//! Hot/Cold Multi-Tenant LRU Manager (`storage.rs`) for 10,000+ isolated users on 1 CPU node.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//!
//! Hardened v1.0.1 invariants:
//! - Zero-TOCTOU, deadlock-free LRU eviction: evicted tenants move to `dir.evicting` until flush
//!   completes AND `Arc::strong_count == 2 && !dirty_flag.load(SeqCst)` proves no concurrent
//!   writer holds a reference or dirtied the slot; any concurrent access rescues the live handle
//!   directly from `dir.evicting` instead of reading stale disk state.
//! - Zero 500 ms data-loss window on `SIGKILL`: every `Irreversible` (`LOCK`), superseding,
//!   tagged, or delete mutation is journaled in `SWAL v1` (`OP_JOURNAL_WRITE` / `OP_DELETE`) and
//!   replayed idempotently over the latest `SSNP v3` snapshot on load/restart.
//! - Shared `RwLock<PayloadWal>` across all tenants -> strictly bounded open FDs (`< 32`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

use crate::codec::Codec;
use crate::controller::TernaryController;
use crate::engine::{
    AdaptivePressureConfig, EngineStats, QueryHit, SenseConfig, SenseCoreEngine, SourceType,
    WriteDecision,
};
use crate::features::CausalFeatureBuilder;
use crate::online::OnlineConfig;
use crate::wal::{JournalOp, PayloadWal, WalStats};

/// Normalize namespace identically to legacy daemons and CLI.
pub fn normalize_namespace(raw: Option<&str>) -> String {
    let Some(s) = raw else {
        return "global".to_string();
    };
    let mut out = String::with_capacity(s.len().min(64));
    let mut prev_sep = false;
    for ch in s.trim().chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches(['.', '_', '-']);
    if trimmed.is_empty() {
        "global".to_string()
    } else {
        trimmed.chars().take(64).collect()
    }
}

#[derive(Debug, Clone, Default)]
pub struct TenantMeta {
    pub step: u64,
    pub total_raw_tokens: u64,
    pub total_refetches: u64,
    pub total_refetch_cost: f64,
}

pub struct TenantSlot {
    pub name: String,
    pub engine: SenseCoreEngine,
    pub fb: CausalFeatureBuilder,
    pub meta: TenantMeta,
    pub dirty: bool,
}

/// Shared handle pairing per-tenant lock with lock-free atomic dirty flag for TOCTOU-free eviction.
struct SharedTenant {
    slot: Mutex<TenantSlot>,
    dirty: AtomicBool,
}

impl SharedTenant {
    fn new(slot: TenantSlot) -> Arc<Self> {
        let d = slot.dirty;
        Arc::new(Self {
            slot: Mutex::new(slot),
            dirty: AtomicBool::new(d),
        })
    }
}

struct HotEntry {
    handle: Arc<SharedTenant>,
    last_touch: u64,
}

type LoadingGate = Arc<(Mutex<bool>, Condvar)>;

struct LoadingGuard<'a> {
    dir: &'a Mutex<LruDirectory>,
    ns: String,
    gate: LoadingGate,
    armed: bool,
}

impl Drop for LoadingGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut d) = self.dir.lock() {
            d.loading.remove(&self.ns);
        }
        let (lock, cvar) = &*self.gate;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
    }
}

struct LruDirectory {
    clock: u64,
    hot: HashMap<String, HotEntry>,
    /// In-flight evicted tenants currently flushing to disk; rescued immediately on concurrent access!
    evicting: HashMap<String, Arc<SharedTenant>>,
    /// Single-flight gates preventing concurrent cold-loads of the same namespace.
    loading: HashMap<String, LoadingGate>,
    lru_order: BTreeSet<(u64, String)>,
    known: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct TenantManagerConfig {
    pub state_dir: PathBuf,
    pub budget_bytes: usize,
    pub d_k: usize,
    pub max_hot_namespaces: usize,
    pub sync_wal_on_write: bool,
    pub online: OnlineConfig,
    pub lock_thresh: f32,
    pub sim_thresh: f32,
}

impl Default for TenantManagerConfig {
    fn default() -> Self {
        Self {
            state_dir: PathBuf::new(),
            budget_bytes: 32768,
            d_k: 128,
            max_hot_namespaces: 512,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            lock_thresh: 0.18,
            sim_thresh: 0.18,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WriteOutcome {
    pub namespace: String,
    pub fact_id: String,
    pub decision: WriteDecision,
    pub controller_score: f32,
    pub stats: EngineStats,
    pub superseded_fact_ids: Vec<String>,
    pub contradiction_fact_ids: Vec<String>,
    pub evicted_fact_ids: Vec<String>,
    pub downgraded_fact_ids: Vec<String>,
    pub tags: Vec<String>,
    pub step: u64,
    pub write_us: f64,
}

#[derive(Debug, Clone)]
pub struct DeleteOutcome {
    pub namespace: String,
    pub fact_id: String,
    pub deleted: bool,
    pub used_bytes: usize,
    pub budget_bytes: usize,
    pub lock_count: usize,
    pub ptr_count: usize,
}

#[derive(Debug, Clone)]
pub struct ResolvedHit {
    pub namespace: String,
    pub fact_id: String,
    pub mode: &'static str,
    pub text: Option<String>,
    pub score: f32,
    pub dense_score: f32,
    pub lexical_score: f32,
    pub via_2hop: bool,
    pub refetched: bool,
    pub refetch_cost: f32,
    pub source_ref: String,
    pub valid_from: u64,
    pub valid_to: u64,
    pub superseded_by: Option<String>,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SnapshotInfo {
    pub namespace: String,
    pub snapshot_bytes: u64,
    pub step: u64,
    pub total_raw_tokens: u64,
    pub total_refetches: u64,
    pub total_refetch_cost: f64,
}

#[derive(Debug, Clone)]
pub struct ManagerStats {
    pub hot_namespaces: usize,
    pub total_namespaces: usize,
    pub max_hot_namespaces: usize,
    pub cold_reloads: u64,
    pub cold_evictions: u64,
    pub wal: WalStats,
}

pub struct TenantManager {
    cfg: TenantManagerConfig,
    snap_dir: PathBuf,
    controller: Option<TernaryController>,
    dir: Mutex<LruDirectory>,
    wal: RwLock<PayloadWal>,
    cold_reloads: AtomicU64,
    cold_evictions: AtomicU64,
}

impl TenantManager {
    pub fn open(
        cfg: TenantManagerConfig,
        controller: Option<TernaryController>,
    ) -> Result<Self, String> {
        fs::create_dir_all(&cfg.state_dir)
            .map_err(|e| format!("failed to create state_dir: {e}"))?;
        let snap_dir = cfg.state_dir.join("snapshots");
        fs::create_dir_all(&snap_dir).map_err(|e| format!("failed to create snap_dir: {e}"))?;

        let wal_path = cfg.state_dir.join("payloads.swal");
        let wal = PayloadWal::open(&wal_path)?;

        // Discover existing persisted snapshots (legacy flat + 256-way sharded) AND WAL journal namespaces!
        // Also validate that any persisted snapshot matches the requested `cfg.d_k`.
        let mut known = HashSet::new();
        let check_snap_file = |ns_name: &str, sp: &std::path::Path, expected_dk: usize| -> Result<(), String> {
            if let Ok(mut f) = fs::File::open(sp) {
                let mut hdr = [0u8; 16];
                if let Ok(n) = std::io::Read::read(&mut f, &mut hdr)
                    && let Some(stored) = crate::engine::snapshot_stored_d_k(&hdr[..n])
                    && stored != expected_dk
                {
                    return Err(format!(
                        "index dimension mismatch for namespace '{ns_name}': stored d_k={stored}, requested d_k={expected_dk} (re-index into a fresh --state-dir or restart with --d-k {stored})"
                    ));
                }
            }
            Ok(())
        };
        if let Ok(rd) = fs::read_dir(&snap_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    if let Ok(sub) = fs::read_dir(&p) {
                        for se in sub.flatten() {
                            let sp = se.path();
                            if sp.extension().and_then(|e| e.to_str()) == Some("snapshot")
                                && let Some(stem) = sp.file_stem().and_then(|s| s.to_str())
                                && !stem.starts_with('.')
                            {
                                let ns_norm = normalize_namespace(Some(stem));
                                check_snap_file(&ns_norm, &sp, cfg.d_k)?;
                                known.insert(ns_norm);
                            }
                        }
                    }
                } else if p.extension().and_then(|e| e.to_str()) == Some("snapshot")
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    && !stem.starts_with('.')
                {
                    let ns_norm = normalize_namespace(Some(stem));
                    check_snap_file(&ns_norm, &p, cfg.d_k)?;
                    known.insert(ns_norm);
                }
            }
        }
        for jns in wal.journal_namespaces() {
            let ns_norm = normalize_namespace(Some(&jns));
            for op in wal.journal_entries_after(&ns_norm, 0) {
                if let JournalOp::Write { key_vec, .. } = op
                    && !key_vec.is_empty()
                    && key_vec.len() != cfg.d_k
                {
                    let stored = key_vec.len();
                    return Err(format!(
                        "index dimension mismatch for namespace '{ns_norm}': stored d_k={stored}, requested d_k={} (re-index into a fresh --state-dir or restart with --d-k {stored})",
                        cfg.d_k
                    ));
                }
            }
            known.insert(ns_norm);
        }

        let max_hot = cfg.max_hot_namespaces.max(1);
        let mut norm_cfg = cfg;
        norm_cfg.max_hot_namespaces = max_hot;

        Ok(Self {
            cfg: norm_cfg,
            snap_dir,
            controller,
            dir: Mutex::new(LruDirectory {
                clock: 0,
                hot: HashMap::with_capacity(max_hot.min(1024)),
                evicting: HashMap::new(),
                loading: HashMap::new(),
                lru_order: BTreeSet::new(),
                known,
            }),
            wal: RwLock::new(wal),
            cold_reloads: AtomicU64::new(0),
            cold_evictions: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &TenantManagerConfig {
        &self.cfg
    }

    pub fn controller(&self) -> Option<&TernaryController> {
        self.controller.as_ref()
    }

    pub fn controller_weight_bytes(&self) -> usize {
        self.controller
            .as_ref()
            .map_or(0, TernaryController::packed_weight_bytes)
    }

    fn new_engine(&self) -> SenseCoreEngine {
        let mut eng = SenseCoreEngine::new(
            SenseConfig {
                budget_bytes: self.cfg.budget_bytes,
                d_k: self.cfg.d_k,
                codec: Codec::Ternary158Bit,
                sim_thresh: self.cfg.sim_thresh,
                lock_thresh: self.cfg.lock_thresh,
                max_refetch_budget: 0.55,
                top_k: 5,
                irrev_weight: 3.0,
                gate: AdaptivePressureConfig {
                    tau_irrev_full: 0.55,
                    tau_rec_full: 0.35,
                    tau_noise_floor: 0.20,
                    ..AdaptivePressureConfig::default()
                },
            },
            self.controller.clone(),
        );
        if self.cfg.online.enabled {
            eng.configure_online(self.cfg.online);
        }
        eng
    }

    fn snap_paths(&self, ns: &str) -> (PathBuf, PathBuf) {
        let shard = (crate::wal::fnv1a_64(ns.as_bytes()) & 0xFF) as u8;
        let dir = self.snap_dir.join(format!("{shard:02x}"));
        (
            dir.join(format!("{ns}.snapshot")),
            dir.join(format!("{ns}.meta.json")),
        )
    }

    fn legacy_flat_snap_paths(&self, ns: &str) -> (PathBuf, PathBuf) {
        (
            self.snap_dir.join(format!("{ns}.snapshot")),
            self.snap_dir.join(format!("{ns}.meta.json")),
        )
    }

    fn promote_into_hot(dir: &mut LruDirectory, ns: &str, handle: Arc<SharedTenant>) {
        dir.known.insert(ns.to_string());
        dir.clock = dir.clock.saturating_add(1);
        let ts = dir.clock;
        if let Some(prev) = dir.hot.insert(
            ns.to_string(),
            HotEntry {
                handle,
                last_touch: ts,
            },
        ) {
            dir.lru_order.remove(&(prev.last_touch, ns.to_string()));
        }
        dir.lru_order.insert((ts, ns.to_string()));
    }

    fn stage_excess_evictions(
        dir: &mut LruDirectory,
        protect_ns: &str,
        max_hot: usize,
    ) -> Vec<(String, Arc<SharedTenant>)> {
        let mut victims = Vec::new();
        while dir.hot.len() > max_hot {
            let victim_key = dir
                .lru_order
                .iter()
                .find(|(_, cand_ns)| {
                    cand_ns != protect_ns
                        && dir
                            .hot
                            .get(cand_ns)
                            .is_some_and(|e| Arc::strong_count(&e.handle) == 1)
                })
                .cloned();
            let Some((old_ts, victim_ns)) = victim_key else {
                break;
            };
            dir.lru_order.remove(&(old_ts, victim_ns.clone()));
            if let Some(entry) = dir.hot.remove(&victim_ns) {
                let vh = entry.handle;
                dir.evicting.insert(victim_ns.clone(), Arc::clone(&vh));
                victims.push((victim_ns, vh));
            }
        }
        victims
    }

    /// Acquire a hot tenant handle (rescuing in-flight evictions or single-flight cold-reloading + replaying WAL).
    fn acquire_tenant(
        &self,
        ns: &str,
        create_if_missing: bool,
    ) -> Result<Option<Arc<SharedTenant>>, String> {
        let gate: LoadingGate = loop {
            let mut wait_gate: Option<LoadingGate> = None;
            let fast_hit = {
                let mut dir = self
                    .dir
                    .lock()
                    .map_err(|_| "tenant dir lock poisoned".to_string())?;
                if dir.hot.contains_key(ns) {
                    dir.clock = dir.clock.saturating_add(1);
                    let new_ts = dir.clock;
                    if let Some(entry) = dir.hot.get_mut(ns) {
                        let old_ts = entry.last_touch;
                        let handle = Arc::clone(&entry.handle);
                        entry.last_touch = new_ts;
                        dir.lru_order.remove(&(old_ts, ns.to_string()));
                        dir.lru_order.insert((new_ts, ns.to_string()));
                        let victims = if dir.hot.len() > self.cfg.max_hot_namespaces {
                            Self::stage_excess_evictions(&mut dir, ns, self.cfg.max_hot_namespaces)
                        } else {
                            Vec::new()
                        };
                        Some((handle, victims))
                    } else {
                        None
                    }
                } else if let Some(ev_handle) = dir.evicting.remove(ns) {
                    // Rescue in-flight evicting tenant directly into hot (never read stale disk!)
                    Self::promote_into_hot(&mut dir, ns, Arc::clone(&ev_handle));
                    let victims = if dir.hot.len() > self.cfg.max_hot_namespaces {
                        Self::stage_excess_evictions(&mut dir, ns, self.cfg.max_hot_namespaces)
                    } else {
                        Vec::new()
                    };
                    Some((ev_handle, victims))
                } else if let Some(in_flight) = dir.loading.get(ns) {
                    wait_gate = Some(Arc::clone(in_flight));
                    None
                } else {
                    if !create_if_missing && !dir.known.contains(ns) {
                        return Ok(None);
                    }
                    let new_gate: LoadingGate = Arc::new((Mutex::new(false), Condvar::new()));
                    dir.loading.insert(ns.to_string(), Arc::clone(&new_gate));
                    break new_gate;
                }
            };

            if let Some((handle, victims)) = fast_hit {
                for (vns, vhandle) in victims {
                    self.finish_staged_eviction(&vns, vhandle);
                }
                return Ok(Some(handle));
            }
            if let Some(wg) = wait_gate {
                let (lock, cvar) = &*wg;
                if let Ok(mut done) = lock.lock() {
                    while !*done {
                        done = match cvar.wait(done) {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                    }
                }
            }
        };

        let mut load_guard = LoadingGuard {
            dir: &self.dir,
            ns: ns.to_string(),
            gate: Arc::clone(&gate),
            armed: true,
        };

        // Cold load or create OUTSIDE global directory lock so other tenants run concurrently.
        let (sharded_snap, sharded_meta) = self.snap_paths(ns);
        let (snap_p, meta_p) = if sharded_snap.exists() {
            (sharded_snap, sharded_meta)
        } else {
            self.legacy_flat_snap_paths(ns)
        };
        let mut eng = self.new_engine();
        let mut meta = TenantMeta::default();
        let mut was_cold_reload = false;
        let mut snap_step = 0u64;
        if let Ok(bytes) = fs::read(&snap_p) {
            if let Some(stored_dk) = crate::engine::snapshot_stored_d_k(&bytes)
                && stored_dk != self.cfg.d_k
            {
                return Err(format!(
                    "index dimension mismatch for namespace '{ns}': stored d_k={stored_dk}, requested d_k={} (re-index into a fresh --state-dir or restart with --d-k {stored_dk})",
                    self.cfg.d_k
                ));
            }
            if eng.load_snapshot_bytes(&bytes).is_ok() {
                was_cold_reload = true;
                snap_step = eng.cur_step();
                meta.step = snap_step.max(eng.stats().total_writes);
                if let Ok(meta_str) = fs::read_to_string(&meta_p) {
                    parse_meta_json_lossy(&meta_str, &mut meta);
                    snap_step = snap_step.max(meta.step);
                }
            } else {
                eng.reset();
            }
        }

        // Replay any committed SWAL v1 journal entries newer than `snap_step` (eliminates SIGKILL loss!)
        let mut replayed_any = false;
        if let Ok(wal_guard) = self.wal.read() {
            // Re-hydrate tags on restored active LOCK slots and archived tokens for PTR history
            if was_cold_reload {
                for h in eng.top_locks(256) {
                    let t = wal_guard.get_tags(ns, &h.fact_id);
                    if !t.is_empty() {
                        eng.set_fact_tags(&h.fact_id, t, h.payload.as_deref().unwrap_or(""));
                    }
                }
                for arch_fid in eng.archived_ptr_fact_ids() {
                    if let Some(txt) = wal_guard.get(ns, &arch_fid) {
                        eng.hydrate_archived_tokens(&arch_fid, &txt);
                    }
                }
            }
            let ops = wal_guard.journal_entries_after(ns, snap_step);
            for op in ops {
                match op {
                    JournalOp::Write {
                        fact_id,
                        source_type,
                        lam,
                        step,
                        source_ref,
                        payload,
                        auto_supersede,
                        explicit_supersedes,
                        tags,
                        key_vec,
                        ctrl_features,
                    } => {
                        let src = SourceType::from_u8(source_type).unwrap_or(SourceType::Irreversible);
                        let _ = eng.write_bitemporal(
                            fact_id.clone(),
                            step,
                            src,
                            lam,
                            &key_vec,
                            &ctrl_features,
                            payload.clone(),
                            source_ref,
                            auto_supersede,
                            explicit_supersedes.as_deref(),
                        );
                        if !tags.is_empty() {
                            eng.set_fact_tags(&fact_id, tags, &payload);
                        }
                        if step > meta.step {
                            meta.step = step;
                        }
                        replayed_any = true;
                    }
                    JournalOp::Delete { fact_id, step } => {
                        let _ = eng.delete(&fact_id);
                        if step > meta.step {
                            meta.step = step;
                        }
                        replayed_any = true;
                    }
                }
            }
        }
        if was_cold_reload {
            self.cold_reloads.fetch_add(1, Ordering::Relaxed);
        }

        let new_handle = SharedTenant::new(TenantSlot {
            name: ns.to_string(),
            engine: eng,
            fb: CausalFeatureBuilder::default(),
            meta,
            dirty: replayed_any,
        });

        // Insert into hot table, release single-flight gate, and stage excess LRU victims
        let evicted: Vec<(String, Arc<SharedTenant>)> = {
            let mut dir = self
                .dir
                .lock()
                .map_err(|_| "tenant dir lock poisoned".to_string())?;
            dir.loading.remove(ns);
            load_guard.armed = false;
            Self::promote_into_hot(&mut dir, ns, Arc::clone(&new_handle));
            Self::stage_excess_evictions(&mut dir, ns, self.cfg.max_hot_namespaces)
        };
        {
            let (lock, cvar) = &*gate;
            if let Ok(mut done) = lock.lock() {
                *done = true;
                cvar.notify_all();
            }
        }

        // Flush staged victims OUTSIDE global directory lock, then finalize eviction under lock
        for (vns, vhandle) in evicted {
            self.finish_staged_eviction(&vns, vhandle);
        }

        Ok(Some(new_handle))
    }

    fn finish_staged_eviction(&self, vns: &str, vhandle: Arc<SharedTenant>) {
        // Step B: flush snapshot to disk while holding only the victim's own slot lock
        if let Ok(mut guard) = vhandle.slot.lock()
            && guard.dirty
            && self.flush_slot_locked(&mut guard, false).is_ok()
        {
            vhandle.dirty.store(false, Ordering::SeqCst);
        }
        // Step C: acquire dir lock; only drop from `evicting` if still present, clean, and unreferenced!
        if let Ok(mut dir) = self.dir.lock()
            && let Some(staged) = dir.evicting.get(vns)
            && Arc::ptr_eq(staged, &vhandle)
        {
            let still_referenced = Arc::strong_count(&vhandle) > 2;
            let got_dirtied = vhandle.dirty.load(Ordering::SeqCst);
            if still_referenced || got_dirtied {
                if let Some(vh) = dir.evicting.remove(vns) {
                    Self::promote_into_hot(&mut dir, vns, vh);
                }
            } else {
                dir.evicting.remove(vns);
                self.cold_evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn flush_slot_locked(
        &self,
        slot: &mut TenantSlot,
        durable: bool,
    ) -> Result<SnapshotInfo, String> {
        let (snap_p, meta_p) = self.snap_paths(&slot.name);
        let Some(parent) = snap_p.parent() else {
            return Err("invalid snapshot parent path".into());
        };
        let _ = fs::create_dir_all(parent);
        let tid = format!("{:?}", std::thread::current().id());
        let tid_clean: String = tid.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let snap_tmp = parent.join(format!(".{}.snapshot.tmp.{tid_clean}", slot.name));

        let snap_bytes = slot.engine.save_snapshot_bytes();
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&snap_tmp)
                .map_err(|e| format!("open snap tmp failed: {e}"))?;
            f.write_all(&snap_bytes)
                .map_err(|e| format!("write snap tmp failed: {e}"))?;
            if durable {
                f.sync_data()
                    .map_err(|e| format!("sync snap tmp failed: {e}"))?;
            }
        }
        fs::rename(&snap_tmp, &snap_p).map_err(|e| format!("rename snap failed: {e}"))?;

        if durable {
            let meta_tmp = parent.join(format!(".{}.meta.json.tmp.{tid_clean}", slot.name));
            let meta_json = format!(
                "{{\"namespace\":\"{}\",\"step\":{},\"total_raw_tokens\":{},\"total_refetches\":{},\"total_refetch_cost\":{:.6}}}",
                slot.name,
                slot.meta.step,
                slot.meta.total_raw_tokens,
                slot.meta.total_refetches,
                slot.meta.total_refetch_cost
            );
            {
                let mut f = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&meta_tmp)
                    .map_err(|e| format!("open meta tmp failed: {e}"))?;
                f.write_all(meta_json.as_bytes())
                    .map_err(|e| format!("write meta tmp failed: {e}"))?;
                f.sync_data()
                    .map_err(|e| format!("sync meta tmp failed: {e}"))?;
            }
            fs::rename(&meta_tmp, &meta_p).map_err(|e| format!("rename meta failed: {e}"))?;
        }

        slot.dirty = false;
        let flushed_step = slot.meta.step;
        if durable && let Ok(mut wal) = self.wal.write() {
            wal.mark_snapshot_step(&slot.name, flushed_step);
        }

        Ok(SnapshotInfo {
            namespace: slot.name.clone(),
            snapshot_bytes: snap_bytes.len() as u64,
            step: slot.meta.step,
            total_raw_tokens: slot.meta.total_raw_tokens,
            total_refetches: slot.meta.total_refetches,
            total_refetch_cost: slot.meta.total_refetch_cost,
        })
    }

    /// Write a fact (`LOCK / BitPointer / EVICT`) + crash-safe `SWAL v1` append + optional `tags`.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &self,
        raw_ns: Option<&str>,
        fact_id: String,
        src: SourceType,
        lam: f32,
        key_vec: &[f32],
        s_sem64: Option<&[f32]>,
        explicit_ctrl_f: Option<&[f32]>,
        text: String,
        source_ref: String,
        auto_supersede: bool,
        explicit_supersedes: Option<&str>,
    ) -> Result<WriteOutcome, String> {
        self.write_with_tags(
            raw_ns,
            fact_id,
            src,
            lam,
            key_vec,
            s_sem64,
            explicit_ctrl_f,
            text,
            source_ref,
            auto_supersede,
            explicit_supersedes,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_with_tags(
        &self,
        raw_ns: Option<&str>,
        fact_id: String,
        src: SourceType,
        lam: f32,
        key_vec: &[f32],
        s_sem64: Option<&[f32]>,
        explicit_ctrl_f: Option<&[f32]>,
        text: String,
        source_ref: String,
        auto_supersede: bool,
        explicit_supersedes: Option<&str>,
        tags: Vec<String>,
    ) -> Result<WriteOutcome, String> {
        let ns = normalize_namespace(raw_ns);
        let Some(handle) = self.acquire_tenant(&ns, true)? else {
            return Err("failed to allocate tenant".into());
        };
        let est_tokens = ((text.split_whitespace().count() as f64) * 1.33).max(1.0) as u64;
        let clean_tags: Vec<String> = tags
            .into_iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .take(16)
            .collect();

        let (
            dec,
            score,
            sup_ids,
            contr_ids,
            evicted_ids,
            downgraded_ids,
            st,
            step,
            write_us,
            ctrl_used,
        ) = {
            let mut slot = handle
                .slot
                .lock()
                .map_err(|_| "tenant lock poisoned".to_string())?;
            slot.meta.total_raw_tokens = slot.meta.total_raw_tokens.saturating_add(est_tokens);
            let built_buf: [f32; 76];
            let ctrl_slice: &[f32] = if let Some(cf) = explicit_ctrl_f {
                cf
            } else if let Some(sem) = s_sem64 {
                built_buf = slot.fb.build(sem, &text, src as u8, lam);
                &built_buf
            } else if self.cfg.online.enabled && !key_vec.is_empty() {
                let mut folded = [0.0f32; 64];
                for (idx, &v) in key_vec.iter().enumerate() {
                    if v.is_finite() {
                        folded[idx & 63] += v;
                    }
                }
                let norm = folded.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-8 {
                    for x in &mut folded {
                        *x /= norm;
                    }
                }
                built_buf = slot.fb.build(&folded, &text, src as u8, lam);
                &built_buf
            } else {
                &[]
            };
            slot.meta.step = slot.meta.step.saturating_add(1);
            let step = slot.meta.step;
            let t0 = Instant::now();
            let (dec, sc, sups, contrs) = slot.engine.write_bitemporal(
                fact_id.clone(),
                step,
                src,
                lam,
                key_vec,
                ctrl_slice,
                text.clone(),
                source_ref.clone(),
                auto_supersede,
                explicit_supersedes,
            );
            let ev_ids = slot.engine.last_evicted_fact_ids().to_vec();
            let dg_ids = slot.engine.last_downgraded_fact_ids().to_vec();
            if !clean_tags.is_empty() && dec != WriteDecision::Evict {
                slot.engine
                    .set_fact_tags(&fact_id, clean_tags.clone(), &text);
            }
            let write_us = t0.elapsed().as_secs_f64() * 1e6;
            slot.dirty = true;
            handle.dirty.store(true, Ordering::SeqCst);
            let st = slot.engine.stats();
            let ctrl_vec = if src == SourceType::Irreversible
                || auto_supersede
                || explicit_supersedes.is_some()
                || !clean_tags.is_empty()
            {
                ctrl_slice.to_vec()
            } else {
                Vec::new()
            };
            (dec, sc, sups, contrs, ev_ids, dg_ids, st, step, write_us, ctrl_vec)
        };

        // Journal ALL Irreversible / LOCK / superseding / tagged writes in SWAL v1 to eliminate
        // the 500 ms SIGKILL data-loss window; write compact OP_PUT for plain Cheap/Tool payloads!
        let needs_journal = (dec != WriteDecision::Evict)
            && (src == SourceType::Irreversible
                || !lam.is_finite()
                || dec == WriteDecision::Lock
                || auto_supersede
                || explicit_supersedes.is_some()
                || !clean_tags.is_empty());

        if needs_journal {
            let mut wal = self
                .wal
                .write()
                .map_err(|_| "wal write lock poisoned".to_string())?;
            wal.put_journal(
                &ns,
                &fact_id,
                src as u8,
                lam,
                step,
                &source_ref,
                &text,
                auto_supersede,
                explicit_supersedes,
                &clean_tags,
                key_vec,
                &ctrl_used,
                self.cfg.sync_wal_on_write,
            )?;
        } else if dec != WriteDecision::Evict && src != SourceType::Irreversible && lam.is_finite() {
            let mut wal = self
                .wal
                .write()
                .map_err(|_| "wal write lock poisoned".to_string())?;
            wal.put(
                &ns,
                &fact_id,
                src as u8,
                lam,
                step,
                &source_ref,
                &text,
                self.cfg.sync_wal_on_write,
            )?;
        }

        Ok(WriteOutcome {
            namespace: ns,
            fact_id,
            decision: dec,
            controller_score: score,
            stats: st,
            superseded_fact_ids: sup_ids,
            contradiction_fact_ids: contr_ids,
            evicted_fact_ids: evicted_ids,
            downgraded_fact_ids: downgraded_ids,
            tags: clean_tags,
            step,
            write_us,
        })
    }

    /// Delete a fact from namespace engine (L1/L2, BM25, MicroGraph, tags) and append WAL tombstone.
    pub fn delete(&self, raw_ns: Option<&str>, fact_id: &str) -> Result<DeleteOutcome, String> {
        let ns = normalize_namespace(raw_ns);
        let Some(handle) = self.acquire_tenant(&ns, false)? else {
            return Ok(DeleteOutcome {
                namespace: ns,
                fact_id: fact_id.to_string(),
                deleted: false,
                used_bytes: 0,
                budget_bytes: self.cfg.budget_bytes,
                lock_count: 0,
                ptr_count: 0,
            });
        };

        let (deleted, st, step) = {
            let mut slot = handle
                .slot
                .lock()
                .map_err(|_| "tenant lock poisoned".to_string())?;
            let removed = slot.engine.delete(fact_id);
            slot.meta.step = slot.meta.step.saturating_add(1);
            let step = slot.meta.step;
            if removed {
                slot.dirty = true;
                handle.dirty.store(true, Ordering::SeqCst);
            }
            (removed, slot.engine.stats(), step)
        };

        if deleted {
            let mut wal = self
                .wal
                .write()
                .map_err(|_| "wal write lock poisoned".to_string())?;
            wal.delete_at_step(&ns, fact_id, step, self.cfg.sync_wal_on_write)?;
        }

        Ok(DeleteOutcome {
            namespace: ns,
            fact_id: fact_id.to_string(),
            deleted,
            used_bytes: st.used_bytes,
            budget_bytes: st.budget_bytes,
            lock_count: st.lock_count,
            ptr_count: st.ptr_count,
        })
    }

    /// Query one namespace and resolve PTR hits via O(1) `SWAL pread`.
    /// When `min_score` is `Some(ms)`, only hits with `dense_score >= ms || lexical_score >= 4.0`
    /// are returned.
    #[allow(clippy::too_many_arguments)]
    pub fn query_one(
        &self,
        ns: &str,
        query_vec: &[f32],
        query_text: &str,
        top_k: usize,
        hybrid: bool,
        as_of: Option<u64>,
        include_history: bool,
        enable_graph_hop: bool,
        min_score: Option<f32>,
    ) -> Result<(Vec<ResolvedHit>, f64), String> {
        let Some(handle) = self.acquire_tenant(ns, false)? else {
            return Ok((Vec::new(), 0.0));
        };

        let (raw_hits, hit_tags, doc_count, q_us) = {
            let mut slot = handle
                .slot
                .lock()
                .map_err(|_| "tenant lock poisoned".to_string())?;
            let step = slot.meta.step;
            let t0 = Instant::now();
            let hits = if as_of.is_some() || include_history {
                slot.engine.query_bitemporal(
                    query_vec,
                    if hybrid { query_text } else { "" },
                    step,
                    Some(top_k),
                    10.0,
                    if hybrid { 0.8 } else { 0.0 },
                    as_of,
                    include_history,
                )
            } else if hybrid && !query_text.is_empty() {
                slot.engine.query_hybrid_graph(
                    query_vec,
                    query_text,
                    step,
                    Some(top_k),
                    10.0,
                    0.8,
                    enable_graph_hop,
                    0.72,
                    0.05,
                    1,
                )
            } else {
                slot.engine.query(query_vec, step, Some(top_k))
            };
            let qus = t0.elapsed().as_secs_f64() * 1e6;
            let dcount = slot.engine.lexical_doc_count();
            let tags_vec: Vec<Vec<String>> = hits
                .iter()
                .map(|h| slot.engine.fact_tags(&h.fact_id))
                .collect();
            (hits, tags_vec, dcount, qus)
        };

        if raw_hits.is_empty() {
            return Ok((Vec::new(), q_us));
        }

        // Scale exact-match BM25 rescue threshold for tiny corpora (1-3 docs have smaller IDF).
        let lex_rescue_thresh = match doc_count {
            0 | 1 => 1.2f32,
            2 => 2.0f32,
            3 => 3.0f32,
            _ => 4.0f32,
        };

        // Check 1-hop direct hits against `min_score`: if NO direct hit passes, abstain cleanly
        // (2-hop bridges must never invent answers for irrelevant queries); if >= 1 direct hit
        // passes, preserve 2-hop hits expanded from passing anchors.
        if let Some(ms) = min_score
            && ms.is_finite()
        {
            let has_passing_direct = raw_hits
                .iter()
                .any(|h| !h.via_2hop && (h.dense_score >= ms || h.lexical_score >= lex_rescue_thresh));
            if !has_passing_direct {
                return Ok((Vec::new(), q_us));
            }
        }

        let mut resolved = Vec::with_capacity(raw_hits.len());
        let mut ptr_refetches = 0u64;
        let mut ptr_cost = 0.0f64;

        let wal_guard = self
            .wal
            .read()
            .map_err(|_| "wal read lock poisoned".to_string())?;
        for (h, eng_tags) in raw_hits.into_iter().zip(hit_tags) {
            if let Some(ms) = min_score
                && ms.is_finite()
                && !h.via_2hop
                && h.dense_score < ms
                && h.lexical_score < lex_rescue_thresh
            {
                continue;
            }
            let tags = if !eng_tags.is_empty() {
                eng_tags
            } else {
                wal_guard.get_tags(ns, &h.fact_id)
            };
            if matches!(h.mode, crate::engine::SlotMode::Lock) {
                resolved.push(ResolvedHit {
                    namespace: ns.to_string(),
                    fact_id: h.fact_id,
                    mode: "LOCK",
                    text: h.payload,
                    score: h.score,
                    dense_score: h.dense_score,
                    lexical_score: h.lexical_score,
                    via_2hop: h.via_2hop,
                    refetched: false,
                    refetch_cost: 0.0,
                    source_ref: h.source_ref,
                    valid_from: h.valid_from,
                    valid_to: h.valid_to,
                    superseded_by: h.superseded_by,
                    tags,
                });
            } else {
                let text = wal_guard.get(ns, &h.fact_id);
                let lam_c = if h.lam.is_finite() { h.lam } else { 0.0 };
                ptr_refetches += 1;
                ptr_cost += f64::from(lam_c);
                resolved.push(ResolvedHit {
                    namespace: ns.to_string(),
                    fact_id: h.fact_id,
                    mode: "PTR",
                    text,
                    score: h.score,
                    dense_score: h.dense_score,
                    lexical_score: h.lexical_score,
                    via_2hop: h.via_2hop,
                    refetched: true,
                    refetch_cost: lam_c,
                    source_ref: h.source_ref,
                    valid_from: h.valid_from,
                    valid_to: h.valid_to,
                    superseded_by: h.superseded_by,
                    tags,
                });
            }
        }
        drop(wal_guard);

        if ptr_refetches > 0
            && let Ok(mut slot) = handle.slot.lock()
        {
            slot.meta.total_refetches = slot.meta.total_refetches.saturating_add(ptr_refetches);
            slot.meta.total_refetch_cost += ptr_cost;
            slot.dirty = true;
            handle.dirty.store(true, Ordering::SeqCst);
        }

        Ok((resolved, q_us))
    }

    pub fn top_locks(&self, ns: &str, limit: usize) -> Result<Vec<QueryHit>, String> {
        let Some(handle) = self.acquire_tenant(ns, false)? else {
            return Ok(Vec::new());
        };
        let slot = handle
            .slot
            .lock()
            .map_err(|_| "tenant lock poisoned".to_string())?;
        Ok(slot.engine.top_locks(limit))
    }

    pub fn namespace_stats(&self, raw_ns: &str) -> Result<(EngineStats, TenantMeta), String> {
        let ns = normalize_namespace(Some(raw_ns));
        let Some(handle) = self.acquire_tenant(&ns, true)? else {
            return Err("failed to load namespace".into());
        };
        let slot = handle
            .slot
            .lock()
            .map_err(|_| "tenant lock poisoned".to_string())?;
        Ok((slot.engine.stats(), slot.meta.clone()))
    }

    pub fn snapshot(&self, raw_ns: Option<&str>) -> Result<Vec<SnapshotInfo>, String> {
        if let Some(rns) = raw_ns {
            let ns = normalize_namespace(Some(rns));
            let Some(handle) = self.acquire_tenant(&ns, true)? else {
                return Ok(Vec::new());
            };
            let mut slot = handle
                .slot
                .lock()
                .map_err(|_| "tenant lock poisoned".to_string())?;
            let info = self.flush_slot_locked(&mut slot, true)?;
            handle.dirty.store(false, Ordering::SeqCst);
            if let Ok(wal) = self.wal.read() {
                let _ = wal.sync();
            }
            return Ok(vec![info]);
        }

        let handles: Vec<Arc<SharedTenant>> = {
            let dir = self
                .dir
                .lock()
                .map_err(|_| "tenant dir lock poisoned".to_string())?;
            dir.hot.values().map(|e| Arc::clone(&e.handle)).collect()
        };
        let mut saved = Vec::with_capacity(handles.len());
        for h in handles {
            if let Ok(mut guard) = h.slot.lock() {
                saved.push(self.flush_slot_locked(&mut guard, true)?);
                h.dirty.store(false, Ordering::SeqCst);
            }
        }
        if let Ok(wal) = self.wal.read() {
            let _ = wal.sync();
        }
        Ok(saved)
    }

    pub fn flush_dirty(&self) {
        let handles: Vec<Arc<SharedTenant>> = match self.dir.lock() {
            Ok(dir) => dir.hot.values().map(|e| Arc::clone(&e.handle)).collect(),
            Err(_) => return,
        };
        let mut any_dirty = false;
        for h in handles {
            if !h.dirty.load(Ordering::Relaxed) {
                continue;
            }
            if let Ok(mut guard) = h.slot.lock()
                && guard.dirty
            {
                if self.flush_slot_locked(&mut guard, true).is_ok() {
                    h.dirty.store(false, Ordering::SeqCst);
                }
                any_dirty = true;
            }
        }
        if any_dirty && let Ok(wal) = self.wal.read() {
            let _ = wal.sync();
        }
    }

    /// Run automatic WAL compaction if dead-record threshold is exceeded.
    pub fn maybe_compact_wal(&self) -> Result<Option<WalStats>, String> {
        let should = self
            .wal
            .read()
            .map_err(|_| "wal read lock poisoned".to_string())?
            .should_compact();
        if !should {
            return Ok(None);
        }
        let mut wal = self
            .wal
            .write()
            .map_err(|_| "wal write lock poisoned".to_string())?;
        if wal.should_compact() {
            Ok(Some(wal.compact()?))
        } else {
            Ok(None)
        }
    }

    pub fn list_namespaces(&self) -> Result<Vec<(String, Option<EngineStats>)>, String> {
        let (all_names, hot_handles): (Vec<String>, HashMap<String, Arc<SharedTenant>>) = {
            let dir = self
                .dir
                .lock()
                .map_err(|_| "tenant dir lock poisoned".to_string())?;
            let mut names: Vec<String> = dir.known.iter().cloned().collect();
            names.sort();
            let hot_map = dir
                .hot
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(&v.handle)))
                .collect();
            (names, hot_map)
        };

        let mut out = Vec::with_capacity(all_names.len());
        for name in all_names {
            let st = hot_handles
                .get(&name)
                .and_then(|h| h.slot.lock().ok())
                .map(|g| g.engine.stats());
            out.push((name, st));
        }
        Ok(out)
    }

    pub fn manager_stats(&self) -> Result<ManagerStats, String> {
        let (hot_n, total_n) = {
            let dir = self
                .dir
                .lock()
                .map_err(|_| "tenant dir lock poisoned".to_string())?;
            (dir.hot.len(), dir.known.len())
        };
        let wal_st = self
            .wal
            .read()
            .map_err(|_| "wal read lock poisoned".to_string())?
            .stats();
        Ok(ManagerStats {
            hot_namespaces: hot_n,
            total_namespaces: total_n,
            max_hot_namespaces: self.cfg.max_hot_namespaces,
            cold_reloads: self.cold_reloads.load(Ordering::Relaxed),
            cold_evictions: self.cold_evictions.load(Ordering::Relaxed),
            wal: wal_st,
        })
    }

    pub fn compact_wal(&self) -> Result<WalStats, String> {
        let mut wal = self
            .wal
            .write()
            .map_err(|_| "wal write lock poisoned".to_string())?;
        wal.compact()
    }
}

fn parse_meta_json_lossy(s: &str, out: &mut TenantMeta) {
    if let Some(v) = extract_u64_field(s, "\"step\"") {
        out.step = v;
    }
    if let Some(v) = extract_u64_field(s, "\"total_raw_tokens\"") {
        out.total_raw_tokens = v;
    }
    if let Some(v) = extract_u64_field(s, "\"total_refetches\"") {
        out.total_refetches = v;
    }
    if let Some(v) = extract_f64_field(s, "\"total_refetch_cost\"") {
        out.total_refetch_cost = v;
    }
}

fn extract_u64_field(s: &str, key: &str) -> Option<u64> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    let end = val
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(val.len());
    val[..end].parse::<u64>().ok()
}

fn extract_f64_field(s: &str, key: &str) -> Option<f64> {
    let pos = s.find(key)?;
    let rest = &s[pos + key.len()..];
    let colon = rest.find(':')?;
    let val = rest[colon + 1..].trim_start();
    let end = val
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(val.len());
    val[..end].parse::<f64>().ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_state_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("sense_storage_test_{tag}_{nanos}"))
    }

    fn unit_vec(d_k: usize, seed: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..d_k)
            .map(|i| (((i + 1) as f32) * 0.17 + (seed as f32) * 0.73).sin())
            .collect();
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        for x in &mut v {
            *x /= n;
        }
        v
    }

    #[test]
    fn test_hot_cold_lru_eviction_reload_and_isolation() {
        let dir = tmp_state_dir("lru");
        let cfg = TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 8192,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        };
        let mgr = TenantManager::open(cfg.clone(), None).unwrap();

        for t in 0..12usize {
            let ns = format!("user_{t:03}");
            let v = unit_vec(128, t + 1);
            mgr.write(
                Some(&ns),
                format!("f_{t}"),
                SourceType::Irreversible,
                f32::INFINITY,
                &v,
                None,
                None,
                format!("Secret invariant for {ns} code=ERR_{t:04}"),
                format!("src://{ns}"),
                false,
                None,
            )
            .unwrap();
            mgr.write(
                Some(&ns),
                format!("ptr_{t}"),
                SourceType::Cheap,
                0.08,
                &unit_vec(128, t + 101),
                None,
                None,
                format!("Recoverable file payload for {ns} token=TOK_{t:04}"),
                format!("file://{ns}.go"),
                false,
                None,
            )
            .unwrap();
        }

        let mst = mgr.manager_stats().unwrap();
        assert!(mst.hot_namespaces <= 4);
        assert_eq!(mst.total_namespaces, 12);
        assert!(mst.cold_evictions >= 8);

        let (hits, _) = mgr
            .query_one("user_000", &unit_vec(128, 1), "ERR_0000", 3, true, None, false, true, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].fact_id, "f_0");
        assert!(hits[0].text.as_deref().unwrap_or("").contains("user_000"));
        assert!(mgr.manager_stats().unwrap().cold_reloads >= 1);

        let (iso_hits, _) = mgr
            .query_one("user_000", &unit_vec(128, 12), "ERR_0011", 5, true, None, false, true, None)
            .unwrap();
        for h in &iso_hits {
            assert_eq!(h.namespace, "user_000");
            assert!(!h.text.as_deref().unwrap_or("").contains("user_011"));
        }

        mgr.flush_dirty();
        drop(mgr);

        let mgr2 = TenantManager::open(cfg, None).unwrap();
        assert_eq!(mgr2.manager_stats().unwrap().hot_namespaces, 0);
        assert_eq!(mgr2.manager_stats().unwrap().total_namespaces, 12);
        let (hits2, _) = mgr2
            .query_one("user_005", &unit_vec(128, 106), "TOK_0005", 3, true, None, false, true, None)
            .unwrap();
        assert!(!hits2.is_empty());
        assert!(hits2[0].text.as_deref().unwrap_or("").contains("TOK_0005"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_r9_toctou_16_threads_evict_reload_zero_lost_writes() {
        let dir = tmp_state_dir("toctou_16t");
        let cfg = TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 16384,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        };
        let mgr = Arc::new(TenantManager::open(cfg, None).unwrap());

        // 16 threads hammer 32 namespaces with max_hot_namespaces=4 (always >=16 evictable victims!)
        let mut joins = Vec::new();
        for tid in 0..16usize {
            let m = Arc::clone(&mgr);
            joins.push(thread::spawn(move || {
                for iter in 0..64usize {
                    let ns_id = (tid * 2 + iter) % 32;
                    let ns = format!("ns_{ns_id:02}");
                    let fid = format!("t{tid}_i{iter}");
                    let v = unit_vec(128, tid * 100 + iter + 1);
                    let w = m
                        .write(
                            Some(&ns),
                            fid.clone(),
                            SourceType::Irreversible,
                            f32::INFINITY,
                            &v,
                            None,
                            None,
                            format!("Rule {fid} in {ns} marker=M_{tid}_{iter}"),
                            "test://toctou".into(),
                            false,
                            None,
                        )
                        .unwrap();
                    assert!(w.step >= 1);
                    if iter % 4 == 0 {
                        let (hits, _) = m
                            .query_one(&ns, &v, &format!("M_{tid}_{iter}"), 5, true, None, false, false, None)
                            .unwrap();
                        assert!(
                            hits.iter().any(|h| h.fact_id == fid),
                            "missing freshly written {fid} in {ns} under concurrent eviction"
                        );
                    }
                }
            }));
        }
        for j in joins {
            j.join().unwrap();
        }

        // Verify monotonicity & zero lost writes across all 32 namespaces!
        let mut total_steps = 0u64;
        for ns_id in 0..32usize {
            let ns = format!("ns_{ns_id:02}");
            let (_st, meta) = mgr.namespace_stats(&ns).unwrap();
            // Each of the 32 namespaces received exactly (16 * 64) / 32 = 32 writes!
            assert_eq!(
                meta.step, 32,
                "TOCTOU lost write detected in {ns}: expected step=32, got {}",
                meta.step
            );
            total_steps += meta.step;
        }
        assert_eq!(total_steps, 16 * 64);
        assert!(mgr.manager_stats().unwrap().cold_evictions > 50);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_r9_delete_and_tags_end_to_end() {
        let dir = tmp_state_dir("del_tags");
        let cfg = TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 8192,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        };
        let mgr = TenantManager::open(cfg, None).unwrap();
        let v = unit_vec(128, 9);
        let w = mgr
            .write_with_tags(
                Some("svc_tags"),
                "tagged_1".into(),
                SourceType::Irreversible,
                f32::INFINITY,
                &v,
                None,
                None,
                "Always enforce soft deletion via purged_at.".into(),
                "doc://rule".into(),
                false,
                None,
                vec!["tag_alpha_99".into(), "pg_policy".into()],
            )
            .unwrap();
        let used_after_write = w.stats.used_bytes;
        assert!(used_after_write > 8);

        // Query strictly by tag token!
        let (hits, _) = mgr
            .query_one("svc_tags", &unit_vec(128, 777), "tag_alpha_99", 3, true, None, false, false, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].fact_id, "tagged_1");
        assert!(hits[0].tags.contains(&"tag_alpha_99".to_string()));

        // Delete -> must disappear and reclaim bytes!
        let del = mgr.delete(Some("svc_tags"), "tagged_1").unwrap();
        assert!(del.deleted);
        assert!(del.used_bytes < used_after_write);
        let (hits2, _) = mgr
            .query_one("svc_tags", &v, "tag_alpha_99", 3, true, None, false, false, None)
            .unwrap();
        assert!(hits2.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
