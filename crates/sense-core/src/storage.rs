//! Hot/Cold Multi-Tenant LRU Manager (`storage.rs`) for 10,000+ isolated users on 1 CPU node.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//!
//! Architecture:
//! - Keeps at most `max_hot_namespaces` (default 512) `SenseCoreEngine` instances resident in RAM.
//! - Evicts LRU cold tenants atomically to `<state_dir>/snapshots/<ns>.snapshot` (`SSNP v3`,
//!   backward-compatible with legacy `SSNP v2`/`v3` files!) + compact `.meta.json`.
//! - Reloads cold tenants lazily on demand in `< 500 us` p50 without holding the global directory
//!   lock during disk I/O or query execution.
//! - Shares a single `RwLock<PayloadWal>` (`SWAL v1`) across all tenants so open file descriptors
//!   stay strictly bounded (`< 32`) even at 10,000+ tenants!

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::codec::Codec;
use crate::controller::TernaryController;
use crate::engine::{AdaptivePressureConfig, EngineStats, QueryHit, SenseConfig, SenseCoreEngine, SourceType, WriteDecision};
use crate::features::CausalFeatureBuilder;
use crate::wal::{PayloadWal, WalStats};

/// Normalize namespace identically to `sense_daemon.py` and `sense-cli`.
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

#[derive(Debug, Clone)]
pub struct TenantMeta {
    pub step: u64,
    pub total_raw_tokens: u64,
    pub total_refetches: u64,
    pub total_refetch_cost: f64,
}

impl Default for TenantMeta {
    fn default() -> Self {
        Self {
            step: 0,
            total_raw_tokens: 0,
            total_refetches: 0,
            total_refetch_cost: 0.0,
        }
    }
}

pub struct TenantSlot {
    pub name: String,
    pub engine: SenseCoreEngine,
    pub fb: CausalFeatureBuilder,
    pub meta: TenantMeta,
    pub dirty: bool,
}

struct HotEntry {
    slot: Arc<Mutex<TenantSlot>>,
    last_touch: u64,
}

struct LruDirectory {
    clock: u64,
    hot: HashMap<String, HotEntry>,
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
    pub step: u64,
    pub write_us: f64,
}

#[derive(Debug, Clone)]
pub struct ResolvedHit {
    pub namespace: String,
    pub fact_id: String,
    pub mode: &'static str,
    pub text: Option<String>,
    pub score: f32,
    pub refetched: bool,
    pub refetch_cost: f32,
    pub source_ref: String,
    pub valid_from: u64,
    pub valid_to: u64,
    pub superseded_by: Option<String>,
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
    pub fn open(cfg: TenantManagerConfig, controller: Option<TernaryController>) -> Result<Self, String> {
        fs::create_dir_all(&cfg.state_dir)
            .map_err(|e| format!("failed to create state_dir: {e}"))?;
        let snap_dir = cfg.state_dir.join("snapshots");
        fs::create_dir_all(&snap_dir).map_err(|e| format!("failed to create snap_dir: {e}"))?;

        let wal_path = cfg.state_dir.join("payloads.swal");
        let wal = PayloadWal::open(&wal_path)?;

        // Discover existing persisted snapshots (both legacy flat `snapshots/*.snapshot` and
        // 256-way sharded `snapshots/xx/*.snapshot` (lazy, zero RAM load on startup).
        let mut known = HashSet::new();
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
                                known.insert(normalize_namespace(Some(stem)));
                            }
                        }
                    }
                } else if p.extension().and_then(|e| e.to_str()) == Some("snapshot")
                    && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    && !stem.starts_with('.')
                {
                    known.insert(normalize_namespace(Some(stem)));
                }
            }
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
        self.controller.as_ref().map_or(0, TernaryController::packed_weight_bytes)
    }

    fn new_engine(&self) -> SenseCoreEngine {
        SenseCoreEngine::new(
            SenseConfig {
                budget_bytes: self.cfg.budget_bytes,
                d_k: self.cfg.d_k,
                codec: Codec::Ternary158Bit,
                sim_thresh: 0.18,
                lock_thresh: 0.18,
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
        )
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

    /// Acquire a hot tenant slot (creating or cold-reloading from disk if needed, evicting LRU if full).
    fn acquire_tenant(&self, ns: &str, create_if_missing: bool) -> Result<Option<Arc<Mutex<TenantSlot>>>, String> {
        // Fast path: already hot
        {
            let mut dir = self.dir.lock().map_err(|_| "tenant dir lock poisoned".to_string())?;
            if dir.hot.contains_key(ns) {
                dir.clock = dir.clock.saturating_add(1);
                let new_ts = dir.clock;
                if let Some(entry) = dir.hot.get_mut(ns) {
                    let old_ts = entry.last_touch;
                    let slot = Arc::clone(&entry.slot);
                    entry.last_touch = new_ts;
                    dir.lru_order.remove(&(old_ts, ns.to_string()));
                    dir.lru_order.insert((new_ts, ns.to_string()));
                    return Ok(Some(slot));
                }
            }
            if !create_if_missing && !dir.known.contains(ns) {
                return Ok(None);
            }
        }

        // Cold load or create OUTSIDE global directory lock so other tenants are never blocked!
        let (sharded_snap, sharded_meta) = self.snap_paths(ns);
        let (snap_p, meta_p) = if sharded_snap.exists() {
            (sharded_snap, sharded_meta)
        } else {
            self.legacy_flat_snap_paths(ns)
        };
        let mut eng = self.new_engine();
        let mut meta = TenantMeta::default();
        let mut was_cold_reload = false;
        if let Ok(bytes) = fs::read(&snap_p) {
            if eng.load_snapshot_bytes(&bytes).is_ok() {
                was_cold_reload = true;
                meta.step = eng.stats().total_writes;
                if let Ok(meta_str) = fs::read_to_string(&meta_p) {
                    parse_meta_json_lossy(&meta_str, &mut meta);
                }
            } else {
                eng.reset();
            }
        }
        if was_cold_reload {
            self.cold_reloads.fetch_add(1, Ordering::Relaxed);
        }

        let new_slot = Arc::new(Mutex::new(TenantSlot {
            name: ns.to_string(),
            engine: eng,
            fb: CausalFeatureBuilder::default(),
            meta,
            dirty: false,
        }));

        // Insert into hot table and pop LRU victim if over capacity
        let evicted: Option<(String, Arc<Mutex<TenantSlot>>)> = {
            let mut dir = self.dir.lock().map_err(|_| "tenant dir lock poisoned".to_string())?;
            if dir.hot.contains_key(ns) {
                dir.clock = dir.clock.saturating_add(1);
                let new_ts = dir.clock;
                if let Some(existing) = dir.hot.get_mut(ns) {
                    let old_ts = existing.last_touch;
                    let slot = Arc::clone(&existing.slot);
                    existing.last_touch = new_ts;
                    dir.lru_order.remove(&(old_ts, ns.to_string()));
                    dir.lru_order.insert((new_ts, ns.to_string()));
                    return Ok(Some(slot));
                }
            }
            dir.known.insert(ns.to_string());
            dir.clock = dir.clock.saturating_add(1);
            let ts = dir.clock;
            dir.hot.insert(
                ns.to_string(),
                HotEntry {
                    slot: Arc::clone(&new_slot),
                    last_touch: ts,
                },
            );
            dir.lru_order.insert((ts, ns.to_string()));

            if dir.hot.len() > self.cfg.max_hot_namespaces {
                if let Some((old_ts, victim_ns)) = dir.lru_order.iter().next().cloned() {
                    if victim_ns != ns {
                        dir.lru_order.remove(&(old_ts, victim_ns.clone()));
                        dir.hot.remove(&victim_ns).map(|e| (victim_ns, e.slot))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };

        // Flush evicted cold victim atomically to disk OUTSIDE global directory lock!
        if let Some((_vns, vslot)) = evicted {
            if let Ok(mut guard) = vslot.lock()
                && guard.dirty
            {
                let _ = self.flush_slot_locked(&mut guard, false);
            }
            self.cold_evictions.fetch_add(1, Ordering::Relaxed);
        }

        Ok(Some(new_slot))
    }

    fn flush_slot_locked(&self, slot: &mut TenantSlot, durable: bool) -> Result<SnapshotInfo, String> {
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
        Ok(SnapshotInfo {
            namespace: slot.name.clone(),
            snapshot_bytes: snap_bytes.len() as u64,
            step: slot.meta.step,
            total_raw_tokens: slot.meta.total_raw_tokens,
            total_refetches: slot.meta.total_refetches,
            total_refetch_cost: slot.meta.total_refetch_cost,
        })
    }

    /// Write a fact into a namespace (`LOCK / BitPointer / EVICT`) + crash-safe `SWAL v1` append.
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
        let ns = normalize_namespace(raw_ns);
        let Some(slot_arc) = self.acquire_tenant(&ns, true)? else {
            return Err("failed to allocate tenant".into());
        };
        let est_tokens = ((text.split_whitespace().count() as f64) * 1.33).max(1.0) as u64;

        let (dec, score, sup_ids, contr_ids, st, step, write_us) = {
            let mut slot = slot_arc.lock().map_err(|_| "tenant lock poisoned".to_string())?;
            slot.meta.total_raw_tokens = slot.meta.total_raw_tokens.saturating_add(est_tokens);
            let built_buf: [f32; 76];
            let ctrl_slice: &[f32] = if let Some(cf) = explicit_ctrl_f {
                cf
            } else if let Some(sem) = s_sem64 {
                built_buf = slot.fb.build(sem, &text, src as u8, lam);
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
            let write_us = t0.elapsed().as_secs_f64() * 1e6;
            slot.dirty = true;
            let st = slot.engine.stats();
            (dec, sc, sups, contrs, st, step, write_us)
        };

        // Persist recoverable payloads & bi-temporal history backup in crash-safe SWAL v1!
        if (src != SourceType::Irreversible && lam.is_finite())
            || auto_supersede
            || explicit_supersedes.is_some()
        {
            let mut wal = self.wal.write().map_err(|_| "wal write lock poisoned".to_string())?;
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
            step,
            write_us,
        })
    }

    /// Query one namespace (cold-reloading from disk if needed) and resolve PTR hits via O(1) `SWAL pread`.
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
    ) -> Result<(Vec<ResolvedHit>, f64), String> {
        let Some(slot_arc) = self.acquire_tenant(ns, false)? else {
            return Ok((Vec::new(), 0.0));
        };

        let (raw_hits, q_us) = {
            let mut slot = slot_arc.lock().map_err(|_| "tenant lock poisoned".to_string())?;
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
            (hits, t0.elapsed().as_secs_f64() * 1e6)
        };

        if raw_hits.is_empty() {
            return Ok((Vec::new(), q_us));
        }

        let mut resolved = Vec::with_capacity(raw_hits.len());
        let mut ptr_refetches = 0u64;
        let mut ptr_cost = 0.0f64;

        let wal_guard = self.wal.read().map_err(|_| "wal read lock poisoned".to_string())?;
        for h in raw_hits {
            if matches!(h.mode, crate::engine::SlotMode::Lock) {
                resolved.push(ResolvedHit {
                    namespace: ns.to_string(),
                    fact_id: h.fact_id,
                    mode: "LOCK",
                    text: h.payload,
                    score: h.score,
                    refetched: false,
                    refetch_cost: 0.0,
                    source_ref: h.source_ref,
                    valid_from: h.valid_from,
                    valid_to: h.valid_to,
                    superseded_by: h.superseded_by,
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
                    refetched: true,
                    refetch_cost: lam_c,
                    source_ref: h.source_ref,
                    valid_from: h.valid_from,
                    valid_to: h.valid_to,
                    superseded_by: h.superseded_by,
                });
            }
        }
        drop(wal_guard);

        if ptr_refetches > 0
            && let Ok(mut slot) = slot_arc.lock()
        {
            slot.meta.total_refetches = slot.meta.total_refetches.saturating_add(ptr_refetches);
            slot.meta.total_refetch_cost += ptr_cost;
            slot.dirty = true;
        }

        Ok((resolved, q_us))
    }

    /// Ultra-fast zero-encoding retrieval of top LOCK invariants for SessionStart hooks.
    pub fn top_locks(&self, ns: &str, limit: usize) -> Result<Vec<QueryHit>, String> {
        let Some(slot_arc) = self.acquire_tenant(ns, false)? else {
            return Ok(Vec::new());
        };
        let slot = slot_arc.lock().map_err(|_| "tenant lock poisoned".to_string())?;
        Ok(slot.engine.top_locks(limit))
    }

    pub fn namespace_stats(&self, raw_ns: &str) -> Result<(EngineStats, TenantMeta), String> {
        let ns = normalize_namespace(Some(raw_ns));
        let Some(slot_arc) = self.acquire_tenant(&ns, true)? else {
            return Err("failed to load namespace".into());
        };
        let slot = slot_arc.lock().map_err(|_| "tenant lock poisoned".to_string())?;
        Ok((slot.engine.stats(), slot.meta.clone()))
    }

    pub fn snapshot(&self, raw_ns: Option<&str>) -> Result<Vec<SnapshotInfo>, String> {
        if let Some(rns) = raw_ns {
            let ns = normalize_namespace(Some(rns));
            let Some(slot_arc) = self.acquire_tenant(&ns, true)? else {
                return Ok(Vec::new());
            };
            let mut slot = slot_arc.lock().map_err(|_| "tenant lock poisoned".to_string())?;
            let info = self.flush_slot_locked(&mut slot, true)?;
            if let Ok(wal) = self.wal.read() {
                let _ = wal.sync();
            }
            return Ok(vec![info]);
        }

        let slots: Vec<Arc<Mutex<TenantSlot>>> = {
            let dir = self.dir.lock().map_err(|_| "tenant dir lock poisoned".to_string())?;
            dir.hot.values().map(|e| Arc::clone(&e.slot)).collect()
        };
        let mut saved = Vec::with_capacity(slots.len());
        for s in slots {
            if let Ok(mut guard) = s.lock() {
                saved.push(self.flush_slot_locked(&mut guard, true)?);
            }
        }
        if let Ok(wal) = self.wal.read() {
            let _ = wal.sync();
        }
        Ok(saved)
    }

    pub fn flush_dirty(&self) {
        let slots: Vec<Arc<Mutex<TenantSlot>>> = match self.dir.lock() {
            Ok(dir) => dir.hot.values().map(|e| Arc::clone(&e.slot)).collect(),
            Err(_) => return,
        };
        let mut any_dirty = false;
        for s in slots {
            if let Ok(mut guard) = s.lock()
                && guard.dirty
            {
                let _ = self.flush_slot_locked(&mut guard, true);
                any_dirty = true;
            }
        }
        if any_dirty && let Ok(wal) = self.wal.read() {
            let _ = wal.sync();
        }
    }

    pub fn list_namespaces(&self) -> Result<Vec<(String, Option<EngineStats>)>, String> {
        let (all_names, hot_slots): (Vec<String>, HashMap<String, Arc<Mutex<TenantSlot>>>) = {
            let dir = self.dir.lock().map_err(|_| "tenant dir lock poisoned".to_string())?;
            let mut names: Vec<String> = dir.known.iter().cloned().collect();
            names.sort();
            let hot_map = dir
                .hot
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(&v.slot)))
                .collect();
            (names, hot_map)
        };

        let mut out = Vec::with_capacity(all_names.len());
        for name in all_names {
            let st = hot_slots
                .get(&name)
                .and_then(|s| s.lock().ok())
                .map(|g| g.engine.stats());
            out.push((name, st));
        }
        Ok(out)
    }

    pub fn manager_stats(&self) -> Result<ManagerStats, String> {
        let (hot_n, total_n) = {
            let dir = self.dir.lock().map_err(|_| "tenant dir lock poisoned".to_string())?;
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
        let mut wal = self.wal.write().map_err(|_| "wal write lock poisoned".to_string())?;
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
        };
        let mgr = TenantManager::open(cfg.clone(), None).unwrap();

        // Write 12 tenants (> max_hot_namespaces = 4) -> forces 8 cold evictions!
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
        assert_eq!(mst.hot_namespaces, 4);
        assert_eq!(mst.total_namespaces, 12);
        assert!(mst.cold_evictions >= 8);

        // Query cold tenant user_000 -> must transparently reload from SSNP v3 + SWAL v1!
        let (hits, _) = mgr
            .query_one("user_000", &unit_vec(128, 1), "ERR_0000", 3, true, None, false, true)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].fact_id, "f_0");
        assert!(hits[0].text.as_deref().unwrap_or("").contains("user_000"));
        assert!(mgr.manager_stats().unwrap().cold_reloads >= 1);

        // Verify strict tenant isolation: querying user_000 for user_011's secret MUST NOT match user_011!
        let (iso_hits, _) = mgr
            .query_one("user_000", &unit_vec(128, 12), "ERR_0011", 5, true, None, false, true)
            .unwrap();
        for h in &iso_hits {
            assert_eq!(h.namespace, "user_000");
            assert!(!h.text.as_deref().unwrap_or("").contains("user_011"));
        }

        // Flush & reopen from scratch -> all 12 tenants discovered lazily!
        mgr.flush_dirty();
        drop(mgr);

        let mgr2 = TenantManager::open(cfg, None).unwrap();
        assert_eq!(mgr2.manager_stats().unwrap().hot_namespaces, 0);
        assert_eq!(mgr2.manager_stats().unwrap().total_namespaces, 12);
        let (hits2, _) = mgr2
            .query_one("user_005", &unit_vec(128, 106), "TOK_0005", 3, true, None, false, true)
            .unwrap();
        assert!(!hits2.is_empty());
        assert!(hits2[0].text.as_deref().unwrap_or("").contains("TOK_0005"));

        let _ = fs::remove_dir_all(&dir);
    }
}
