//! Pure-Rust Daemon Service + Isolated Unix Socket (`0600`) + Non-Starving `poll()` HTTP/1.1 Server.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//!
//! Hardened v1.1.5 architecture:
//! - Zero-busy-wait POSIX `poll()` multiplexing on Unix listener, TCP listener, and parked idle
//!   HTTP Keep-Alive sockets (<= 0.1% idle CPU).
//! - Isolated Unix worker pool + HTTP worker pool so HTTP load can never starve local `mcp`/`hook`.
//! - Idle Keep-Alive sockets are parked on `poll()` without occupying any worker thread (32+ idle
//!   HTTP clients never block the 33rd HTTP request or Unix socket!), with hard idle timeout and
//!   backpressure `Connection: close`.
//! - Strict bounded HTTP parser: request-line <= 8 KiB, single header <= 8 KiB, total headers <= 32 KiB,
//!   header count <= 64, body <= 2 MiB with 10s slowloris deadline -> clean `400`/`413`/`431`.
//! - Zero-fork RSS measurement via `mach_task_basic_info` (macOS) / `/proc/self/status` (Linux).

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use sense_core::compactor::{CompactConfig, CompactTurn, TurnKind, TurnRole, sense_compact};
use sense_core::controller::TernaryController;
use sense_core::engine::SourceType;
use sense_core::online::OnlineConfig;
use sense_core::simd::active_simd_backend;
use sense_core::storage::{
    ResolvedHit, TenantManager, TenantManagerConfig, normalize_namespace,
};
use sense_core::wal::fnv1a_64;

use crate::encoder::NativeEncoder;
use crate::json::{JsonVal, parse_json};
use crate::ort_ffi::{
    POLLERR, POLLHUP, POLLIN, POLLNVAL, PollFd, current_rss_mb_native, install_shutdown_signals,
    poll_fds, shutdown_requested,
};

pub const VERSION: &str = "1.1.5";

const MAX_UNIX_REQ_BYTES: usize = 2 * 1024 * 1024;
const MAX_HTTP_REQ_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS_TOTAL_BYTES: usize = 32 * 1024;
const MAX_HTTP_HEADER_COUNT: usize = 64;
const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_HTTP_CONNS: usize = 64;
const HTTP_KEEPALIVE_IDLE_MS: u64 = 8_000;
const HTTP_BODY_DEADLINE_SECS: u64 = 10;

pub struct DaemonConfig {
    pub state_dir: PathBuf,
    pub socket_path: PathBuf,
    pub http_addr: Option<String>,
    pub api_key: Option<String>,
    pub budget_bytes: usize,
    pub d_k: usize,
    pub max_hot_namespaces: usize,
    pub flush_interval_ms: u64,
    pub workers: usize,
    pub sync_wal_on_write: bool,
    pub online_adapt: bool,
    pub min_score: Option<f32>,
}

pub struct SenseService {
    pub manager: TenantManager,
    pub encoder: NativeEncoder,
    pub api_key: Option<String>,
    pub d_k: usize,
    pub min_score: Option<f32>,
}

impl SenseService {
    pub fn new(
        cfg: &DaemonConfig,
        controller: Option<TernaryController>,
        encoder: NativeEncoder,
    ) -> Result<Self, String> {
        let online = OnlineConfig {
            enabled: cfg.online_adapt,
            ..OnlineConfig::default()
        };
        let mgr_cfg = TenantManagerConfig {
            state_dir: cfg.state_dir.clone(),
            budget_bytes: cfg.budget_bytes,
            d_k: cfg.d_k,
            max_hot_namespaces: cfg.max_hot_namespaces,
            sync_wal_on_write: cfg.sync_wal_on_write,
            online,
            ..TenantManagerConfig::default()
        };
        let manager = TenantManager::open(mgr_cfg, controller)?;
        Ok(Self {
            manager,
            encoder,
            api_key: cfg.api_key.clone(),
            d_k: cfg.d_k,
            min_score: cfg.min_score,
        })
    }

    pub fn op_health(&self) -> Result<JsonVal, String> {
        let mst = self.manager.manager_stats()?;
        Ok(JsonVal::Obj(vec![
            ("ok".into(), JsonVal::Bool(true)),
            ("version".into(), JsonVal::Str(VERSION.into())),
            ("runtime".into(), JsonVal::Str("pure_rust".into())),
            ("encoder_mode".into(), JsonVal::Str(self.encoder.mode_name().into())),
            ("pid".into(), JsonVal::Int(i64::from(std::process::id()))),
            ("rss_mb".into(), JsonVal::Num(current_rss_mb())),
            ("torch_loaded".into(), JsonVal::Bool(false)),
            ("transformers_loaded".into(), JsonVal::Bool(false)),
            ("simd_backend".into(), JsonVal::Str(active_simd_backend().into())),
            ("budget_bytes".into(), JsonVal::Int(self.manager.config().budget_bytes as i64)),
            ("hot_namespaces".into(), JsonVal::Int(mst.hot_namespaces as i64)),
            ("total_namespaces".into(), JsonVal::Int(mst.total_namespaces as i64)),
            ("max_hot_namespaces".into(), JsonVal::Int(mst.max_hot_namespaces as i64)),
            ("cold_reloads".into(), JsonVal::Int(mst.cold_reloads as i64)),
            ("cold_evictions".into(), JsonVal::Int(mst.cold_evictions as i64)),
            ("wal_live_entries".into(), JsonVal::Int(mst.wal.live_entries as i64)),
            ("wal_total_records".into(), JsonVal::Int(mst.wal.total_records as i64)),
            ("wal_file_bytes".into(), JsonVal::Int(mst.wal.file_bytes as i64)),
        ]))
    }

    pub fn op_write(&self, params: &JsonVal) -> Result<JsonVal, String> {
        let text = params
            .obj_get("text")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| "sense_write requires string 'text'".to_string())?;
        let ns = parse_validated_namespace(params.obj_get("namespace"))?
            .unwrap_or_else(|| "default".to_string());

        let fact_id = match params.obj_get("fact_id").and_then(JsonVal::as_str) {
            Some(fid) if !fid.is_empty() => fid.chars().take(128).collect::<String>(),
            _ => {
                let mut h_in = String::with_capacity(ns.len() + 1 + text.len());
                h_in.push_str(&ns);
                h_in.push(':');
                h_in.push_str(text);
                format!("f_{:016x}", fnv1a_64(h_in.as_bytes()))
            }
        };

        let (src, default_lam) = parse_source_type(
            params
                .obj_get("recoverability")
                .or_else(|| params.obj_get("source_type")),
        )?;
        let lam_val = parse_lam(params.obj_get("lam"), default_lam)?;

        let source_ref = params
            .obj_get("source_ref")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| format!("swal://{ns}/{fact_id}"));

        let auto_supersede = params
            .obj_get("auto_supersede")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        let explicit_sup = params
            .obj_get("supersedes_fact_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty());

        let tags = parse_tags(params.obj_get("tags"));
        let supplied_vec = params.obj_get("key_vec").and_then(JsonVal::as_f32_vec);
        let supplied_ctrl = params.obj_get("ctrl_features").and_then(JsonVal::as_f32_vec);

        let (k_vec, s_sem, enc_ms) =
            self.encoder
                .encode_or_byo(text, false, supplied_vec.as_deref())?;

        let out = self.manager.write_with_tags(
            Some(&ns),
            fact_id,
            src,
            lam_val,
            &k_vec,
            s_sem.as_deref(),
            supplied_ctrl.as_deref(),
            text.to_string(),
            source_ref,
            auto_supersede,
            explicit_sup,
            tags,
        )?;

        Ok(JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str(out.namespace)),
            ("fact_id".into(), JsonVal::Str(out.fact_id)),
            ("decision".into(), JsonVal::Str(out.decision.as_str().into())),
            ("controller_score".into(), JsonVal::Num(round5(f64::from(out.controller_score)))),
            ("used_bytes".into(), JsonVal::Int(out.stats.used_bytes as i64)),
            ("budget_bytes".into(), JsonVal::Int(out.stats.budget_bytes as i64)),
            ("lock_count".into(), JsonVal::Int(out.stats.lock_count as i64)),
            ("ptr_count".into(), JsonVal::Int(out.stats.ptr_count as i64)),
            (
                "superseded_fact_ids".into(),
                JsonVal::Arr(out.superseded_fact_ids.into_iter().map(JsonVal::Str).collect()),
            ),
            (
                "contradiction_fact_ids".into(),
                JsonVal::Arr(out.contradiction_fact_ids.into_iter().map(JsonVal::Str).collect()),
            ),
            (
                "evicted_fact_ids".into(),
                JsonVal::Arr(out.evicted_fact_ids.into_iter().map(JsonVal::Str).collect()),
            ),
            (
                "downgraded_fact_ids".into(),
                JsonVal::Arr(out.downgraded_fact_ids.into_iter().map(JsonVal::Str).collect()),
            ),
            (
                "tags".into(),
                JsonVal::Arr(out.tags.into_iter().map(JsonVal::Str).collect()),
            ),
            ("step".into(), JsonVal::Int(out.step as i64)),
            ("write_us".into(), JsonVal::Num(round2(out.write_us))),
            ("encode_ms".into(), JsonVal::Num(round2(enc_ms))),
        ]))
    }

    pub fn op_delete(&self, params: &JsonVal) -> Result<JsonVal, String> {
        let fact_id = params
            .obj_get("fact_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "sense_delete requires non-empty string 'fact_id'".to_string())?;
        let ns_opt = parse_validated_namespace(params.obj_get("namespace"))?;
        let out = self.manager.delete(ns_opt.as_deref(), fact_id)?;
        Ok(JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str(out.namespace)),
            ("fact_id".into(), JsonVal::Str(out.fact_id)),
            ("deleted".into(), JsonVal::Bool(out.deleted)),
            ("used_bytes".into(), JsonVal::Int(out.used_bytes as i64)),
            ("budget_bytes".into(), JsonVal::Int(out.budget_bytes as i64)),
            ("lock_count".into(), JsonVal::Int(out.lock_count as i64)),
            ("ptr_count".into(), JsonVal::Int(out.ptr_count as i64)),
        ]))
    }

    pub fn op_compact_wal(&self) -> Result<JsonVal, String> {
        let st = self.manager.compact_wal()?;
        Ok(JsonVal::Obj(vec![
            ("compacted".into(), JsonVal::Bool(true)),
            ("live_entries".into(), JsonVal::Int(st.live_entries as i64)),
            ("total_records".into(), JsonVal::Int(st.total_records as i64)),
            ("file_bytes".into(), JsonVal::Int(st.file_bytes as i64)),
            ("epoch".into(), JsonVal::Int(st.epoch as i64)),
        ]))
    }

    pub fn op_query(&self, params: &JsonVal) -> Result<JsonVal, String> {
        let q_text = params
            .obj_get("query")
            .or_else(|| params.obj_get("question"))
            .and_then(JsonVal::as_str)
            .ok_or_else(|| "sense_query requires string 'query'".to_string())?;
        let ns = parse_validated_namespace(params.obj_get("namespace"))?
            .unwrap_or_else(|| "default".to_string());
        let include_global = params
            .obj_get("include_global")
            .and_then(JsonVal::as_bool)
            .unwrap_or(true);
        let hybrid = params
            .obj_get("hybrid")
            .and_then(JsonVal::as_bool)
            .unwrap_or(true);
        let enable_graph_hop = params
            .obj_get("enable_graph_hop")
            .and_then(JsonVal::as_bool)
            .unwrap_or(true);
        let include_history = params
            .obj_get("include_history")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        let as_of = params
            .obj_get("as_of")
            .and_then(JsonVal::as_i64)
            .and_then(|v| if v >= 0 { Some(v as u64) } else { None });
        let top_k = params
            .obj_get("top_k")
            .and_then(JsonVal::as_i64)
            .unwrap_or(5)
            .clamp(1, 64) as usize;
        let min_score = params
            .obj_get("min_score")
            .and_then(JsonVal::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .or(self.min_score);

        let supplied_qvec = params.obj_get("query_vec").and_then(JsonVal::as_f32_vec);
        let (q_vec, _, enc_ms) =
            self.encoder
                .encode_or_byo(q_text, true, supplied_qvec.as_deref())?;

        let mut target_nss = vec![ns.clone()];
        if include_global && ns != "global" {
            target_nss.push("global".to_string());
        }

        let mut merged: Vec<ResolvedHit> = Vec::new();
        let mut tot_q_us = 0.0f64;
        let mut seen: HashSet<(String, Option<String>)> = HashSet::new();

        for tns in &target_nss {
            let (hits, qus) = self.manager.query_one(
                tns,
                &q_vec,
                q_text,
                top_k,
                hybrid,
                as_of,
                include_history,
                enable_graph_hop,
                min_score,
            )?;
            tot_q_us += qus;
            for h in hits {
                let dk = (h.fact_id.clone(), h.text.clone());
                if seen.insert(dk) {
                    merged.push(h);
                }
            }
        }

        merged.sort_by(|a, b| b.score.total_cmp(&a.score));
        merged.truncate(top_k);

        if merged.is_empty() {
            return Ok(JsonVal::Obj(vec![
                ("status".into(), JsonVal::Str("ABSTAIN".into())),
                ("namespace".into(), JsonVal::Str(ns)),
                ("include_global".into(), JsonVal::Bool(include_global)),
                ("best_hit".into(), JsonVal::Null),
                ("hits".into(), JsonVal::Arr(Vec::new())),
                ("memory_query_us".into(), JsonVal::Num(round2(tot_q_us))),
                ("encode_ms".into(), JsonVal::Num(round2(enc_ms))),
            ]));
        }

        let status = if merged[0].mode == "LOCK" {
            "LOCK_HIT"
        } else {
            "PTR_HIT"
        };
        let best_json = hit_to_json(&merged[0]);
        let hits_json = JsonVal::Arr(merged.iter().map(hit_to_json).collect());

        Ok(JsonVal::Obj(vec![
            ("status".into(), JsonVal::Str(status.into())),
            ("namespace".into(), JsonVal::Str(ns)),
            ("include_global".into(), JsonVal::Bool(include_global)),
            ("best_hit".into(), best_json),
            ("hits".into(), hits_json),
            ("memory_query_us".into(), JsonVal::Num(round2(tot_q_us))),
            ("encode_ms".into(), JsonVal::Num(round2(enc_ms))),
        ]))
    }

    pub fn op_top_locks(&self, params: &JsonVal) -> Result<JsonVal, String> {
        let ns = parse_validated_namespace(params.obj_get("namespace"))?
            .unwrap_or_else(|| "default".to_string());
        let include_global = params
            .obj_get("include_global")
            .and_then(JsonVal::as_bool)
            .unwrap_or(true);
        let limit = params
            .obj_get("limit")
            .and_then(JsonVal::as_i64)
            .unwrap_or(5)
            .clamp(1, 20) as usize;

        let mut target_nss = vec![ns.clone()];
        if include_global && ns != "global" {
            target_nss.push("global".to_string());
        }

        struct InvItem {
            ns: String,
            fact_id: String,
            text: String,
            src_type: u8,
            score: f32,
        }
        let mut items: Vec<InvItem> = Vec::new();
        let mut seen_txt: HashSet<String> = HashSet::new();

        for tns in &target_nss {
            let locks = self.manager.top_locks(tns, limit)?;
            for h in locks {
                let txt = h.payload.unwrap_or_default().trim().to_string();
                if txt.is_empty() || !seen_txt.insert(txt.clone()) {
                    continue;
                }
                items.push(InvItem {
                    ns: tns.clone(),
                    fact_id: h.fact_id,
                    text: txt,
                    src_type: h.source_type as u8,
                    score: h.score,
                });
            }
        }

        items.sort_by(|a, b| {
            let a_loc = a.ns == ns;
            let b_loc = b.ns == ns;
            let a_irr = a.src_type == 2;
            let b_irr = b.src_type == 2;
            b_loc
                .cmp(&a_loc)
                .then_with(|| b_irr.cmp(&a_irr))
                .then_with(|| b.score.total_cmp(&a.score))
        });
        items.truncate(limit);

        let inv_json = items
            .into_iter()
            .map(|it| {
                JsonVal::Obj(vec![
                    ("namespace".into(), JsonVal::Str(it.ns)),
                    ("fact_id".into(), JsonVal::Str(it.fact_id)),
                    ("text".into(), JsonVal::Str(it.text)),
                    ("source_type".into(), JsonVal::Int(i64::from(it.src_type))),
                    ("score".into(), JsonVal::Num(round4(f64::from(it.score)))),
                ])
            })
            .collect();

        Ok(JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str(ns)),
            ("invariants".into(), JsonVal::Arr(inv_json)),
        ]))
    }

    pub fn op_stats(&self, params: &JsonVal) -> Result<JsonVal, String> {
        if let Some(ns) = parse_validated_namespace(params.obj_get("namespace"))? {
            let (st, meta) = self.manager.namespace_stats(&ns)?;
            let raw_est = (st.total_writes as usize * (self.d_k + 64)).max(1);
            let saved = (1.0 - (st.used_bytes as f64 / raw_est as f64)).max(0.0);
            return Ok(JsonVal::Obj(vec![
                ("namespace".into(), JsonVal::Str(ns)),
                ("used_bytes".into(), JsonVal::Int(st.used_bytes as i64)),
                ("budget_bytes".into(), JsonVal::Int(st.budget_bytes as i64)),
                ("peak_bytes".into(), JsonVal::Int(st.peak_bytes as i64)),
                ("lock_count".into(), JsonVal::Int(st.lock_count as i64)),
                ("ptr_count".into(), JsonVal::Int(st.ptr_count as i64)),
                ("total_writes".into(), JsonVal::Int(st.total_writes as i64)),
                ("total_evicts".into(), JsonVal::Int(st.total_evicts as i64)),
                ("total_queries".into(), JsonVal::Int(st.total_queries as i64)),
                ("current_pressure".into(), JsonVal::Num(round4(f64::from(st.current_pressure)))),
                ("simd_backend".into(), JsonVal::Str(st.simd_backend.into())),
                ("controller_weight_bytes".into(), JsonVal::Int(self.manager.controller_weight_bytes() as i64)),
                ("memory_saved_ratio".into(), JsonVal::Num(round4(saved))),
                ("total_raw_tokens_ingested".into(), JsonVal::Int(meta.total_raw_tokens as i64)),
                ("total_refetches".into(), JsonVal::Int(meta.total_refetches as i64)),
                ("total_refetch_cost".into(), JsonVal::Num(round4(meta.total_refetch_cost))),
                ("daemon_rss_mb".into(), JsonVal::Num(current_rss_mb())),
                ("torch_loaded".into(), JsonVal::Bool(false)),
            ]));
        }

        let mst = self.manager.manager_stats()?;
        let ns_list = self.manager.list_namespaces()?;
        let mut ns_objs = Vec::new();
        let mut tot_locks = 0i64;
        let mut tot_ptrs = 0i64;
        let mut tot_bytes = 0i64;
        for (name, st_opt) in ns_list {
            if let Some(st) = st_opt {
                tot_locks += st.lock_count as i64;
                tot_ptrs += st.ptr_count as i64;
                tot_bytes += st.used_bytes as i64;
                if ns_objs.len() < 128 {
                    ns_objs.push((
                        name,
                        JsonVal::Obj(vec![
                            ("used_bytes".into(), JsonVal::Int(st.used_bytes as i64)),
                            ("budget_bytes".into(), JsonVal::Int(st.budget_bytes as i64)),
                            ("lock_count".into(), JsonVal::Int(st.lock_count as i64)),
                            ("ptr_count".into(), JsonVal::Int(st.ptr_count as i64)),
                            ("total_writes".into(), JsonVal::Int(st.total_writes as i64)),
                            ("total_queries".into(), JsonVal::Int(st.total_queries as i64)),
                        ]),
                    ));
                }
            }
        }

        Ok(JsonVal::Obj(vec![
            ("version".into(), JsonVal::Str(VERSION.into())),
            ("runtime".into(), JsonVal::Str("pure_rust".into())),
            ("encoder_mode".into(), JsonVal::Str(self.encoder.mode_name().into())),
            ("daemon_pid".into(), JsonVal::Int(i64::from(std::process::id()))),
            ("daemon_rss_mb".into(), JsonVal::Num(current_rss_mb())),
            ("torch_loaded".into(), JsonVal::Bool(false)),
            ("simd_backend".into(), JsonVal::Str(active_simd_backend().into())),
            ("controller_weight_bytes".into(), JsonVal::Int(self.manager.controller_weight_bytes() as i64)),
            ("hot_namespaces".into(), JsonVal::Int(mst.hot_namespaces as i64)),
            ("total_namespaces".into(), JsonVal::Int(mst.total_namespaces as i64)),
            ("cold_reloads".into(), JsonVal::Int(mst.cold_reloads as i64)),
            ("cold_evictions".into(), JsonVal::Int(mst.cold_evictions as i64)),
            ("wal_live_entries".into(), JsonVal::Int(mst.wal.live_entries as i64)),
            ("wal_total_records".into(), JsonVal::Int(mst.wal.total_records as i64)),
            ("wal_file_bytes".into(), JsonVal::Int(mst.wal.file_bytes as i64)),
            ("total_lock_count".into(), JsonVal::Int(tot_locks)),
            ("total_ptr_count".into(), JsonVal::Int(tot_ptrs)),
            ("total_used_bytes".into(), JsonVal::Int(tot_bytes)),
            ("namespaces".into(), JsonVal::Obj(ns_objs)),
        ]))
    }

    pub fn op_snapshot(&self, params: &JsonVal) -> Result<JsonVal, String> {
        let ns_opt = parse_validated_namespace(params.obj_get("namespace"))?;
        let saved = self.manager.snapshot(ns_opt.as_deref())?;
        let do_compact = params
            .obj_get("compact_wal")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        if do_compact {
            let _ = self.manager.compact_wal();
        }
        if ns_opt.is_some()
            && let Some(first) = saved.first()
        {
            return Ok(JsonVal::Obj(vec![
                ("namespace".into(), JsonVal::Str(first.namespace.clone())),
                ("saved".into(), JsonVal::Bool(true)),
                ("snapshot_bytes".into(), JsonVal::Int(first.snapshot_bytes as i64)),
                ("step".into(), JsonVal::Int(first.step as i64)),
                ("total_raw_tokens".into(), JsonVal::Int(first.total_raw_tokens as i64)),
                ("total_refetches".into(), JsonVal::Int(first.total_refetches as i64)),
                ("total_refetch_cost".into(), JsonVal::Num(round6(first.total_refetch_cost))),
            ]));
        }
        let arr: Vec<JsonVal> = saved
            .into_iter()
            .map(|s| {
                JsonVal::Obj(vec![
                    ("namespace".into(), JsonVal::Str(s.namespace)),
                    ("saved".into(), JsonVal::Bool(true)),
                    ("snapshot_bytes".into(), JsonVal::Int(s.snapshot_bytes as i64)),
                    ("step".into(), JsonVal::Int(s.step as i64)),
                ])
            })
            .collect();
        Ok(JsonVal::Obj(vec![
            ("saved_count".into(), JsonVal::Int(arr.len() as i64)),
            ("snapshots".into(), JsonVal::Arr(arr)),
        ]))
    }

    pub fn op_namespaces(&self) -> Result<JsonVal, String> {
        let rows = self.manager.list_namespaces()?;
        let count = rows.len();
        let arr: Vec<JsonVal> = rows
            .into_iter()
            .map(|(ns, st_opt)| {
                let mut fields = vec![
                    ("namespace".into(), JsonVal::Str(ns)),
                    ("hot".into(), JsonVal::Bool(st_opt.is_some())),
                ];
                if let Some(st) = st_opt {
                    fields.push(("lock_count".into(), JsonVal::Int(st.lock_count as i64)));
                    fields.push(("ptr_count".into(), JsonVal::Int(st.ptr_count as i64)));
                    fields.push(("used_bytes".into(), JsonVal::Int(st.used_bytes as i64)));
                    fields.push(("budget_bytes".into(), JsonVal::Int(st.budget_bytes as i64)));
                }
                JsonVal::Obj(fields)
            })
            .collect();
        Ok(JsonVal::Obj(vec![
            ("namespaces".into(), JsonVal::Arr(arr)),
            ("count".into(), JsonVal::Int(count as i64)),
        ]))
    }

    pub fn op_compact(&self, params: &JsonVal) -> Result<JsonVal, String> {
        compact_json_params(params, self.manager.controller())
    }

    pub fn dispatch(&self, req: &JsonVal) -> JsonVal {
        if !matches!(req, JsonVal::Obj(_)) {
            return err_envelope(-32600, "Invalid Request: expected object");
        }
        let op = req.obj_get("op").and_then(JsonVal::as_str).unwrap_or("");
        let empty = JsonVal::Obj(Vec::new());
        let params = match req.obj_get("params") {
            None | Some(JsonVal::Null) => &empty,
            Some(v @ JsonVal::Obj(_)) => v,
            Some(_) => return err_envelope(-32602, "Invalid params: expected object"),
        };

        let res = match op {
            "health" => self.op_health(),
            "write" => self.op_write(params),
            "delete" => self.op_delete(params),
            "query" => self.op_query(params),
            "top_locks" => self.op_top_locks(params),
            "stats" => self.op_stats(params),
            "snapshot" => self.op_snapshot(params),
            "compact_wal" => self.op_compact_wal(),
            "namespaces" => self.op_namespaces(),
            "compact" => self.op_compact(params),
            _ => return err_envelope(-32601, &format!("Unknown op: {op}")),
        };
        match res {
            Ok(v) => JsonVal::Obj(vec![("ok".into(), JsonVal::Bool(true)), ("result".into(), v)]),
            Err(e) => err_envelope(-32000, &e),
        }
    }
}

pub fn compact_json_params(
    params: &JsonVal,
    controller: Option<&TernaryController>,
) -> Result<JsonVal, String> {
    let raw_turns = params
        .obj_get("turns")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "sense_compact requires list 'turns'".to_string())?;
    let target_budget = params
        .obj_get("target_token_budget")
        .and_then(JsonVal::as_i64)
        .unwrap_or(4000)
        .clamp(64, 256_000) as usize;
    let keep_recent = params
        .obj_get("keep_recent_turns")
        .and_then(JsonVal::as_i64)
        .unwrap_or(6)
        .clamp(0, 64) as usize;
    let enable_cg = params
        .obj_get("enable_change_guard")
        .and_then(JsonVal::as_bool)
        .unwrap_or(true);
    let enable_ptr = params
        .obj_get("enable_pointerize")
        .and_then(JsonVal::as_bool)
        .unwrap_or(true);

    let mut turns = Vec::with_capacity(raw_turns.len());
    for (idx, item) in raw_turns.iter().enumerate() {
        let turn_id = item
            .obj_get("turn_id")
            .and_then(JsonVal::as_str)
            .map(String::from)
            .unwrap_or_else(|| format!("t_{idx}"));
        let role = TurnRole::from_str_lossy(
            item.obj_get("role").and_then(JsonVal::as_str).unwrap_or("user"),
        );
        let kind = TurnKind::from_str_lossy(
            item.obj_get("kind").and_then(JsonVal::as_str).unwrap_or("chat"),
        );
        let text = item
            .obj_get("text")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let token_count = item
            .obj_get("token_count")
            .and_then(JsonVal::as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let source_ref = item
            .obj_get("source_ref")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .to_string();
        let lam = parse_lam(item.obj_get("lam"), f32::INFINITY).unwrap_or(f32::INFINITY);
        let key_vec = item
            .obj_get("key_vec")
            .and_then(JsonVal::as_f32_vec)
            .unwrap_or_default();
        let ctrl_features = item
            .obj_get("ctrl_features")
            .or_else(|| item.obj_get("feat_vec"))
            .and_then(JsonVal::as_f32_vec)
            .unwrap_or_default();

        turns.push(CompactTurn {
            turn_id,
            role,
            kind,
            text,
            token_count,
            source_ref,
            lam,
            key_vec,
            ctrl_features,
        });
    }

    let cfg = CompactConfig {
        target_token_budget: target_budget,
        keep_recent_turns: keep_recent,
        enable_change_guard: enable_cg,
        enable_pointerize: enable_ptr,
    };
    let t0 = Instant::now();
    let res = sense_compact(&turns, cfg, controller);
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    let out_turns = res
        .turns
        .into_iter()
        .map(|ct| {
            JsonVal::Obj(vec![
                ("turn_id".into(), JsonVal::Str(ct.turn_id)),
                ("role".into(), JsonVal::Str(ct.role.as_str().into())),
                ("kind".into(), JsonVal::Str(ct.kind.as_str().into())),
                ("action".into(), JsonVal::Str(ct.action.as_str().into())),
                ("text".into(), JsonVal::Str(ct.text)),
                ("orig_tokens".into(), JsonVal::Int(ct.orig_tokens as i64)),
                ("out_tokens".into(), JsonVal::Int(ct.out_tokens as i64)),
                ("source_ref".into(), JsonVal::Str(ct.source_ref)),
                (
                    "superseded_by".into(),
                    match ct.superseded_by {
                        Some(s) => JsonVal::Str(s),
                        None => JsonVal::Null,
                    },
                ),
                ("truncated".into(), JsonVal::Bool(ct.truncated)),
            ])
        })
        .collect();

    Ok(JsonVal::Obj(vec![
        ("turns".into(), JsonVal::Arr(out_turns)),
        ("orig_total_tokens".into(), JsonVal::Int(res.orig_total_tokens as i64)),
        ("out_total_tokens".into(), JsonVal::Int(res.out_total_tokens as i64)),
        ("target_token_budget".into(), JsonVal::Int(res.target_token_budget as i64)),
        ("kept_verbatim_count".into(), JsonVal::Int(res.kept_verbatim_count as i64)),
        ("pointerized_count".into(), JsonVal::Int(res.pointerized_count as i64)),
        ("dropped_count".into(), JsonVal::Int(res.dropped_count as i64)),
        ("superseded_count".into(), JsonVal::Int(res.superseded_count as i64)),
        ("elapsed_us".into(), JsonVal::Num(round2(elapsed_us))),
    ]))
}

// ---------------------------------------------------------------------------
// Zero-Busy-Wait `poll()` Multiplexer + Isolated Unix & HTTP Worker Pools
// ---------------------------------------------------------------------------

struct HttpConn {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    last_active: Instant,
}

impl HttpConn {
    fn from_stream(stream: TcpStream) -> Result<Self, std::io::Error> {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
        let writer = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::with_capacity(8192, stream),
            writer,
            last_active: Instant::now(),
        })
    }

    fn raw_fd(&self) -> i32 {
        self.reader.get_ref().as_raw_fd()
    }
}

pub fn run_daemon(
    cfg: DaemonConfig,
    controller: Option<TernaryController>,
    encoder: NativeEncoder,
) -> Result<(), String> {
    fs::create_dir_all(&cfg.state_dir)
        .map_err(|e| format!("failed to create state_dir: {e}"))?;
    let _ = fs::set_permissions(&cfg.state_dir, fs::Permissions::from_mode(0o700));

    let lock_path = cfg.state_dir.join("daemon.lock");
    let pid_path = cfg.state_dir.join("daemon.pid");

    let mut lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open daemon.lock: {e}"))?;

    if lock_file.try_lock().is_err() {
        eprintln!(
            "sense daemon already running for state_dir={}",
            cfg.state_dir.display()
        );
        return Ok(());
    }
    let _ = lock_file.set_len(0);
    let pid_str = std::process::id().to_string();
    let _ = lock_file.write_all(pid_str.as_bytes());
    let _ = lock_file.flush();
    let _ = fs::write(&pid_path, &pid_str);

    if cfg.socket_path.exists() {
        let _ = fs::remove_file(&cfg.socket_path);
    }

    let service = Arc::new(SenseService::new(&cfg, controller, encoder)?);
    install_shutdown_signals();

    let stop_flag = Arc::new(AtomicBool::new(false));
    let res = run_server_loop(
        &cfg.socket_path,
        cfg.http_addr.as_deref(),
        cfg.workers,
        cfg.flush_interval_ms,
        Arc::clone(&service),
        Arc::clone(&stop_flag),
    );

    let _ = fs::remove_file(&cfg.socket_path);
    let _ = fs::remove_file(&pid_path);
    let _ = lock_file.unlock();
    res
}

/// Reusable server loop (called by `run_daemon` and directly by Rust integration tests).
pub fn run_server_loop(
    socket_path: &std::path::Path,
    http_addr: Option<&str>,
    workers: usize,
    flush_interval_ms: u64,
    service: Arc<SenseService>,
    stop_flag: Arc<AtomicBool>,
) -> Result<(), String> {
    let unix_listener = UnixListener::bind(socket_path)
        .map_err(|e| format!("failed to bind unix socket {}: {e}", socket_path.display()))?;
    let _ = fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600));
    unix_listener
        .set_nonblocking(true)
        .map_err(|e| format!("unix set_nonblocking failed: {e}"))?;

    let http_listener = if let Some(addr) = http_addr {
        let l = TcpListener::bind(addr).map_err(|e| format!("failed to bind http {addr}: {e}"))?;
        l.set_nonblocking(true)
            .map_err(|e| format!("tcp set_nonblocking failed: {e}"))?;
        Some(l)
    } else {
        None
    };

    // Wakeup pipe so HTTP workers returning keep-alive connections wake `poll()` immediately!
    let (wake_rd, wake_wr) =
        UnixStream::pair().map_err(|e| format!("failed to create wakeup pipe: {e}"))?;
    let _ = wake_rd.set_nonblocking(true);
    let _ = wake_wr.set_nonblocking(true);
    let wake_wr = Arc::new(Mutex::new(wake_wr));

    // Pool 1: Dedicated Unix-socket worker pool (HTTP load can NEVER starve Unix mcp/hook!)
    let n_unix_workers = workers.clamp(4, 16);
    let (unix_tx, unix_rx) = mpsc::channel::<UnixStream>();
    let unix_rx = Arc::new(Mutex::new(unix_rx));
    let mut all_workers = Vec::with_capacity(n_unix_workers + workers.clamp(4, 32));
    for _ in 0..n_unix_workers {
        let rx_c = Arc::clone(&unix_rx);
        let svc_c = Arc::clone(&service);
        let stop_c = Arc::clone(&stop_flag);
        all_workers.push(thread::spawn(move || {
            loop {
                let job = {
                    let Ok(g) = rx_c.lock() else { break };
                    g.recv()
                };
                match job {
                    Ok(stream) => handle_unix_conn(stream, &svc_c, &stop_c),
                    Err(_) => break,
                }
            }
        }));
    }

    // Pool 2: Dedicated HTTP worker pool (handles 1 request per turn, then parks idle keep-alive on `poll()`!)
    let n_http_workers = workers.clamp(4, 32);
    let (http_tx, http_rx) = mpsc::channel::<HttpConn>();
    let http_rx = Arc::new(Mutex::new(http_rx));
    let (park_tx, park_rx) = mpsc::channel::<HttpConn>();
    let active_http_conns = Arc::new(AtomicUsize::new(0));

    for _ in 0..n_http_workers {
        let rx_c = Arc::clone(&http_rx);
        let svc_c = Arc::clone(&service);
        let stop_c = Arc::clone(&stop_flag);
        let park_c = park_tx.clone();
        let wake_c = Arc::clone(&wake_wr);
        let active_c = Arc::clone(&active_http_conns);
        all_workers.push(thread::spawn(move || {
            loop {
                let job = {
                    let Ok(g) = rx_c.lock() else { break };
                    g.recv()
                };
                let Ok(mut conn) = job else { break };
                // Process ready request(s) while bytes are already buffered, then park on `poll()`!
                loop {
                    let allow_ka = active_c.load(Ordering::Relaxed) < MAX_HTTP_CONNS;
                    match handle_single_http_request(&mut conn, &svc_c, &stop_c, allow_ka) {
                        HttpTurn::KeepAlive => {
                            if !conn.reader.buffer().is_empty()
                                && !stop_c.load(Ordering::Relaxed)
                                && !shutdown_requested()
                            {
                                continue;
                            }
                            conn.last_active = Instant::now();
                            if park_c.send(conn).is_ok() {
                                if let Ok(mut w) = wake_c.lock() {
                                    let _ = w.write_all(&[1u8]);
                                }
                            } else {
                                active_c.fetch_sub(1, Ordering::Relaxed);
                            }
                            break;
                        }
                        HttpTurn::Close => {
                            active_c.fetch_sub(1, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            }
        }));
    }
    drop(park_tx);

    // Main zero-busy-wait POSIX `poll()` event loop:
    // Watches [unix_listener, wake_rd, optional tcp_listener, parked idle HTTP keep-alive conns...]
    // Also drives periodic `flush_dirty()` and automatic WAL compaction with ~0.0% idle CPU!
    let mut parked: Vec<HttpConn> = Vec::with_capacity(MAX_HTTP_CONNS);
    let mut poll_buf: Vec<PollFd> = Vec::with_capacity(MAX_HTTP_CONNS + 4);
    let flush_period = Duration::from_millis(flush_interval_ms.max(100));
    let mut last_flush = Instant::now();
    let keepalive_idle = Duration::from_millis(HTTP_KEEPALIVE_IDLE_MS);
    let mut wake_drain = [0u8; 64];

    while !stop_flag.load(Ordering::Relaxed) && !shutdown_requested() {
        // Drain newly returned idle keep-alive connections
        while let Ok(conn) = park_rx.try_recv() {
            if parked.len() < MAX_HTTP_CONNS {
                parked.push(conn);
            } else {
                active_http_conns.fetch_sub(1, Ordering::Relaxed);
            }
        }

        // Evict expired idle keep-alive connections
        let now = Instant::now();
        let mut idx = 0usize;
        while idx < parked.len() {
            if now.duration_since(parked[idx].last_active) >= keepalive_idle {
                parked.swap_remove(idx);
                active_http_conns.fetch_sub(1, Ordering::Relaxed);
            } else {
                idx += 1;
            }
        }

        poll_buf.clear();
        poll_buf.push(PollFd {
            fd: unix_listener.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        poll_buf.push(PollFd {
            fd: wake_rd.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        });
        let http_slot = if let Some(ref hl) = http_listener {
            let slot = poll_buf.len();
            poll_buf.push(PollFd {
                fd: hl.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
            Some(slot)
        } else {
            None
        };
        let parked_base = poll_buf.len();
        for c in &parked {
            poll_buf.push(PollFd {
                fd: c.raw_fd(),
                events: POLLIN,
                revents: 0,
            });
        }

        // Sleep inside kernel up to 150ms (<= 0.1% idle CPU, instant wakeup on any socket event!)
        let rc = poll_fds(&mut poll_buf, 150);

        if rc > 0 {
            // 1. Drain wakeup pipe
            if (poll_buf[1].revents & POLLIN) != 0 {
                let mut r_ref = &wake_rd;
                while r_ref.read(&mut wake_drain).is_ok_and(|n| n > 0) {}
            }

            // 2. Accept all ready Unix connections
            if (poll_buf[0].revents & POLLIN) != 0 {
                loop {
                    match unix_listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
                            let _ = unix_tx.send(stream);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(_) => break,
                    }
                }
            }

            // 3. Accept all ready HTTP connections
            if let Some(slot) = http_slot
                && (poll_buf[slot].revents & POLLIN) != 0
                && let Some(ref hl) = http_listener
            {
                loop {
                    match hl.accept() {
                        Ok((stream, _)) => {
                            if let Ok(conn) = HttpConn::from_stream(stream) {
                                // Always serve even under burst; if parked is full, evict oldest idle conn!
                                if active_http_conns.load(Ordering::Relaxed) >= MAX_HTTP_CONNS
                                    && let Some((oldest_i, _)) = parked
                                        .iter()
                                        .enumerate()
                                        .min_by_key(|(_, c)| c.last_active)
                                {
                                    parked.swap_remove(oldest_i);
                                    active_http_conns.fetch_sub(1, Ordering::Relaxed);
                                }
                                active_http_conns.fetch_add(1, Ordering::Relaxed);
                                if http_tx.send(conn).is_err() {
                                    active_http_conns.fetch_sub(1, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(_) => break,
                    }
                }
            }

            // 4. Wake ready parked HTTP keep-alive connections (iterate backwards for safe swap_remove)
            let mut p_idx = parked.len();
            while p_idx > 0 {
                p_idx -= 1;
                let rev = poll_buf
                    .get(parked_base + p_idx)
                    .map_or(0, |pf| pf.revents);
                if rev == 0 {
                    continue;
                }
                let conn = parked.swap_remove(p_idx);
                let is_dead = (rev & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (rev & POLLIN) == 0;
                if is_dead || http_tx.send(conn).is_err() {
                    active_http_conns.fetch_sub(1, Ordering::Relaxed);
                }
            }
        }

        // Periodic background dirty snapshot flush + automatic SWAL v1 compaction
        if last_flush.elapsed() >= flush_period {
            service.manager.flush_dirty();
            let _ = service.manager.maybe_compact_wal();
            last_flush = Instant::now();
        }
    }

    // Graceful shutdown: close channels, drop parked sockets, join workers, flush dirty state!
    stop_flag.store(true, Ordering::SeqCst);
    parked.clear();
    drop(unix_tx);
    drop(http_tx);
    for h in all_workers {
        let _ = h.join();
    }
    service.manager.flush_dirty();
    let _ = service.manager.maybe_compact_wal();
    Ok(())
}

fn handle_unix_conn(stream: UnixStream, service: &SenseService, stop_flag: &AtomicBool) {
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    let mut reader = BufReader::new(stream);
    let mut line = String::new();

    loop {
        if stop_flag.load(Ordering::Relaxed) || shutdown_requested() {
            break;
        }
        line.clear();
        let n = match reader
            .by_ref()
            .take((MAX_UNIX_REQ_BYTES + 1) as u64)
            .read_line(&mut line)
        {
            Ok(n) => n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if line.is_empty() {
                    continue;
                }
                break;
            }
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        let resp = if line.len() > MAX_UNIX_REQ_BYTES {
            err_envelope(-32600, "Request too large")
        } else {
            match parse_json(line.trim()) {
                Ok(req) => service.dispatch(&req),
                Err(e) => err_envelope(-32700, &format!("Parse error: {e}")),
            }
        };
        let mut wire = resp.to_json_string();
        wire.push('\n');
        if writer.write_all(wire.as_bytes()).is_err() || writer.flush().is_err() {
            break;
        }
    }
}

enum LineOutcome {
    Line(String),
    TooLong,
    Eof,
    Error,
}

fn read_line_bounded(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    stop_flag: &AtomicBool,
    deadline: Instant,
) -> LineOutcome {
    let mut buf: Vec<u8> = Vec::with_capacity(256);
    loop {
        if stop_flag.load(Ordering::Relaxed) || shutdown_requested() || Instant::now() >= deadline {
            return LineOutcome::Error;
        }
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => return LineOutcome::Error,
        };
        if avail.is_empty() {
            if buf.is_empty() {
                return LineOutcome::Eof;
            }
            return match String::from_utf8(buf) {
                Ok(s) => LineOutcome::Line(s),
                Err(_) => LineOutcome::Error,
            };
        }
        if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
            let take = nl_pos + 1;
            if buf.len() + take > max_bytes {
                reader.consume(take);
                return LineOutcome::TooLong;
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return match String::from_utf8(buf) {
                Ok(s) => LineOutcome::Line(s),
                Err(_) => LineOutcome::Error,
            };
        }
        let n = avail.len();
        if buf.len() + n > max_bytes {
            reader.consume(n);
            return LineOutcome::TooLong;
        }
        buf.extend_from_slice(avail);
        reader.consume(n);
    }
}

fn read_exact_bounded(
    reader: &mut BufReader<TcpStream>,
    len: usize,
    stop_flag: &AtomicBool,
    deadline: Instant,
) -> Result<Vec<u8>, &'static str> {
    let mut body = vec![0u8; len];
    let mut filled = 0usize;
    while filled < len {
        if stop_flag.load(Ordering::Relaxed) || shutdown_requested() {
            return Err("server shutting down");
        }
        if Instant::now() >= deadline {
            return Err("body read deadline exceeded");
        }
        match reader.read(&mut body[filled..]) {
            Ok(0) => return Err("unexpected EOF while reading body"),
            Ok(n) => filled += n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(_) => return Err("socket read error"),
        }
    }
    Ok(body)
}

enum HttpTurn {
    KeepAlive,
    Close,
}

fn handle_single_http_request(
    conn: &mut HttpConn,
    service: &SenseService,
    stop_flag: &AtomicBool,
    allow_keepalive: bool,
) -> HttpTurn {
    let hdr_deadline = Instant::now() + Duration::from_secs(5);
    let req_line = match read_line_bounded(
        &mut conn.reader,
        MAX_HTTP_REQ_LINE_BYTES,
        stop_flag,
        hdr_deadline,
    ) {
        LineOutcome::Line(s) => s,
        LineOutcome::TooLong => {
            let _ = write_http_json(
                &mut conn.writer,
                431,
                "Request Header Fields Too Large",
                &err_json("request line exceeds 8 KiB limit"),
                false,
            );
            return HttpTurn::Close;
        }
        LineOutcome::Eof | LineOutcome::Error => return HttpTurn::Close,
    };

    let trimmed = req_line.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return if allow_keepalive {
            HttpTurn::KeepAlive
        } else {
            HttpTurn::Close
        };
    }

    let mut parts = trimmed.split_whitespace();
    let Some(method) = parts.next() else {
        let _ = write_http_json(
            &mut conn.writer,
            400,
            "Bad Request",
            &err_json("missing HTTP method"),
            false,
        );
        return HttpTurn::Close;
    };
    let Some(target) = parts.next() else {
        let _ = write_http_json(
            &mut conn.writer,
            400,
            "Bad Request",
            &err_json("missing HTTP target"),
            false,
        );
        return HttpTurn::Close;
    };
    let version = parts.next().unwrap_or("HTTP/1.1");
    let mut keep_alive = allow_keepalive && version != "HTTP/1.0";

    let mut content_len = 0usize;
    let mut auth_header: Option<String> = None;
    let mut hdr_bytes = req_line.len();
    let mut hdr_count = 0usize;

    loop {
        match read_line_bounded(
            &mut conn.reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            stop_flag,
            hdr_deadline,
        ) {
            LineOutcome::TooLong => {
                let _ = write_http_json(
                    &mut conn.writer,
                    431,
                    "Request Header Fields Too Large",
                    &err_json("header line exceeds 8 KiB limit"),
                    false,
                );
                return HttpTurn::Close;
            }
            LineOutcome::Eof | LineOutcome::Error => return HttpTurn::Close,
            LineOutcome::Line(hdr_line) => {
                hdr_bytes += hdr_line.len();
                if hdr_bytes > MAX_HTTP_HEADERS_TOTAL_BYTES {
                    let _ = write_http_json(
                        &mut conn.writer,
                        431,
                        "Request Header Fields Too Large",
                        &err_json("total headers exceed 32 KiB limit"),
                        false,
                    );
                    return HttpTurn::Close;
                }
                let h = hdr_line.trim_end_matches(['\r', '\n']);
                if h.is_empty() {
                    break;
                }
                hdr_count += 1;
                if hdr_count > MAX_HTTP_HEADER_COUNT {
                    let _ = write_http_json(
                        &mut conn.writer,
                        431,
                        "Request Header Fields Too Large",
                        &err_json("header count exceeds 64 limit"),
                        false,
                    );
                    return HttpTurn::Close;
                }
                let Some((k, v)) = h.split_once(':') else {
                    let _ = write_http_json(
                        &mut conn.writer,
                        400,
                        "Bad Request",
                        &err_json("malformed HTTP header"),
                        false,
                    );
                    return HttpTurn::Close;
                };
                let kl = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if kl == "content-length" {
                    match val.parse::<usize>() {
                        Ok(cl) => content_len = cl,
                        Err(_) => {
                            let _ = write_http_json(
                                &mut conn.writer,
                                400,
                                "Bad Request",
                                &err_json("invalid Content-Length header"),
                                false,
                            );
                            return HttpTurn::Close;
                        }
                    }
                } else if kl == "authorization" {
                    auth_header = Some(val.to_string());
                } else if kl == "connection" {
                    if val.eq_ignore_ascii_case("close") {
                        keep_alive = false;
                    } else if val.eq_ignore_ascii_case("keep-alive") && allow_keepalive {
                        keep_alive = true;
                    }
                }
            }
        }
    }

    if content_len > MAX_HTTP_BODY_BYTES {
        let _ = write_http_json(
            &mut conn.writer,
            413,
            "Payload Too Large",
            &err_json("body exceeds 2 MiB limit"),
            false,
        );
        return HttpTurn::Close;
    }

    let body = if content_len > 0 {
        let body_deadline = Instant::now() + Duration::from_secs(HTTP_BODY_DEADLINE_SECS);
        match read_exact_bounded(&mut conn.reader, content_len, stop_flag, body_deadline) {
            Ok(b) => b,
            Err(msg) => {
                let _ = write_http_json(
                    &mut conn.writer,
                    408,
                    "Request Timeout",
                    &err_json(msg),
                    false,
                );
                return HttpTurn::Close;
            }
        }
    } else {
        Vec::new()
    };

    let (path, query_str) = match target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (target, None),
    };

    // Constant-time Bearer auth for `/v1/*` when `--api-key` is configured (`/health` stays open)
    if path.starts_with("/v1/")
        && let Some(ref expected) = service.api_key
    {
        let ok = auth_header
            .as_deref()
            .and_then(|h| {
                h.strip_prefix("Bearer ")
                    .or_else(|| h.strip_prefix("bearer "))
            })
            .is_some_and(|tok| ct_eq(tok.as_bytes(), expected.as_bytes()));
        if !ok {
            let _ = write_http_json(
                &mut conn.writer,
                401,
                "Unauthorized",
                &err_json("invalid or missing Bearer token"),
                keep_alive,
            );
            return if keep_alive {
                HttpTurn::KeepAlive
            } else {
                HttpTurn::Close
            };
        }
    }

    let (status_code, status_text, resp_val) =
        route_http(service, method, path, query_str, &body);
    if write_http_json(&mut conn.writer, status_code, status_text, &resp_val, keep_alive).is_err() {
        return HttpTurn::Close;
    }
    if keep_alive {
        HttpTurn::KeepAlive
    } else {
        HttpTurn::Close
    }
}

fn route_http(
    service: &SenseService,
    method: &str,
    path: &str,
    query_str: Option<&str>,
    body: &[u8],
) -> (u16, &'static str, JsonVal) {
    let parse_body = || -> Result<JsonVal, String> {
        if body.is_empty() {
            return Ok(JsonVal::Obj(Vec::new()));
        }
        let s = std::str::from_utf8(body).map_err(|_| "invalid UTF-8 body".to_string())?;
        parse_json(s.trim())
    };

    match (method, path) {
        ("GET", "/health") => match service.op_health() {
            Ok(v) => (200, "OK", v),
            Err(e) => (500, "Internal Server Error", err_json(&e)),
        },
        ("POST", "/v1/write") => match parse_body().and_then(|p| service.op_write(&p)) {
            Ok(v) => (200, "OK", v),
            Err(e) => (400, "Bad Request", err_json(&e)),
        },
        ("POST", "/v1/delete") => match parse_body().and_then(|p| service.op_delete(&p)) {
            Ok(v) => (200, "OK", v),
            Err(e) => (400, "Bad Request", err_json(&e)),
        },
        ("DELETE", "/v1/fact") => {
            let mut params = JsonVal::Obj(Vec::new());
            if let Some(qs) = query_str {
                for pair in qs.split('&') {
                    if let Some((k, v)) = pair.split_once('=') {
                        if k == "namespace" {
                            params.obj_set("namespace", JsonVal::Str(url_decode_lossy(v)));
                        } else if k == "fact_id" && !v.is_empty() {
                            params.obj_set("fact_id", JsonVal::Str(url_decode_lossy(v)));
                        }
                    }
                }
            }
            match service.op_delete(&params) {
                Ok(v) => (200, "OK", v),
                Err(e) => (400, "Bad Request", err_json(&e)),
            }
        }
        ("POST", "/v1/query") => match parse_body().and_then(|p| service.op_query(&p)) {
            Ok(v) => (200, "OK", v),
            Err(e) => (400, "Bad Request", err_json(&e)),
        },
        ("POST", "/v1/compact") => match parse_body().and_then(|p| service.op_compact(&p)) {
            Ok(v) => (200, "OK", v),
            Err(e) => (400, "Bad Request", err_json(&e)),
        },
        ("POST", "/v1/compact_wal") => match service.op_compact_wal() {
            Ok(v) => (200, "OK", v),
            Err(e) => (500, "Internal Server Error", err_json(&e)),
        },
        ("GET", "/v1/stats") => {
            let mut params = JsonVal::Obj(Vec::new());
            if let Some(qs) = query_str {
                for pair in qs.split('&') {
                    if let Some((k, v)) = pair.split_once('=')
                        && k == "namespace"
                    {
                        params.obj_set("namespace", JsonVal::Str(url_decode_lossy(v)));
                    }
                }
            }
            match service.op_stats(&params) {
                Ok(v) => (200, "OK", v),
                Err(e) if e.starts_with("invalid namespace:") => (400, "Bad Request", err_json(&e)),
                Err(e) => (500, "Internal Server Error", err_json(&e)),
            }
        }
        ("GET", "/v1/namespaces") => match service.op_namespaces() {
            Ok(v) => (200, "OK", v),
            Err(e) => (500, "Internal Server Error", err_json(&e)),
        },
        ("POST", "/v1/snapshot") => match parse_body().and_then(|p| service.op_snapshot(&p)) {
            Ok(v) => (200, "OK", v),
            Err(e) => (400, "Bad Request", err_json(&e)),
        },
        _ => (
            404,
            "Not Found",
            err_json(&format!("route not found: {method} {path}")),
        ),
    }
}

fn write_http_json(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    val: &JsonVal,
    keep_alive: bool,
) -> std::io::Result<()> {
    let body = val.to_json_string();
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let n = a.len().min(b.len());
    for i in 0..n {
        diff |= usize::from(a[i] ^ b[i]);
    }
    diff == 0
}

fn url_decode_lossy(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        } else if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_validated_namespace(v: Option<&JsonVal>) -> Result<Option<String>, String> {
    match v {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(s)) => {
            if s.as_bytes().contains(&0) {
                return Err("invalid namespace: NUL byte is not allowed".to_string());
            }
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("invalid namespace: must not be empty or whitespace".to_string());
            }
            if trimmed.len() > 128 {
                return Err(format!(
                    "invalid namespace: length {} exceeds 128 bytes",
                    trimmed.len()
                ));
            }
            let norm = normalize_namespace(Some(trimmed));
            if norm.is_empty() {
                return Err("invalid namespace: must not be empty".to_string());
            }
            Ok(Some(norm))
        }
        Some(_) => Err("invalid namespace: expected string".to_string()),
    }
}

fn parse_tags(v: Option<&JsonVal>) -> Vec<String> {
    let Some(arr) = v.and_then(JsonVal::as_arr) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(JsonVal::as_str)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .take(16)
        .collect()
}

fn err_json(msg: &str) -> JsonVal {
    JsonVal::Obj(vec![
        ("ok".into(), JsonVal::Bool(false)),
        ("error".into(), JsonVal::Str(msg.to_string())),
    ])
}

fn err_envelope(code: i64, msg: &str) -> JsonVal {
    JsonVal::Obj(vec![
        ("ok".into(), JsonVal::Bool(false)),
        (
            "error".into(),
            JsonVal::Obj(vec![
                ("code".into(), JsonVal::Int(code)),
                ("message".into(), JsonVal::Str(msg.to_string())),
            ]),
        ),
    ])
}

fn parse_source_type(v: Option<&JsonVal>) -> Result<(SourceType, f32), String> {
    match v {
        None | Some(JsonVal::Null) => Ok((SourceType::Irreversible, f32::INFINITY)),
        Some(JsonVal::Str(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "cheap" | "cheap_local" | "file" | "repo" => Ok((SourceType::Cheap, 0.08)),
            "tool" | "costly_tool" | "db" | "api" => Ok((SourceType::Tool, 0.45)),
            "irrev" | "irreversible" | "user" | "invariant" => {
                Ok((SourceType::Irreversible, f32::INFINITY))
            }
            other => Err(format!("unknown recoverability/source_type: {other}")),
        },
        Some(JsonVal::Int(0)) => Ok((SourceType::Cheap, 0.08)),
        Some(JsonVal::Int(1)) => Ok((SourceType::Tool, 0.45)),
        Some(JsonVal::Int(2)) => Ok((SourceType::Irreversible, f32::INFINITY)),
        _ => Err("invalid source_type".into()),
    }
}

fn parse_lam(v: Option<&JsonVal>, default_lam: f32) -> Result<f32, String> {
    match v {
        None | Some(JsonVal::Null) => Ok(default_lam),
        Some(JsonVal::Str(s)) => {
            if s.trim().eq_ignore_ascii_case("inf") {
                Ok(f32::INFINITY)
            } else {
                s.trim()
                    .parse::<f32>()
                    .map(|f| if f.is_nan() { f32::INFINITY } else { f })
                    .map_err(|_| format!("invalid lam string: {s}"))
            }
        }
        Some(other) => {
            let f = other.as_f64().ok_or("invalid lam number")? as f32;
            Ok(if f.is_nan() { f32::INFINITY } else { f })
        }
    }
}

fn hit_to_json(h: &ResolvedHit) -> JsonVal {
    JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str(h.namespace.clone())),
        ("fact_id".into(), JsonVal::Str(h.fact_id.clone())),
        ("mode".into(), JsonVal::Str(h.mode.into())),
        (
            "text".into(),
            match &h.text {
                Some(t) => JsonVal::Str(t.clone()),
                None => JsonVal::Null,
            },
        ),
        ("score".into(), JsonVal::Num(round5(f64::from(h.score)))),
        ("dense_score".into(), JsonVal::Num(round5(f64::from(h.dense_score)))),
        ("lexical_score".into(), JsonVal::Num(round5(f64::from(h.lexical_score)))),
        ("via_2hop".into(), JsonVal::Bool(h.via_2hop)),
        ("refetched".into(), JsonVal::Bool(h.refetched)),
        ("refetch_cost".into(), JsonVal::Num(round4(f64::from(h.refetch_cost)))),
        ("source_ref".into(), JsonVal::Str(h.source_ref.clone())),
        ("valid_from".into(), JsonVal::Int(h.valid_from as i64)),
        ("valid_to".into(), JsonVal::Int(h.valid_to as i64)),
        (
            "superseded_by".into(),
            match &h.superseded_by {
                Some(s) => JsonVal::Str(s.clone()),
                None => JsonVal::Null,
            },
        ),
        (
            "tags".into(),
            JsonVal::Arr(h.tags.iter().cloned().map(JsonVal::Str).collect()),
        ),
    ])
}

#[inline]
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

#[inline]
fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

#[inline]
fn round5(x: f64) -> f64 {
    (x * 100_000.0).round() / 100_000.0
}

#[inline]
fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

/// Real current process RSS in MiB without spawning any external process.
pub fn current_rss_mb() -> f64 {
    current_rss_mb_native()
}
