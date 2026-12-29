//! Safe Rust SoA 3-mode memory engine (LOCK / BitPointer / EVICT) with
//! Overload-Adaptive Pressure Gate and Two-Tier L1 -> L2 Cost-Aware Lookup.
//!
//! Zero `unsafe` in this module (`#![deny(unsafe_code)]` enforced crate-wide!).
//! Key buffers are stored in cache-line aligned SoA pools with reusable scratch
//! buffers so `query()` performs ZERO key-buffer reallocations on the hot path.

use std::collections::HashMap;

use crate::codec::{Codec, QueryRepr, encode_lock_key_int8, encode_ptr_key, lock_slot_bytes};
use crate::controller::TernaryController;
use crate::graph::MicroGraph;
use crate::lexical::{LexicalIndex, SupersedeRelation, check_zero_llm_supersede};
use crate::online::{OnlineConfig, OnlineStats, OnlineSteState, quantize_feat80};
use crate::sbit::fnv1a_32;
use crate::simd;
use crate::wal::fnv1a_64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceType {
    Cheap = 0,
    Tool = 1,
    Irreversible = 2,
}

impl SourceType {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Cheap),
            1 => Ok(Self::Tool),
            2 => Ok(Self::Irreversible),
            _ => Err(format!("invalid source_type: {v}")),
        }
    }

    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "cheap" | "cheap_local" => Ok(Self::Cheap),
            "tool" | "costly_tool" => Ok(Self::Tool),
            "irrev" | "irreversible" => Ok(Self::Irreversible),
            _ => Err(format!("unknown source_type: {s}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotMode {
    Lock = 0,
    Ptr = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteDecision {
    Lock,
    Pointerize,
    Evict,
}

impl WriteDecision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lock => "LOCK",
            Self::Pointerize => "POINTERIZE",
            Self::Evict => "EVICT",
        }
    }
}

/// Overload-Adaptive Pressure Gate config (VAL-frozen O8 + R5 Elastic PTR Overflow).
#[derive(Debug, Clone, Copy)]
pub struct AdaptivePressureConfig {
    pub tau_irrev_full: f32,
    pub tau_rec_full: f32,
    pub tau_noise_floor: f32,
    pub fill_start: f32,
    pub overload_full: f32,
    pub ptr_pressure_thresh: f32,
    pub ptr_aggressiveness: f32,
    pub age_decay_strength: f32,
    pub age_window_mult: f32,
    pub ptr_budget_cap_low_p: f32,
    pub elastic_fill_start: f32,
    pub elastic_ptr_max_share: f32,
    pub elastic_min_p: f32,
}

impl Default for AdaptivePressureConfig {
    fn default() -> Self {
        Self {
            tau_irrev_full: 0.60,
            tau_rec_full: 0.30,
            tau_noise_floor: 0.04,
            fill_start: 0.75,
            overload_full: 8.0,
            ptr_pressure_thresh: 0.55,
            ptr_aggressiveness: 2.0,
            age_decay_strength: 0.90,
            age_window_mult: 1.4,
            ptr_budget_cap_low_p: 0.05,
            elastic_fill_start: 0.90,
            elastic_ptr_max_share: 0.50,
            elastic_min_p: 0.92,
        }
    }
}

impl AdaptivePressureConfig {
    #[inline]
    pub fn pressure(&self, fill_ratio: f32, n_writes: u64, cap_lock: f32) -> f32 {
        if fill_ratio <= self.fill_start {
            return 0.0;
        }
        let fill_f = ((fill_ratio - self.fill_start) / (1.0 - self.fill_start).max(1e-6)).min(1.0);
        let overload = ((n_writes as f32) / cap_lock.max(1.0) - 1.0).max(0.0);
        let ov_f = (overload / self.overload_full.max(1e-6)).min(1.0);
        fill_f * ov_f
    }

    #[inline]
    pub fn effective_thresholds(&self, pressure: f32) -> (f32, f32) {
        let t_irrev = self.tau_noise_floor + (self.tau_irrev_full - self.tau_noise_floor) * pressure;
        let t_rec = self.tau_noise_floor + (self.tau_rec_full - self.tau_noise_floor) * pressure;
        (t_irrev, t_rec)
    }
}

#[derive(Debug, Clone)]
pub struct SenseConfig {
    pub budget_bytes: usize,
    pub d_k: usize,
    pub codec: Codec,
    pub sim_thresh: f32,
    pub lock_thresh: f32,
    pub max_refetch_budget: f32,
    pub top_k: usize,
    pub irrev_weight: f32,
    pub gate: AdaptivePressureConfig,
}

impl Default for SenseConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 8192,
            d_k: 128,
            codec: Codec::Ternary158Bit,
            sim_thresh: 0.40,
            lock_thresh: 0.50,
            max_refetch_budget: 0.55,
            top_k: 3,
            irrev_weight: 3.0,
            gate: AdaptivePressureConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct QueryHit {
    pub fact_id: String,
    pub mode: SlotMode,
    pub score: f32,
    pub dense_score: f32,
    pub lexical_score: f32,
    pub via_2hop: bool,
    pub lam: f32,
    pub source_type: SourceType,
    pub payload: Option<String>,
    pub source_ref: String,
    pub valid_from: u64,
    pub valid_to: u64,
    pub superseded_by: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EngineStats {
    pub used_bytes: usize,
    pub budget_bytes: usize,
    pub peak_bytes: usize,
    pub lock_count: usize,
    pub ptr_count: usize,
    pub total_writes: u64,
    pub total_evicts: u64,
    pub total_queries: u64,
    pub current_pressure: f32,
    pub simd_backend: &'static str,
}

/// Cache-line aligned (64 B) SoA pool for L1 LOCK slots (contiguous INT8 keys + norms + metadata).
#[repr(C, align(64))]
#[derive(Debug, Clone)]
struct LockPoolSoA {
    d_k: usize,
    keys_i8: Vec<i8>,    // len = count * d_k
    norms_i8: Vec<f32>,  // precomputed sqrt(sum(k^2)) + 1e-8
    fact_ids: Vec<String>,
    steps: Vec<u64>,
    last_used: Vec<u64>,
    freqs: Vec<u32>,
    srcs: Vec<SourceType>,
    lams: Vec<f32>,
    p_reuses: Vec<f32>,
    l_bases: Vec<f64>,
    payloads: Vec<String>,
    source_refs: Vec<String>,
    valid_from: Vec<u64>,
    valid_to: Vec<u64>,
    superseded_by: Vec<String>,
}

impl LockPoolSoA {
    fn new(d_k: usize, cap_hint: usize) -> Self {
        Self {
            d_k,
            keys_i8: Vec::with_capacity(cap_hint * d_k),
            norms_i8: Vec::with_capacity(cap_hint),
            fact_ids: Vec::with_capacity(cap_hint),
            steps: Vec::with_capacity(cap_hint),
            last_used: Vec::with_capacity(cap_hint),
            freqs: Vec::with_capacity(cap_hint),
            srcs: Vec::with_capacity(cap_hint),
            lams: Vec::with_capacity(cap_hint),
            p_reuses: Vec::with_capacity(cap_hint),
            l_bases: Vec::with_capacity(cap_hint),
            payloads: Vec::with_capacity(cap_hint),
            source_refs: Vec::with_capacity(cap_hint),
            valid_from: Vec::with_capacity(cap_hint),
            valid_to: Vec::with_capacity(cap_hint),
            superseded_by: Vec::with_capacity(cap_hint),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.fact_ids.len()
    }

    fn clear(&mut self) {
        self.keys_i8.clear();
        self.norms_i8.clear();
        self.fact_ids.clear();
        self.steps.clear();
        self.last_used.clear();
        self.freqs.clear();
        self.srcs.clear();
        self.lams.clear();
        self.p_reuses.clear();
        self.l_bases.clear();
        self.payloads.clear();
        self.source_refs.clear();
        self.valid_from.clear();
        self.valid_to.clear();
        self.superseded_by.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        fact_id: String,
        key_i8: &[i8],
        step: u64,
        last_used: u64,
        freq: u32,
        src: SourceType,
        lam: f32,
        p_reuse: f32,
        l_base: f64,
        payload: String,
        source_ref: String,
    ) -> usize {
        let idx = self.fact_ids.len();
        self.keys_i8.extend_from_slice(key_i8);
        let nsq = simd::int8_norm_sq_i32(key_i8);
        self.norms_i8.push((nsq as f32).sqrt() + 1e-8);
        self.fact_ids.push(fact_id);
        self.steps.push(step);
        self.last_used.push(last_used);
        self.freqs.push(freq);
        self.srcs.push(src);
        self.lams.push(lam);
        self.p_reuses.push(p_reuse);
        self.l_bases.push(l_base);
        self.payloads.push(payload);
        self.source_refs.push(source_ref);
        self.valid_from.push(step);
        self.valid_to.push(0);
        self.superseded_by.push(String::new());
        idx
    }

    /// O(1) swap-remove; returns the fact_id that was moved into `idx` (if any) so caller updates index.
    fn swap_remove(&mut self, idx: usize) -> Option<String> {
        let last = self.fact_ids.len() - 1;
        let d_k = self.d_k;
        if idx != last {
            let src_start = last * d_k;
            let dst_start = idx * d_k;
            self.keys_i8.copy_within(src_start..src_start + d_k, dst_start);
        }
        self.keys_i8.truncate(last * d_k);
        self.norms_i8.swap_remove(idx);
        self.fact_ids.swap_remove(idx);
        self.steps.swap_remove(idx);
        self.last_used.swap_remove(idx);
        self.freqs.swap_remove(idx);
        self.srcs.swap_remove(idx);
        self.lams.swap_remove(idx);
        self.p_reuses.swap_remove(idx);
        self.l_bases.swap_remove(idx);
        self.payloads.swap_remove(idx);
        self.source_refs.swap_remove(idx);
        self.valid_from.swap_remove(idx);
        self.valid_to.swap_remove(idx);
        self.superseded_by.swap_remove(idx);
        if idx < self.fact_ids.len() {
            Some(self.fact_ids[idx].clone())
        } else {
            None
        }
    }
}

/// Cache-line aligned (64 B) SoA pool for L2 BitPointer slots (contiguous packed uint8 keys).
#[repr(C, align(64))]
#[derive(Debug, Clone)]
struct PtrPoolSoA {
    key_bytes: usize,
    keys_u8: Vec<u8>, // len = count * key_bytes
    fact_ids: Vec<String>,
    steps: Vec<u64>,
    last_used: Vec<u64>,
    freqs: Vec<u32>,
    srcs: Vec<SourceType>,
    lams: Vec<f32>,
    p_reuses: Vec<f32>,
    l_bases: Vec<f64>,
    source_refs: Vec<String>,
    valid_from: Vec<u64>,
    valid_to: Vec<u64>,
    superseded_by: Vec<String>,
}

impl PtrPoolSoA {
    fn new(key_bytes: usize, cap_hint: usize) -> Self {
        Self {
            key_bytes,
            keys_u8: Vec::with_capacity(cap_hint * key_bytes),
            fact_ids: Vec::with_capacity(cap_hint),
            steps: Vec::with_capacity(cap_hint),
            last_used: Vec::with_capacity(cap_hint),
            freqs: Vec::with_capacity(cap_hint),
            srcs: Vec::with_capacity(cap_hint),
            lams: Vec::with_capacity(cap_hint),
            p_reuses: Vec::with_capacity(cap_hint),
            l_bases: Vec::with_capacity(cap_hint),
            source_refs: Vec::with_capacity(cap_hint),
            valid_from: Vec::with_capacity(cap_hint),
            valid_to: Vec::with_capacity(cap_hint),
            superseded_by: Vec::with_capacity(cap_hint),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.fact_ids.len()
    }

    fn clear(&mut self) {
        self.keys_u8.clear();
        self.fact_ids.clear();
        self.steps.clear();
        self.last_used.clear();
        self.freqs.clear();
        self.srcs.clear();
        self.lams.clear();
        self.p_reuses.clear();
        self.l_bases.clear();
        self.source_refs.clear();
        self.valid_from.clear();
        self.valid_to.clear();
        self.superseded_by.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        fact_id: String,
        key_u8: &[u8],
        step: u64,
        last_used: u64,
        freq: u32,
        src: SourceType,
        lam: f32,
        p_reuse: f32,
        l_base: f64,
        source_ref: String,
    ) -> usize {
        let idx = self.fact_ids.len();
        self.keys_u8.extend_from_slice(key_u8);
        self.fact_ids.push(fact_id);
        self.steps.push(step);
        self.last_used.push(last_used);
        self.freqs.push(freq);
        self.srcs.push(src);
        self.lams.push(lam);
        self.p_reuses.push(p_reuse);
        self.l_bases.push(l_base);
        self.source_refs.push(source_ref);
        self.valid_from.push(step);
        self.valid_to.push(0);
        self.superseded_by.push(String::new());
        idx
    }

    fn swap_remove(&mut self, idx: usize) -> Option<String> {
        let last = self.fact_ids.len() - 1;
        let kb = self.key_bytes;
        if idx != last {
            let src_start = last * kb;
            let dst_start = idx * kb;
            self.keys_u8.copy_within(src_start..src_start + kb, dst_start);
        }
        self.keys_u8.truncate(last * kb);
        self.fact_ids.swap_remove(idx);
        self.steps.swap_remove(idx);
        self.last_used.swap_remove(idx);
        self.freqs.swap_remove(idx);
        self.srcs.swap_remove(idx);
        self.lams.swap_remove(idx);
        self.p_reuses.swap_remove(idx);
        self.l_bases.swap_remove(idx);
        self.source_refs.swap_remove(idx);
        self.valid_from.swap_remove(idx);
        self.valid_to.swap_remove(idx);
        self.superseded_by.swap_remove(idx);
        if idx < self.fact_ids.len() {
            Some(self.fact_ids[idx].clone())
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SlotRef {
    mode: SlotMode,
    idx: usize,
}

#[derive(Debug, Clone)]
pub struct SenseCoreEngine {
    pub config: SenseConfig,
    pub lock_bytes: usize,
    pub ptr_bytes: usize,
    pub ptr_key_bytes: usize,
    cap_lock: f32,
    controller: Option<TernaryController>,
    online: Option<Box<OnlineSteState>>,

    locks: LockPoolSoA,
    ptrs: PtrPoolSoA,
    index: HashMap<String, SlotRef>,

    // Alchemy A: Pure-Rust BM25 inverted index + R7 2-Hop CSR Micro-Graph mapped via monotonic doc_id
    lexical: LexicalIndex,
    graph: MicroGraph,
    next_doc_id: u32,
    fid_to_doc: HashMap<String, u32>,
    doc_to_fid: HashMap<u32, String>,
    tags_map: HashMap<String, Vec<String>>,
    /// Compact sorted unique token hashes for archived (`valid_to != 0`) slots, used only by `as_of` / `include_history`.
    archived_tokens: HashMap<String, Vec<u32>>,
    scratch_lex: Vec<(u32, f32, f32)>,
    scratch_graph: Vec<(u32, f32)>,

    used_bytes: usize,
    peak_bytes: usize,
    ptr_used_bytes: usize,
    aging_l: f64,
    cur_step: u64,
    cur_pressure: f32,
    total_writes: u64,
    total_evicts: u64,
    total_queries: u64,

    // Reusable zero-allocation scratch buffers for hot-path query()!
    scratch_l1: Vec<(usize, f32)>,
    scratch_l2: Vec<(usize, f32)>,
    // Per-write eviction/downgrade transparency (not serialized in SSNP).
    last_evicted_fact_ids: Vec<String>,
    last_downgraded_fact_ids: Vec<String>,
}

const OVERHEAD_BYTES: usize = 8; // aging scalar L

#[inline]
fn base_overhead(budget_bytes: usize) -> usize {
    OVERHEAD_BYTES.min(budget_bytes)
}

impl SenseCoreEngine {
    pub fn new(mut config: SenseConfig, controller: Option<TernaryController>) -> Self {
        // Panic-free sanitization of d_k (clamp to 8..=512 multiple of 8)
        let clean_dk = (config.d_k.clamp(8, 512) / 8) * 8;
        config.d_k = clean_dk.max(8);
        let lock_bytes = lock_slot_bytes(config.d_k);
        let ptr_bytes = config.codec.ptr_slot_bytes(config.d_k);
        let ptr_key_bytes = config.codec.ptr_key_bytes(config.d_k);
        let cap_lock = ((config.budget_bytes / lock_bytes).max(1)) as f32;
        let cap_ptr = (config.budget_bytes / ptr_bytes).max(4);
        let init_used = base_overhead(config.budget_bytes);
        Self {
            locks: LockPoolSoA::new(config.d_k, (cap_lock as usize).max(4)),
            ptrs: PtrPoolSoA::new(ptr_key_bytes, cap_ptr),
            index: HashMap::with_capacity(cap_ptr),
            lexical: LexicalIndex::new(),
            graph: MicroGraph::new(),
            next_doc_id: 1,
            fid_to_doc: HashMap::with_capacity(cap_ptr),
            doc_to_fid: HashMap::with_capacity(cap_ptr),
            tags_map: HashMap::new(),
            archived_tokens: HashMap::new(),
            scratch_lex: Vec::with_capacity(32),
            scratch_graph: Vec::with_capacity(16),
            config,
            lock_bytes,
            ptr_bytes,
            ptr_key_bytes,
            cap_lock,
            controller,
            online: None,
            used_bytes: init_used,
            peak_bytes: init_used,
            ptr_used_bytes: 0,
            aging_l: 0.0,
            cur_step: 0,
            cur_pressure: 0.0,
            total_writes: 0,
            total_evicts: 0,
            total_queries: 0,
            scratch_l1: Vec::with_capacity(16),
            scratch_l2: Vec::with_capacity(16),
            last_evicted_fact_ids: Vec::new(),
            last_downgraded_fact_ids: Vec::new(),
        }
    }

    /// Fact IDs evicted from resident L1/L2 slots during the most recent `write()` call.
    pub fn last_evicted_fact_ids(&self) -> &[String] {
        &self.last_evicted_fact_ids
    }

    /// Fact IDs downgraded from L1 `LOCK` to L2 `PTR` during the most recent `write()` call.
    pub fn last_downgraded_fact_ids(&self) -> &[String] {
        &self.last_downgraded_fact_ids
    }

    pub fn set_controller(&mut self, ctrl: TernaryController) {
        self.controller = Some(ctrl);
    }

    pub fn controller(&self) -> Option<&TernaryController> {
        self.controller.as_ref()
    }

    /// Enable or disable online Ghost-Counterfactual 1.58-bit STE self-adaptation.
    /// Zero memory overhead when disabled (`online = None`).
    pub fn configure_online(&mut self, cfg: OnlineConfig) {
        if !cfg.enabled {
            self.online = None;
            return;
        }
        if self.controller.is_none() {
            self.controller = Some(TernaryController::new_byo_prior());
        }
        if let Some(ref ctrl) = self.controller {
            self.online = Some(Box::new(OnlineSteState::new(cfg, ctrl)));
        }
    }

    pub fn online_stats(&self) -> OnlineStats {
        self.online
            .as_ref()
            .map_or_else(OnlineStats::default, |o| o.stats())
    }

    pub fn reset(&mut self) {
        self.locks.clear();
        self.ptrs.clear();
        self.index.clear();
        self.lexical.clear();
        self.graph.clear();
        self.next_doc_id = 1;
        self.fid_to_doc.clear();
        self.doc_to_fid.clear();
        self.tags_map.clear();
        self.scratch_lex.clear();
        self.scratch_graph.clear();
        let init_used = base_overhead(self.config.budget_bytes);
        self.tags_map.clear();
        self.archived_tokens.clear();
        self.used_bytes = init_used;
        self.peak_bytes = init_used;
        self.ptr_used_bytes = 0;
        self.aging_l = 0.0;
        self.cur_step = 0;
        self.cur_pressure = 0.0;
        self.total_writes = 0;
        self.total_evicts = 0;
        self.total_queries = 0;
        self.last_evicted_fact_ids.clear();
        self.last_downgraded_fact_ids.clear();
        if let (Some(online), Some(ctrl)) = (self.online.as_mut(), self.controller.as_mut()) {
            online.reset_episode(ctrl);
        }
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn cur_step(&self) -> u64 {
        self.cur_step
    }

    /// Number of active documents currently indexed in the BM25 lexical index.
    #[inline]
    pub fn lexical_doc_count(&self) -> usize {
        self.lexical.doc_count()
    }

    /// Return fact IDs of archived (`valid_to != 0`) PTR slots (for WAL token hydration on cold reload).
    pub fn archived_ptr_fact_ids(&self) -> Vec<String> {
        (0..self.ptrs.len())
            .filter(|&i| self.ptrs.valid_to[i] != 0)
            .map(|i| self.ptrs.fact_ids[i].clone())
            .collect()
    }

    /// Populate archived lexical tokens for an archived slot (used on cold reload from WAL).
    pub fn hydrate_archived_tokens(&mut self, fact_id: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        let toks = Self::extract_sorted_unique_tokens(text);
        if !toks.is_empty() {
            self.archived_tokens.insert(fact_id.to_string(), toks);
        }
    }

    fn extract_sorted_unique_tokens(text: &str) -> Vec<u32> {
        let mut raw = Vec::with_capacity(32);
        crate::lexical::tokenize_to_hashes(text, &mut raw, 128);
        let mut hashes: Vec<u32> = raw.into_iter().map(|(h, _)| h).collect();
        hashes.sort_unstable();
        hashes.dedup();
        hashes
    }

    /// Serialize the current active 1.58-bit ternary controller to `.sbit` bytes.
    pub fn controller_sbit_bytes(&self) -> Option<Vec<u8>> {
        self.controller.as_ref().map(|c| c.to_sbit_bytes())
    }

    /// Delete a fact by `fact_id` from L1/L2 pools, BM25 lexical index, MicroGraph, and tag table.
    /// Returns `true` if the fact existed and was removed.
    pub fn delete(&mut self, fact_id: &str) -> bool {
        let Some(&sr) = self.index.get(fact_id) else {
            return false;
        };
        self.delete_slot(sr);
        true
    }

    /// Associate tags with an existing resident fact and index them into BM25 + MicroGraph.
    pub fn set_fact_tags(&mut self, fact_id: &str, tags: Vec<String>, base_text: &str) {
        if !self.index.contains_key(fact_id) {
            return;
        }
        let clean: Vec<String> = tags
            .into_iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .take(16)
            .collect();
        if clean.is_empty() {
            self.tags_map.remove(fact_id);
            return;
        }
        let mut combined = String::with_capacity(base_text.len() + clean.len() * 16 + 8);
        combined.push_str(base_text);
        for t in &clean {
            combined.push(' ');
            combined.push_str(t);
        }
        self.lexical_upsert(fact_id, &combined);
        self.tags_map.insert(fact_id.to_string(), clean);
    }

    pub fn fact_tags(&self, fact_id: &str) -> Vec<String> {
        self.tags_map.get(fact_id).cloned().unwrap_or_default()
    }

    pub fn stats(&self) -> EngineStats {
        EngineStats {
            used_bytes: self.used_bytes,
            budget_bytes: self.config.budget_bytes,
            peak_bytes: self.peak_bytes,
            lock_count: self.locks.len(),
            ptr_count: self.ptrs.len(),
            total_writes: self.total_writes,
            total_evicts: self.total_evicts,
            total_queries: self.total_queries,
            current_pressure: self.cur_pressure,
            simd_backend: simd::active_simd_backend(),
        }
    }

    /// Compute live 4D memory context `[max_cos, mean_cos, fill_ratio, irrev_lock_share]`
    /// directly from stored INT8/bit keys (zero FP32 state!).
    pub fn compute_mem_context(&self, key_vec: &[f32]) -> [f32; 4] {
        let budget_f = (self.config.budget_bytes.max(1)) as f32;
        let fill = (self.used_bytes as f32) / budget_f;
        let n_irrev = self.locks.srcs.iter().filter(|&&s| s == SourceType::Irreversible).count();
        let irrev_share = ((n_irrev * self.lock_bytes) as f32) / budget_f;
        let total_n = self.locks.len() + self.ptrs.len();
        if total_n == 0 {
            return [0.0, 0.0, fill, irrev_share];
        }

        let qr = QueryRepr::prepare(key_vec, self.config.codec);
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;
        let mut max_s = f32::NEG_INFINITY;
        let mut sum_s = 0.0f64;

        for i in 0..self.locks.len() {
            let s = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            if s > max_s {
                max_s = s;
            }
            sum_s += s as f64;
        }
        for i in 0..self.ptrs.len() {
            let s = qr.score_ptr_key(&self.ptrs.keys_u8[i * kb..(i + 1) * kb]);
            if s > max_s {
                max_s = s;
            }
            sum_s += s as f64;
        }
        [max_s, (sum_s / (total_n as f64)) as f32, fill, irrev_share]
    }

    #[inline]
    fn recoverability_tier(src: SourceType, lam: f32) -> u8 {
        if src == SourceType::Irreversible || !lam.is_finite() || lam >= 1.0 {
            2
        } else if src == SourceType::Cheap || (lam.is_finite() && lam <= 0.15) {
            0
        } else {
            1
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn density_formula(
        &self,
        mode: SlotMode,
        src: SourceType,
        lam: f32,
        p_reuse: f32,
        freq: u32,
        last_used: u64,
        l_base: f64,
    ) -> f64 {
        let tier = Self::recoverability_tier(src, lam);
        let is_irrev = tier == 2;
        let is_cheap = tier == 0;
        let mut p_eff = (p_reuse as f64) * (1.0 + 0.5 * ((freq.saturating_sub(1)) as f64));
        let g = &self.config.gate;
        if g.age_decay_strength > 0.0 {
            let age = self.cur_step.saturating_sub(last_used) as f64;
            let win = ((g.age_window_mult * self.cap_lock) as f64).max(20.0);
            let decay = (-age / win).exp();
            // Soft decay floor (>= 0.45) for Irreversible invariants so age never burns them below Cheap noise.
            let s = if is_irrev {
                (g.age_decay_strength as f64).min(0.55)
            } else {
                g.age_decay_strength as f64
            };
            p_eff *= (1.0 - s) + s * decay;
        }
        match mode {
            SlotMode::Ptr => {
                let gain = (1.0 - (lam as f64)).max(0.0);
                l_base + (p_eff * gain) / (self.ptr_bytes as f64)
            }
            SlotMode::Lock => {
                if is_irrev {
                    let iw_eff = (self.config.irrev_weight as f64).max(3.0);
                    l_base + (p_eff * iw_eff) / (self.lock_bytes as f64)
                } else if is_cheap {
                    // Always scale Cheap LOCK density by lambda so cheap logs never outrank Irreversible slots.
                    let lam_scale = if lam.is_finite() { (lam as f64).max(0.01) } else { 0.08 };
                    l_base + (p_eff * lam_scale) / (self.lock_bytes as f64)
                } else if self.cur_pressure < g.ptr_pressure_thresh {
                    let lam_scale = if lam.is_finite() { (lam as f64).clamp(0.15, 0.99) } else { 0.45 };
                    l_base + (p_eff * lam_scale) / (self.lock_bytes as f64)
                } else {
                    let diff = self.lock_bytes.saturating_sub(self.ptr_bytes).max(1) as f64;
                    l_base + (p_eff * (lam as f64)) / diff
                }
            }
        }
    }

    /// Elastic PTR Overflow cap: smoothly expands PTR budget share above `ptr_budget_cap_low_p`
    /// when `fill_ratio >= elastic_fill_start` and a high-value recoverable fact (`p_reuse >= elastic_min_p`)
    /// would otherwise be evicted under useful-fact overload (e.g. overload-85: 85 facts in 8 KB).
    #[inline]
    fn ptr_cap_bytes_for(&self, p_reuse: f32) -> usize {
        let g = &self.config.gate;
        if self.cur_pressure >= g.ptr_pressure_thresh {
            return self.config.budget_bytes;
        }
        let base_share = g.ptr_budget_cap_low_p;
        let fill_ratio = (self.used_bytes as f32) / (self.config.budget_bytes.max(1) as f32);
        let share = if fill_ratio >= g.elastic_fill_start
            && p_reuse >= g.elastic_min_p
            && g.elastic_ptr_max_share > base_share
        {
            let fill_ramp = ((fill_ratio - g.elastic_fill_start)
                / (1.0 - g.elastic_fill_start).max(1e-6))
            .clamp(0.0, 1.0);
            let excess = ((self.total_writes as f32) / self.cap_lock.max(1.0) - 1.0).clamp(0.0, 1.0);
            base_share + (g.elastic_ptr_max_share - base_share) * fill_ramp * excess
        } else {
            base_share
        };
        ((self.config.budget_bytes as f32) * share) as usize
    }

    #[inline]
    fn choose_initial_mode(&self, src: SourceType, lam: f32) -> SlotMode {
        if src == SourceType::Irreversible || !lam.is_finite() || lam >= 1.0 {
            return SlotMode::Lock;
        }
        if (src == SourceType::Cheap || lam <= 0.15)
            && self.used_bytes.saturating_add(self.lock_bytes) > self.config.budget_bytes
            && self.ptr_used_bytes.saturating_add(self.ptr_bytes) <= self.ptr_cap_bytes_for(0.75)
        {
            return SlotMode::Ptr;
        }
        if self.cur_pressure < self.config.gate.ptr_pressure_thresh {
            return SlotMode::Lock;
        }
        let d_ptr = (1.0 - lam) / (self.ptr_bytes as f32);
        let d_upg = lam / (self.lock_bytes.saturating_sub(self.ptr_bytes).max(1) as f32);
        if d_ptr > self.config.gate.ptr_aggressiveness * d_upg {
            SlotMode::Ptr
        } else {
            SlotMode::Lock
        }
    }

    fn lexical_upsert(&mut self, fact_id: &str, text: &str) {
        if text.is_empty() {
            return;
        }
        let doc_id = if let Some(&existing) = self.fid_to_doc.get(fact_id) {
            existing
        } else {
            let id = self.next_doc_id;
            self.next_doc_id = self.next_doc_id.wrapping_add(1).max(1);
            self.fid_to_doc.insert(fact_id.to_string(), id);
            self.doc_to_fid.insert(id, fact_id.to_string());
            id
        };
        self.lexical.upsert(doc_id, text);
        self.graph.upsert(doc_id, text);
    }

    fn lexical_remove(&mut self, fact_id: &str) {
        self.tags_map.remove(fact_id);
        if let Some(doc_id) = self.fid_to_doc.remove(fact_id) {
            self.doc_to_fid.remove(&doc_id);
            self.lexical.remove(doc_id);
            self.graph.remove(doc_id);
        }
    }

    fn delete_slot(&mut self, sr: SlotRef) {
        match sr.mode {
            SlotMode::Lock => {
                let fid = self.locks.fact_ids[sr.idx].clone();
                self.index.remove(&fid);
                self.lexical_remove(&fid);
                self.archived_tokens.remove(&fid);
                if let Some(moved_fid) = self.locks.swap_remove(sr.idx) {
                    self.index.insert(moved_fid, SlotRef { mode: SlotMode::Lock, idx: sr.idx });
                }
                self.used_bytes = self.used_bytes.saturating_sub(self.lock_bytes);
            }
            SlotMode::Ptr => {
                let fid = self.ptrs.fact_ids[sr.idx].clone();
                self.index.remove(&fid);
                self.lexical_remove(&fid);
                self.archived_tokens.remove(&fid);
                if let Some(moved_fid) = self.ptrs.swap_remove(sr.idx) {
                    self.index.insert(moved_fid, SlotRef { mode: SlotMode::Ptr, idx: sr.idx });
                }
                self.used_bytes = self.used_bytes.saturating_sub(self.ptr_bytes);
                self.ptr_used_bytes = self.ptr_used_bytes.saturating_sub(self.ptr_bytes);
            }
        }
    }

    fn downgrade_lock_to_ptr(&mut self, lock_idx: usize, new_l_base: f64) {
        let d_k = self.config.d_k;
        let mut k_f32 = [0.0f32; 512];
        let src_slice = &self.locks.keys_i8[lock_idx * d_k..(lock_idx + 1) * d_k];
        for i in 0..d_k {
            k_f32[i] = src_slice[i] as f32;
        }
        let mut key_u8 = [0u8; 128];
        encode_ptr_key(&k_f32[..d_k], self.config.codec, &mut key_u8[..self.ptr_key_bytes]);

        let fid = self.locks.fact_ids[lock_idx].clone();
        let step = self.locks.steps[lock_idx];
        let last_used = self.locks.last_used[lock_idx];
        let freq = self.locks.freqs[lock_idx];
        let src = self.locks.srcs[lock_idx];
        let lam = self.locks.lams[lock_idx];
        let p_reuse = self.locks.p_reuses[lock_idx];
        let source_ref = self.locks.source_refs[lock_idx].clone();
        let valid_from = self.locks.valid_from[lock_idx];
        let valid_to = self.locks.valid_to[lock_idx];
        let superseded_by = self.locks.superseded_by[lock_idx].clone();

        // Remove from LockPoolSoA
        if let Some(moved_fid) = self.locks.swap_remove(lock_idx) {
            self.index.insert(moved_fid, SlotRef { mode: SlotMode::Lock, idx: lock_idx });
        }
        self.used_bytes = self.used_bytes.saturating_sub(self.lock_bytes);

        // Insert into PtrPoolSoA preserving bi-temporal history
        let pidx = self.ptrs.push(
            fid.clone(),
            &key_u8[..self.ptr_key_bytes],
            step,
            last_used,
            freq,
            src,
            lam,
            p_reuse,
            new_l_base,
            source_ref,
        );
        self.ptrs.valid_from[pidx] = valid_from;
        self.ptrs.valid_to[pidx] = valid_to;
        self.ptrs.superseded_by[pidx] = superseded_by;
        self.index.insert(fid, SlotRef { mode: SlotMode::Ptr, idx: pidx });
        self.used_bytes += self.ptr_bytes;
        self.ptr_used_bytes += self.ptr_bytes;
    }

    /// Archive an active slot as superseded at `step` by `new_fact_id`.
    /// If resident in LOCK (192 B), downgrades it to a compact archived PTR (40 B), reclaiming 152 B!
    pub fn supersede_slot(&mut self, old_fact_id: &str, new_fact_id: &str, step: u64) -> bool {
        let Some(&sr) = self.index.get(old_fact_id) else {
            return false;
        };
        // Check active status BEFORE mutating lexical index.
        let is_active = match sr.mode {
            SlotMode::Lock => self.locks.valid_to[sr.idx] == 0,
            SlotMode::Ptr => self.ptrs.valid_to[sr.idx] == 0,
        };
        if !is_active {
            return false;
        }
        // Snapshot sorted unique tokens for point-in-time `as_of` / `include_history` lexical recall
        // before removing the slot from the active BM25 index (so `as_of=None` stays 0% stale).
        let archived_toks = self
            .fid_to_doc
            .get(old_fact_id)
            .and_then(|&did| self.lexical.get_doc_tokens(did))
            .map(|s| s.to_vec())
            .filter(|v| !v.is_empty())
            .or_else(|| {
                if sr.mode == SlotMode::Lock && !self.locks.payloads[sr.idx].is_empty() {
                    let toks = Self::extract_sorted_unique_tokens(&self.locks.payloads[sr.idx]);
                    if toks.is_empty() { None } else { Some(toks) }
                } else {
                    None
                }
            });
        if let Some(toks) = archived_toks {
            self.archived_tokens.insert(old_fact_id.to_string(), toks);
        }
        self.lexical_remove(old_fact_id);
        match sr.mode {
            SlotMode::Lock => {
                self.locks.valid_to[sr.idx] = step.max(1);
                self.locks.superseded_by[sr.idx] = new_fact_id.to_string();
                let l_new = self.aging_l;
                // Reclaim 152 B by archiving LOCK -> 40 B PTR when budget allows
                if self.used_bytes.saturating_sub(self.lock_bytes) + self.ptr_bytes <= self.config.budget_bytes {
                    self.downgrade_lock_to_ptr(sr.idx, l_new);
                }
                true
            }
            SlotMode::Ptr => {
                self.ptrs.valid_to[sr.idx] = step.max(1);
                self.ptrs.superseded_by[sr.idx] = new_fact_id.to_string();
                true
            }
        }
    }

    /// Bi-temporal write with optional zero-LLM `ChangeGuard` supersede/contradiction detection.
    /// Returns `(decision, p_reuse, superseded_fact_ids, contradiction_fact_ids)`.
    #[allow(clippy::too_many_arguments)]
    pub fn write_bitemporal(
        &mut self,
        fact_id: String,
        step: u64,
        source_type: SourceType,
        lam: f32,
        key_vec: &[f32],
        ctrl_features_base: &[f32],
        payload: String,
        source_ref: String,
        auto_supersede: bool,
        explicit_supersedes: Option<&str>,
    ) -> (WriteDecision, f32, Vec<String>, Vec<String>) {
        let mut to_sup: Vec<String> = Vec::new();
        let mut contradictions: Vec<String> = Vec::new();

        if let Some(old_fid) = explicit_supersedes
            && old_fid != fact_id
            && self.index.contains_key(old_fid)
        {
            to_sup.push(old_fid.to_string());
        }

        if auto_supersede && !payload.is_empty() && key_vec.len() == self.config.d_k {
            let qr = QueryRepr::prepare(key_vec, self.config.codec);
            let d_k = self.config.d_k;
            let mut cands: [(usize, f32); 3] = [(0, -2.0); 3];
            let mut n_cands = 0usize;
            for i in 0..self.locks.len() {
                if self.locks.valid_to[i] != 0 || self.locks.fact_ids[i] == fact_id {
                    continue;
                }
                let sc = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
                if sc >= 0.62 {
                    if n_cands < 3 {
                        cands[n_cands] = (i, sc);
                        n_cands += 1;
                    } else if sc > cands[2].1 {
                        cands[2] = (i, sc);
                    }
                    // Keep tiny 3-slot candidate list sorted desc
                    for a in 0..n_cands {
                        for b in (a + 1)..n_cands {
                            if cands[b].1 > cands[a].1 {
                                cands.swap(a, b);
                            }
                        }
                    }
                }
            }
            for &(idx, cos) in &cands[..n_cands] {
                let rel = check_zero_llm_supersede(&self.locks.payloads[idx], &payload, cos);
                match rel {
                    SupersedeRelation::Supersede => {
                        let fid = &self.locks.fact_ids[idx];
                        if !to_sup.iter().any(|x| x == fid) {
                            to_sup.push(fid.clone());
                        }
                    }
                    SupersedeRelation::Contradict => contradictions.push(self.locks.fact_ids[idx].clone()),
                    SupersedeRelation::Distinct => {}
                }
            }
        }

        // Apply pending supersedes ONLY if the new write is actually admitted (`dec != Evict`).
        let (dec, score, superseded) = self.write_inner(
            fact_id,
            step,
            source_type,
            lam,
            key_vec,
            ctrl_features_base,
            payload,
            source_ref,
            &to_sup,
        );
        (dec, score, superseded, contradictions)
    }

    fn free_space_with_reserved(
        &mut self,
        need: usize,
        reclaim_bytes: usize,
        cand_dens: f64,
        cand_src: SourceType,
        cand_lam: f32,
        protected_fids: &[&str],
    ) -> bool {
        if need > self.config.budget_bytes {
            return false;
        }
        let cand_is_irrev = Self::recoverability_tier(cand_src, cand_lam) == 2;
        // Tie-break identical densities deterministically by oldest insertion step (matching Python dict order!)
        // Enforce recoverability economy: recoverable candidates (`Cheap` / `Tool`) NEVER evict
        // `Irreversible` slots, and `Irreversible` candidates always evict/downgrade recoverable slots first.
        // Within recoverable slots, density (`value / bytes`) naturally downgrades `Cheap LOCK` and
        // `Tool LOCK` before ever touching high-density 40B Elastic PTR slots.
        while self.used_bytes.saturating_sub(reclaim_bytes) + need > self.config.budget_bytes
            && !self.index.is_empty()
        {
            let mut best_ref: Option<SlotRef> = None;
            let mut best_is_irrev = true;
            let mut min_d = f64::INFINITY;
            let mut best_step = u64::MAX;

            for i in 0..self.locks.len() {
                if protected_fids.contains(&self.locks.fact_ids[i].as_str()) {
                    continue;
                }
                let is_irrev = Self::recoverability_tier(self.locks.srcs[i], self.locks.lams[i]) == 2;
                if is_irrev && !cand_is_irrev {
                    continue;
                }
                let d = self.density_formula(
                    SlotMode::Lock,
                    self.locks.srcs[i],
                    self.locks.lams[i],
                    self.locks.p_reuses[i],
                    self.locks.freqs[i],
                    self.locks.last_used[i],
                    self.locks.l_bases[i],
                );
                let st = self.locks.steps[i];
                if (!is_irrev && best_is_irrev)
                    || (is_irrev == best_is_irrev && (d < min_d || (d == min_d && st < best_step)))
                {
                    best_is_irrev = is_irrev;
                    min_d = d;
                    best_step = st;
                    best_ref = Some(SlotRef { mode: SlotMode::Lock, idx: i });
                }
            }
            for i in 0..self.ptrs.len() {
                if protected_fids.contains(&self.ptrs.fact_ids[i].as_str()) {
                    continue;
                }
                let is_irrev = Self::recoverability_tier(self.ptrs.srcs[i], self.ptrs.lams[i]) == 2;
                if is_irrev && !cand_is_irrev {
                    continue;
                }
                let d = self.density_formula(
                    SlotMode::Ptr,
                    self.ptrs.srcs[i],
                    self.ptrs.lams[i],
                    self.ptrs.p_reuses[i],
                    self.ptrs.freqs[i],
                    self.ptrs.last_used[i],
                    self.ptrs.l_bases[i],
                );
                let st = self.ptrs.steps[i];
                if (!is_irrev && best_is_irrev)
                    || (is_irrev == best_is_irrev && (d < min_d || (d == min_d && st < best_step)))
                {
                    best_is_irrev = is_irrev;
                    min_d = d;
                    best_step = st;
                    best_ref = Some(SlotRef { mode: SlotMode::Ptr, idx: i });
                }
            }

            let Some(victim) = best_ref else { return false };
            if best_is_irrev == cand_is_irrev && min_d > cand_dens * 1.02 {
                return false;
            }
            if best_is_irrev == cand_is_irrev && min_d > self.aging_l {
                self.aging_l = min_d;
            }

            let can_downgrade = match victim.mode {
                SlotMode::Lock => {
                    let src = self.locks.srcs[victim.idx];
                    let lam = self.locks.lams[victim.idx];
                    let vp = self.locks.p_reuses[victim.idx];
                    src != SourceType::Irreversible
                        && lam.is_finite()
                        && lam < 1.0
                        && (self.ptr_used_bytes + self.ptr_bytes <= self.ptr_cap_bytes_for(vp))
                }
                SlotMode::Ptr => false,
            };

            if can_downgrade {
                let downgraded_fid = self.locks.fact_ids[victim.idx].clone();
                let l_new = self.aging_l;
                self.downgrade_lock_to_ptr(victim.idx, l_new);
                self.last_downgraded_fact_ids.push(downgraded_fid);
            } else {
                let evicted_fid = match victim.mode {
                    SlotMode::Lock => self.locks.fact_ids[victim.idx].clone(),
                    SlotMode::Ptr => self.ptrs.fact_ids[victim.idx].clone(),
                };
                self.record_eviction_for_online(victim);
                self.delete_slot(victim);
                self.total_evicts += 1;
                self.last_evicted_fact_ids.push(evicted_fid);
            }
        }
        self.used_bytes.saturating_sub(reclaim_bytes) + need <= self.config.budget_bytes
    }

    /// Write a fact using precomputed causal `ctrl_features` (without live ctx4, appended internally).
    /// Returns `(WriteDecision, p_reuse_score)`.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &mut self,
        fact_id: String,
        step: u64,
        source_type: SourceType,
        lam: f32,
        key_vec: &[f32],
        ctrl_features_base: &[f32],
        payload: String,
        source_ref: String,
    ) -> (WriteDecision, f32) {
        let (dec, p_reuse, _) = self.write_inner(
            fact_id,
            step,
            source_type,
            lam,
            key_vec,
            ctrl_features_base,
            payload,
            source_ref,
            &[],
        );
        (dec, p_reuse)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_inner(
        &mut self,
        fact_id: String,
        step: u64,
        source_type: SourceType,
        lam: f32,
        key_vec: &[f32],
        ctrl_features_base: &[f32],
        payload: String,
        source_ref: String,
        pending_supersedes: &[String],
    ) -> (WriteDecision, f32, Vec<String>) {
        self.total_writes += 1;
        self.cur_step = step;
        self.last_evicted_fact_ids.clear();
        self.last_downgraded_fact_ids.clear();

        let lam = if lam.is_nan() {
            f32::INFINITY
        } else if lam < 0.0 {
            0.0
        } else {
            lam
        };
        let ctx4 = self.compute_mem_context(key_vec);
        let mut feat = [0.0f32; 256];
        let feat_dim = self.controller.as_ref().map_or(80, |c| c.in_dim).min(256);
        let max_base = feat_dim.saturating_sub(4).min(252);
        let n_copy = ctrl_features_base.len().min(max_base);
        feat[..n_copy].copy_from_slice(&ctrl_features_base[..n_copy]);
        if feat_dim >= 4 {
            feat[feat_dim - 4..feat_dim].copy_from_slice(&ctx4);
        }

        let fid_hash = fnv1a_64(fact_id.as_bytes());
        let mut ghost_boosted = false;
        if let (Some(online), Some(ctrl)) = (self.online.as_mut(), self.controller.as_mut()) {
            ghost_boosted = online.on_write_check_ghost(
                ctrl,
                fid_hash,
                key_vec,
                self.config.codec,
                self.ptr_key_bytes,
                &feat[..feat_dim],
                lam,
                step,
            );
        }

        let mut p_reuse = if let Some(ref ctrl) = self.controller {
            ctrl.predict(&feat[..ctrl.in_dim])
        } else {
            0.75
        };
        if ghost_boosted {
            p_reuse = p_reuse.max(0.85);
        }

        // Preserve any existing slot for `fact_id` (and pending supersedes) until admission succeeds!
        let existing_ref = self.index.get(&fact_id).copied();
        let old_slot_bytes = match existing_ref {
            Some(sr) => match sr.mode {
                SlotMode::Lock => self.lock_bytes,
                SlotMode::Ptr => self.ptr_bytes,
            },
            None => 0,
        };
        let old_ptr_bytes = match existing_ref {
            Some(sr) if sr.mode == SlotMode::Ptr => self.ptr_bytes,
            _ => 0,
        };
        let mut supersede_reclaim = 0usize;
        for old_fid in pending_supersedes {
            if old_fid != &fact_id
                && let Some(&sr) = self.index.get(old_fid)
                && sr.mode == SlotMode::Lock
                && self.locks.valid_to[sr.idx] == 0
                && self.used_bytes.saturating_sub(self.lock_bytes) + self.ptr_bytes
                    <= self.config.budget_bytes
            {
                supersede_reclaim =
                    supersede_reclaim.saturating_add(self.lock_bytes.saturating_sub(self.ptr_bytes));
            }
        }
        let total_reclaim = old_slot_bytes.saturating_add(supersede_reclaim);

        let effective_used = self.used_bytes.saturating_sub(old_slot_bytes);
        let fill_ratio = (effective_used as f32) / (self.config.budget_bytes.max(1) as f32);
        self.cur_pressure = self.config.gate.pressure(fill_ratio, self.total_writes, self.cap_lock);
        let (t_irrev, t_rec) = self.config.gate.effective_thresholds(self.cur_pressure);
        let is_irrev = source_type == SourceType::Irreversible || !lam.is_finite() || lam >= 1.0;
        let explicit_irrev_free_budget = source_type == SourceType::Irreversible
            && self.cur_pressure == 0.0
            && effective_used.saturating_add(self.lock_bytes) <= self.config.budget_bytes;
        let thresh = if explicit_irrev_free_budget {
            0.0
        } else if is_irrev {
            t_irrev
        } else {
            t_rec
        };

        if p_reuse < thresh {
            if let Some(online) = self.online.as_mut() {
                let mut k_u8 = [0u8; 128];
                encode_ptr_key(key_vec, self.config.codec, &mut k_u8[..self.ptr_key_bytes]);
                let (fq, fs) = quantize_feat80(&feat[..feat_dim]);
                online.push_ghost(
                    self.controller.as_mut(),
                    fid_hash,
                    &k_u8[..self.ptr_key_bytes],
                    fq,
                    fs,
                    lam,
                    source_type,
                    false,
                    step,
                );
            }
            self.total_evicts += 1;
            return (WriteDecision::Evict, p_reuse, Vec::new());
        }

        let mut protected_fids: Vec<&str> = Vec::with_capacity(1 + pending_supersedes.len());
        if existing_ref.is_some() {
            protected_fids.push(fact_id.as_str());
        }
        for s in pending_supersedes {
            protected_fids.push(s.as_str());
        }

        let init_mode = self.choose_initial_mode(source_type, lam);
        let need = match init_mode {
            SlotMode::Lock => self.lock_bytes,
            SlotMode::Ptr => self.ptr_bytes,
        };
        let init_l_base = self.aging_l;
        // Floor stored `p_reuse` for explicit Irreversible rules so OOD text is not evicted first.
        let stored_p = if source_type == SourceType::Irreversible {
            p_reuse.max(0.50)
        } else {
            p_reuse
        };
        let cand_dens = self.density_formula(init_mode, source_type, lam, stored_p, 1, step, init_l_base);

        let admitted_mode = if self.free_space_with_reserved(
            need,
            total_reclaim,
            cand_dens,
            source_type,
            lam,
            &protected_fids,
        ) {
            Some(init_mode)
        } else if init_mode == SlotMode::Lock
            && !is_irrev
            && (self.ptr_used_bytes.saturating_sub(old_ptr_bytes) + self.ptr_bytes
                <= self.ptr_cap_bytes_for(p_reuse))
        {
            // Graceful fallback to PTR if LOCK couldn't fit a recoverable item
            let ptr_dens =
                self.density_formula(SlotMode::Ptr, source_type, lam, stored_p, 1, step, init_l_base);
            if self.free_space_with_reserved(
                self.ptr_bytes,
                total_reclaim,
                ptr_dens,
                source_type,
                lam,
                &protected_fids,
            ) {
                Some(SlotMode::Ptr)
            } else {
                None
            }
        } else {
            None
        };

        let Some(final_mode) = admitted_mode else {
            if let Some(online) = self.online.as_mut() {
                let mut k_u8 = [0u8; 128];
                encode_ptr_key(key_vec, self.config.codec, &mut k_u8[..self.ptr_key_bytes]);
                let (fq, fs) = quantize_feat80(&feat[..feat_dim]);
                online.push_ghost(
                    self.controller.as_mut(),
                    fid_hash,
                    &k_u8[..self.ptr_key_bytes],
                    fq,
                    fs,
                    lam,
                    source_type,
                    false,
                    step,
                );
            }
            self.total_evicts += 1;
            return (WriteDecision::Evict, p_reuse, Vec::new());
        };

        // Admission guaranteed: commit pending supersedes and remove previous version of `fact_id`.
        let mut superseded = Vec::with_capacity(pending_supersedes.len());
        for old_fid in pending_supersedes {
            if old_fid != &fact_id && self.supersede_slot(old_fid, &fact_id, step) {
                superseded.push(old_fid.clone());
            }
        }
        if let Some(&cur_existing) = self.index.get(&fact_id) {
            if let Some(online) = self.online.as_mut() {
                online.remove_resident_feat(fid_hash);
            }
            self.delete_slot(cur_existing);
        }

        match final_mode {
            SlotMode::Lock => {
                let mut k_i8 = [0i8; 512];
                encode_lock_key_int8(key_vec, &mut k_i8[..self.config.d_k]);
                let idx = self.locks.push(
                    fact_id.clone(),
                    &k_i8[..self.config.d_k],
                    step,
                    step,
                    1,
                    source_type,
                    lam,
                    stored_p,
                    init_l_base,
                    payload.clone(),
                    source_ref,
                );
                self.lexical_upsert(&fact_id, &payload);
                self.index.insert(fact_id, SlotRef { mode: SlotMode::Lock, idx });
                if let Some(online) = self.online.as_mut() {
                    online.record_resident_feat(fid_hash, &feat[..feat_dim]);
                }
                self.used_bytes += self.lock_bytes;
                self.peak_bytes = self.peak_bytes.max(self.used_bytes);
                debug_assert!(self.used_bytes <= self.config.budget_bytes);
                (WriteDecision::Lock, p_reuse, superseded)
            }
            SlotMode::Ptr => {
                let mut k_u8 = [0u8; 128];
                encode_ptr_key(key_vec, self.config.codec, &mut k_u8[..self.ptr_key_bytes]);
                let idx = self.ptrs.push(
                    fact_id.clone(),
                    &k_u8[..self.ptr_key_bytes],
                    step,
                    step,
                    1,
                    source_type,
                    lam,
                    stored_p,
                    init_l_base,
                    source_ref,
                );
                self.lexical_upsert(&fact_id, &payload);
                self.index.insert(fact_id, SlotRef { mode: SlotMode::Ptr, idx });
                if let Some(online) = self.online.as_mut() {
                    online.record_resident_feat(fid_hash, &feat[..feat_dim]);
                }
                self.used_bytes += self.ptr_bytes;
                self.ptr_used_bytes += self.ptr_bytes;
                self.peak_bytes = self.peak_bytes.max(self.used_bytes);
                debug_assert!(self.used_bytes <= self.config.budget_bytes);
                (WriteDecision::Pointerize, p_reuse, superseded)
            }
        }
    }

    /// Hot-path Two-Tier L1 (INT8 LOCK) -> L2 (SIMD BitPointer) ranking.
    /// Zero allocations for key buffers; populates `self.scratch_l1` and `self.scratch_l2`.
    pub fn rank_l1_l2_indices(&mut self, query_vec: &[f32], top_k: usize) {
        self.scratch_l1.clear();
        self.scratch_l2.clear();
        let qr = QueryRepr::prepare(query_vec, self.config.codec);
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        // Tier L1: active LOCK slots only (valid_to == 0)
        for i in 0..self.locks.len() {
            if self.locks.valid_to[i] != 0 {
                continue;
            }
            let sc = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            if sc >= self.config.lock_thresh {
                insert_topk_step(&mut self.scratch_l1, (i, sc), self.locks.steps[i], &self.locks.steps, top_k);
            }
        }
        // Tier L2: active BitPointer slots only (valid_to == 0)
        for i in 0..self.ptrs.len() {
            if self.ptrs.valid_to[i] != 0 {
                continue;
            }
            let sc = qr.score_ptr_key(&self.ptrs.keys_u8[i * kb..(i + 1) * kb]);
            if sc >= self.config.sim_thresh {
                insert_topk_step(&mut self.scratch_l2, (i, sc), self.ptrs.steps[i], &self.ptrs.steps, top_k);
            }
        }
    }

    /// Touch a resident slot on access (updates freq, last_used, p_reuse belief, and L_base).
    pub fn touch_hit(&mut self, mode: SlotMode, idx: usize, step: u64) {
        match mode {
            SlotMode::Lock => {
                self.locks.last_used[idx] = step;
                self.locks.freqs[idx] = self.locks.freqs[idx].saturating_add(1);
                self.locks.p_reuses[idx] = self.locks.p_reuses[idx].max(0.85);
                self.locks.l_bases[idx] = self.aging_l;
            }
            SlotMode::Ptr => {
                self.ptrs.last_used[idx] = step;
                self.ptrs.freqs[idx] = self.ptrs.freqs[idx].saturating_add(1);
                self.ptrs.p_reuses[idx] = self.ptrs.p_reuses[idx].max(0.85);
                self.ptrs.l_bases[idx] = self.aging_l;
            }
        }
    }

    /// Hybrid BM25 + L1 INT8 / L2 1.58-bit SIMD query using Reciprocal Rank Fusion (RRF).
    /// When `query_text` is empty or yields zero lexical matches (e.g. pure cross-lingual RU<->EN),
    /// ordering reduces identically to dense SIMD retrieval with zero degradation!
    pub fn query_hybrid(
        &mut self,
        query_vec: &[f32],
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
    ) -> Vec<QueryHit> {
        if query_text.is_empty() || lex_weight <= 0.0 || self.lexical.doc_count() == 0 {
            return self.query(query_vec, step, top_k);
        }
        self.total_queries += 1;
        let k = top_k.unwrap_or(self.config.top_k);
        if k == 0 {
            return Vec::new();
        }
        let cand_k = (k * 4).clamp(12, 32);
        self.rank_l1_l2_indices(query_vec, cand_k);
        self.on_query_online_hook(query_vec, step);
        self.lexical.search_bm25(query_text, cand_k, &mut self.scratch_lex);

        let rrf_k = rrf_k.max(1.0);
        // Merge dense (L1 + L2) and lexical BM25 ranks via RRF into a tiny stack-bounded Vec
        // Keyed by SlotRef (mode, idx): `(SlotRef, fused_rrf, dense_score, lex_score)`
        let mut fused: Vec<(SlotRef, f32, f32, f32)> = Vec::with_capacity(cand_k * 2);
        let mut upsert_cand = |sr: SlotRef, rrf_add: f32, d_sc: f32, l_sc: f32| {
            if let Some(entry) = fused.iter_mut().find(|e| e.0.mode == sr.mode && e.0.idx == sr.idx) {
                entry.1 += rrf_add;
                if d_sc > entry.2 {
                    entry.2 = d_sc;
                }
                if l_sc > entry.3 {
                    entry.3 = l_sc;
                }
            } else {
                fused.push((sr, rrf_add, d_sc, l_sc));
            }
        };

        let max_dense = self
            .scratch_l1
            .first()
            .map(|x| x.1)
            .unwrap_or(0.0)
            .max(self.scratch_l2.first().map(|x| x.1).unwrap_or(0.0))
            .max(1e-6);

        for (rank, &(idx, sc)) in self.scratch_l1.iter().enumerate() {
            let conf = 0.5 + 0.5 * (sc / max_dense).clamp(0.0, 1.0);
            upsert_cand(
                SlotRef { mode: SlotMode::Lock, idx },
                conf / (rrf_k + (rank as f32) + 1.0),
                sc,
                0.0,
            );
        }
        for (rank, &(idx, sc)) in self.scratch_l2.iter().enumerate() {
            let conf = 0.5 + 0.5 * (sc / max_dense).clamp(0.0, 1.0);
            upsert_cand(
                SlotRef { mode: SlotMode::Ptr, idx },
                conf / (rrf_k + (rank as f32) + 1.0),
                sc,
                0.0,
            );
        }

        // Score-ratio-weighted BM25 + Exact-ID RRF:
        // Preserves BM25 score dominance (exact unique ID vs family boilerplate) and protects
        // cross-lingual semantic queries from single-word accidental overlaps.
        let max_bm25 = self.scratch_lex.first().map(|x| x.1).unwrap_or(0.0).max(1e-6);
        let max_exact = self.scratch_lex.iter().map(|x| x.2).fold(0.0f32, f32::max);
        let n_docs = self.lexical.doc_count().max(2) as f32;
        let max_single_idf = ((n_docs - 0.5) / 1.5 + 1.0).ln().max(1.0);
        let prose_thresh = (2.2 * max_single_idf).clamp(4.5, 10.0);
        let mut exact_rank = 0usize;

        for (rank, &(doc_id, bm25, exact_bm25)) in self.scratch_lex.iter().enumerate() {
            let Some(fid) = self.doc_to_fid.get(&doc_id) else {
                continue;
            };
            let Some(&sr) = self.index.get(fid) else {
                continue;
            };
            let mut lex_rrf = 0.0f32;
            if max_exact > 0.0 {
                if exact_bm25 > 0.0 {
                    let er = (exact_bm25 / max_exact).clamp(0.0, 1.0);
                    lex_rrf += (lex_weight * 2.0 * er * er) / (rrf_k + (exact_rank as f32) + 1.0);
                    exact_rank += 1;
                }
                if bm25 >= 5.0 {
                    let br = (bm25 / max_bm25).clamp(0.0, 1.0);
                    lex_rrf += (lex_weight * 0.2 * br * br) / (rrf_k + (rank as f32) + 1.0);
                }
            } else if bm25 >= prose_thresh {
                // Pure prose query (no rare exact identifiers): doc-count-adaptive multi-term IDF boost
                let br = (bm25 / max_bm25).clamp(0.0, 1.0);
                lex_rrf += (lex_weight * 0.25 * br * br) / (rrf_k + (rank as f32) + 1.0);
            }
            if lex_rrf > 0.0 {
                upsert_cand(sr, lex_rrf, 0.0, bm25);
            }
        }

        fused.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| b.3.total_cmp(&a.3))
        });

        let mut out = Vec::with_capacity(k);
        let mut planned_ref = 0.0f32;
        let mut touch_locks: [usize; 32] = [0; 32];
        let mut n_touch_locks = 0usize;
        let mut lazy_qr: Option<QueryRepr> = None;
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        for &(sr, rrf_sc, d_sc, l_sc) in &fused {
            if out.len() >= k {
                break;
            }
            let unified_sc = rrf_sc * (rrf_k + 1.0);
            match sr.mode {
                SlotMode::Lock => {
                    if let Some(fid) = self.locks.fact_ids.get(sr.idx) {
                        let actual_dense = if d_sc != 0.0 {
                            d_sc
                        } else if query_vec.len() == d_k {
                            let qr = lazy_qr.get_or_insert_with(|| QueryRepr::prepare(query_vec, self.config.codec));
                            qr.score_lock_key(
                                &self.locks.keys_i8[sr.idx * d_k..(sr.idx + 1) * d_k],
                                self.locks.norms_i8[sr.idx],
                            )
                        } else {
                            0.0
                        };
                        out.push(QueryHit {
                            fact_id: fid.clone(),
                            mode: SlotMode::Lock,
                            score: unified_sc,
                            dense_score: actual_dense,
                            lexical_score: l_sc,
                            via_2hop: false,
                            lam: 0.0,
                            source_type: self.locks.srcs[sr.idx],
                            payload: Some(self.locks.payloads[sr.idx].clone()),
                            source_ref: self.locks.source_refs[sr.idx].clone(),
                            valid_from: self.locks.valid_from[sr.idx],
                            valid_to: self.locks.valid_to[sr.idx],
                            superseded_by: if self.locks.superseded_by[sr.idx].is_empty() {
                                None
                            } else {
                                Some(self.locks.superseded_by[sr.idx].clone())
                            },
                        });
                        if n_touch_locks < touch_locks.len() {
                            touch_locks[n_touch_locks] = sr.idx;
                            n_touch_locks += 1;
                        }
                    }
                }
                SlotMode::Ptr => {
                    if let Some(fid) = self.ptrs.fact_ids.get(sr.idx) {
                        let lam = self.ptrs.lams[sr.idx];
                        let slot_lam = if lam.is_finite() { lam } else { 1e9 };
                        let pass_gate = (planned_ref + slot_lam <= self.config.max_refetch_budget)
                            && (d_sc >= self.config.sim_thresh + 0.12 * slot_lam || l_sc >= 4.0);
                        if pass_gate {
                            let actual_dense = if d_sc != 0.0 {
                                d_sc
                            } else if query_vec.len() == d_k {
                                let qr = lazy_qr.get_or_insert_with(|| QueryRepr::prepare(query_vec, self.config.codec));
                                qr.score_ptr_key(&self.ptrs.keys_u8[sr.idx * kb..(sr.idx + 1) * kb])
                            } else {
                                0.0
                            };
                            planned_ref += slot_lam;
                            out.push(QueryHit {
                                fact_id: fid.clone(),
                                mode: SlotMode::Ptr,
                                score: unified_sc,
                                dense_score: actual_dense,
                                lexical_score: l_sc,
                                via_2hop: false,
                                lam: slot_lam,
                                source_type: self.ptrs.srcs[sr.idx],
                                payload: None,
                                source_ref: self.ptrs.source_refs[sr.idx].clone(),
                                valid_from: self.ptrs.valid_from[sr.idx],
                                valid_to: self.ptrs.valid_to[sr.idx],
                                superseded_by: if self.ptrs.superseded_by[sr.idx].is_empty() {
                                    None
                                } else {
                                    Some(self.ptrs.superseded_by[sr.idx].clone())
                                },
                            });
                        }
                    }
                }
            }
        }
        for &idx in &touch_locks[..n_touch_locks] {
            self.touch_hit(SlotMode::Lock, idx, step);
        }
        out
    }

    /// Bi-temporal hybrid query supporting point-in-time `as_of` and `include_history`.
    #[allow(clippy::too_many_arguments)]
    pub fn query_bitemporal(
        &mut self,
        query_vec: &[f32],
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
        as_of: Option<u64>,
        include_history: bool,
    ) -> Vec<QueryHit> {
        if as_of.is_none() && !include_history {
            return self.query_hybrid(query_vec, query_text, step, top_k, rrf_k, lex_weight);
        }
        self.total_queries += 1;
        let k = top_k.unwrap_or(self.config.top_k);
        if k == 0 || query_vec.len() != self.config.d_k {
            return Vec::new();
        }
        let qr = QueryRepr::prepare(query_vec, self.config.codec);
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        let matches_time = |vf: u64, vt: u64| -> bool {
            if let Some(t) = as_of {
                vf <= t && (vt == 0 || vt > t)
            } else {
                include_history || vt == 0
            }
        };

        let mut q_toks: Vec<(u32, u16)> = Vec::new();
        if !query_text.is_empty() && lex_weight > 0.0 {
            let mut raw_q = Vec::with_capacity(32);
            crate::lexical::tokenize_to_hashes(query_text, &mut raw_q, 128);
            raw_q.sort_unstable_by_key(|&(h, _)| h);
            for (h, w) in raw_q {
                if let Some(last) = q_toks.last_mut()
                    && last.0 == h
                {
                    if w > last.1 {
                        last.1 = w;
                    }
                } else {
                    q_toks.push((h, w));
                }
            }
        }
        let score_slot_tokens = |toks: &[u32], q_toks: &[(u32, u16)]| -> f32 {
            if toks.is_empty() || q_toks.is_empty() {
                return 0.0;
            }
            let mut matched_w = 0.0f32;
            let mut matched_cnt = 0usize;
            for &(qh, qw) in q_toks {
                if toks.binary_search(&qh).is_ok() {
                    matched_w += f32::from(qw);
                    matched_cnt += 1;
                }
            }
            if matched_cnt == 0 {
                return 0.0;
            }
            let frac = (matched_cnt as f32) / (q_toks.len() as f32);
            matched_w * (1.0 + 0.5 * frac)
        };

        let mut cands: Vec<(SlotRef, f32, f32, f32)> = Vec::with_capacity(k * 4);
        for i in 0..self.locks.len() {
            if !matches_time(self.locks.valid_from[i], self.locks.valid_to[i]) {
                continue;
            }
            let dense_sc =
                qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            let lex_sc = if q_toks.is_empty() {
                0.0
            } else {
                let fid = &self.locks.fact_ids[i];
                if let Some(&did) = self.fid_to_doc.get(fid)
                    && let Some(toks) = self.lexical.get_doc_tokens(did)
                {
                    score_slot_tokens(toks, &q_toks)
                } else if let Some(toks) = self.archived_tokens.get(fid) {
                    score_slot_tokens(toks, &q_toks)
                } else if !self.locks.payloads[i].is_empty() {
                    let toks = Self::extract_sorted_unique_tokens(&self.locks.payloads[i]);
                    score_slot_tokens(&toks, &q_toks)
                } else {
                    0.0
                }
            };
            if dense_sc >= self.config.lock_thresh || lex_sc > 0.0 {
                let combined = if dense_sc >= self.config.lock_thresh {
                    dense_sc + 0.25 * lex_sc
                } else {
                    0.25 * lex_sc
                };
                cands.push((SlotRef { mode: SlotMode::Lock, idx: i }, combined, dense_sc, lex_sc));
            }
        }
        for i in 0..self.ptrs.len() {
            if !matches_time(self.ptrs.valid_from[i], self.ptrs.valid_to[i]) {
                continue;
            }
            let dense_sc = qr.score_ptr_key(&self.ptrs.keys_u8[i * kb..(i + 1) * kb]);
            let lex_sc = if q_toks.is_empty() {
                0.0
            } else {
                let fid = &self.ptrs.fact_ids[i];
                if let Some(&did) = self.fid_to_doc.get(fid)
                    && let Some(toks) = self.lexical.get_doc_tokens(did)
                {
                    score_slot_tokens(toks, &q_toks)
                } else if let Some(toks) = self.archived_tokens.get(fid) {
                    score_slot_tokens(toks, &q_toks)
                } else {
                    0.0
                }
            };
            if dense_sc >= self.config.sim_thresh || lex_sc > 0.0 {
                let combined = if dense_sc >= self.config.sim_thresh {
                    dense_sc + 0.25 * lex_sc
                } else {
                    0.25 * lex_sc
                };
                cands.push((SlotRef { mode: SlotMode::Ptr, idx: i }, combined, dense_sc, lex_sc));
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(k);

        let mut out = Vec::with_capacity(cands.len());
        for (sr, sc, dense_sc, lex_sc) in cands {
            match sr.mode {
                SlotMode::Lock => {
                    out.push(QueryHit {
                        fact_id: self.locks.fact_ids[sr.idx].clone(),
                        mode: SlotMode::Lock,
                        score: sc,
                        dense_score: dense_sc,
                        lexical_score: lex_sc,
                        via_2hop: false,
                        lam: 0.0,
                        source_type: self.locks.srcs[sr.idx],
                        payload: Some(self.locks.payloads[sr.idx].clone()),
                        source_ref: self.locks.source_refs[sr.idx].clone(),
                        valid_from: self.locks.valid_from[sr.idx],
                        valid_to: self.locks.valid_to[sr.idx],
                        superseded_by: if self.locks.superseded_by[sr.idx].is_empty() {
                            None
                        } else {
                            Some(self.locks.superseded_by[sr.idx].clone())
                        },
                    });
                }
                SlotMode::Ptr => {
                    let lam = self.ptrs.lams[sr.idx];
                    out.push(QueryHit {
                        fact_id: self.ptrs.fact_ids[sr.idx].clone(),
                        mode: SlotMode::Ptr,
                        score: sc,
                        dense_score: dense_sc,
                        lexical_score: lex_sc,
                        via_2hop: false,
                        lam: if lam.is_finite() { lam } else { 0.0 },
                        source_type: self.ptrs.srcs[sr.idx],
                        payload: None,
                        source_ref: self.ptrs.source_refs[sr.idx].clone(),
                        valid_from: self.ptrs.valid_from[sr.idx],
                        valid_to: self.ptrs.valid_to[sr.idx],
                        superseded_by: if self.ptrs.superseded_by[sr.idx].is_empty() {
                            None
                        } else {
                            Some(self.ptrs.superseded_by[sr.idx].clone())
                        },
                    });
                }
            }
        }
        out
    }

    /// Hybrid BM25+RRF + optional 2-Hop CSR Micro-Graph Spreading Activation.
    /// Protects Rank #1 1-hop exact-ID/semantic precision by capping pure 2-hop bridge scores
    /// strictly below `0.85 * top1_1hop_score`, while promoting multi-hop bridge evidence into top-k!
    #[allow(clippy::too_many_arguments)]
    pub fn query_hybrid_graph(
        &mut self,
        query_vec: &[f32],
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
        enable_graph_hop: bool,
        graph_boost: f32,
        max_df_ratio: f32,
        top_anchors: usize,
    ) -> Vec<QueryHit> {
        let mut hits = self.query_hybrid(query_vec, query_text, step, top_k, rrf_k, lex_weight);
        if !enable_graph_hop || graph_boost <= 0.0 || hits.is_empty() || self.graph.doc_count() < 2 {
            return hits;
        }
        let k = top_k.unwrap_or(self.config.top_k);
        if k <= 1 {
            return hits;
        }
        let n_anch = top_anchors.clamp(1, 4).min(hits.len());
        let mut anchors: [(u32, f32); 4] = [(0, 0.0); 4];
        let mut a_cnt = 0usize;
        let top1_score = hits[0].score.max(1e-6);
        for h in hits.iter().take(n_anch) {
            if let Some(&doc_id) = self.fid_to_doc.get(&h.fact_id) {
                anchors[a_cnt] = (doc_id, h.score / top1_score);
                a_cnt += 1;
            }
        }
        if a_cnt == 0 {
            return hits;
        }

        self.graph
            .expand_2hop(&anchors[..a_cnt], max_df_ratio, k, &mut self.scratch_graph);
        if self.scratch_graph.is_empty() {
            return hits;
        }

        let max_hop = self.scratch_graph[0].1.max(1e-6);
        // Never allow a pure 2-hop bridge to displace the 1-hop Rank #1 winner!
        let cap_score = top1_score * 0.85;
        let mut extras: Vec<QueryHit> = Vec::with_capacity(self.scratch_graph.len());
        let mut lazy_qr: Option<QueryRepr> = None;
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        for i in 0..self.scratch_graph.len() {
            let (nb_doc, h_sc) = self.scratch_graph[i];
            let Some(fid) = self.doc_to_fid.get(&nb_doc) else {
                continue;
            };
            let Some(&sr) = self.index.get(fid) else {
                continue;
            };
            // Boost existing hit if already in `hits`, or inject bridge candidate!
            let norm_h = (h_sc / max_hop).clamp(0.0, 1.0);
            let bridge_score = (top1_score * graph_boost * norm_h).min(cap_score);

            if let Some((pos, existing)) = hits.iter_mut().enumerate().find(|(_, x)| x.fact_id == *fid) {
                existing.score = (existing.score + 0.25 * bridge_score).min(cap_score.max(existing.score));
                if pos > 0 && bridge_score > 0.0 && existing.lexical_score < 4.0 {
                    existing.via_2hop = true;
                }
                continue;
            }
            match sr.mode {
                SlotMode::Lock => {
                    if self.locks.valid_to[sr.idx] != 0 {
                        continue;
                    }
                    let d_sc = if query_vec.len() == d_k {
                        let qr = lazy_qr.get_or_insert_with(|| QueryRepr::prepare(query_vec, self.config.codec));
                        qr.score_lock_key(
                            &self.locks.keys_i8[sr.idx * d_k..(sr.idx + 1) * d_k],
                            self.locks.norms_i8[sr.idx],
                        )
                    } else {
                        0.0
                    };
                    extras.push(QueryHit {
                        fact_id: fid.clone(),
                        mode: SlotMode::Lock,
                        score: bridge_score,
                        dense_score: d_sc,
                        lexical_score: 0.0,
                        via_2hop: true,
                        lam: 0.0,
                        source_type: self.locks.srcs[sr.idx],
                        payload: Some(self.locks.payloads[sr.idx].clone()),
                        source_ref: self.locks.source_refs[sr.idx].clone(),
                        valid_from: self.locks.valid_from[sr.idx],
                        valid_to: self.locks.valid_to[sr.idx],
                        superseded_by: None,
                    });
                }
                SlotMode::Ptr => {
                    if self.ptrs.valid_to[sr.idx] != 0 {
                        continue;
                    }
                    let lam = self.ptrs.lams[sr.idx];
                    let slot_lam = if lam.is_finite() { lam } else { 1e9 };
                    if slot_lam <= self.config.max_refetch_budget {
                        let d_sc = if query_vec.len() == d_k {
                            let qr = lazy_qr.get_or_insert_with(|| QueryRepr::prepare(query_vec, self.config.codec));
                            qr.score_ptr_key(&self.ptrs.keys_u8[sr.idx * kb..(sr.idx + 1) * kb])
                        } else {
                            0.0
                        };
                        extras.push(QueryHit {
                            fact_id: fid.clone(),
                            mode: SlotMode::Ptr,
                            score: bridge_score,
                            dense_score: d_sc,
                            lexical_score: 0.0,
                            via_2hop: true,
                            lam: slot_lam,
                            source_type: self.ptrs.srcs[sr.idx],
                            payload: None,
                            source_ref: self.ptrs.source_refs[sr.idx].clone(),
                            valid_from: self.ptrs.valid_from[sr.idx],
                            valid_to: self.ptrs.valid_to[sr.idx],
                            superseded_by: None,
                        });
                    }
                }
            }
        }

        if !extras.is_empty() {
            // Keep Rank #1 fixed (1-hop protection invariant), sort remaining candidates by score!
            let first = hits.remove(0);
            hits.extend(extras);
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.insert(0, first);
            hits.truncate(k);
        }
        hits
    }

    pub fn lexical_index_bytes(&self) -> usize {
        self.lexical.approx_bytes()
    }

    pub fn graph_index_bytes(&self) -> usize {
        self.graph.approx_bytes()
    }

    pub fn graph_edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// Record an evicted resident slot into the Ghost Buffer and emit a Dead-Weight LOCK STE signal if unused.
    fn record_eviction_for_online(&mut self, victim: SlotRef) {
        if self.online.is_none() {
            return;
        }
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;
        let cur_step = self.cur_step;
        let (fid_hash, key_u8, src, lam, freq, is_lock) = match victim.mode {
            SlotMode::Lock => {
                let fid_hash = fnv1a_64(self.locks.fact_ids[victim.idx].as_bytes());
                let mut k_f32 = [0.0f32; 512];
                let sl = &self.locks.keys_i8[victim.idx * d_k..(victim.idx + 1) * d_k];
                for i in 0..d_k {
                    k_f32[i] = f32::from(sl[i]);
                }
                let mut ku = [0u8; 128];
                encode_ptr_key(&k_f32[..d_k], self.config.codec, &mut ku[..kb]);
                (
                    fid_hash,
                    ku,
                    self.locks.srcs[victim.idx],
                    self.locks.lams[victim.idx],
                    self.locks.freqs[victim.idx],
                    true,
                )
            }
            SlotMode::Ptr => {
                let fid_hash = fnv1a_64(self.ptrs.fact_ids[victim.idx].as_bytes());
                let mut ku = [0u8; 128];
                ku[..kb].copy_from_slice(&self.ptrs.keys_u8[victim.idx * kb..(victim.idx + 1) * kb]);
                (
                    fid_hash,
                    ku,
                    self.ptrs.srcs[victim.idx],
                    self.ptrs.lams[victim.idx],
                    self.ptrs.freqs[victim.idx],
                    false,
                )
            }
        };

        if let (Some(online), Some(ctrl)) = (self.online.as_mut(), self.controller.as_mut())
            && let Some((fq, fs)) = online.remove_resident_feat(fid_hash)
        {
            let was_dead_lock = is_lock && freq <= 1;
            online.push_ghost(
                Some(ctrl),
                fid_hash,
                &key_u8[..kb],
                fq,
                fs,
                lam,
                src,
                was_dead_lock,
                cur_step,
            );
        }
    }

    /// Strictly causal query-time hook for Ghost Buffer miss detection & costly PTR refetch feedback.
    /// Runs BEFORE any gold evaluation so test labels can NEVER leak into weight updates!
    fn on_query_online_hook(&mut self, query_vec: &[f32], step: u64) {
        if self.online.is_none() {
            return;
        }
        let l1_best = self.scratch_l1.first().map_or(-1.0f32, |&(_, sc)| sc);
        let l2_best = self.scratch_l2.first().map_or(-1.0f32, |&(_, sc)| sc);
        // Scale INT8 L1 cosine by 0.85 to match 1.58-bit ternary cosine scale fairly!
        let best_res_sim = l2_best.max(if l1_best > 0.0 { l1_best * 0.85 } else { -1.0 });

        let lock_conf_thresh = (self.config.lock_thresh + 0.08).min(0.65);
        let top_lock_hit = self.scratch_l1.first().and_then(|&(idx, sc)| {
            if sc >= lock_conf_thresh {
                Some(fnv1a_64(self.locks.fact_ids[idx].as_bytes()))
            } else {
                None
            }
        });

        let costly_ptr = self.scratch_l2.first().and_then(|&(idx, sc)| {
            let lam = self.ptrs.lams[idx];
            if lam.is_finite()
                && lam <= self.config.max_refetch_budget
                && sc >= self.config.sim_thresh + 0.12 * lam
            {
                let fid_hash = fnv1a_64(self.ptrs.fact_ids[idx].as_bytes());
                Some((fid_hash, lam, self.ptrs.freqs[idx].saturating_add(1)))
            } else {
                None
            }
        });

        if let (Some(online), Some(ctrl)) = (self.online.as_mut(), self.controller.as_mut()) {
            online.on_query_causal(
                ctrl,
                query_vec,
                self.config.codec,
                self.ptr_key_bytes,
                best_res_sim,
                top_lock_hit,
                costly_ptr,
                step,
            );
        }
    }

    /// Query memory (L1 LOCK first -> L2 Cost-Aware BitPointer gated by `max_refetch_budget`).
    /// Zero-allocation scratch snapshot via stack arrays for up to 32 candidates per tier.
    pub fn query(&mut self, query_vec: &[f32], step: u64, top_k: Option<usize>) -> Vec<QueryHit> {
        self.total_queries += 1;
        let k = top_k.unwrap_or(self.config.top_k).min(32);
        self.rank_l1_l2_indices(query_vec, k);
        self.on_query_online_hook(query_vec, step);

        let n1 = self.scratch_l1.len().min(32);
        let n2 = self.scratch_l2.len().min(32);
        let mut l1_arr = [(0usize, 0.0f32); 32];
        let mut l2_arr = [(0usize, 0.0f32); 32];
        l1_arr[..n1].copy_from_slice(&self.scratch_l1[..n1]);
        l2_arr[..n2].copy_from_slice(&self.scratch_l2[..n2]);

        let mut out = Vec::with_capacity(n1 + n2);
        for &(idx, sc) in &l1_arr[..n1] {
            out.push(QueryHit {
                fact_id: self.locks.fact_ids[idx].clone(),
                mode: SlotMode::Lock,
                score: sc,
                dense_score: sc,
                lexical_score: 0.0,
                via_2hop: false,
                lam: 0.0,
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
                valid_from: self.locks.valid_from[idx],
                valid_to: self.locks.valid_to[idx],
                superseded_by: if self.locks.superseded_by[idx].is_empty() {
                    None
                } else {
                    Some(self.locks.superseded_by[idx].clone())
                },
            });
        }
        let mut planned_ref = 0.0f32;
        for &(idx, sc) in &l2_arr[..n2] {
            let lam = self.ptrs.lams[idx];
            let slot_lam = if lam.is_finite() { lam } else { 1e9 };
            if (planned_ref + slot_lam <= self.config.max_refetch_budget)
                && (sc >= self.config.sim_thresh + 0.12 * slot_lam)
            {
                planned_ref += slot_lam;
                out.push(QueryHit {
                    fact_id: self.ptrs.fact_ids[idx].clone(),
                    mode: SlotMode::Ptr,
                    score: sc,
                    dense_score: sc,
                    lexical_score: 0.0,
                    via_2hop: false,
                    lam: slot_lam,
                    source_type: self.ptrs.srcs[idx],
                    payload: None,
                    source_ref: self.ptrs.source_refs[idx].clone(),
                    valid_from: self.ptrs.valid_from[idx],
                    valid_to: self.ptrs.valid_to[idx],
                    superseded_by: if self.ptrs.superseded_by[idx].is_empty() {
                        None
                    } else {
                        Some(self.ptrs.superseded_by[idx].clone())
                    },
                });
            }
        }
        for &(idx, _) in &l1_arr[..n1] {
            self.touch_hit(SlotMode::Lock, idx, step);
        }
        out
    }

    /// Return up to `limit` highest-priority resident LOCK invariants (irreversible first,
    /// then controller score * access frequency, then recency). Zero encoding overhead, ideal for SessionStart hooks.
    pub fn top_locks(&self, limit: usize) -> Vec<QueryHit> {
        if limit == 0 || self.locks.len() == 0 {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..self.locks.len())
            .filter(|&i| self.locks.valid_to[i] == 0)
            .collect();
        order.sort_by(|&a, &b| {
            let a_irrev = u8::from(self.locks.srcs[a] == SourceType::Irreversible);
            let b_irrev = u8::from(self.locks.srcs[b] == SourceType::Irreversible);
            let a_prio = self.locks.p_reuses[a] * (1.0 + 0.5 * (self.locks.freqs[a].saturating_sub(1) as f32));
            let b_prio = self.locks.p_reuses[b] * (1.0 + 0.5 * (self.locks.freqs[b].saturating_sub(1) as f32));
            b_irrev
                .cmp(&a_irrev)
                .then_with(|| b_prio.total_cmp(&a_prio))
                .then_with(|| self.locks.last_used[b].cmp(&self.locks.last_used[a]))
                .then_with(|| self.locks.steps[b].cmp(&self.locks.steps[a]))
        });
        order
            .into_iter()
            .take(limit)
            .map(|idx| QueryHit {
                fact_id: self.locks.fact_ids[idx].clone(),
                mode: SlotMode::Lock,
                score: self.locks.p_reuses[idx],
                dense_score: self.locks.p_reuses[idx],
                lexical_score: 0.0,
                via_2hop: false,
                lam: self.locks.lams[idx],
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
                valid_from: self.locks.valid_from[idx],
                valid_to: self.locks.valid_to[idx],
                superseded_by: None,
            })
            .collect()
    }

    /// Concurrent read-only query (`&self`, zero mutation, safe under `Arc<RwLock<SenseCoreEngine>>`).
    /// Returns identical ordered `Vec<QueryHit>` to `query()` without touching frequency/recency metadata.
    pub fn query_readonly(&self, query_vec: &[f32], top_k: Option<usize>) -> Vec<QueryHit> {
        let k = top_k.unwrap_or(self.config.top_k);
        if k == 0 || query_vec.len() != self.config.d_k {
            return Vec::new();
        }
        let qr = QueryRepr::prepare(query_vec, self.config.codec);
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        let mut l1 = Vec::with_capacity(k);
        let mut l2 = Vec::with_capacity(k);
        for i in 0..self.locks.len() {
            if self.locks.valid_to[i] != 0 {
                continue;
            }
            let sc = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            if sc >= self.config.lock_thresh {
                insert_topk_step(&mut l1, (i, sc), self.locks.steps[i], &self.locks.steps, k);
            }
        }
        for i in 0..self.ptrs.len() {
            if self.ptrs.valid_to[i] != 0 {
                continue;
            }
            let sc = qr.score_ptr_key(&self.ptrs.keys_u8[i * kb..(i + 1) * kb]);
            if sc >= self.config.sim_thresh {
                insert_topk_step(&mut l2, (i, sc), self.ptrs.steps[i], &self.ptrs.steps, k);
            }
        }

        let mut out = Vec::with_capacity(l1.len() + l2.len());
        for &(idx, sc) in &l1 {
            out.push(QueryHit {
                fact_id: self.locks.fact_ids[idx].clone(),
                mode: SlotMode::Lock,
                score: sc,
                dense_score: sc,
                lexical_score: 0.0,
                via_2hop: false,
                lam: 0.0,
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
                valid_from: self.locks.valid_from[idx],
                valid_to: self.locks.valid_to[idx],
                superseded_by: None,
            });
        }
        let mut planned_ref = 0.0f32;
        for &(idx, sc) in &l2 {
            let lam = self.ptrs.lams[idx];
            let slot_lam = if lam.is_finite() { lam } else { 1e9 };
            if (planned_ref + slot_lam <= self.config.max_refetch_budget)
                && (sc >= self.config.sim_thresh + 0.12 * slot_lam)
            {
                planned_ref += slot_lam;
                out.push(QueryHit {
                    fact_id: self.ptrs.fact_ids[idx].clone(),
                    mode: SlotMode::Ptr,
                    score: sc,
                    dense_score: sc,
                    lexical_score: 0.0,
                    via_2hop: false,
                    lam: slot_lam,
                    source_type: self.ptrs.srcs[idx],
                    payload: None,
                    source_ref: self.ptrs.source_refs[idx].clone(),
                    valid_from: self.ptrs.valid_from[idx],
                    valid_to: self.ptrs.valid_to[idx],
                    superseded_by: None,
                });
            }
        }
        out
    }

    /// Exact benchmark-harness query matching Python `RawQueryMemoryBase.query_raw` step-for-step!
    /// Returns `(task_error, refetch_cost, is_irrev_fail, n_false_refetches)`.
    pub fn query_eval_gold(
        &mut self,
        query_vec: &[f32],
        step: u64,
        q_source_type: SourceType,
        gold_fact_ids: &[&str],
    ) -> (f32, f32, u32, u32) {
        self.total_queries += 1;
        let k = self.config.top_k;
        self.rank_l1_l2_indices(query_vec, k);
        // Strictly causal online hook BEFORE inspecting `gold_fact_ids` -> 100% zero leakage!
        self.on_query_online_hook(query_vec, step);

        // Tier L1: Local LOCK (0.0 cost)
        for pos in 0..self.scratch_l1.len() {
            let (idx, _) = self.scratch_l1[pos];
            self.touch_hit(SlotMode::Lock, idx, step);
            let fid = self.locks.fact_ids[idx].as_str();
            if gold_fact_ids.contains(&fid) {
                return (0.0, 0.0, 0, 0);
            }
        }

        // In BitLinear INT8 activation quantization (`rint(x / sx)`), exact IEEE-754 parity with Python float64
        // `query_raw` is guaranteed by checking the cost-aware gate in f64 (matching Python's float!).
        let mut spent = 0.0f64;
        let mut n_false = 0u32;
        for pos in 0..self.scratch_l2.len() {
            let (idx, sc) = self.scratch_l2[pos];
            let lam = self.ptrs.lams[idx] as f64;
            let slot_lam = if lam.is_finite() { lam } else { 1e9 };
            if (spent + slot_lam > self.config.max_refetch_budget as f64)
                || ((sc as f64) < (self.config.sim_thresh as f64) + 0.12 * slot_lam)
            {
                continue;
            }
            self.touch_hit(SlotMode::Ptr, idx, step);
            spent += slot_lam;
            let fid = self.ptrs.fact_ids[idx].as_str();
            if gold_fact_ids.contains(&fid)
                && self.ptrs.srcs[idx] != SourceType::Irreversible
                && lam.is_finite()
            {
                return (0.0, spent as f32, 0, n_false);
            }
            n_false += 1;
        }
        let irf = u32::from(q_source_type == SourceType::Irreversible);
        (1.0, spent as f32, irf, n_false)
    }

    /// Serialize full dynamic engine snapshot to portable binary bytes (SSNP v3, or v4 if online-adapted).
    pub fn save_snapshot_bytes(&self) -> Vec<u8> {
        let save_v4 = self
            .online
            .as_ref()
            .is_some_and(|o| o.total_updates > 0)
            && self.controller.is_some();
        let mut buf = Vec::with_capacity(self.used_bytes + 4096);
        buf.extend_from_slice(b"SSNP");
        buf.push(if save_v4 { 4u8 } else { 3u8 });
        buf.extend_from_slice(&(self.config.budget_bytes as u32).to_le_bytes());
        buf.extend_from_slice(&(self.config.d_k as u16).to_le_bytes());
        buf.push(match self.config.codec {
            Codec::SimHash1Bit => 0,
            Codec::Ternary158Bit => 1,
            Codec::Asym2Bit => 2,
        });
        buf.extend_from_slice(&self.aging_l.to_le_bytes());
        buf.extend_from_slice(&self.cur_step.to_le_bytes());
        buf.extend_from_slice(&self.cur_pressure.to_le_bytes());
        buf.extend_from_slice(&self.total_writes.to_le_bytes());
        buf.extend_from_slice(&self.total_evicts.to_le_bytes());
        buf.extend_from_slice(&self.total_queries.to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            let bytes = s.as_bytes();
            b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            b.extend_from_slice(bytes);
        };

        buf.extend_from_slice(&(self.locks.len() as u32).to_le_bytes());
        let d_k = self.config.d_k;
        for i in 0..self.locks.len() {
            write_str(&mut buf, &self.locks.fact_ids[i]);
            for &v in &self.locks.keys_i8[i * d_k..(i + 1) * d_k] {
                buf.push(v as u8);
            }
            buf.extend_from_slice(&self.locks.steps[i].to_le_bytes());
            buf.extend_from_slice(&self.locks.last_used[i].to_le_bytes());
            buf.extend_from_slice(&self.locks.freqs[i].to_le_bytes());
            buf.push(self.locks.srcs[i] as u8);
            buf.extend_from_slice(&self.locks.lams[i].to_le_bytes());
            buf.extend_from_slice(&self.locks.p_reuses[i].to_le_bytes());
            buf.extend_from_slice(&self.locks.l_bases[i].to_le_bytes());
            write_str(&mut buf, &self.locks.payloads[i]);
            write_str(&mut buf, &self.locks.source_refs[i]);
            buf.extend_from_slice(&self.locks.valid_from[i].to_le_bytes());
            buf.extend_from_slice(&self.locks.valid_to[i].to_le_bytes());
            write_str(&mut buf, &self.locks.superseded_by[i]);
        }

        buf.extend_from_slice(&(self.ptrs.len() as u32).to_le_bytes());
        let kb = self.ptr_key_bytes;
        for i in 0..self.ptrs.len() {
            write_str(&mut buf, &self.ptrs.fact_ids[i]);
            buf.extend_from_slice(&self.ptrs.keys_u8[i * kb..(i + 1) * kb]);
            buf.extend_from_slice(&self.ptrs.steps[i].to_le_bytes());
            buf.extend_from_slice(&self.ptrs.last_used[i].to_le_bytes());
            buf.extend_from_slice(&self.ptrs.freqs[i].to_le_bytes());
            buf.push(self.ptrs.srcs[i] as u8);
            buf.extend_from_slice(&self.ptrs.lams[i].to_le_bytes());
            buf.extend_from_slice(&self.ptrs.p_reuses[i].to_le_bytes());
            buf.extend_from_slice(&self.ptrs.l_bases[i].to_le_bytes());
            write_str(&mut buf, &self.ptrs.source_refs[i]);
            buf.extend_from_slice(&self.ptrs.valid_from[i].to_le_bytes());
            buf.extend_from_slice(&self.ptrs.valid_to[i].to_le_bytes());
            write_str(&mut buf, &self.ptrs.superseded_by[i]);
        }
        if save_v4 && let Some(ref ctrl) = self.controller {
            let sbit = ctrl.to_sbit_bytes();
            buf.extend_from_slice(&(sbit.len() as u32).to_le_bytes());
            buf.extend_from_slice(&sbit);
        }
        let csum = fnv1a_32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Atomically validate and restore dynamic engine state from snapshot bytes (v1, v2, v3, or v4).
    /// On ANY corruption/truncation/mismatch error, the existing engine state is guaranteed untouched!
    pub fn load_snapshot_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        const MAX_SNAP_STR_BYTES: usize = 16 * 1024 * 1024;
        if data.len() < 48 || &data[0..4] != b"SSNP" {
            return Err("invalid sense snapshot header".into());
        }
        let version = data[4];
        let payload = match version {
            1 => data,
            2..=4 => {
                if data.len() < 52 {
                    return Err("truncated checksummed snapshot".into());
                }
                let body_len = data.len() - 4;
                let expected = u32::from_le_bytes([
                    data[body_len],
                    data[body_len + 1],
                    data[body_len + 2],
                    data[body_len + 3],
                ]);
                let got = fnv1a_32(&data[..body_len]);
                if got != expected {
                    return Err(format!("snapshot checksum mismatch ({got:#x} != {expected:#x})"));
                }
                &data[..body_len]
            }
            _ => return Err(format!("unsupported snapshot version: {version}")),
        };

        let mut p = 5usize;
        let read_u8 = |d: &[u8], p: &mut usize| -> Result<u8, String> {
            if *p >= d.len() { return Err("truncated snapshot u8".into()); }
            let v = d[*p];
            *p += 1;
            Ok(v)
        };
        let read_u32 = |d: &[u8], p: &mut usize| -> Result<u32, String> {
            if *p + 4 > d.len() { return Err("truncated snapshot u32".into()); }
            let v = u32::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], p: &mut usize| -> Result<u64, String> {
            if *p + 8 > d.len() { return Err("truncated snapshot u64".into()); }
            let v = u64::from_le_bytes(d[*p..*p + 8].try_into().map_err(|_| "slice")?);
            *p += 8;
            Ok(v)
        };
        let read_f32 = |d: &[u8], p: &mut usize| -> Result<f32, String> {
            Ok(f32::from_bits(read_u32(d, p)?))
        };
        let read_f64 = |d: &[u8], p: &mut usize| -> Result<f64, String> {
            Ok(f64::from_bits(read_u64(d, p)?))
        };
        let read_str = |d: &[u8], p: &mut usize| -> Result<String, String> {
            let n = read_u32(d, p)? as usize;
            if n > MAX_SNAP_STR_BYTES || *p + n > d.len() {
                return Err("truncated or oversized snapshot string".into());
            }
            let s = String::from_utf8(d[*p..*p + n].to_vec()).map_err(|e| e.to_string())?;
            *p += n;
            Ok(s)
        };

        let budget = read_u32(payload, &mut p)? as usize;
        if p + 3 > payload.len() { return Err("truncated snapshot meta".into()); }
        let d_k = u16::from_le_bytes([payload[p], payload[p + 1]]) as usize;
        let codec_id = payload[p + 2];
        p += 3;
        if d_k != self.config.d_k || budget != self.config.budget_bytes {
            return Err(format!("snapshot config mismatch (d_k={d_k}, budget={budget})"));
        }
        let expected_cid = match self.config.codec {
            Codec::SimHash1Bit => 0,
            Codec::Ternary158Bit => 1,
            Codec::Asym2Bit => 2,
        };
        if codec_id != expected_cid {
            return Err("snapshot codec mismatch".into());
        }

        let aging_l = read_f64(payload, &mut p)?;
        let cur_step = read_u64(payload, &mut p)?;
        let cur_pressure = read_f32(payload, &mut p)?;
        let total_writes = read_u64(payload, &mut p)?;
        let total_evicts = read_u64(payload, &mut p)?;
        let total_queries = read_u64(payload, &mut p)?;
        if !aging_l.is_finite() || !cur_pressure.is_finite() {
            return Err("non-finite snapshot header scalars".into());
        }

        let n_locks = read_u32(payload, &mut p)? as usize;
        let max_locks = self.config.budget_bytes / self.lock_bytes;
        if n_locks > max_locks {
            return Err(format!("snapshot lock count {n_locks} exceeds budget capacity {max_locks}"));
        }

        let mut tmp_locks = LockPoolSoA::new(d_k, n_locks.max(4));
        let mut tmp_index: HashMap<String, SlotRef> = HashMap::with_capacity(n_locks + 16);
        let mut tmp_used = base_overhead(self.config.budget_bytes);

        for _ in 0..n_locks {
            let fid = read_str(payload, &mut p)?;
            if p + d_k > payload.len() { return Err("truncated lock key".into()); }
            let mut k_i8 = [0i8; 512];
            for i in 0..d_k {
                k_i8[i] = payload[p + i] as i8;
            }
            p += d_k;
            let step = read_u64(payload, &mut p)?;
            let last_used = read_u64(payload, &mut p)?;
            let freq = read_u32(payload, &mut p)?;
            let src = SourceType::from_u8(read_u8(payload, &mut p)?)?;
            let lam = read_f32(payload, &mut p)?;
            let p_reuse = read_f32(payload, &mut p)?;
            let l_base = read_f64(payload, &mut p)?;
            if lam.is_nan() || !p_reuse.is_finite() || !l_base.is_finite() {
                return Err("non-finite lock slot metadata in snapshot".into());
            }
            let pl = read_str(payload, &mut p)?;
            let sref = read_str(payload, &mut p)?;
            let (vf, vt, sup) = if version >= 3 {
                (read_u64(payload, &mut p)?, read_u64(payload, &mut p)?, read_str(payload, &mut p)?)
            } else {
                (step, 0, String::new())
            };
            if tmp_index.contains_key(&fid) {
                return Err(format!("duplicate fact_id in snapshot: {fid}"));
            }
            let idx = tmp_locks.push(fid.clone(), &k_i8[..d_k], step, last_used, freq, src, lam, p_reuse, l_base, pl, sref);
            tmp_locks.valid_from[idx] = vf;
            tmp_locks.valid_to[idx] = vt;
            tmp_locks.superseded_by[idx] = sup;
            tmp_index.insert(fid, SlotRef { mode: SlotMode::Lock, idx });
            tmp_used = tmp_used.saturating_add(self.lock_bytes);
            if tmp_used > self.config.budget_bytes {
                return Err("snapshot exceeds budget_bytes".into());
            }
        }

        let n_ptrs = read_u32(payload, &mut p)? as usize;
        let max_ptrs = self.config.budget_bytes / self.ptr_bytes;
        if n_ptrs > max_ptrs {
            return Err(format!("snapshot ptr count {n_ptrs} exceeds budget capacity {max_ptrs}"));
        }
        let kb = self.ptr_key_bytes;
        let mut tmp_ptrs = PtrPoolSoA::new(kb, n_ptrs.max(4));
        let mut tmp_ptr_used = 0usize;

        for _ in 0..n_ptrs {
            let fid = read_str(payload, &mut p)?;
            if p + kb > payload.len() { return Err("truncated ptr key".into()); }
            let key_u8 = &payload[p..p + kb];
            p += kb;
            let step = read_u64(payload, &mut p)?;
            let last_used = read_u64(payload, &mut p)?;
            let freq = read_u32(payload, &mut p)?;
            let src = SourceType::from_u8(read_u8(payload, &mut p)?)?;
            let lam = read_f32(payload, &mut p)?;
            let p_reuse = read_f32(payload, &mut p)?;
            let l_base = read_f64(payload, &mut p)?;
            if lam.is_nan() || !p_reuse.is_finite() || !l_base.is_finite() {
                return Err("non-finite ptr slot metadata in snapshot".into());
            }
            let sref = read_str(payload, &mut p)?;
            let (vf, vt, sup) = if version >= 3 {
                (read_u64(payload, &mut p)?, read_u64(payload, &mut p)?, read_str(payload, &mut p)?)
            } else {
                (step, 0, String::new())
            };
            if tmp_index.contains_key(&fid) {
                return Err(format!("duplicate fact_id in snapshot: {fid}"));
            }
            let idx = tmp_ptrs.push(fid.clone(), key_u8, step, last_used, freq, src, lam, p_reuse, l_base, sref);
            tmp_ptrs.valid_from[idx] = vf;
            tmp_ptrs.valid_to[idx] = vt;
            tmp_ptrs.superseded_by[idx] = sup;
            tmp_index.insert(fid, SlotRef { mode: SlotMode::Ptr, idx });
            tmp_used = tmp_used.saturating_add(self.ptr_bytes);
            tmp_ptr_used = tmp_ptr_used.saturating_add(self.ptr_bytes);
            if tmp_used > self.config.budget_bytes {
                return Err("snapshot exceeds budget_bytes".into());
            }
        }

        let mut restored_ctrl: Option<TernaryController> = None;
        if version == 4 {
            let sbit_len = read_u32(payload, &mut p)? as usize;
            if sbit_len > 65_536 || p + sbit_len > payload.len() {
                return Err("truncated or oversized v4 controller block".into());
            }
            let c = TernaryController::from_sbit_bytes(&payload[p..p + sbit_len])?;
            p += sbit_len;
            restored_ctrl = Some(c);
        }

        if p != payload.len() {
            return Err(format!("trailing bytes in snapshot ({p} != {})", payload.len()));
        }

        // Atomic commit after 100% validation succeeds!
        if let Some(c) = restored_ctrl {
            if let Some(online) = self.online.as_mut() {
                online.reanchor_from(&c);
            }
            self.controller = Some(c);
        }
        self.locks = tmp_locks;
        self.ptrs = tmp_ptrs;
        self.index = tmp_index;
        self.lexical.clear();
        self.graph.clear();
        self.fid_to_doc.clear();
        self.doc_to_fid.clear();
        self.next_doc_id = 1;
        // Rebuild lexical index strictly from ACTIVE restored LOCK payloads, and archived token index from archived LOCKs.
        self.tags_map.clear();
        self.archived_tokens.clear();
        let restored_locks: Vec<(String, String, u64)> = (0..self.locks.len())
            .map(|i| {
                (
                    self.locks.fact_ids[i].clone(),
                    self.locks.payloads[i].clone(),
                    self.locks.valid_to[i],
                )
            })
            .collect();
        for (fid, pl, vt) in restored_locks {
            if vt == 0 {
                self.lexical_upsert(&fid, &pl);
            } else if !pl.is_empty() {
                self.hydrate_archived_tokens(&fid, &pl);
            }
        }
        self.used_bytes = tmp_used;
        self.peak_bytes = tmp_used;
        self.ptr_used_bytes = tmp_ptr_used;
        self.aging_l = aging_l;
        self.cur_step = cur_step;
        self.cur_pressure = cur_pressure;
        self.total_writes = total_writes;
        self.total_evicts = total_evicts;
        self.total_queries = total_queries;
        self.last_evicted_fact_ids.clear();
        self.last_downgraded_fact_ids.clear();
        Ok(())
    }
}

/// Inspect the stored key dimension `d_k` from an SSNP v1..=v4 snapshot header without decoding slots.
pub fn snapshot_stored_d_k(data: &[u8]) -> Option<usize> {
    if data.len() < 11 || &data[0..4] != b"SSNP" {
        return None;
    }
    let version = data[4];
    if !(1..=4).contains(&version) {
        return None;
    }
    Some(u16::from_le_bytes([data[9], data[10]]) as usize)
}

/// Insert `(idx, score)` into a tiny descending-sorted top-k buffer without allocating,
/// breaking exact score ties deterministically by oldest step (`step_a < step_b` wins).
#[inline]
fn insert_topk_step(
    buf: &mut Vec<(usize, f32)>,
    item: (usize, f32),
    item_step: u64,
    steps: &[u64],
    k: usize,
) {
    if k == 0 {
        return;
    }
    let better = |a: (usize, f32), a_step: u64, b: (usize, f32)| -> bool {
        a.1 > b.1 || (a.1 == b.1 && a_step < steps[b.0])
    };
    if buf.len() == k && !better(item, item_step, buf[k - 1]) {
        return;
    }
    let pos = buf
        .iter()
        .position(|&x| better(item, item_step, x))
        .unwrap_or(buf.len());
    if buf.len() < k {
        buf.insert(pos, item);
    } else if pos < k {
        buf.pop();
        buf.insert(pos, item);
    }
}
