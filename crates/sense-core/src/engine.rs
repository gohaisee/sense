//! Three-mode SoA memory engine (LOCK / BitPointer / EVICT) with
//! adaptive pressure gating and two-tier L1 -> L2 lookup.
//!
//! No unsafe code in this module. Key buffers live in 64-byte aligned SoA pools
//! with reusable scratch vectors to avoid allocations during query().

use std::collections::HashMap;

use crate::codec::{Codec, QueryRepr, encode_lock_key_int8, encode_ptr_key, lock_slot_bytes};
use crate::controller::TernaryController;
use crate::sbit::fnv1a_32;
use crate::simd;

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

/// Adaptive pressure gate parameters.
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
    pub lam: f32,
    pub source_type: SourceType,
    pub payload: Option<String>,
    pub source_ref: String,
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

    locks: LockPoolSoA,
    ptrs: PtrPoolSoA,
    index: HashMap<String, SlotRef>,

    used_bytes: usize,
    peak_bytes: usize,
    ptr_used_bytes: usize,
    aging_l: f64,
    cur_step: u64,
    cur_pressure: f32,
    total_writes: u64,
    total_evicts: u64,
    total_queries: u64,

    // Reusable scratch buffers for query().
    scratch_l1: Vec<(usize, f32)>,
    scratch_l2: Vec<(usize, f32)>,
}

const OVERHEAD_BYTES: usize = 8; // aging scalar L

#[inline]
fn base_overhead(budget_bytes: usize) -> usize {
    OVERHEAD_BYTES.min(budget_bytes)
}

impl SenseCoreEngine {
    pub fn new(config: SenseConfig, controller: Option<TernaryController>) -> Self {
        assert!(
            config.d_k > 0 && config.d_k <= 512 && config.d_k.is_multiple_of(8),
            "d_k must be in 8..=512 and multiple of 8"
        );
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
            config,
            lock_bytes,
            ptr_bytes,
            ptr_key_bytes,
            cap_lock,
            controller,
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
        }
    }

    pub fn set_controller(&mut self, ctrl: TernaryController) {
        self.controller = Some(ctrl);
    }

    pub fn controller(&self) -> Option<&TernaryController> {
        self.controller.as_ref()
    }

    pub fn reset(&mut self) {
        self.locks.clear();
        self.ptrs.clear();
        self.index.clear();
        let init_used = base_overhead(self.config.budget_bytes);
        self.used_bytes = init_used;
        self.peak_bytes = init_used;
        self.ptr_used_bytes = 0;
        self.aging_l = 0.0;
        self.cur_step = 0;
        self.cur_pressure = 0.0;
        self.total_writes = 0;
        self.total_evicts = 0;
        self.total_queries = 0;
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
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
    /// directly from stored INT8/bit keys.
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
        let mut p_eff = (p_reuse as f64) * (1.0 + 0.5 * ((freq.saturating_sub(1)) as f64));
        let g = &self.config.gate;
        if g.age_decay_strength > 0.0 {
            let age = self.cur_step.saturating_sub(last_used) as f64;
            let win = ((g.age_window_mult * self.cap_lock) as f64).max(20.0);
            let decay = (-age / win).exp();
            let s = g.age_decay_strength as f64;
            p_eff *= (1.0 - s) + s * decay;
        }
        match mode {
            SlotMode::Ptr => {
                let gain = (1.0 - (lam as f64)).max(0.0);
                l_base + (p_eff * gain) / (self.ptr_bytes as f64)
            }
            SlotMode::Lock => {
                if src == SourceType::Irreversible || !lam.is_finite() || lam >= 1.0 {
                    let iw_eff = 1.0 + ((self.config.irrev_weight - 1.0) as f64) * (self.cur_pressure.max(0.35) as f64);
                    l_base + (p_eff * iw_eff) / (self.lock_bytes as f64)
                } else if self.cur_pressure < g.ptr_pressure_thresh {
                    l_base + p_eff / (self.lock_bytes as f64)
                } else {
                    let diff = self.lock_bytes.saturating_sub(self.ptr_bytes).max(1) as f64;
                    l_base + (p_eff * (lam as f64)) / diff
                }
            }
        }
    }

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

    fn delete_slot(&mut self, sr: SlotRef) {
        match sr.mode {
            SlotMode::Lock => {
                let fid = self.locks.fact_ids[sr.idx].clone();
                self.index.remove(&fid);
                if let Some(moved_fid) = self.locks.swap_remove(sr.idx) {
                    self.index.insert(moved_fid, SlotRef { mode: SlotMode::Lock, idx: sr.idx });
                }
                self.used_bytes -= self.lock_bytes;
            }
            SlotMode::Ptr => {
                let fid = self.ptrs.fact_ids[sr.idx].clone();
                self.index.remove(&fid);
                if let Some(moved_fid) = self.ptrs.swap_remove(sr.idx) {
                    self.index.insert(moved_fid, SlotRef { mode: SlotMode::Ptr, idx: sr.idx });
                }
                self.used_bytes -= self.ptr_bytes;
                self.ptr_used_bytes -= self.ptr_bytes;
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

        // Remove from LockPoolSoA
        if let Some(moved_fid) = self.locks.swap_remove(lock_idx) {
            self.index.insert(moved_fid, SlotRef { mode: SlotMode::Lock, idx: lock_idx });
        }
        self.used_bytes -= self.lock_bytes;

        // Insert into PtrPoolSoA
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
        self.index.insert(fid, SlotRef { mode: SlotMode::Ptr, idx: pidx });
        self.used_bytes += self.ptr_bytes;
        self.ptr_used_bytes += self.ptr_bytes;
    }

    fn free_space(&mut self, need: usize, cand_dens: f64) -> bool {
        // Break equal densities by oldest insertion step.
        while self.used_bytes + need > self.config.budget_bytes && !self.index.is_empty() {
            let mut best_ref: Option<SlotRef> = None;
            let mut min_d = f64::INFINITY;
            let mut best_step = u64::MAX;

            for i in 0..self.locks.len() {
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
                if d < min_d || (d == min_d && st < best_step) {
                    min_d = d;
                    best_step = st;
                    best_ref = Some(SlotRef { mode: SlotMode::Lock, idx: i });
                }
            }
            for i in 0..self.ptrs.len() {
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
                if d < min_d || (d == min_d && st < best_step) {
                    min_d = d;
                    best_step = st;
                    best_ref = Some(SlotRef { mode: SlotMode::Ptr, idx: i });
                }
            }

            let Some(victim) = best_ref else { break };
            if min_d > cand_dens * 1.02 {
                return false;
            }
            if min_d > self.aging_l {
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
                let l_new = self.aging_l;
                self.downgrade_lock_to_ptr(victim.idx, l_new);
            } else {
                self.delete_slot(victim);
            }
        }
        self.used_bytes + need <= self.config.budget_bytes
    }

    /// Write a fact using write-time `ctrl_features` (live 4D memory context is appended internally).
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
        self.total_writes += 1;
        self.cur_step = step;

        let lam = if lam.is_nan() {
            f32::INFINITY
        } else if lam < 0.0 {
            0.0
        } else {
            lam
        };
        let ctx4 = self.compute_mem_context(key_vec);
        let p_reuse = if let Some(ref ctrl) = self.controller {
            let mut feat = [0.0f32; 256];
            let max_base = ctrl.in_dim.saturating_sub(4).min(252);
            let n_copy = ctrl_features_base.len().min(max_base);
            feat[..n_copy].copy_from_slice(&ctrl_features_base[..n_copy]);
            if ctrl.in_dim >= 4 {
                feat[ctrl.in_dim - 4..ctrl.in_dim].copy_from_slice(&ctx4);
            }
            ctrl.predict(&feat[..ctrl.in_dim])
        } else {
            0.75
        };

        // If already resident, remove old slot before re-admitting cleanly
        if let Some(&existing) = self.index.get(&fact_id) {
            self.delete_slot(existing);
        }

        let fill_ratio = (self.used_bytes as f32) / (self.config.budget_bytes.max(1) as f32);
        self.cur_pressure = self.config.gate.pressure(fill_ratio, self.total_writes, self.cap_lock);
        let (t_irrev, t_rec) = self.config.gate.effective_thresholds(self.cur_pressure);
        let is_irrev = source_type == SourceType::Irreversible || !lam.is_finite() || lam >= 1.0;
        let thresh = if is_irrev { t_irrev } else { t_rec };

        if p_reuse < thresh {
            self.total_evicts += 1;
            return (WriteDecision::Evict, p_reuse);
        }

        let init_mode = self.choose_initial_mode(source_type, lam);
        let need = match init_mode {
            SlotMode::Lock => self.lock_bytes,
            SlotMode::Ptr => self.ptr_bytes,
        };
        let init_l_base = self.aging_l;
        let cand_dens = self.density_formula(init_mode, source_type, lam, p_reuse, 1, step, init_l_base);

        if self.free_space(need, cand_dens) {
            match init_mode {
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
                        p_reuse,
                        init_l_base,
                        payload,
                        source_ref,
                    );
                    self.index.insert(fact_id, SlotRef { mode: SlotMode::Lock, idx });
                    self.used_bytes += self.lock_bytes;
                    self.peak_bytes = self.peak_bytes.max(self.used_bytes);
                    debug_assert!(self.used_bytes <= self.config.budget_bytes);
                    return (WriteDecision::Lock, p_reuse);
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
                        p_reuse,
                        init_l_base,
                        source_ref,
                    );
                    self.index.insert(fact_id, SlotRef { mode: SlotMode::Ptr, idx });
                    self.used_bytes += self.ptr_bytes;
                    self.ptr_used_bytes += self.ptr_bytes;
                    self.peak_bytes = self.peak_bytes.max(self.used_bytes);
                    debug_assert!(self.used_bytes <= self.config.budget_bytes);
                    return (WriteDecision::Pointerize, p_reuse);
                }
            }
        }

        // Graceful fallback to PTR if LOCK couldn't fit a recoverable item
        if init_mode == SlotMode::Lock
            && !is_irrev
            && (self.ptr_used_bytes + self.ptr_bytes <= self.ptr_cap_bytes_for(p_reuse))
        {
            let ptr_dens = self.density_formula(SlotMode::Ptr, source_type, lam, p_reuse, 1, step, init_l_base);
            if self.free_space(self.ptr_bytes, ptr_dens) {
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
                    p_reuse,
                    init_l_base,
                    source_ref,
                );
                self.index.insert(fact_id, SlotRef { mode: SlotMode::Ptr, idx });
                self.used_bytes += self.ptr_bytes;
                self.ptr_used_bytes += self.ptr_bytes;
                self.peak_bytes = self.peak_bytes.max(self.used_bytes);
                debug_assert!(self.used_bytes <= self.config.budget_bytes);
                return (WriteDecision::Pointerize, p_reuse);
            }
        }

        self.total_evicts += 1;
        (WriteDecision::Evict, p_reuse)
    }

    /// Hot-path Two-Tier L1 (INT8 LOCK) -> L2 (SIMD BitPointer) ranking.
    /// Zero allocations for key buffers; populates `self.scratch_l1` and `self.scratch_l2`.
    pub fn rank_l1_l2_indices(&mut self, query_vec: &[f32], top_k: usize) {
        self.scratch_l1.clear();
        self.scratch_l2.clear();
        let qr = QueryRepr::prepare(query_vec, self.config.codec);
        let d_k = self.config.d_k;
        let kb = self.ptr_key_bytes;

        // Tier L1: LOCK slots (tie-break by oldest step).
        for i in 0..self.locks.len() {
            let sc = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            if sc >= self.config.lock_thresh {
                insert_topk_step(&mut self.scratch_l1, (i, sc), self.locks.steps[i], &self.locks.steps, top_k);
            }
        }
        // Tier L2: BitPointer slots (SIMD bit-scan, tie-break by oldest step).
        for i in 0..self.ptrs.len() {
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

    /// Query memory (L1 LOCK first -> L2 Cost-Aware BitPointer gated by `max_refetch_budget`).
    /// Returns ordered `Vec<QueryHit>` ready for agent / MCP consumption.
    pub fn query(&mut self, query_vec: &[f32], step: u64, top_k: Option<usize>) -> Vec<QueryHit> {
        self.total_queries += 1;
        let k = top_k.unwrap_or(self.config.top_k);
        self.rank_l1_l2_indices(query_vec, k);

        let mut out = Vec::with_capacity(self.scratch_l1.len() + self.scratch_l2.len());
        let l1_snap: Vec<(usize, f32)> = self.scratch_l1.clone();
        let l2_snap: Vec<(usize, f32)> = self.scratch_l2.clone();

        for &(idx, sc) in &l1_snap {
            out.push(QueryHit {
                fact_id: self.locks.fact_ids[idx].clone(),
                mode: SlotMode::Lock,
                score: sc,
                lam: 0.0,
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
            });
        }
        let mut planned_ref = 0.0f32;
        for &(idx, sc) in &l2_snap {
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
                    lam: slot_lam,
                    source_type: self.ptrs.srcs[idx],
                    payload: None,
                    source_ref: self.ptrs.source_refs[idx].clone(),
                });
            }
        }
        // Touch top L1/L2 hits
        for &(idx, _) in &l1_snap {
            self.touch_hit(SlotMode::Lock, idx, step);
        }
        out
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
            let sc = qr.score_lock_key(&self.locks.keys_i8[i * d_k..(i + 1) * d_k], self.locks.norms_i8[i]);
            if sc >= self.config.lock_thresh {
                insert_topk_step(&mut l1, (i, sc), self.locks.steps[i], &self.locks.steps, k);
            }
        }
        for i in 0..self.ptrs.len() {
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
                lam: 0.0,
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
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
                    lam: slot_lam,
                    source_type: self.ptrs.srcs[idx],
                    payload: None,
                    source_ref: self.ptrs.source_refs[idx].clone(),
                });
            }
        }
        out
    }

    /// Evaluation helper returning `(task_error, refetch_cost, is_irrev_fail, n_false_refetches)`.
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

        // Tier L1: Local LOCK (0.0 cost)
        for pos in 0..self.scratch_l1.len() {
            let (idx, _) = self.scratch_l1[pos];
            self.touch_hit(SlotMode::Lock, idx, step);
            let fid = self.locks.fact_ids[idx].as_str();
            if gold_fact_ids.contains(&fid) {
                return (0.0, 0.0, 0, 0);
            }
        }

        // Evaluate the cost-aware refetch gate in f64 to avoid float32 boundary drift.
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

    /// Return top LOCK slots ordered by irreversibility, reuse priority, and recency.
    pub fn top_locks(&self, limit: usize) -> Vec<QueryHit> {
        if limit == 0 || self.locks.len() == 0 {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..self.locks.len()).collect();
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
                lam: self.locks.lams[idx],
                source_type: self.locks.srcs[idx],
                payload: Some(self.locks.payloads[idx].clone()),
                source_ref: self.locks.source_refs[idx].clone(),
            })
            .collect()
    }

    /// Serialize full engine state to binary snapshot bytes (v2 with trailing FNV-1a checksum).
    pub fn save_snapshot_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.used_bytes + 4096);
        buf.extend_from_slice(b"SSNP");
        buf.push(2u8); // version 2: appends trailing 4-byte FNV-1a checksum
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
        }
        let csum = fnv1a_32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Validate and restore engine state from snapshot bytes (v1 or checksummed v2).
    /// On error, the existing engine state is left untouched.
    pub fn load_snapshot_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 48 || &data[0..4] != b"SSNP" {
            return Err("invalid sense snapshot header".into());
        }
        let version = data[4];
        let payload = match version {
            1 => data,
            2 => {
                if data.len() < 52 {
                    return Err("truncated v2 snapshot".into());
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
            if *p + n > d.len() { return Err("truncated snapshot string".into()); }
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
            if tmp_index.contains_key(&fid) {
                return Err(format!("duplicate fact_id in snapshot: {fid}"));
            }
            let idx = tmp_locks.push(fid.clone(), &k_i8[..d_k], step, last_used, freq, src, lam, p_reuse, l_base, pl, sref);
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
            if tmp_index.contains_key(&fid) {
                return Err(format!("duplicate fact_id in snapshot: {fid}"));
            }
            let idx = tmp_ptrs.push(fid.clone(), key_u8, step, last_used, freq, src, lam, p_reuse, l_base, sref);
            tmp_index.insert(fid, SlotRef { mode: SlotMode::Ptr, idx });
            tmp_used = tmp_used.saturating_add(self.ptr_bytes);
            tmp_ptr_used = tmp_ptr_used.saturating_add(self.ptr_bytes);
            if tmp_used > self.config.budget_bytes {
                return Err("snapshot exceeds budget_bytes".into());
            }
        }

        if p != payload.len() {
            return Err(format!("trailing bytes in snapshot ({p} != {})", payload.len()));
        }

        // Commit only after full validation succeeds.
        self.locks = tmp_locks;
        self.ptrs = tmp_ptrs;
        self.index = tmp_index;
        self.used_bytes = tmp_used;
        self.peak_bytes = tmp_used;
        self.ptr_used_bytes = tmp_ptr_used;
        self.aging_l = aging_l;
        self.cur_step = cur_step;
        self.cur_pressure = cur_pressure;
        self.total_writes = total_writes;
        self.total_evicts = total_evicts;
        self.total_queries = total_queries;
        Ok(())
    }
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
