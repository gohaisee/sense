//! PyO3 Python bindings exposing `sense_core` directly to Python (`import sense_core`).

use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use ::sense_core::codec::{Codec, QueryRepr, encode_ptr_key};
use ::sense_core::simd;
use ::sense_core::{
    AdaptivePressureConfig, CompactConfig, CompactTurn, OnlineConfig, SenseConfig, SenseCoreEngine,
    SlotMode, SourceType, TernaryController, TurnKind, TurnRole, sense_compact,
};

#[pyclass(name = "TernaryController")]
#[derive(Clone)]
pub struct PyTernaryController {
    inner: TernaryController,
}

#[pymethods]
impl PyTernaryController {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_dim: usize,
        hidden_dim: usize,
        ws_t: Vec<i8>,
        gs: f32,
        bs: f32,
        w1_t: Vec<i8>,
        g1: f32,
        b1: Vec<f32>,
        w2_t: Vec<i8>,
        g2: f32,
        b2: f32,
        ln_w: Vec<f32>,
        ln_b: Vec<f32>,
        mu: Vec<f32>,
        sd: Vec<f32>,
    ) -> PyResult<Self> {
        let inner = TernaryController::new(
            in_dim, hidden_dim, ws_t, gs, bs, w1_t, g1, b1, w2_t, g2, b2, ln_w, ln_b, mu, sd,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn new_byo_prior() -> Self {
        Self {
            inner: TernaryController::new_byo_prior(),
        }
    }

    #[staticmethod]
    fn from_sbit_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = TernaryController::from_sbit_bytes(data).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn to_sbit_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_sbit_bytes())
    }

    fn save_sbit(&self, path: &str) -> PyResult<()> {
        std::fs::write(path, self.inner.to_sbit_bytes())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn load_sbit(path: &str) -> PyResult<Self> {
        let data = std::fs::read(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Self::from_sbit_bytes(&data)
    }

    fn predict(&self, raw_x: Vec<f32>) -> PyResult<f32> {
        if raw_x.len() != self.inner.in_dim {
            return Err(PyValueError::new_err(format!(
                "expected {} features, got {}",
                self.inner.in_dim,
                raw_x.len()
            )));
        }
        Ok(self.inner.predict(&raw_x))
    }

    #[getter]
    fn packed_weight_bytes(&self) -> usize {
        self.inner.packed_weight_bytes()
    }

    #[getter]
    fn in_dim(&self) -> usize {
        self.inner.in_dim
    }

    #[getter]
    fn hidden_dim(&self) -> usize {
        self.inner.hidden_dim
    }
}

#[pyclass(name = "SenseCoreEngine")]
pub struct PySenseCoreEngine {
    inner: SenseCoreEngine,
}

#[pymethods]
impl PySenseCoreEngine {
    #[new]
    #[pyo3(signature = (
        budget_bytes = 8192,
        d_k = 128,
        codec = "ternary_158bit",
        sim_thresh = 0.40,
        lock_thresh = 0.50,
        max_refetch_budget = 0.55,
        top_k = 3,
        irrev_weight = 3.0,
        tau_irrev_full = 0.60,
        tau_rec_full = 0.30,
        tau_noise_floor = 0.04,
        fill_start = 0.75,
        overload_full = 8.0,
        ptr_pressure_thresh = 0.55,
        ptr_aggressiveness = 2.0,
        age_decay_strength = 0.90,
        age_window_mult = 1.4,
        ptr_budget_cap_low_p = 0.05,
        elastic_fill_start = 0.90,
        elastic_ptr_max_share = 0.50,
        elastic_min_p = 0.92,
        controller = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        budget_bytes: usize,
        d_k: usize,
        codec: &str,
        sim_thresh: f32,
        lock_thresh: f32,
        max_refetch_budget: f32,
        top_k: usize,
        irrev_weight: f32,
        tau_irrev_full: f32,
        tau_rec_full: f32,
        tau_noise_floor: f32,
        fill_start: f32,
        overload_full: f32,
        ptr_pressure_thresh: f32,
        ptr_aggressiveness: f32,
        age_decay_strength: f32,
        age_window_mult: f32,
        ptr_budget_cap_low_p: f32,
        elastic_fill_start: f32,
        elastic_ptr_max_share: f32,
        elastic_min_p: f32,
        controller: Option<PyTernaryController>,
    ) -> PyResult<Self> {
        if d_k == 0 || d_k > 512 || !d_k.is_multiple_of(8) {
            return Err(PyValueError::new_err(format!(
                "d_k must be in 8..=512 and a multiple of 8, got {d_k}"
            )));
        }
        let codec_enum = Codec::from_name(codec).map_err(PyValueError::new_err)?;
        let cfg = SenseConfig {
            budget_bytes,
            d_k,
            codec: codec_enum,
            sim_thresh,
            lock_thresh,
            max_refetch_budget,
            top_k,
            irrev_weight,
            gate: AdaptivePressureConfig {
                tau_irrev_full,
                tau_rec_full,
                tau_noise_floor,
                fill_start,
                overload_full,
                ptr_pressure_thresh,
                ptr_aggressiveness,
                age_decay_strength,
                age_window_mult,
                ptr_budget_cap_low_p,
                elastic_fill_start,
                elastic_ptr_max_share,
                elastic_min_p,
            },
        };
        Ok(Self {
            inner: SenseCoreEngine::new(cfg, controller.map(|c| c.inner)),
        })
    }

    fn set_controller(&mut self, ctrl: PyTernaryController) {
        self.inner.set_controller(ctrl.inner);
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn used_bytes(&self) -> usize {
        self.inner.used_bytes()
    }

    #[pyo3(signature = (fact_id, step, source_type, lam, key_vec, ctrl_features_base, payload = "", source_ref = ""))]
    #[allow(clippy::too_many_arguments)]
    fn write(
        &mut self,
        fact_id: String,
        step: u64,
        source_type: u8,
        lam: f32,
        key_vec: Vec<f32>,
        ctrl_features_base: Vec<f32>,
        payload: &str,
        source_ref: &str,
    ) -> PyResult<(String, f32)> {
        let src = SourceType::from_u8(source_type).map_err(PyValueError::new_err)?;
        if key_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "key_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                key_vec.len()
            )));
        }
        if let Some(ctrl) = self.inner.controller()
            && ctrl_features_base.len() + 4 != ctrl.in_dim
        {
            return Err(PyValueError::new_err(format!(
                "ctrl_features_base length mismatch: expected {}, got {}",
                ctrl.in_dim.saturating_sub(4),
                ctrl_features_base.len()
            )));
        }
        let (dec, score) = self.inner.write(
            fact_id,
            step,
            src,
            lam,
            &key_vec,
            &ctrl_features_base,
            payload.to_string(),
            source_ref.to_string(),
        );
        Ok((dec.as_str().to_string(), score))
    }

    #[pyo3(signature = (fact_id, step, source_type, lam, key_vec, ctrl_features_base, payload = "", source_ref = "", auto_supersede = false, explicit_supersedes = None))]
    #[allow(clippy::too_many_arguments)]
    fn write_bitemporal(
        &mut self,
        fact_id: String,
        step: u64,
        source_type: u8,
        lam: f32,
        key_vec: Vec<f32>,
        ctrl_features_base: Vec<f32>,
        payload: &str,
        source_ref: &str,
        auto_supersede: bool,
        explicit_supersedes: Option<&str>,
    ) -> PyResult<(String, f32, Vec<String>, Vec<String>)> {
        let src = SourceType::from_u8(source_type).map_err(PyValueError::new_err)?;
        if key_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "key_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                key_vec.len()
            )));
        }
        if let Some(ctrl) = self.inner.controller()
            && ctrl_features_base.len() + 4 != ctrl.in_dim
        {
            return Err(PyValueError::new_err(format!(
                "ctrl_features_base length mismatch: expected {}, got {}",
                ctrl.in_dim.saturating_sub(4),
                ctrl_features_base.len()
            )));
        }
        let (dec, score, sup, con) = self.inner.write_bitemporal(
            fact_id,
            step,
            src,
            lam,
            &key_vec,
            &ctrl_features_base,
            payload.to_string(),
            source_ref.to_string(),
            auto_supersede,
            explicit_supersedes,
        );
        Ok((dec.as_str().to_string(), score, sup, con))
    }

    fn supersede_fact(&mut self, old_fact_id: &str, new_fact_id: &str, step: u64) -> bool {
        self.inner.supersede_slot(old_fact_id, new_fact_id, step)
    }

    #[pyo3(signature = (query_vec, query_text, step, top_k = None, rrf_k = 10.0, lex_weight = 0.8, as_of = None, include_history = false))]
    #[allow(clippy::too_many_arguments)]
    fn query_bitemporal<'py>(
        &mut self,
        py: Python<'py>,
        query_vec: Vec<f32>,
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
        as_of: Option<u64>,
        include_history: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if query_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "query_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                query_vec.len()
            )));
        }
        let hits = self.inner.query_bitemporal(
            &query_vec,
            query_text,
            step,
            top_k,
            rrf_k,
            lex_weight,
            as_of,
            include_history,
        );
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("fact_id", h.fact_id)?;
            d.set_item(
                "mode",
                match h.mode {
                    SlotMode::Lock => "LOCK",
                    SlotMode::Ptr => "PTR",
                },
            )?;
            d.set_item("score", h.score)?;
            d.set_item("lam", h.lam)?;
            d.set_item("source_type", h.source_type as u8)?;
            d.set_item("payload", h.payload)?;
            d.set_item("source_ref", h.source_ref)?;
            d.set_item("valid_from", h.valid_from)?;
            d.set_item("valid_to", h.valid_to)?;
            d.set_item("superseded_by", h.superseded_by)?;
            out.push(d);
        }
        Ok(out)
    }

    #[pyo3(signature = (query_vec, query_text, step, top_k = None, rrf_k = 10.0, lex_weight = 0.8))]
    #[allow(clippy::too_many_arguments)]
    fn query_hybrid<'py>(
        &mut self,
        py: Python<'py>,
        query_vec: Vec<f32>,
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if query_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "query_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                query_vec.len()
            )));
        }
        let hits = self.inner.query_hybrid(&query_vec, query_text, step, top_k, rrf_k, lex_weight);
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("fact_id", h.fact_id)?;
            d.set_item(
                "mode",
                match h.mode {
                    SlotMode::Lock => "LOCK",
                    SlotMode::Ptr => "PTR",
                },
            )?;
            d.set_item("score", h.score)?;
            d.set_item("lam", h.lam)?;
            d.set_item("source_type", h.source_type as u8)?;
            d.set_item("payload", h.payload)?;
            d.set_item("source_ref", h.source_ref)?;
            d.set_item("valid_from", h.valid_from)?;
            d.set_item("valid_to", h.valid_to)?;
            d.set_item("superseded_by", h.superseded_by)?;
            out.push(d);
        }
        Ok(out)
    }

    #[pyo3(signature = (query_vec, query_text, step, top_k = None, rrf_k = 10.0, lex_weight = 0.8, enable_graph_hop = true, graph_boost = 0.72, max_df_ratio = 0.08, top_anchors = 2))]
    #[allow(clippy::too_many_arguments)]
    fn query_hybrid_graph<'py>(
        &mut self,
        py: Python<'py>,
        query_vec: Vec<f32>,
        query_text: &str,
        step: u64,
        top_k: Option<usize>,
        rrf_k: f32,
        lex_weight: f32,
        enable_graph_hop: bool,
        graph_boost: f32,
        max_df_ratio: f32,
        top_anchors: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if query_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "query_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                query_vec.len()
            )));
        }
        let hits = self.inner.query_hybrid_graph(
            &query_vec,
            query_text,
            step,
            top_k,
            rrf_k,
            lex_weight,
            enable_graph_hop,
            graph_boost,
            max_df_ratio,
            top_anchors,
        );
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("fact_id", h.fact_id)?;
            d.set_item(
                "mode",
                match h.mode {
                    SlotMode::Lock => "LOCK",
                    SlotMode::Ptr => "PTR",
                },
            )?;
            d.set_item("score", h.score)?;
            d.set_item("lam", h.lam)?;
            d.set_item("source_type", h.source_type as u8)?;
            d.set_item("payload", h.payload)?;
            d.set_item("source_ref", h.source_ref)?;
            d.set_item("valid_from", h.valid_from)?;
            d.set_item("valid_to", h.valid_to)?;
            d.set_item("superseded_by", h.superseded_by)?;
            out.push(d);
        }
        Ok(out)
    }

    #[pyo3(signature = (
        enabled = true,
        ghost_only = false,
        ghost_cap = 48,
        ghost_sim_thresh = 0.42,
        ghost_margin = 0.02,
        lr = 0.04,
        anchor_decay = 0.005,
        grad_clip = 1.5,
        w_max = 1.5,
        neg_weight = 0.35,
        update_every_k = 2,
        max_updates_per_window = 24,
        irrev_weight = 3.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn configure_online(
        &mut self,
        enabled: bool,
        ghost_only: bool,
        ghost_cap: usize,
        ghost_sim_thresh: f32,
        ghost_margin: f32,
        lr: f32,
        anchor_decay: f32,
        grad_clip: f32,
        w_max: f32,
        neg_weight: f32,
        update_every_k: u32,
        max_updates_per_window: u32,
        irrev_weight: f32,
    ) {
        self.inner.configure_online(OnlineConfig {
            enabled,
            ghost_only,
            ghost_cap,
            ghost_sim_thresh,
            ghost_margin,
            lr,
            anchor_decay,
            grad_clip,
            w_max,
            neg_weight,
            update_every_k,
            max_updates_per_window,
            irrev_weight,
        });
    }

    fn online_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.online_stats();
        let d = PyDict::new(py);
        d.set_item("enabled", st.enabled)?;
        d.set_item("ghost_only", st.ghost_only)?;
        d.set_item("total_updates", st.total_updates)?;
        d.set_item("ghost_query_hits", st.ghost_query_hits)?;
        d.set_item("ghost_write_hits", st.ghost_write_hits)?;
        d.set_item("ptr_refetch_updates", st.ptr_refetch_updates)?;
        d.set_item("dead_lock_updates", st.dead_lock_updates)?;
        d.set_item("ghost_occupied", st.ghost_occupied)?;
        d.set_item("approx_state_bytes", st.approx_state_bytes)?;
        Ok(d)
    }

    fn controller_sbit_bytes<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.inner
            .controller()
            .map(|c| PyBytes::new(py, &c.to_sbit_bytes()))
    }

    fn lexical_index_bytes(&self) -> usize {
        self.inner.lexical_index_bytes()
    }

    fn graph_index_bytes(&self) -> usize {
        self.inner.graph_index_bytes()
    }

    fn graph_edge_count(&self) -> usize {
        self.inner.graph_edge_count()
    }

    #[pyo3(signature = (query_vec, step, top_k = None))]
    fn query<'py>(
        &mut self,
        py: Python<'py>,
        query_vec: Vec<f32>,
        step: u64,
        top_k: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        if query_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "query_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                query_vec.len()
            )));
        }
        let hits = self.inner.query(&query_vec, step, top_k);
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("fact_id", h.fact_id)?;
            d.set_item(
                "mode",
                match h.mode {
                    SlotMode::Lock => "LOCK",
                    SlotMode::Ptr => "PTR",
                },
            )?;
            d.set_item("score", h.score)?;
            d.set_item("lam", h.lam)?;
            d.set_item("source_type", h.source_type as u8)?;
            d.set_item("payload", h.payload)?;
            d.set_item("source_ref", h.source_ref)?;
            d.set_item("valid_from", h.valid_from)?;
            d.set_item("valid_to", h.valid_to)?;
            d.set_item("superseded_by", h.superseded_by)?;
            out.push(d);
        }
        Ok(out)
    }

    fn query_eval_gold(
        &mut self,
        query_vec: Vec<f32>,
        step: u64,
        q_source_type: u8,
        gold_fact_ids: Vec<String>,
    ) -> PyResult<(f32, f32, u32, u32)> {
        if query_vec.len() != self.inner.config.d_k {
            return Err(PyValueError::new_err(format!(
                "query_vec length mismatch: expected {}, got {}",
                self.inner.config.d_k,
                query_vec.len()
            )));
        }
        let src = SourceType::from_u8(q_source_type).map_err(PyValueError::new_err)?;
        let refs: Vec<&str> = gold_fact_ids.iter().map(String::as_str).collect();
        Ok(self.inner.query_eval_gold(&query_vec, step, src, &refs))
    }

    #[pyo3(signature = (limit = 5))]
    fn top_locks<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let hits = self.inner.top_locks(limit);
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            let d = PyDict::new(py);
            d.set_item("fact_id", h.fact_id)?;
            d.set_item("mode", "LOCK")?;
            d.set_item("score", h.score)?;
            d.set_item("lam", h.lam)?;
            d.set_item("source_type", h.source_type as u8)?;
            d.set_item("payload", h.payload)?;
            d.set_item("source_ref", h.source_ref)?;
            out.push(d);
        }
        Ok(out)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("used_bytes", st.used_bytes)?;
        d.set_item("budget_bytes", st.budget_bytes)?;
        d.set_item("peak_bytes", st.peak_bytes)?;
        d.set_item("lock_count", st.lock_count)?;
        d.set_item("ptr_count", st.ptr_count)?;
        d.set_item("total_writes", st.total_writes)?;
        d.set_item("total_evicts", st.total_evicts)?;
        d.set_item("total_queries", st.total_queries)?;
        d.set_item("current_pressure", st.current_pressure)?;
        d.set_item("simd_backend", st.simd_backend)?;
        Ok(d)
    }

    fn save_snapshot_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.save_snapshot_bytes())
    }

    fn load_snapshot_bytes(&mut self, data: &[u8]) -> PyResult<()> {
        self.inner
            .load_snapshot_bytes(data)
            .map_err(PyValueError::new_err)
    }

    fn save_snapshot(&self, path: &str) -> PyResult<()> {
        std::fs::write(path, self.inner.save_snapshot_bytes())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn load_snapshot(&mut self, path: &str) -> PyResult<()> {
        let data = std::fs::read(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.load_snapshot_bytes(&data)
    }
}

#[pyfunction]
fn active_simd_backend() -> &'static str {
    simd::active_simd_backend()
}

/// Fast pure-Rust ternary bit-scan benchmark callable from Python for direct apples-to-apples timing.
#[pyfunction]
fn bench_ternary_scan_rust(
    py: Python<'_>,
    n_ptrs: usize,
    d_k: usize,
    iters: usize,
) -> PyResult<Bound<'_, PyDict>> {
    if d_k == 0 || d_k > 512 || !d_k.is_multiple_of(8) || iters == 0 {
        return Err(PyValueError::new_err("invalid d_k or iters"));
    }
    let codec = Codec::Ternary158Bit;
    let kb = codec.ptr_key_bytes(d_k);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 32) as u32) as f64 / (u32::MAX as f64) * 2.0 - 1.0) as f32
    };
    let mut buf = vec![0u8; n_ptrs * kb];
    let mut tmp = vec![0.0f32; d_k];
    for i in 0..n_ptrs {
        for x in &mut tmp { *x = next_f32(); }
        encode_ptr_key(&tmp, codec, &mut buf[i * kb..(i + 1) * kb]);
    }
    for x in &mut tmp { *x = next_f32(); }
    let qr = QueryRepr::prepare(&tmp, codec);

    let mut simd_us = Vec::with_capacity(iters);
    let mut scal_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let mut best = -2.0f32;
        for i in 0..n_ptrs {
            let s = qr.score_ptr_key(&buf[i * kb..(i + 1) * kb]);
            if s > best { best = s; }
        }
        std::hint::black_box(best);
        simd_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);

        let t1 = Instant::now();
        let mut best_s = -2.0f32;
        for i in 0..n_ptrs {
            let s = qr.score_ptr_key_scalar(&buf[i * kb..(i + 1) * kb]);
            if s > best_s { best_s = s; }
        }
        std::hint::black_box(best_s);
        scal_us.push(t1.elapsed().as_nanos() as f64 / 1000.0);
    }
    simd_us.sort_by(|a, b| a.total_cmp(b));
    scal_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = |v: &[f64]| v[v.len() / 2];
    let p95 = |v: &[f64]| v[((v.len() - 1) as f64 * 0.95).round() as usize];

    let d = PyDict::new(py);
    d.set_item("backend", simd::active_simd_backend())?;
    d.set_item("n_ptrs", n_ptrs)?;
    d.set_item("simd_p50_us", p50(&simd_us))?;
    d.set_item("simd_p95_us", p95(&simd_us))?;
    d.set_item("scalar_p50_us", p50(&scal_us))?;
    d.set_item("scalar_p95_us", p95(&scal_us))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (turns, target_token_budget = 4000, keep_recent_turns = 6, enable_change_guard = true, enable_pointerize = true, controller = None))]
fn compact_turns<'py>(
    py: Python<'py>,
    turns: Vec<Bound<'py, PyDict>>,
    target_token_budget: usize,
    keep_recent_turns: usize,
    enable_change_guard: bool,
    enable_pointerize: bool,
    controller: Option<PyRef<'py, PyTernaryController>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed = Vec::with_capacity(turns.len());
    for (idx, d) in turns.iter().enumerate() {
        let turn_id: String = d
            .get_item("turn_id")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_else(|| format!("t_{idx}"));
        let role_s: String = d
            .get_item("role")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_else(|| "user".to_string());
        let kind_s: String = d
            .get_item("kind")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_else(|| "chat".to_string());
        let text: String = d
            .get_item("text")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_default();
        let token_count: usize = d
            .get_item("token_count")?
            .and_then(|v| v.extract().ok())
            .unwrap_or(0);
        let source_ref: String = d
            .get_item("source_ref")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_default();
        let lam: f32 = d
            .get_item("lam")?
            .and_then(|v| v.extract().ok())
            .unwrap_or(f32::INFINITY);
        let key_vec: Vec<f32> = d
            .get_item("key_vec")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_default();
        let ctrl_features: Vec<f32> = d
            .get_item("ctrl_features")?
            .and_then(|v| v.extract().ok())
            .unwrap_or_default();

        parsed.push(CompactTurn {
            turn_id,
            role: TurnRole::from_str_lossy(&role_s),
            kind: TurnKind::from_str_lossy(&kind_s),
            text,
            token_count,
            source_ref,
            lam,
            key_vec,
            ctrl_features,
        });
    }

    let cfg = CompactConfig {
        target_token_budget,
        keep_recent_turns,
        enable_change_guard,
        enable_pointerize,
    };
    let ctrl_ref = controller.as_ref().map(|c| &c.inner);
    let t0 = Instant::now();
    let res = sense_compact(&parsed, cfg, ctrl_ref);
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    let out_turns: Vec<Bound<'py, PyDict>> = res
        .turns
        .into_iter()
        .map(|ct| {
            let td = PyDict::new(py);
            td.set_item("turn_id", ct.turn_id)?;
            td.set_item("role", ct.role.as_str())?;
            td.set_item("kind", ct.kind.as_str())?;
            td.set_item("action", ct.action.as_str())?;
            td.set_item("text", ct.text)?;
            td.set_item("orig_tokens", ct.orig_tokens)?;
            td.set_item("out_tokens", ct.out_tokens)?;
            td.set_item("source_ref", ct.source_ref)?;
            td.set_item("superseded_by", ct.superseded_by)?;
            Ok(td)
        })
        .collect::<PyResult<Vec<_>>>()?;

    let out = PyDict::new(py);
    out.set_item("turns", out_turns)?;
    out.set_item("orig_total_tokens", res.orig_total_tokens)?;
    out.set_item("out_total_tokens", res.out_total_tokens)?;
    out.set_item("target_token_budget", res.target_token_budget)?;
    out.set_item("kept_verbatim_count", res.kept_verbatim_count)?;
    out.set_item("pointerized_count", res.pointerized_count)?;
    out.set_item("dropped_count", res.dropped_count)?;
    out.set_item("superseded_count", res.superseded_count)?;
    out.set_item("compact_us", elapsed_us)?;
    Ok(out)
}

#[pymodule]
fn sense_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTernaryController>()?;
    m.add_class::<PySenseCoreEngine>()?;
    m.add_function(wrap_pyfunction!(active_simd_backend, m)?)?;
    m.add_function(wrap_pyfunction!(bench_ternary_scan_rust, m)?)?;
    m.add_function(wrap_pyfunction!(compact_turns, m)?)?;
    Ok(())
}
