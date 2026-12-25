//! Stable C-ABI (`extern "C"`) interface for embedding `sense-core` in C/C++/Go/Swift/Node.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::slice;

use sense_core::{
    Codec, CompactConfig, CompactTurn, SenseConfig, SenseCoreEngine, SlotMode, SourceType,
    TernaryController, TurnKind, TurnRole, WriteDecision, sense_compact,
};

pub struct SenseEngineHandle {
    inner: SenseCoreEngine,
}

/// Create a new `SenseCoreEngine` with default VAL-frozen R3 Adaptive Pressure Gate.
#[unsafe(no_mangle)]
pub extern "C" fn sense_engine_new(budget_bytes: usize, d_k: usize, codec_id: u8) -> *mut SenseEngineHandle {
    if d_k == 0 || d_k > 512 || !d_k.is_multiple_of(8) {
        return std::ptr::null_mut();
    }
    let codec = match codec_id {
        0 => Codec::SimHash1Bit,
        1 => Codec::Ternary158Bit,
        2 => Codec::Asym2Bit,
        _ => return std::ptr::null_mut(),
    };
    let cfg = SenseConfig {
        budget_bytes,
        d_k,
        codec,
        ..Default::default()
    };
    let handle = Box::new(SenseEngineHandle {
        inner: SenseCoreEngine::new(cfg, None),
    });
    Box::into_raw(handle)
}

/// Free a previously created engine handle.
///
/// # Safety
/// `handle` must be null or a pointer returned by `sense_engine_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_free(handle: *mut SenseEngineHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Load `.sbit` 5-trit packed ternary controller weights into the engine. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must be valid and `data` must point to `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_load_sbit(
    handle: *mut SenseEngineHandle,
    data: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || data.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    match TernaryController::from_sbit_bytes(bytes) {
        Ok(ctrl) => {
            eng.set_controller(ctrl);
            0
        }
        Err(_) => -1,
    }
}

/// Return current used persistent state bytes.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_used_bytes(handle: *const SenseEngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    unsafe { (*handle).inner.used_bytes() }
}

/// Write a fact into the engine. Returns decision code: 0=LOCK, 1=POINTERIZE, 2=EVICT, -1=error.
///
/// # Safety
/// All pointers must be valid for their specified lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_write(
    handle: *mut SenseEngineHandle,
    fact_id: *const c_char,
    step: u64,
    source_type: u8,
    lam: f32,
    key_ptr: *const f32,
    key_len: usize,
    feat_ptr: *const f32,
    feat_len: usize,
    out_score: *mut f32,
) -> i32 {
    if handle.is_null() || fact_id.is_null() || key_ptr.is_null() || feat_ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    if key_len != eng.config.d_k {
        return -1;
    }
    let Ok(fid) = unsafe { CStr::from_ptr(fact_id) }.to_str() else {
        return -1;
    };
    let Ok(src) = SourceType::from_u8(source_type) else {
        return -1;
    };
    let key = unsafe { slice::from_raw_parts(key_ptr, key_len) };
    let feat = unsafe { slice::from_raw_parts(feat_ptr, feat_len) };
    let (dec, sc) = eng.write(
        fid.to_string(),
        step,
        src,
        lam,
        key,
        feat,
        String::new(),
        fid.to_string(),
    );
    if !out_score.is_null() {
        unsafe { *out_score = sc; }
    }
    match dec {
        WriteDecision::Lock => 0,
        WriteDecision::Pointerize => 1,
        WriteDecision::Evict => 2,
    }
}

/// Query top-1 match score and mode (`0=LOCK`, `1=PTR`, `-1=ABSTAIN`).
///
/// # Safety
/// `handle` and `query_ptr` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_query_top1(
    handle: *mut SenseEngineHandle,
    query_ptr: *const f32,
    query_len: usize,
    step: u64,
    out_score: *mut f32,
) -> i32 {
    if handle.is_null() || query_ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    if query_len != eng.config.d_k {
        return -1;
    }
    let q = unsafe { slice::from_raw_parts(query_ptr, query_len) };
    let hits = eng.query(q, step, Some(3));
    if let Some(first) = hits.first() {
        if !out_score.is_null() {
            unsafe { *out_score = first.score; }
        }
        match first.mode {
            SlotMode::Lock => 0,
            SlotMode::Ptr => 1,
        }
    } else {
        -1
    }
}

/// Query top-1 using Hybrid BM25+RRF + SIMD (`0=LOCK`, `1=PTR`, `-1=ABSTAIN`).
///
/// # Safety
/// `handle`, `query_ptr`, and optional `query_text` (if non-null) must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_query_hybrid_top1(
    handle: *mut SenseEngineHandle,
    query_ptr: *const f32,
    query_len: usize,
    query_text: *const c_char,
    step: u64,
    out_score: *mut f32,
) -> i32 {
    if handle.is_null() || query_ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    if query_len != eng.config.d_k {
        return -1;
    }
    let q = unsafe { slice::from_raw_parts(query_ptr, query_len) };
    let qtxt = if query_text.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(query_text) }.to_str().unwrap_or("")
    };
    let hits = eng.query_hybrid(q, qtxt, step, Some(3), 10.0, 0.8);
    if let Some(first) = hits.first() {
        if !out_score.is_null() {
            unsafe { *out_score = first.score; }
        }
        match first.mode {
            SlotMode::Lock => 0,
            SlotMode::Ptr => 1,
        }
    } else {
        -1
    }
}

/// Write a fact with payload, source_ref, and optional zero-LLM `auto_supersede` (`0` or `1`).
/// Returns `0=LOCK`, `1=POINTERIZE`, `2=EVICT`, `-1=error`.
///
/// # Safety
/// All non-null pointers must be valid for their specified lengths.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sense_engine_write_bitemporal(
    handle: *mut SenseEngineHandle,
    fact_id: *const c_char,
    step: u64,
    source_type: u8,
    lam: f32,
    key_ptr: *const f32,
    key_len: usize,
    feat_ptr: *const f32,
    feat_len: usize,
    payload: *const c_char,
    source_ref: *const c_char,
    auto_supersede: u8,
    out_score: *mut f32,
) -> i32 {
    if handle.is_null() || fact_id.is_null() || key_ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    if key_len != eng.config.d_k {
        return -1;
    }
    let Ok(fid) = unsafe { CStr::from_ptr(fact_id) }.to_str() else {
        return -1;
    };
    let Ok(src) = SourceType::from_u8(source_type) else {
        return -1;
    };
    let key = unsafe { slice::from_raw_parts(key_ptr, key_len) };
    let feat: &[f32] = if feat_ptr.is_null() || feat_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(feat_ptr, feat_len) }
    };
    let pl = if payload.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(payload) }.to_str().unwrap_or("").to_string()
    };
    let sref = if source_ref.is_null() {
        fid.to_string()
    } else {
        unsafe { CStr::from_ptr(source_ref) }.to_str().unwrap_or(fid).to_string()
    };
    let (dec, sc, _sup, _con) = eng.write_bitemporal(
        fid.to_string(),
        step,
        src,
        lam,
        key,
        feat,
        pl,
        sref,
        auto_supersede != 0,
        None,
    );
    if !out_score.is_null() {
        unsafe { *out_score = sc; }
    }
    match dec {
        WriteDecision::Lock => 0,
        WriteDecision::Pointerize => 1,
        WriteDecision::Evict => 2,
    }
}

/// Query top-1 using Hybrid BM25+RRF + optional 2-Hop CSR Graph + optional bi-temporal `as_of` (`0` = active-only).
/// Writes matched `fact_id` as NUL-terminated UTF-8 into `out_fid_buf` (up to `out_fid_cap`).
/// Returns `0=LOCK`, `1=PTR`, `-1=ABSTAIN/error`.
///
/// # Safety
/// All non-null pointers must be valid.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sense_engine_query_bitemporal_top1(
    handle: *mut SenseEngineHandle,
    query_ptr: *const f32,
    query_len: usize,
    query_text: *const c_char,
    step: u64,
    as_of: u64,
    enable_graph_hop: u8,
    out_score: *mut f32,
    out_fid_buf: *mut c_char,
    out_fid_cap: usize,
) -> i32 {
    if handle.is_null() || query_ptr.is_null() {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    if query_len != eng.config.d_k {
        return -1;
    }
    let q = unsafe { slice::from_raw_parts(query_ptr, query_len) };
    let qtxt = if query_text.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(query_text) }.to_str().unwrap_or("")
    };
    let hits = if as_of > 0 {
        eng.query_bitemporal(q, qtxt, step, Some(5), 10.0, 0.8, Some(as_of), false)
    } else {
        eng.query_hybrid_graph(q, qtxt, step, Some(5), 10.0, 0.8, enable_graph_hop != 0, 0.72, 0.05, 1)
    };
    let Some(first) = hits.first() else {
        return -1;
    };
    if !out_score.is_null() {
        unsafe { *out_score = first.score; }
    }
    if !out_fid_buf.is_null() && out_fid_cap > 0 {
        let bytes = first.fact_id.as_bytes();
        let copy_n = bytes.len().min(out_fid_cap - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_fid_buf as *mut u8, copy_n);
            *out_fid_buf.add(copy_n) = 0;
        }
    }
    match first.mode {
        SlotMode::Lock => 0,
        SlotMode::Ptr => 1,
    }
}

/// Owned byte buffer returned across C-ABI (must be freed with `sense_bytes_free`).
#[repr(C)]
pub struct SenseByteBuf {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

/// Save SSNP v3 snapshot bytes. Caller MUST free with `sense_bytes_free`.
///
/// # Safety
/// `handle` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_save_snapshot(handle: *const SenseEngineHandle) -> SenseByteBuf {
    if handle.is_null() {
        return SenseByteBuf { ptr: std::ptr::null_mut(), len: 0, cap: 0 };
    }
    let eng = unsafe { &(*handle).inner };
    let mut vec = eng.save_snapshot_bytes();
    let buf = SenseByteBuf {
        ptr: vec.as_mut_ptr(),
        len: vec.len(),
        cap: vec.capacity(),
    };
    std::mem::forget(vec);
    buf
}

/// Free a `SenseByteBuf` allocated by `sense_engine_save_snapshot`.
///
/// # Safety
/// `buf` must have been returned by `sense_engine_save_snapshot` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_bytes_free(buf: SenseByteBuf) {
    if !buf.ptr.is_null() && buf.cap > 0 {
        unsafe {
            drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap));
        }
    }
}

/// Restore engine state from SSNP v1/v2/v3 snapshot bytes. Returns `0` on success, `-1` on error.
///
/// # Safety
/// `handle` and `data` (`len` bytes) must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_engine_load_snapshot(
    handle: *mut SenseEngineHandle,
    data: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || data.is_null() || len == 0 {
        return -1;
    }
    let eng = unsafe { &mut (*handle).inner };
    let bytes = unsafe { slice::from_raw_parts(data, len) };
    if eng.load_snapshot_bytes(bytes).is_ok() { 0 } else { -1 }
}

/// C-ABI input turn for `sense_compact_turns_c`.
#[repr(C)]
pub struct SenseCompactTurnIn {
    pub turn_id: *const c_char,
    pub role: u8,
    pub kind: u8,
    pub text: *const c_char,
    pub token_count: usize,
    pub source_ref: *const c_char,
    pub lam: f32,
}

/// C-ABI output turn from `sense_compact_turns_c`.
#[repr(C)]
pub struct SenseCompactTurnOut {
    pub turn_id: *mut c_char,
    pub action: u8, // 0=KEEP_VERBATIM, 1=POINTERIZE
    pub text: *mut c_char,
    pub orig_tokens: usize,
    pub out_tokens: usize,
}

/// C-ABI compaction result buffer (must be freed with `sense_compact_result_free`).
#[repr(C)]
pub struct SenseCompactResultC {
    pub turns: *mut SenseCompactTurnOut,
    pub len: usize,
    pub cap: usize,
    pub orig_total_tokens: usize,
    pub out_total_tokens: usize,
    pub kept_verbatim_count: usize,
    pub pointerized_count: usize,
    pub dropped_count: usize,
    pub superseded_count: usize,
}

/// Run 1ms Zero-LLM Context Compaction across C-ABI. Caller MUST free result with `sense_compact_result_free`.
///
/// # Safety
/// `turns_ptr` must point to `turns_len` valid `SenseCompactTurnIn` elements (or null if `turns_len == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_compact_turns_c(
    turns_ptr: *const SenseCompactTurnIn,
    turns_len: usize,
    target_token_budget: usize,
    keep_recent_turns: usize,
    enable_change_guard: u8,
    enable_pointerize: u8,
) -> SenseCompactResultC {
    let empty = SenseCompactResultC {
        turns: std::ptr::null_mut(),
        len: 0,
        cap: 0,
        orig_total_tokens: 0,
        out_total_tokens: 0,
        kept_verbatim_count: 0,
        pointerized_count: 0,
        dropped_count: 0,
        superseded_count: 0,
    };
    if turns_len == 0 || turns_ptr.is_null() {
        return empty;
    }
    let slice_in = unsafe { slice::from_raw_parts(turns_ptr, turns_len) };
    let mut parsed = Vec::with_capacity(turns_len);
    for (idx, t) in slice_in.iter().enumerate() {
        let turn_id = if t.turn_id.is_null() {
            format!("t_{idx}")
        } else {
            unsafe { CStr::from_ptr(t.turn_id) }.to_str().unwrap_or("").to_string()
        };
        let text = if t.text.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(t.text) }.to_str().unwrap_or("").to_string()
        };
        let source_ref = if t.source_ref.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(t.source_ref) }.to_str().unwrap_or("").to_string()
        };
        let role = match t.role {
            0 => TurnRole::System,
            1 => TurnRole::User,
            2 => TurnRole::Assistant,
            _ => TurnRole::Tool,
        };
        let kind = match t.kind {
            0 => TurnKind::Constraint,
            1 => TurnKind::Decision,
            2 => TurnKind::Error,
            3 => TurnKind::FileRead,
            4 => TurnKind::Diff,
            5 => TurnKind::Search,
            6 => TurnKind::Log,
            _ => TurnKind::Chat,
        };
        parsed.push(CompactTurn {
            turn_id,
            role,
            kind,
            text,
            token_count: t.token_count,
            source_ref,
            lam: t.lam,
            key_vec: Vec::new(),
            ctrl_features: Vec::new(),
        });
    }

    let res = sense_compact(
        &parsed,
        CompactConfig {
            target_token_budget,
            keep_recent_turns,
            enable_change_guard: enable_change_guard != 0,
            enable_pointerize: enable_pointerize != 0,
        },
        None,
    );

    let mut out_vec: Vec<SenseCompactTurnOut> = Vec::with_capacity(res.turns.len());
    for ct in res.turns {
        let c_tid = CString::new(ct.turn_id.replace('\0', " ")).map(CString::into_raw).unwrap_or(std::ptr::null_mut());
        let c_txt = CString::new(ct.text.replace('\0', " ")).map(CString::into_raw).unwrap_or(std::ptr::null_mut());
        out_vec.push(SenseCompactTurnOut {
            turn_id: c_tid,
            action: if matches!(ct.action, sense_core::CompactAction::Pointerize) { 1 } else { 0 },
            text: c_txt,
            orig_tokens: ct.orig_tokens,
            out_tokens: ct.out_tokens,
        });
    }
    let ptr = out_vec.as_mut_ptr();
    let len = out_vec.len();
    let cap = out_vec.capacity();
    std::mem::forget(out_vec);
    SenseCompactResultC {
        turns: ptr,
        len,
        cap,
        orig_total_tokens: res.orig_total_tokens,
        out_total_tokens: res.out_total_tokens,
        kept_verbatim_count: res.kept_verbatim_count,
        pointerized_count: res.pointerized_count,
        dropped_count: res.dropped_count,
        superseded_count: res.superseded_count,
    }
}

/// Free a `SenseCompactResultC` returned by `sense_compact_turns_c`.
///
/// # Safety
/// `res` must have been returned by `sense_compact_turns_c` and not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sense_compact_result_free(res: SenseCompactResultC) {
    if !res.turns.is_null() && res.cap > 0 {
        let items = unsafe { Vec::from_raw_parts(res.turns, res.len, res.cap) };
        for item in items {
            if !item.turn_id.is_null() {
                unsafe { drop(CString::from_raw(item.turn_id)); }
            }
            if !item.text.is_null() {
                unsafe { drop(CString::from_raw(item.text)); }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn test_capi_lifecycle() {
        let h = sense_engine_new(8192, 128, 1);
        assert!(!h.is_null());
        let fid = CString::new("fact_c1").unwrap();
        let key = vec![0.1f32; 128];
        let feat = vec![0.0f32; 76];
        let mut sc = 0.0f32;
        unsafe {
            let dec = sense_engine_write(h, fid.as_ptr(), 1, 2, f32::INFINITY, key.as_ptr(), 128, feat.as_ptr(), 76, &mut sc);
            assert_eq!(dec, 0); // LOCK
            assert!(sense_engine_used_bytes(h) <= 8192);
            let mut qsc = 0.0f32;
            let qmode = sense_engine_query_top1(h, key.as_ptr(), 128, 2, &mut qsc);
            assert_eq!(qmode, 0);
            assert!(qsc > 0.9);
            sense_engine_free(h);
        }
    }
}
