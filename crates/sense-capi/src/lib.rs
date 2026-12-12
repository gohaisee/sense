//! Stable C-ABI (`extern "C"`) interface for embedding `sense-core` in C/C++/Go/Swift/Node.

use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

use sense_core::{
    Codec, SenseConfig, SenseCoreEngine, SlotMode, SourceType, TernaryController, WriteDecision,
};

pub struct SenseEngineHandle {
    inner: SenseCoreEngine,
}

/// Create a new `SenseCoreEngine` with default adaptive pressure config.
#[unsafe(no_mangle)]
pub extern "C" fn sense_engine_new(budget_bytes: usize, d_k: usize, codec_id: u8) -> *mut SenseEngineHandle {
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

#[cfg(test)]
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
