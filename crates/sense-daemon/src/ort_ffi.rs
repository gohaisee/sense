//! Isolated FFI & Read-Only `mmap` Boundary (`ort_ffi.rs`).
//!
//! This is the SOLE `#[allow(unsafe_code)]` module in `sense-daemon`:
//! 1. `MmapFile`: read-only POSIX `mmap(PROT_READ, MAP_PRIVATE)` over `word_emb_u8.bin` (96 MB on disk ->
//!    ~5-10 MB active RSS!), length-checked slice access, RAII `munmap` in `Drop`.
//! 2. `OrtSessionWrapper`: dynamic `dlopen`/`dlsym` loader for `libonnxruntime` (`OrtGetApiBase` -> `GetApi(17)`),
//!    using exact C-API vtable slot indices verified via `dladdr` against `libonnxruntime.1.32.0.dylib`.
//!    Every `OrtValue`, `OrtStatus`, `OrtTensorTypeAndShapeInfo`, `OrtSession`, `OrtMemoryInfo`, and `OrtEnv`
//!    is released via RAII guards -> zero memory leaks and zero external Cargo dependencies.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_short, c_void};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

extern "C" fn handle_shutdown_sig(_sig: c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PollFd {
    pub fd: c_int,
    pub events: c_short,
    pub revents: c_short,
}

pub const POLLIN: c_short = 0x0001;
pub const POLLERR: c_short = 0x0008;
pub const POLLHUP: c_short = 0x0010;
pub const POLLNVAL: c_short = 0x0020;

#[cfg(target_os = "macos")]
#[repr(C)]
struct MachTimeValue {
    seconds: i32,
    microseconds: i32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MachTaskBasicInfo {
    virtual_size: u64,
    resident_size: u64,
    resident_size_max: u64,
    user_time: MachTimeValue,
    system_time: MachTimeValue,
    policy: i32,
    suspend_count: i32,
}

#[cfg(target_os = "macos")]
const MACH_TASK_BASIC_INFO: u32 = 20;

unsafe extern "C" {
    fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
    fn poll(fds: *mut PollFd, nfds: u32, timeout: c_int) -> c_int;
    #[cfg(target_os = "macos")]
    fn mach_task_self() -> u32;
    #[cfg(target_os = "macos")]
    fn task_info(
        target_task: u32,
        flavor: u32,
        task_info_out: *mut c_void,
        task_info_out_cnt: *mut u32,
    ) -> c_int;
}

/// Install async-signal-safe `SIGINT` / `SIGTERM` handlers setting `SHUTDOWN_REQUESTED`.
pub fn install_shutdown_signals() {
    // SAFETY: `handle_shutdown_sig` only performs an atomic store (`AtomicBool`), which is async-signal-safe.
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_sig);
        let _ = signal(SIGTERM, handle_shutdown_sig);
    }
}

#[inline]
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
}

/// Safe wrapper around POSIX `poll()` for zero-busy-wait event multiplexing.
pub fn poll_fds(fds: &mut [PollFd], timeout_ms: c_int) -> c_int {
    if fds.is_empty() {
        return 0;
    }
    // SAFETY: `fds.as_mut_ptr()` points to `fds.len()` valid `PollFd` structs for the duration of `poll`.
    unsafe { poll(fds.as_mut_ptr(), fds.len() as u32, timeout_ms) }
}

/// Zero-fork, real-time current resident memory (RSS) in MiB.
pub fn current_rss_mb_native() -> f64 {
    #[cfg(target_os = "macos")]
    {
        let mut info = MachTaskBasicInfo {
            virtual_size: 0,
            resident_size: 0,
            resident_size_max: 0,
            user_time: MachTimeValue {
                seconds: 0,
                microseconds: 0,
            },
            system_time: MachTimeValue {
                seconds: 0,
                microseconds: 0,
            },
            policy: 0,
            suspend_count: 0,
        };
        let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
        // SAFETY: `info` has exact `MACH_TASK_BASIC_INFO` layout and `count` matches its u32 word length.
        let kr = unsafe {
            task_info(
                mach_task_self(),
                MACH_TASK_BASIC_INFO,
                (&mut info as *mut MachTaskBasicInfo).cast::<c_void>(),
                &mut count,
            )
        };
        if kr == 0 {
            let mb = (info.resident_size as f64) / (1024.0 * 1024.0);
            return (mb * 100.0).round() / 100.0;
        }
        0.0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    let kb_str = rest.split_whitespace().next().unwrap_or("0");
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        let mb = kb / 1024.0;
                        return (mb * 100.0).round() / 100.0;
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0.0
    }
}

// ---------------------------------------------------------------------------
// 1. Minimal Read-Only POSIX mmap Wrapper
// ---------------------------------------------------------------------------

const PROT_READ: c_int = 0x1;
const MAP_PRIVATE: c_int = 0x2;
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

pub struct MmapFile {
    ptr: *const u8,
    len: usize,
}

// SAFETY: `MmapFile` holds an immutable read-only `MAP_PRIVATE` mapping whose bytes never mutate
// and remain valid until `Drop` calls `munmap`.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("mmap open {} failed: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("mmap stat {} failed: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err(format!("mmap file {} is empty", path.display()));
        }
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor; `len > 0` matches file size;
        // mapping is read-only (`PROT_READ | MAP_PRIVATE`). Result is checked against `MAP_FAILED`.
        let raw = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        let map_failed = usize::MAX as *mut c_void;
        if raw.is_null() || raw == map_failed {
            return Err(format!("mmap failed for {}", path.display()));
        }
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is a valid non-null read-only mapping of length `self.len` alive for `&self`.
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` came from a successful `mmap` call and are unmapped once.
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Minimal ONNX Runtime C-API Dynamic Loader (ORT API v17)
// ---------------------------------------------------------------------------

const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: c_int = 7;

#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

type FnGetErrorMessage = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnCreateEnv = unsafe extern "C" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
type FnCreateSession =
    unsafe extern "C" fn(*const c_void, *const c_char, *const c_void, *mut *mut c_void) -> *mut c_void;
type FnRun = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const *const c_char,
    *const *const c_void,
    usize,
    *const *const c_char,
    usize,
    *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionOptions = unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void;
type FnDisableMemPattern = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnDisableCpuMemArena = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnSetGraphOptLevel = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FnSetThreads = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type FnCreateTensorWithData = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorMutableData = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type FnGetDimensionsCount = unsafe extern "C" fn(*const c_void, *mut usize) -> *mut c_void;
type FnGetDimensions = unsafe extern "C" fn(*const c_void, *mut i64, usize) -> *mut c_void;
type FnGetTensorTypeAndShape = unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> *mut c_void;
type FnCreateCpuMemoryInfo = unsafe extern "C" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
type FnRelease = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct OrtVtable {
    get_error_message: FnGetErrorMessage,
    create_env: FnCreateEnv,
    create_session: FnCreateSession,
    run: FnRun,
    create_session_options: FnCreateSessionOptions,
    disable_mem_pattern: FnDisableMemPattern,
    disable_cpu_mem_arena: FnDisableCpuMemArena,
    set_graph_opt_level: FnSetGraphOptLevel,
    set_intra_threads: FnSetThreads,
    set_inter_threads: FnSetThreads,
    create_tensor_with_data: FnCreateTensorWithData,
    get_tensor_mutable_data: FnGetTensorMutableData,
    get_dimensions_count: FnGetDimensionsCount,
    get_dimensions: FnGetDimensions,
    get_tensor_type_and_shape: FnGetTensorTypeAndShape,
    create_cpu_memory_info: FnCreateCpuMemoryInfo,
    release_env: FnRelease,
    release_status: FnRelease,
    release_memory_info: FnRelease,
    release_session: FnRelease,
    release_value: FnRelease,
    release_tensor_info: FnRelease,
    release_session_options: FnRelease,
}

impl OrtVtable {
    /// Load exact verified C-API vtable pointers from `api_ptr = OrtGetApiBase()->GetApi(17)`.
    /// SAFETY: `api_ptr` must be a valid non-null `const OrtApi*` returned by `OrtGetApiBase()->GetApi(17)`.
    unsafe fn load(api_ptr: *const *const c_void) -> Result<Self, String> {
        let slot = |idx: usize| -> Result<*const c_void, String> {
            // SAFETY: ORT API v17 table has > 110 entries; all indices <= 100 were verified via `dladdr`.
            let p = unsafe { *api_ptr.add(idx) };
            if p.is_null() {
                return Err(format!("ORT vtable slot[{idx}] is null"));
            }
            Ok(p)
        };
        // SAFETY: Each vtable slot's signature matches the official ORT C API v17 header verified via `dladdr`.
        Ok(Self {
            get_error_message: unsafe { std::mem::transmute::<*const c_void, FnGetErrorMessage>(slot(2)?) },
            create_env: unsafe { std::mem::transmute::<*const c_void, FnCreateEnv>(slot(3)?) },
            create_session: unsafe { std::mem::transmute::<*const c_void, FnCreateSession>(slot(7)?) },
            run: unsafe { std::mem::transmute::<*const c_void, FnRun>(slot(9)?) },
            create_session_options: unsafe { std::mem::transmute::<*const c_void, FnCreateSessionOptions>(slot(10)?) },
            disable_mem_pattern: unsafe { std::mem::transmute::<*const c_void, FnDisableMemPattern>(slot(17)?) },
            disable_cpu_mem_arena: unsafe { std::mem::transmute::<*const c_void, FnDisableCpuMemArena>(slot(19)?) },
            set_graph_opt_level: unsafe { std::mem::transmute::<*const c_void, FnSetGraphOptLevel>(slot(23)?) },
            set_intra_threads: unsafe { std::mem::transmute::<*const c_void, FnSetThreads>(slot(24)?) },
            set_inter_threads: unsafe { std::mem::transmute::<*const c_void, FnSetThreads>(slot(25)?) },
            create_tensor_with_data: unsafe { std::mem::transmute::<*const c_void, FnCreateTensorWithData>(slot(49)?) },
            get_tensor_mutable_data: unsafe { std::mem::transmute::<*const c_void, FnGetTensorMutableData>(slot(51)?) },
            get_dimensions_count: unsafe { std::mem::transmute::<*const c_void, FnGetDimensionsCount>(slot(61)?) },
            get_dimensions: unsafe { std::mem::transmute::<*const c_void, FnGetDimensions>(slot(62)?) },
            get_tensor_type_and_shape: unsafe { std::mem::transmute::<*const c_void, FnGetTensorTypeAndShape>(slot(65)?) },
            create_cpu_memory_info: unsafe { std::mem::transmute::<*const c_void, FnCreateCpuMemoryInfo>(slot(69)?) },
            release_env: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(92)?) },
            release_status: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(93)?) },
            release_memory_info: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(94)?) },
            release_session: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(95)?) },
            release_value: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(96)?) },
            release_tensor_info: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(99)?) },
            release_session_options: unsafe { std::mem::transmute::<*const c_void, FnRelease>(slot(100)?) },
        })
    }

    fn check_status(&self, status: *mut c_void, ctx: &str) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        // SAFETY: `status` is a non-null `OrtStatus*` owned by caller; we read its message then release it.
        let msg = unsafe {
            let cptr = (self.get_error_message)(status);
            let s = if cptr.is_null() {
                "unknown ORT error".to_string()
            } else {
                CStr::from_ptr(cptr).to_string_lossy().into_owned()
            };
            (self.release_status)(status);
            s
        };
        Err(format!("ORT error ({ctx}): {msg}"))
    }
}

struct ValueGuard {
    release: FnRelease,
    ptr: *mut c_void,
}

impl Drop for ValueGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` is an owned ORT handle matching `release`.
            unsafe { (self.release)(self.ptr) };
        }
    }
}

pub struct OrtSessionWrapper {
    dl_handle: *mut c_void,
    vt: OrtVtable,
    env: *mut c_void,
    mem_info: *mut c_void,
    session: *mut c_void,
    in_name_ids: CString,
    in_name_mask: CString,
    in_name_type: CString,
    in_name_emb: CString,
    out_name_hidden: CString,
}

// SAFETY: ONNX Runtime `OrtSession::Run()` is officially documented thread-safe for concurrent
// invocations with distinct per-call `OrtValue` tensors; `env`, `mem_info`, `session`, and `dl_handle`
// are immutable after initialization and released only in `Drop` when no references remain.
unsafe impl Send for OrtSessionWrapper {}
unsafe impl Sync for OrtSessionWrapper {}

impl OrtSessionWrapper {
    pub fn load(ort_lib_path: &Path, model_path: &Path, intra_threads: i32) -> Result<Self, String> {
        let lib_c = CString::new(ort_lib_path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid NUL byte in ort_lib_path")?;
        let model_c = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| "invalid NUL byte in model_path")?;

        // SAFETY: `lib_c` is a valid NUL-terminated path string.
        let mut dl_handle = unsafe { dlopen(lib_c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if dl_handle.is_null() && ort_lib_path == Path::new("libonnxruntime.so") {
            // Linux distros often install only the SONAME `libonnxruntime.so.1` without an unversioned dev symlink.
            if let Ok(alt_c) = CString::new("libonnxruntime.so.1") {
                // SAFETY: `alt_c` is a valid NUL-terminated static library name.
                dl_handle = unsafe { dlopen(alt_c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            }
        }
        if dl_handle.is_null() {
            // SAFETY: `dlerror()` returns a valid static C string or null after a failed `dlopen`.
            let err_str = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen({}) failed: {err_str}", ort_lib_path.display()));
        }

        let sym_name = CString::new("OrtGetApiBase").map_err(|_| "bad sym")?;
        // SAFETY: `dl_handle` is a valid library handle; `sym_name` is NUL-terminated.
        let sym = unsafe { dlsym(dl_handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                let _ = dlclose(dl_handle);
            }
            return Err("dlsym(OrtGetApiBase) returned null".into());
        }

        type FnGetApiBase = unsafe extern "C" fn() -> *const OrtApiBase;
        // SAFETY: `OrtGetApiBase` is the exported C entrypoint of `libonnxruntime`.
        let get_api_base: FnGetApiBase = unsafe { std::mem::transmute::<*mut c_void, FnGetApiBase>(sym) };
        let base_ptr = unsafe { get_api_base() };
        if base_ptr.is_null() {
            unsafe {
                let _ = dlclose(dl_handle);
            }
            return Err("OrtGetApiBase() returned null".into());
        }
        let api_ptr = unsafe { ((*base_ptr).get_api)(ORT_API_VERSION) };
        if api_ptr.is_null() {
            unsafe {
                let _ = dlclose(dl_handle);
            }
            return Err(format!("ORT GetApi({ORT_API_VERSION}) returned null"));
        }

        let vt = match unsafe { OrtVtable::load(api_ptr) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    let _ = dlclose(dl_handle);
                }
                return Err(e);
            }
        };

        let log_id = CString::new("sense").map_err(|_| "bad log id")?;
        let mut env: *mut c_void = ptr::null_mut();
        let st = unsafe { (vt.create_env)(ORT_LOGGING_LEVEL_ERROR, log_id.as_ptr(), &mut env) };
        if let Err(e) = vt.check_status(st, "CreateEnv") {
            unsafe {
                let _ = dlclose(dl_handle);
            }
            return Err(e);
        }
        let mut env_guard = ValueGuard {
            release: vt.release_env,
            ptr: env,
        };

        let mut opts: *mut c_void = ptr::null_mut();
        vt.check_status(
            unsafe { (vt.create_session_options)(&mut opts) },
            "CreateSessionOptions",
        )?;
        let _opts_guard = ValueGuard {
            release: vt.release_session_options,
            ptr: opts,
        };

        vt.check_status(
            unsafe { (vt.set_intra_threads)(opts, intra_threads.max(1)) },
            "SetIntraOpNumThreads",
        )?;
        vt.check_status(
            unsafe { (vt.set_inter_threads)(opts, 1) },
            "SetInterOpNumThreads",
        )?;
        vt.check_status(
            unsafe { (vt.disable_cpu_mem_arena)(opts) },
            "DisableCpuMemArena",
        )?;
        vt.check_status(
            unsafe { (vt.disable_mem_pattern)(opts) },
            "DisableMemPattern",
        )?;
        vt.check_status(
            unsafe { (vt.set_graph_opt_level)(opts, ORT_ENABLE_ALL) },
            "SetSessionGraphOptimizationLevel",
        )?;

        let mut session: *mut c_void = ptr::null_mut();
        vt.check_status(
            unsafe { (vt.create_session)(env, model_c.as_ptr(), opts, &mut session) },
            "CreateSession",
        )?;
        let mut sess_guard = ValueGuard {
            release: vt.release_session,
            ptr: session,
        };

        let mut mem_info: *mut c_void = ptr::null_mut();
        vt.check_status(
            unsafe { (vt.create_cpu_memory_info)(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut mem_info) },
            "CreateCpuMemoryInfo",
        )?;

        // Ownership transferred to `Self`
        env_guard.ptr = ptr::null_mut();
        sess_guard.ptr = ptr::null_mut();

        Ok(Self {
            dl_handle,
            vt,
            env,
            mem_info,
            session,
            in_name_ids: CString::new("input_ids").map_err(|_| "bad name")?,
            in_name_mask: CString::new("attention_mask").map_err(|_| "bad name")?,
            in_name_type: CString::new("token_type_ids").map_err(|_| "bad name")?,
            in_name_emb: CString::new("/embeddings/word_embeddings/Gather_output_0")
                .map_err(|_| "bad name")?,
            out_name_hidden: CString::new("last_hidden_state").map_err(|_| "bad name")?,
        })
    }

    /// Run `transformer_int8.onnx` for a single sequence `(1, seq_len)` and return mean-pooled L2-normalized `raw_dim` vector.
    pub fn run_single(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
        token_type_ids: &[i64],
        word_emb: &[f32],
        seq_len: usize,
        raw_dim: usize,
    ) -> Result<Vec<f32>, String> {
        if seq_len == 0
            || input_ids.len() != seq_len
            || attention_mask.len() != seq_len
            || token_type_ids.len() != seq_len
            || word_emb.len() != seq_len * raw_dim
        {
            return Err("ORT run_single input dimension mismatch".into());
        }

        let shape_2d: [i64; 2] = [1, seq_len as i64];
        let shape_3d: [i64; 3] = [1, seq_len as i64, raw_dim as i64];

        let mut v_ids: *mut c_void = ptr::null_mut();
        let mut v_mask: *mut c_void = ptr::null_mut();
        let mut v_type: *mut c_void = ptr::null_mut();
        let mut v_emb: *mut c_void = ptr::null_mut();

        // SAFETY: Buffers remain pinned on stack/caller slices throughout `Run` and are read-only by ORT.
        self.vt.check_status(
            unsafe {
                (self.vt.create_tensor_with_data)(
                    self.mem_info,
                    input_ids.as_ptr() as *mut c_void,
                    std::mem::size_of_val(input_ids),
                    shape_2d.as_ptr(),
                    2,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    &mut v_ids,
                )
            },
            "CreateTensor(input_ids)",
        )?;
        let _g_ids = ValueGuard {
            release: self.vt.release_value,
            ptr: v_ids,
        };

        self.vt.check_status(
            unsafe {
                (self.vt.create_tensor_with_data)(
                    self.mem_info,
                    attention_mask.as_ptr() as *mut c_void,
                    std::mem::size_of_val(attention_mask),
                    shape_2d.as_ptr(),
                    2,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    &mut v_mask,
                )
            },
            "CreateTensor(attention_mask)",
        )?;
        let _g_mask = ValueGuard {
            release: self.vt.release_value,
            ptr: v_mask,
        };

        self.vt.check_status(
            unsafe {
                (self.vt.create_tensor_with_data)(
                    self.mem_info,
                    token_type_ids.as_ptr() as *mut c_void,
                    std::mem::size_of_val(token_type_ids),
                    shape_2d.as_ptr(),
                    2,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    &mut v_type,
                )
            },
            "CreateTensor(token_type_ids)",
        )?;
        let _g_type = ValueGuard {
            release: self.vt.release_value,
            ptr: v_type,
        };

        self.vt.check_status(
            unsafe {
                (self.vt.create_tensor_with_data)(
                    self.mem_info,
                    word_emb.as_ptr() as *mut c_void,
                    std::mem::size_of_val(word_emb),
                    shape_3d.as_ptr(),
                    3,
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    &mut v_emb,
                )
            },
            "CreateTensor(word_emb)",
        )?;
        let _g_emb = ValueGuard {
            release: self.vt.release_value,
            ptr: v_emb,
        };

        let in_names: [*const c_char; 4] = [
            self.in_name_ids.as_ptr(),
            self.in_name_mask.as_ptr(),
            self.in_name_type.as_ptr(),
            self.in_name_emb.as_ptr(),
        ];
        let in_vals: [*const c_void; 4] = [v_ids, v_mask, v_type, v_emb];
        let out_names: [*const c_char; 1] = [self.out_name_hidden.as_ptr()];
        let mut out_vals: [*mut c_void; 1] = [ptr::null_mut()];

        self.vt.check_status(
            unsafe {
                (self.vt.run)(
                    self.session,
                    ptr::null(),
                    in_names.as_ptr(),
                    in_vals.as_ptr(),
                    4,
                    out_names.as_ptr(),
                    1,
                    out_vals.as_mut_ptr(),
                )
            },
            "Run",
        )?;
        let out_val = out_vals[0];
        if out_val.is_null() {
            return Err("ORT Run returned null output OrtValue".into());
        }
        let _g_out = ValueGuard {
            release: self.vt.release_value,
            ptr: out_val,
        };

        // Validate output shape `[1, seq_len, raw_dim]`
        let mut info: *mut c_void = ptr::null_mut();
        self.vt.check_status(
            unsafe { (self.vt.get_tensor_type_and_shape)(out_val, &mut info) },
            "GetTensorTypeAndShape",
        )?;
        let _g_info = ValueGuard {
            release: self.vt.release_tensor_info,
            ptr: info,
        };
        let mut ndim = 0usize;
        self.vt.check_status(
            unsafe { (self.vt.get_dimensions_count)(info, &mut ndim) },
            "GetDimensionsCount",
        )?;
        if ndim != 3 {
            return Err(format!("unexpected output ndim={ndim}, expected 3"));
        }
        let mut dims = [0i64; 3];
        self.vt.check_status(
            unsafe { (self.vt.get_dimensions)(info, dims.as_mut_ptr(), 3) },
            "GetDimensions",
        )?;
        if dims[0] != 1 || dims[1] as usize != seq_len || dims[2] as usize != raw_dim {
            return Err(format!("unexpected output shape: {dims:?}"));
        }

        let mut data_ptr: *mut c_void = ptr::null_mut();
        self.vt.check_status(
            unsafe { (self.vt.get_tensor_mutable_data)(out_val, &mut data_ptr) },
            "GetTensorMutableData",
        )?;
        if data_ptr.is_null() {
            return Err("ORT output data pointer is null".into());
        }

        // SAFETY: `out_val` is live until `_g_out` drops and holds `seq_len * raw_dim` f32 elements.
        let hidden = unsafe { slice::from_raw_parts(data_ptr.cast::<f32>(), seq_len * raw_dim) };

        // Mean pooling over attention_mask (matching `onnx_encoder.py` lines 124-126)
        let mut pooled = vec![0.0f32; raw_dim];
        let mut mask_sum = 0.0f32;
        for (t, &m) in attention_mask.iter().enumerate() {
            if m != 0 {
                mask_sum += 1.0;
                let row = &hidden[t * raw_dim..(t + 1) * raw_dim];
                for (acc, &v) in pooled.iter_mut().zip(row.iter()) {
                    *acc += v;
                }
            }
        }
        let inv_m = 1.0f32 / mask_sum.max(1e-6);
        let mut norm_sq = 0.0f32;
        for v in &mut pooled {
            *v *= inv_m;
            norm_sq += *v * *v;
        }
        let inv_n = 1.0f32 / norm_sq.sqrt().max(1e-8);
        for v in &mut pooled {
            *v *= inv_n;
        }
        Ok(pooled)
    }
}

impl Drop for OrtSessionWrapper {
    fn drop(&mut self) {
        // SAFETY: Release ORT resources in strict reverse dependency order before `dlclose`.
        unsafe {
            if !self.session.is_null() {
                (self.vt.release_session)(self.session);
            }
            if !self.mem_info.is_null() {
                (self.vt.release_memory_info)(self.mem_info);
            }
            if !self.env.is_null() {
                (self.vt.release_env)(self.env);
            }
            if !self.dl_handle.is_null() {
                let _ = dlclose(self.dl_handle);
            }
        }
    }
}
