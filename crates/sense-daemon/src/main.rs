//! `sense` (v1.1.5) - Unified Pure-Rust AI agent memory binary.
//!
//! Strictly `#![deny(unsafe_code)]` everywhere except isolated `ort_ffi.rs`, zero external Cargo deps,
//! zero `.unwrap()`/`.expect()`/`panic!()`, and zero Python in the runtime.
//!
//! Subcommands:
//!   - `sense daemon [--state-dir DIR] [--socket-path SOCK] [--http-addr HOST:PORT] [--api-key KEY]
//!                   [--budget-bytes N] [--max-hot-namespaces N] [--encoder-mode onnx|byo]
//!                   [--online-adapt] [--model-dir DIR] [--sbit FILE] [--sproj FILE] [--ort-lib FILE] [--threads N]`
//!   - `sense mcp [--state-dir DIR] [--socket-path SOCK] [--budget-bytes N] [--namespace NS]
//!                [--encoder-mode onnx|byo] [--model-dir DIR] [--sbit FILE] [--sproj FILE]`
//!     (Auto-starts `current_exe() daemon ...`, zero Python, zero `.venv`.)
//!   - `sense hook session-start [--state-dir DIR] [--socket-path SOCK]` (< 3 ms, strict fail-open `{}`)
//!   - `sense compact` (reads JSON from stdin, runs 1ms zero-LLM `sense_compact`, writes JSON to stdout)
//!   - `sense status [--state-dir DIR] [--socket-path SOCK]`
//!   - `sense encode-debug [--model-dir DIR] [--sproj FILE]` (for automated encoder parity verification)

#![deny(unsafe_code)]

mod encoder;
mod json;
mod ort_ffi;
mod server;
#[cfg(test)]
mod tests_r9;
mod tokenizer;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Seek, SeekFrom, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use sense_core::controller::TernaryController;
use sense_core::features::CausalFeatureBuilder;
use sense_core::storage::normalize_namespace;

use crate::encoder::NativeEncoder;
use crate::json::{JsonVal, parse_json};
use crate::server::{DaemonConfig, VERSION, compact_json_params, run_daemon};

const MAX_HOOK_CHARS: usize = 900;

fn default_state_dir() -> PathBuf {
    if let Ok(v) = env::var("SENSE_STATE_DIR")
        && !v.trim().is_empty()
    {
        return expand_tilde(&v);
    }
    if let Ok(xdg) = env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return expand_tilde(&xdg).join("sense-memory");
    }
    if let Ok(home) = env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".local/share/sense-memory");
    }
    PathBuf::from("/tmp/sense-memory")
}

fn default_socket_path(state_dir: &Path) -> PathBuf {
    let direct = state_dir.join("sense.sock");
    if direct.to_string_lossy().len() <= 96 {
        direct
    } else {
        let h = sense_core::wal::fnv1a_64(state_dir.to_string_lossy().as_bytes());
        PathBuf::from(format!("/tmp/sense_{h:016x}.sock"))
    }
}

fn expand_tilde(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(s)
}

fn detect_namespace_from_cwd(cwd: &Path) -> String {
    let resolved = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let mut cur: Option<&Path> = Some(resolved.as_path());
    while let Some(dir) = cur {
        if dir.join(".git").exists()
            && let Some(name) = dir.file_name().and_then(|n| n.to_str())
        {
            return normalize_namespace(Some(name));
        }
        cur = dir.parent();
    }
    "global".to_string()
}

fn locate_asset(rel_paths: &[&str]) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        while let Some(d) = cur {
            roots.push(d.to_path_buf());
            cur = d.parent();
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        while let Some(d) = cur {
            roots.push(d.to_path_buf());
            cur = d.parent();
        }
    }
    for root in &roots {
        for rel in rel_paths {
            let cand = root.join(rel);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn default_model_assets() -> (PathBuf, PathBuf, PathBuf) {
    let model_dir = if let Ok(v) = env::var("SENSE_MODEL_DIR")
        && !v.trim().is_empty()
    {
        expand_tilde(&v)
    } else {
        let state_model = default_state_dir().join("models/multilingual-e5-small-onnx");
        if state_model.exists() {
            state_model
        } else {
            locate_asset(&["models/multilingual-e5-small-onnx"]).unwrap_or(state_model)
        }
    };

    let sbit = locate_asset(&[
        "python/sense_mcp/assets/multilingual_controller.sbit",
        "models/senior_multilingual_559b.sbit",
        "models/multilingual_controller.sbit",
    ])
    .unwrap_or_else(|| PathBuf::from("python/sense_mcp/assets/multilingual_controller.sbit"));

    let sproj = locate_asset(&[
        "python/sense_mcp/assets/multilingual_projector_128d.sproj",
        "models/multilingual_projector_128d.sproj",
    ])
    .unwrap_or_else(|| PathBuf::from("python/sense_mcp/assets/multilingual_projector_128d.sproj"));

    (model_dir, sbit, sproj)
}

// ---------------------------------------------------------------------------
// Subcommand: `sense daemon`
// ---------------------------------------------------------------------------

fn cmd_daemon(args: &[String]) {
    let (mut model_dir, mut sbit_path, mut sproj_path) = default_model_assets();
    let mut state_dir = default_state_dir();
    let mut socket_path: Option<PathBuf> = None;
    let mut http_addr: Option<String> = None;
    let mut api_key: Option<String> = env::var("SENSE_API_KEY").ok().filter(|s| !s.is_empty());
    let mut budget_bytes: usize = 32768;
    let mut d_k: usize = 128;
    let mut max_hot_namespaces: usize = 512;
    let mut flush_interval_ms: u64 = 500;
    let mut workers: usize = 16;
    let mut intra_threads: i32 = 1;
    let mut encoder_mode = String::from("onnx");
    let mut sbit_explicit = false;
    let mut ort_lib: Option<PathBuf> = None;
    let mut sync_wal_on_write = false;
    let mut online_adapt = false;
    let mut min_score: Option<f32> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: sense daemon [--state-dir DIR] [--socket-path SOCK] [--http-addr HOST:PORT] [--api-key KEY] [--budget-bytes N] [--d-k 128|384] [--max-hot-namespaces N] [--flush-interval-ms N] [--workers N] [--threads N] [--encoder-mode onnx|byo] [--model-dir DIR] [--sbit FILE] [--sproj FILE] [--ort-lib FILE] [--sync-wal] [--online-adapt] [--min-score F]"
                );
                return;
            }
            "--state-dir" => {
                state_dir = expand_tilde(require_arg(args, i, "daemon"));
                i += 2;
            }
            "--socket-path" => {
                socket_path = Some(expand_tilde(require_arg(args, i, "daemon")));
                i += 2;
            }
            "--http-addr" => {
                http_addr = Some(require_arg(args, i, "daemon").to_string());
                i += 2;
            }
            "--api-key" => {
                api_key = Some(require_arg(args, i, "daemon").to_string());
                i += 2;
            }
            "--budget-bytes" => {
                let raw = require_arg(args, i, "daemon");
                budget_bytes = parse_flag_val(raw, "--budget-bytes", "daemon");
                i += 2;
            }
            "--d-k" => {
                let raw = require_arg(args, i, "daemon");
                d_k = parse_flag_val(raw, "--d-k", "daemon");
                i += 2;
            }
            "--max-hot-namespaces" => {
                let raw = require_arg(args, i, "daemon");
                max_hot_namespaces = parse_flag_val(raw, "--max-hot-namespaces", "daemon");
                i += 2;
            }
            "--flush-interval-ms" => {
                let raw = require_arg(args, i, "daemon");
                flush_interval_ms = parse_flag_val(raw, "--flush-interval-ms", "daemon");
                i += 2;
            }
            "--workers" => {
                let raw = require_arg(args, i, "daemon");
                workers = parse_flag_val(raw, "--workers", "daemon");
                i += 2;
            }
            "--threads" => {
                let raw = require_arg(args, i, "daemon");
                let v: i32 = parse_flag_val(raw, "--threads", "daemon");
                intra_threads = v.max(1);
                i += 2;
            }
            "--encoder-mode" => {
                encoder_mode = require_arg(args, i, "daemon").to_ascii_lowercase();
                i += 2;
            }
            "--model-dir" => {
                model_dir = expand_tilde(require_arg(args, i, "daemon"));
                i += 2;
            }
            "--sbit" => {
                sbit_path = expand_tilde(require_arg(args, i, "daemon"));
                sbit_explicit = true;
                i += 2;
            }
            "--sproj" => {
                sproj_path = expand_tilde(require_arg(args, i, "daemon"));
                i += 2;
            }
            "--ort-lib" => {
                ort_lib = Some(expand_tilde(require_arg(args, i, "daemon")));
                i += 2;
            }
            "--sync-wal" => {
                sync_wal_on_write = true;
                i += 1;
            }
            "--online-adapt" => {
                online_adapt = true;
                i += 1;
            }
            "--min-score" => {
                let raw = require_arg(args, i, "daemon");
                let v: f32 = parse_flag_val(raw, "--min-score", "daemon");
                if !v.is_finite() {
                    eprintln!("sense daemon: --min-score must be finite, got {raw}");
                    std::process::exit(2);
                }
                min_score = Some(v);
                i += 2;
            }
            other => {
                eprintln!("sense daemon: unknown argument '{other}' (try `sense daemon --help`)");
                std::process::exit(2);
            }
        }
    }

    let is_byo = encoder_mode == "byo" || encoder_mode == "byo-vector";
    let controller = if (!is_byo || sbit_explicit) && sbit_path.exists() {
        fs::read(&sbit_path)
            .ok()
            .and_then(|b| TernaryController::from_sbit_bytes(&b).ok())
    } else if is_byo && online_adapt {
        Some(TernaryController::new_byo_prior())
    } else {
        None
    };

    let encoder = if is_byo {
        NativeEncoder::byo(d_k)
    } else {
        match NativeEncoder::load_onnx(
            &model_dir,
            Some(&sproj_path),
            ort_lib.as_deref(),
            d_k,
            intra_threads,
        ) {
            Ok(enc) => enc,
            Err(e) => {
                eprintln!("sense daemon failed to load ONNX encoder: {e}");
                std::process::exit(1);
            }
        }
    };

    let sock = socket_path.unwrap_or_else(|| default_socket_path(&state_dir));
    let cfg = DaemonConfig {
        state_dir,
        socket_path: sock,
        http_addr,
        api_key,
        budget_bytes,
        d_k,
        max_hot_namespaces,
        flush_interval_ms,
        workers,
        sync_wal_on_write,
        online_adapt,
        min_score,
    };

    if let Err(e) = run_daemon(cfg, controller, encoder) {
        eprintln!("sense daemon error: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Subcommand: `sense mcp` (Zero-Python! Auto-starts `current_exe() daemon`)
// ---------------------------------------------------------------------------

struct PureRustDaemonClient {
    state_dir: PathBuf,
    socket_path: PathBuf,
    budget_bytes: usize,
    d_k: usize,
    min_score: Option<f32>,
    encoder_mode: String,
    model_dir: PathBuf,
    sbit_path: PathBuf,
    sproj_path: PathBuf,
    ort_lib: Option<PathBuf>,
    stream: Option<BufReader<UnixStream>>,
}

fn read_last_nonempty_line_from(path: &Path, start_offset: u64) -> Option<String> {
    let mut f = fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if start_offset > 0 && start_offset < len {
        let _ = f.seek(SeekFrom::Start(start_offset));
    }
    let mut buf = String::new();
    let _ = f.take(16 * 1024).read_to_string(&mut buf);
    let last_tail = buf
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(String::from);
    if last_tail.is_some() || start_offset == 0 {
        return last_tail;
    }
    let full = fs::read_to_string(path).ok()?;
    full.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(String::from)
}

impl PureRustDaemonClient {
    fn connect(&mut self) -> bool {
        self.stream = None;
        if !self.socket_path.exists() {
            return false;
        }
        match UnixStream::connect(&self.socket_path) {
            Ok(s) => {
                let _ = s.set_read_timeout(Some(Duration::from_secs(15)));
                let _ = s.set_write_timeout(Some(Duration::from_secs(15)));
                self.stream = Some(BufReader::new(s));
                true
            }
            Err(_) => false,
        }
    }

    fn ensure_daemon_running(&mut self) -> Result<(), String> {
        if self.connect() {
            return Ok(());
        }
        let _ = fs::create_dir_all(&self.state_dir);
        let lock_path = self.state_dir.join("autostart.lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("failed to open autostart lock: {e}"))?;
        lock_file
            .lock()
            .map_err(|e| format!("failed to lock autostart.lock: {e}"))?;

        if self.connect() {
            return Ok(());
        }

        let log_path = self.state_dir.join("daemon.log");
        let log_start_len = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
        let log_out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("failed to open daemon.log: {e}"))?;
        let log_err = log_out
            .try_clone()
            .map_err(|e| format!("failed to clone daemon.log fd: {e}"))?;

        let self_exe =
            env::current_exe().map_err(|e| format!("failed to resolve current_exe: {e}"))?;

        let mut cmd = Command::new(self_exe);
        cmd.arg("daemon")
            .arg("--state-dir")
            .arg(&self.state_dir)
            .arg("--socket-path")
            .arg(&self.socket_path)
            .arg("--budget-bytes")
            .arg(self.budget_bytes.to_string())
            .arg("--d-k")
            .arg(self.d_k.to_string())
            .arg("--encoder-mode")
            .arg(&self.encoder_mode)
            .arg("--model-dir")
            .arg(&self.model_dir)
            .arg("--sbit")
            .arg(&self.sbit_path)
            .arg("--sproj")
            .arg(&self.sproj_path)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err));

        if let Some(ms) = self.min_score {
            cmd.arg("--min-score").arg(ms.to_string());
        }
        if let Some(ref ol) = self.ort_lib {
            cmd.arg("--ort-lib").arg(ol);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn pure-rust sense daemon: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if self.connect() {
                return Ok(());
            }
            match child.try_wait() {
                Ok(Some(status)) => {
                    // Wait a tiny moment for stderr flush to land in daemon.log if empty.
                    let detail = read_last_nonempty_line_from(&log_path, log_start_len)
                        .map(|l| format!(": {l}"))
                        .unwrap_or_default();
                    return Err(format!(
                        "sense daemon exited immediately ({status}){detail} (see {})",
                        log_path.display()
                    ));
                }
                Ok(None) => {}
                Err(e) => {
                    return Err(format!("failed to poll sense daemon child: {e}"));
                }
            }
            thread::sleep(Duration::from_millis(15));
        }
        Err(format!(
            "sense daemon failed to start within 12s (see {})",
            log_path.display()
        ))
    }

    fn request(&mut self, op: &str, params: JsonVal) -> Result<JsonVal, String> {
        let req_obj = JsonVal::Obj(vec![
            ("op".into(), JsonVal::Str(op.to_string())),
            ("params".into(), params),
        ]);
        let mut wire = req_obj.to_json_string();
        wire.push('\n');
        let bytes = wire.as_bytes();

        let mut last_err = String::from("connection error");
        for attempt in 0..6u64 {
            if self.stream.is_none()
                && let Err(e) = self.ensure_daemon_running()
            {
                if e.contains("exited immediately") {
                    return Err(e);
                }
                last_err = e;
                thread::sleep(Duration::from_millis(40 * (attempt + 1)));
                continue;
            }
            let send_recv = if let Some(ref mut reader) = self.stream {
                if let Err(e) = reader.get_mut().write_all(bytes) {
                    Err(format!("write failed: {e}"))
                } else {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) => Err("EOF from sense daemon".to_string()),
                        Ok(_) => parse_json(line.trim()),
                        Err(e) => Err(format!("read failed: {e}")),
                    }
                }
            } else {
                Err("disconnected".to_string())
            };
            match send_recv {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    last_err = e;
                    self.stream = None;
                    thread::sleep(Duration::from_millis(40 * (attempt + 1)));
                    let _ = self.ensure_daemon_running();
                }
            }
        }
        Err(format!("sense daemon RPC failed after retries: {last_err}"))
    }
}

const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"sense_write","description":"Write a fact or invariant into SENSE v1.1.5 Pure-Rust 3-mode bi-temporal memory (LOCK / BitPointer / EVICT) under strict per-namespace byte budget.","inputSchema":{"type":"object","properties":{"text":{"type":"string"},"fact_id":{"type":"string"},"namespace":{"type":"string"},"recoverability":{"type":"string","enum":["irreversible","cheap","tool"],"default":"irreversible"},"tags":{"type":"array","items":{"type":"string"},"default":[]},"source_ref":{"type":"string","default":""},"auto_supersede":{"type":"boolean","default":false},"supersedes_fact_id":{"type":"string"}},"required":["text"]}},{"name":"sense_delete","description":"Delete a fact by fact_id from namespace memory (L1/L2, BM25, MicroGraph, tags) and append a WAL tombstone.","inputSchema":{"type":"object","properties":{"fact_id":{"type":"string"},"namespace":{"type":"string"}},"required":["fact_id"]}},{"name":"sense_query","description":"Query SENSE v1.1.5 memory via Pure-Rust Hybrid BM25+RRF + 2-Hop CSR Micro-Graph + Two-Tier L1/L2 SIMD, with optional bi-temporal as_of/include_history and min_score ABSTAIN threshold.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"namespace":{"type":"string"},"include_global":{"type":"boolean","default":true},"hybrid":{"type":"boolean","default":true},"enable_graph_hop":{"type":"boolean","default":true},"as_of":{"type":"integer"},"include_history":{"type":"boolean","default":false},"top_k":{"type":"integer","default":5,"minimum":1,"maximum":20},"min_score":{"type":"number"}},"required":["query"]}},{"name":"sense_stats","description":"Report byte usage, LOCK/PTR counts, Hot/Cold LRU stats, WAL stats, SIMD backend, and daemon RSS.","inputSchema":{"type":"object","properties":{"namespace":{"type":"string"}}}},{"name":"sense_snapshot","description":"Atomically flush SSNP v3 bi-temporal snapshot(s) + SWAL v1 to disk.","inputSchema":{"type":"object","properties":{"namespace":{"type":"string"},"compact_wal":{"type":"boolean","default":false}}}},{"name":"sense_namespaces","description":"List all known memory namespaces (hot & cold) with LOCK/PTR counts and byte utilization.","inputSchema":{"type":"object","properties":{}}},{"name":"sense_compact","description":"1ms Zero-LLM turn-level context compactor (KEEP_VERBATIM / POINTERIZE / DROP + ChangeGuard) guaranteeing out_tokens <= target_token_budget.","inputSchema":{"type":"object","properties":{"turns":{"type":"array","items":{"type":"object"}},"target_token_budget":{"type":"integer","default":4000,"minimum":64},"keep_recent_turns":{"type":"integer","default":6,"minimum":0},"enable_change_guard":{"type":"boolean","default":true},"enable_pointerize":{"type":"boolean","default":true}},"required":["turns"]}}]}"#;

fn rpc_error(id: JsonVal, code: i64, msg: &str) -> JsonVal {
    JsonVal::Obj(vec![
        ("jsonrpc".into(), JsonVal::Str("2.0".into())),
        ("id".into(), id),
        (
            "error".into(),
            JsonVal::Obj(vec![
                ("code".into(), JsonVal::Int(code)),
                ("message".into(), JsonVal::Str(msg.to_string())),
            ]),
        ),
    ])
}

fn rpc_ok(id: JsonVal, result: JsonVal) -> JsonVal {
    JsonVal::Obj(vec![
        ("jsonrpc".into(), JsonVal::Str("2.0".into())),
        ("id".into(), id),
        ("result".into(), result),
    ])
}

fn handle_mcp_request(
    client: &mut PureRustDaemonClient,
    default_ns: &str,
    req: &JsonVal,
) -> Option<JsonVal> {
    if !matches!(req, JsonVal::Obj(_)) {
        return Some(rpc_error(JsonVal::Null, -32600, "Invalid Request: expected object"));
    }
    let method = req.obj_get("method").and_then(JsonVal::as_str).unwrap_or("");
    let req_id_opt = req.obj_get("id").cloned();
    let req_id = req_id_opt.clone().unwrap_or(JsonVal::Null);
    let params = match req.obj_get("params") {
        None | Some(JsonVal::Null) => JsonVal::Obj(Vec::new()),
        Some(v @ JsonVal::Obj(_)) => v.clone(),
        Some(_) => return Some(rpc_error(req_id, -32602, "Invalid params: expected object")),
    };

    match method {
        "notifications/initialized" => None,
        "initialize" => Some(rpc_ok(
            req_id,
            JsonVal::Obj(vec![
                ("protocolVersion".into(), JsonVal::Str("2024-11-05".into())),
                (
                    "capabilities".into(),
                    JsonVal::Obj(vec![("tools".into(), JsonVal::Obj(Vec::new()))]),
                ),
                (
                    "serverInfo".into(),
                    JsonVal::Obj(vec![
                        ("name".into(), JsonVal::Str("sense-memory".into())),
                        ("version".into(), JsonVal::Str(VERSION.into())),
                    ]),
                ),
            ]),
        )),
        "ping" => Some(rpc_ok(req_id, JsonVal::Obj(Vec::new()))),
        "tools/list" => {
            let parsed = parse_json(TOOLS_LIST_JSON).unwrap_or_else(|_| JsonVal::Obj(Vec::new()));
            Some(rpc_ok(req_id, parsed))
        }
        "tools/call" => {
            let name = params.obj_get("name").and_then(JsonVal::as_str).unwrap_or("");
            let mut args = match params.obj_get("arguments") {
                None | Some(JsonVal::Null) => JsonVal::Obj(Vec::new()),
                Some(v @ JsonVal::Obj(_)) => v.clone(),
                Some(_) => return Some(rpc_error(req_id, -32602, "Invalid tool arguments")),
            };

            let (op, call_params) = match name {
                "sense_write" => {
                    if args.obj_get("text").is_none() {
                        return Some(rpc_error(req_id, -32602, "sense_write requires 'text'"));
                    }
                    if args.obj_get("namespace").is_none() {
                        args.obj_set("namespace", JsonVal::Str(default_ns.to_string()));
                    }
                    ("write", args)
                }
                "sense_delete" => {
                    if args.obj_get("fact_id").is_none() {
                        return Some(rpc_error(req_id, -32602, "sense_delete requires 'fact_id'"));
                    }
                    if args.obj_get("namespace").is_none() {
                        args.obj_set("namespace", JsonVal::Str(default_ns.to_string()));
                    }
                    ("delete", args)
                }
                "sense_query" => {
                    if args.obj_get("query").is_none() {
                        if let Some(q) = args.obj_get("question").cloned() {
                            args.obj_set("query", q);
                        } else {
                            return Some(rpc_error(req_id, -32602, "sense_query requires 'query'"));
                        }
                    }
                    if args.obj_get("namespace").is_none() {
                        args.obj_set("namespace", JsonVal::Str(default_ns.to_string()));
                    }
                    ("query", args)
                }
                "sense_stats" => ("stats", args),
                "sense_snapshot" => ("snapshot", args),
                "sense_namespaces" => ("namespaces", JsonVal::Obj(Vec::new())),
                "sense_compact" => {
                    if args.obj_get("turns").is_none() {
                        return Some(rpc_error(req_id, -32602, "sense_compact requires 'turns'"));
                    }
                    ("compact", args)
                }
                _ => return Some(rpc_error(req_id, -32601, &format!("Unknown tool: {name}"))),
            };

            match client.request(op, call_params) {
                Ok(dresp) => {
                    if dresp.obj_get("ok").and_then(JsonVal::as_bool) != Some(true) {
                        let err_obj = dresp.obj_get("error").cloned().unwrap_or_else(|| {
                            JsonVal::Obj(vec![
                                ("code".into(), JsonVal::Int(-32000)),
                                ("message".into(), JsonVal::Str("daemon error".into())),
                            ])
                        });
                        return Some(JsonVal::Obj(vec![
                            ("jsonrpc".into(), JsonVal::Str("2.0".into())),
                            ("id".into(), req_id),
                            ("error".into(), err_obj),
                        ]));
                    }
                    let res_str = dresp
                        .obj_get("result")
                        .map(JsonVal::to_json_string)
                        .unwrap_or_else(|| "{}".to_string());
                    let content = JsonVal::Obj(vec![(
                        "content".into(),
                        JsonVal::Arr(vec![JsonVal::Obj(vec![
                            ("type".into(), JsonVal::Str("text".into())),
                            ("text".into(), JsonVal::Str(res_str)),
                        ])]),
                    )]);
                    Some(rpc_ok(req_id, content))
                }
                Err(e) => Some(rpc_error(req_id, -32000, &e)),
            }
        }
        _ => {
            req_id_opt?;
            Some(rpc_error(req_id, -32601, &format!("Method not found: {method}")))
        }
    }
}

fn cmd_mcp(args: &[String]) {
    let (mut model_dir, mut sbit_path, mut sproj_path) = default_model_assets();
    let mut state_dir = default_state_dir();
    let mut socket_path: Option<PathBuf> = None;
    let mut budget_bytes: usize = 32768;
    let mut d_k: usize = 128;
    let mut min_score: Option<f32> = None;
    let mut ns_override: Option<String> = None;
    let mut encoder_mode = env::var("SENSE_ENCODER_MODE").unwrap_or_else(|_| "onnx".to_string());
    let mut _sbit_explicit = false;
    let mut ort_lib: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "Usage: sense mcp [--state-dir DIR] [--socket-path SOCK] [--budget-bytes N] [--d-k 128|384] [--min-score F] [--namespace NS] [--encoder-mode onnx|byo] [--model-dir DIR] [--sbit FILE] [--sproj FILE] [--ort-lib FILE]"
                );
                return;
            }
            "--state-dir" => {
                state_dir = expand_tilde(require_arg(args, i, "mcp"));
                i += 2;
            }
            "--socket-path" => {
                socket_path = Some(expand_tilde(require_arg(args, i, "mcp")));
                i += 2;
            }
            "--budget-bytes" => {
                let raw = require_arg(args, i, "mcp");
                budget_bytes = parse_flag_val(raw, "--budget-bytes", "mcp");
                i += 2;
            }
            "--d-k" => {
                let raw = require_arg(args, i, "mcp");
                d_k = parse_flag_val(raw, "--d-k", "mcp");
                i += 2;
            }
            "--min-score" => {
                let raw = require_arg(args, i, "mcp");
                let v: f32 = parse_flag_val(raw, "--min-score", "mcp");
                if !v.is_finite() {
                    eprintln!("sense mcp: --min-score must be finite, got {raw}");
                    std::process::exit(2);
                }
                min_score = Some(v);
                i += 2;
            }
            "--namespace" => {
                ns_override = Some(normalize_namespace(Some(require_arg(args, i, "mcp"))));
                i += 2;
            }
            "--encoder-mode" => {
                encoder_mode = require_arg(args, i, "mcp").to_ascii_lowercase();
                i += 2;
            }
            "--model-dir" => {
                model_dir = expand_tilde(require_arg(args, i, "mcp"));
                i += 2;
            }
            "--sbit" => {
                sbit_path = expand_tilde(require_arg(args, i, "mcp"));
                _sbit_explicit = true;
                i += 2;
            }
            "--sproj" => {
                sproj_path = expand_tilde(require_arg(args, i, "mcp"));
                i += 2;
            }
            "--ort-lib" => {
                ort_lib = Some(expand_tilde(require_arg(args, i, "mcp")));
                i += 2;
            }
            other => {
                eprintln!("sense mcp: unknown argument '{other}' (try `sense mcp --help`)");
                std::process::exit(2);
            }
        }
    }

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let default_ns = ns_override.unwrap_or_else(|| detect_namespace_from_cwd(&cwd));
    let sock = socket_path.unwrap_or_else(|| default_socket_path(&state_dir));
    let _ = fs::create_dir_all(&state_dir);

    let mut client = PureRustDaemonClient {
        state_dir,
        socket_path: sock,
        budget_bytes,
        d_k,
        min_score,
        encoder_mode,
        model_dir,
        sbit_path,
        sproj_path,
        ort_lib,
        stream: None,
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    let mut line = String::new();
    let mut reader = stdin.lock();

    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let resp = match parse_json(trimmed) {
                    Ok(req) => handle_mcp_request(&mut client, &default_ns, &req),
                    Err(e) => Some(rpc_error(JsonVal::Null, -32700, &format!("Parse error: {e}"))),
                };
                if let Some(r) = resp {
                    let _ = writeln!(out_lock, "{}", r.to_json_string());
                    let _ = out_lock.flush();
                }
            }
            Err(_) => break,
        }
    }
}

// ---------------------------------------------------------------------------
// Subcommand: `sense hook session-start` (< 3 ms, strict fail-open `{}`)
// ---------------------------------------------------------------------------

fn cmd_hook_session_start(args: &[String]) {
    let mut state_dir_arg: Option<PathBuf> = None;
    let mut socket_path_arg: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: sense hook session-start [--state-dir DIR] [--socket-path SOCK]");
                return;
            }
            "--state-dir" => {
                state_dir_arg = Some(expand_tilde(require_arg(args, i, "hook session-start")));
                i += 2;
            }
            "--socket-path" => {
                socket_path_arg = Some(expand_tilde(require_arg(args, i, "hook session-start")));
                i += 2;
            }
            other => {
                eprintln!(
                    "sense hook session-start: unknown argument '{other}' (try `sense hook session-start --help`)"
                );
                std::process::exit(2);
            }
        }
    }

    let mut cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut ns_override = env::var("SENSE_NAMESPACE").ok().filter(|s| !s.trim().is_empty());

    if !io::stdin().is_terminal() {
        let mut buf = String::new();
        let _ = io::stdin().take(65536).read_to_string(&mut buf);
        let trimmed = buf.trim();
        if !trimmed.is_empty()
            && let Ok(payload) = parse_json(trimmed)
        {
            if let Some(c) = payload
                .obj_get("cwd")
                .or_else(|| payload.obj_get("workspacePath"))
                .and_then(JsonVal::as_str)
            {
                cwd = PathBuf::from(c);
            }
            if let Some(n) = payload.obj_get("namespace").and_then(JsonVal::as_str)
                && !n.trim().is_empty()
            {
                ns_override = Some(normalize_namespace(Some(n)));
            }
        }
    }

    let ns = ns_override.unwrap_or_else(|| detect_namespace_from_cwd(&cwd));
    let sock_path = if let Some(s) = socket_path_arg {
        s
    } else if let Some(sd) = state_dir_arg {
        default_socket_path(&sd)
    } else {
        env::var("SENSE_SOCKET_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| expand_tilde(&s))
            .unwrap_or_else(|| default_socket_path(&default_state_dir()))
    };

    if !sock_path.exists() {
        println!("{{}}");
        return;
    }

    let Ok(mut stream) = UnixStream::connect(&sock_path) else {
        println!("{{}}");
        return;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(50)));

    let req = JsonVal::Obj(vec![
        ("op".into(), JsonVal::Str("top_locks".into())),
        (
            "params".into(),
            JsonVal::Obj(vec![
                ("namespace".into(), JsonVal::Str(ns.clone())),
                ("include_global".into(), JsonVal::Bool(true)),
                ("limit".into(), JsonVal::Int(5)),
            ]),
        ),
    ]);
    let mut wire = req.to_json_string();
    wire.push('\n');
    if stream.write_all(wire.as_bytes()).is_err() {
        println!("{{}}");
        return;
    }

    let mut resp_line = String::new();
    let mut reader = BufReader::new(stream);
    if reader.read_line(&mut resp_line).unwrap_or(0) == 0 {
        println!("{{}}");
        return;
    }
    let Ok(resp) = parse_json(resp_line.trim()) else {
        println!("{{}}");
        return;
    };
    if resp.obj_get("ok").and_then(JsonVal::as_bool) != Some(true) {
        println!("{{}}");
        return;
    }
    let Some(invs) = resp
        .obj_get("result")
        .and_then(|r| r.obj_get("invariants"))
        .and_then(JsonVal::as_arr)
    else {
        println!("{{}}");
        return;
    };
    if invs.is_empty() {
        println!("{{}}");
        return;
    }

    let header = format!("[SENSE Memory Invariants - ns:{ns}]");
    let mut lines: Vec<String> = vec![header.clone()];
    let mut total_chars = header.chars().count();

    for item in invs {
        let tag = item.obj_get("namespace").and_then(JsonVal::as_str).unwrap_or("global");
        let raw_txt = item.obj_get("text").and_then(JsonVal::as_str).unwrap_or("");
        let mut norm_txt = raw_txt.split_whitespace().collect::<Vec<_>>().join(" ");
        if norm_txt.chars().count() > 165 {
            let trunc: String = norm_txt.chars().take(162).collect();
            norm_txt = format!("{trunc}...");
        }
        let bullet = format!("- [{tag}] {norm_txt}");
        let blen = bullet.chars().count();
        if total_chars + blen + 1 > MAX_HOOK_CHARS {
            break;
        }
        lines.push(bullet);
        total_chars += blen + 1;
    }

    if lines.len() <= 1 {
        println!("{{}}");
        return;
    }

    let out = JsonVal::Obj(vec![(
        "injectSteps".into(),
        JsonVal::Arr(vec![JsonVal::Obj(vec![(
            "systemMessage".into(),
            JsonVal::Obj(vec![("systemMessage".into(), JsonVal::Str(lines.join("\n")))]),
        )])]),
    )]);
    println!("{}", out.to_json_string());
}

// ---------------------------------------------------------------------------
// Subcommand: `sense compact` (1ms zero-LLM in-process compactor over stdin/stdout)
// ---------------------------------------------------------------------------

fn cmd_compact(args: &[String]) {
    let (_, mut sbit_path, _) = default_model_assets();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: sense compact [--sbit FILE]");
                return;
            }
            "--sbit" => {
                sbit_path = expand_tilde(require_arg(args, i, "compact"));
                i += 2;
            }
            other => {
                eprintln!("sense compact: unknown argument '{other}' (try `sense compact --help`)");
                std::process::exit(2);
            }
        }
    }
    let controller = if sbit_path.exists() {
        fs::read(&sbit_path)
            .ok()
            .and_then(|b| TernaryController::from_sbit_bytes(&b).ok())
    } else {
        None
    };

    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        eprintln!("sense compact stdin error: {e}");
        std::process::exit(1);
    }
    let parsed = match parse_json(input.trim()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("sense compact JSON parse error: {e}");
            std::process::exit(1);
        }
    };
    match compact_json_params(&parsed, controller.as_ref()) {
        Ok(res) => println!("{}", res.to_json_string()),
        Err(e) => {
            eprintln!("sense compact error: {e}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Subcommand: `sense status`
// ---------------------------------------------------------------------------

fn cmd_status(args: &[String]) {
    let mut state_dir = default_state_dir();
    let mut socket_path: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: sense status [--state-dir DIR] [--socket-path SOCK]");
                return;
            }
            "--state-dir" => {
                state_dir = expand_tilde(require_arg(args, i, "status"));
                i += 2;
            }
            "--socket-path" => {
                socket_path = Some(expand_tilde(require_arg(args, i, "status")));
                i += 2;
            }
            other => {
                eprintln!("sense status: unknown argument '{other}' (try `sense status --help`)");
                std::process::exit(2);
            }
        }
    }
    let sock = socket_path.unwrap_or_else(|| default_socket_path(&state_dir));
    let Ok(mut stream) = UnixStream::connect(&sock) else {
        let out = JsonVal::Obj(vec![
            ("running".into(), JsonVal::Bool(false)),
            ("socket_path".into(), JsonVal::Str(sock.to_string_lossy().into_owned())),
        ]);
        println!("{}", out.to_json_string());
        return;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let req = "{\"op\":\"health\",\"params\":{}}\n";
    if stream.write_all(req.as_bytes()).is_err() {
        println!("{{\"running\":false}}");
        return;
    }
    let mut line = String::new();
    let mut reader = BufReader::new(stream);
    if reader.read_line(&mut line).unwrap_or(0) > 0 {
        println!("{}", line.trim());
    } else {
        println!("{{\"running\":false}}");
    }
}

// ---------------------------------------------------------------------------
// Subcommand: `sense encode-debug` (batch parity check helper)
// ---------------------------------------------------------------------------

fn cmd_encode_debug(args: &[String]) {
    let (mut model_dir, _, mut sproj_path) = default_model_assets();
    let mut ort_lib: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: sense encode-debug [--model-dir DIR] [--sproj FILE] [--ort-lib FILE]");
                return;
            }
            "--model-dir" => {
                model_dir = expand_tilde(require_arg(args, i, "encode-debug"));
                i += 2;
            }
            "--sproj" => {
                sproj_path = expand_tilde(require_arg(args, i, "encode-debug"));
                i += 2;
            }
            "--ort-lib" => {
                ort_lib = Some(expand_tilde(require_arg(args, i, "encode-debug")));
                i += 2;
            }
            other => {
                eprintln!(
                    "sense encode-debug: unknown argument '{other}' (try `sense encode-debug --help`)"
                );
                std::process::exit(2);
            }
        }
    }
    let enc = match NativeEncoder::load_onnx(&model_dir, Some(&sproj_path), ort_lib.as_deref(), 128, 1) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("encode-debug load failed: {e}");
            std::process::exit(1);
        }
    };

    let mut fb = CausalFeatureBuilder::default();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(obj) = parse_json(trimmed) else { continue };
        let text = obj.obj_get("text").and_then(JsonVal::as_str).unwrap_or("");
        let is_query = obj.obj_get("is_query").and_then(JsonVal::as_bool).unwrap_or(false);
        let src = obj.obj_get("src").and_then(JsonVal::as_i64).unwrap_or(2) as u8;
        let lam = obj
            .obj_get("lam")
            .and_then(JsonVal::as_f64)
            .map(|v| v as f32)
            .unwrap_or(f32::INFINITY);

        match enc.debug_encode(text, is_query) {
            Ok((ids, _raw, k, s64)) => {
                let feat76 = fb.build(&s64, text, src, lam);
                let resp = JsonVal::Obj(vec![
                    ("ids".into(), JsonVal::Arr(ids.into_iter().map(JsonVal::Int).collect())),
                    ("key128".into(), JsonVal::Arr(k.into_iter().map(|v| JsonVal::Num(f64::from(v))).collect())),
                    ("ctrl64".into(), JsonVal::Arr(s64.into_iter().map(|v| JsonVal::Num(f64::from(v))).collect())),
                    ("feat76".into(), JsonVal::Arr(feat76.into_iter().map(|v| JsonVal::Num(f64::from(v))).collect())),
                ]);
                let _ = writeln!(out, "{}", resp.to_json_string());
                let _ = out.flush();
            }
            Err(e) => {
                let _ = writeln!(out, "{{\"error\":\"{e}\"}}");
                let _ = out.flush();
            }
        }
    }
}

fn require_arg<'a>(args: &'a [String], idx: usize, subcmd: &str) -> &'a str {
    if let Some(val) = args.get(idx + 1) {
        val.as_str()
    } else {
        let flag = args.get(idx).map(String::as_str).unwrap_or("");
        eprintln!("sense {subcmd}: flag '{flag}' requires a value");
        std::process::exit(2);
    }
}

fn parse_flag_val<T: std::str::FromStr>(raw: &str, flag: &str, subcmd: &str) -> T {
    match raw.parse::<T>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("sense {subcmd}: invalid value '{raw}' for {flag}");
            std::process::exit(2);
        }
    }
}

fn usage_text() -> String {
    format!(
        "SENSE {VERSION} - Pure-Rust AI Agent Memory Engine\nUsage:\n  sense daemon [--state-dir DIR] [--socket-path SOCK] [--http-addr HOST:PORT] [--api-key KEY] [--d-k 128|384] [--min-score F] [--encoder-mode onnx|byo] [--online-adapt]\n  sense mcp [--state-dir DIR] [--socket-path SOCK] [--namespace NS] [--d-k 128|384] [--min-score F] [--encoder-mode onnx|byo]\n  sense hook session-start [--state-dir DIR] [--socket-path SOCK]\n  sense compact [--sbit FILE]\n  sense status [--state-dir DIR] [--socket-path SOCK]\n  sense --help | -h\n  sense --version | -V"
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("daemon") => cmd_daemon(&args[2..]),
        Some("mcp") => cmd_mcp(&args[2..]),
        Some("hook") => match args.get(2).map(String::as_str) {
            Some("session-start") => cmd_hook_session_start(&args[3..]),
            Some("--help") | Some("-h") => {
                println!("Usage: sense hook session-start [--state-dir DIR] [--socket-path SOCK]");
            }
            Some(other) => {
                eprintln!("sense hook: unknown subcommand '{other}' (expected: session-start)");
                std::process::exit(2);
            }
            None => {
                eprintln!("sense hook: missing subcommand (expected: session-start)");
                std::process::exit(2);
            }
        },
        Some("compact") => cmd_compact(&args[2..]),
        Some("status") => cmd_status(&args[2..]),
        Some("encode-debug") => cmd_encode_debug(&args[2..]),
        Some("--help") | Some("-h") => println!("{}", usage_text()),
        Some("--version") | Some("-V") => println!("sense {VERSION}"),
        Some(other) => {
            eprintln!("sense: unknown command '{other}'\n{}", usage_text());
            std::process::exit(2);
        }
        None => {
            eprintln!("{}", usage_text());
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_tools_list_valid_json_and_version() {
        let parsed = parse_json(TOOLS_LIST_JSON).unwrap();
        let tools = parsed.obj_get("tools").and_then(JsonVal::as_arr).unwrap();
        assert_eq!(tools.len(), 7);
        assert_eq!(VERSION, "1.1.5");
    }
}
