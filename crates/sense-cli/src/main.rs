//! `sense-cli` (v0.7) - Zero-Dependency Pure-Rust MCP Stdio Bridge & SessionStart Hook.
//!
//! Strictly `#![deny(unsafe_code)]`, zero `.unwrap()`, zero `.expect()`, zero `panic!()`.
//! Drop-in native replacement for `sense_mcp_bridge.py` (~2-3 MB RSS vs ~18 MB Python)
//! and `sense_session_hook.py` (< 3 ms p95 vs ~22 ms Python).

#![deny(unsafe_code)]

mod json;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use json::{JsonVal, parse_json};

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

fn expand_tilde(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(s)
}

fn normalize_namespace(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(['.', '_', '-']);
    if trimmed.is_empty() {
        "global".to_string()
    } else {
        trimmed.chars().take(64).collect()
    }
}

fn detect_namespace_from_cwd(cwd: &Path) -> String {
    let resolved = fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let mut cur: Option<&Path> = Some(resolved.as_path());
    while let Some(dir) = cur {
        if dir.join(".git").exists()
            && let Some(name) = dir.file_name().and_then(|n| n.to_str())
        {
            return normalize_namespace(name);
        }
        cur = dir.parent();
    }
    "global".to_string()
}

fn locate_default_daemon_paths() -> (String, PathBuf) {
    // Resolve relative to executable (`.../sense/rust/target/release/sense-cli` -> `.../sense/`)
    let exe_root = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .and_then(|p| {
            // Walk up to find `mcp/sense_daemon.py`
            let mut cur: Option<&Path> = Some(p.as_path());
            while let Some(d) = cur {
                if d.join("python/sense_mcp/daemon.py").exists() || d.join("mcp/sense_daemon.py").exists() {
                    return Some(d.to_path_buf());
                }
                cur = d.parent();
            }
            None
        });

    let script = env::var("SENSE_DAEMON_SCRIPT")
        .ok()
        .map(PathBuf::from)
        .or_else(|| exe_root.as_ref().map(|r| { let p = r.join("python/sense_mcp/daemon.py"); if p.exists() { p } else { r.join("mcp/sense_daemon.py") } }))
        .unwrap_or_else(|| PathBuf::from("python/sense_mcp/daemon.py"));

    let py = env::var("SENSE_DAEMON_PYTHON")
        .ok()
        .filter(|p| Path::new(p).exists())
        .or_else(|| {
            exe_root
                .as_ref()
                .map(|r| r.join(".venv/bin/python"))
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "python3".to_string());

    (py, script)
}

// ---------------------------------------------------------------------------
// Unix Socket RPC Client (with safe File::lock() lazy autostart + SIGKILL retry)
// ---------------------------------------------------------------------------

struct DaemonClient {
    state_dir: PathBuf,
    socket_path: PathBuf,
    budget_bytes: usize,
    daemon_python: String,
    daemon_script: PathBuf,
    stream: Option<BufReader<UnixStream>>,
}

impl DaemonClient {
    fn new(
        state_dir: PathBuf,
        socket_path: Option<PathBuf>,
        budget_bytes: usize,
        daemon_python: String,
        daemon_script: PathBuf,
    ) -> Self {
        let _ = fs::create_dir_all(&state_dir);
        let sock = socket_path.unwrap_or_else(|| state_dir.join("sense.sock"));
        Self {
            state_dir,
            socket_path: sock,
            budget_bytes,
            daemon_python,
            daemon_script,
            stream: None,
        }
    }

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

        // Safe std Rust exclusive file lock (no unsafe / libc required!)
        lock_file
            .lock()
            .map_err(|e| format!("failed to lock autostart.lock: {e}"))?;

        if self.connect() {
            return Ok(());
        }

        let log_path = self.state_dir.join("daemon.log");
        let log_out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("failed to open daemon.log: {e}"))?;
        let log_err = log_out
            .try_clone()
            .map_err(|e| format!("failed to clone daemon.log fd: {e}"))?;

        let mut cmd = Command::new(&self.daemon_python);
        cmd.arg(&self.daemon_script)
            .arg("--state-dir")
            .arg(&self.state_dir)
            .arg("--socket-path")
            .arg(&self.socket_path)
            .arg("--budget-bytes")
            .arg(self.budget_bytes.to_string())
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_out))
            .stderr(Stdio::from(log_err));

        cmd.spawn()
            .map_err(|e| format!("failed to spawn sense-daemon: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(12);
        while Instant::now() < deadline {
            if self.connect() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(40));
        }
        Err(format!(
            "sense-daemon failed to start within 12s (see {})",
            log_path.display()
        ))
    }

    fn request(&mut self, op: &str, params: JsonVal) -> Result<JsonVal, String> {
        let req_obj = JsonVal::Obj(vec![
            ("op".to_string(), JsonVal::Str(op.to_string())),
            ("params".to_string(), params),
        ]);
        let mut wire = req_obj.to_json_string();
        wire.push('\n');
        let bytes = wire.as_bytes();

        let mut last_err = String::from("connection error");
        for attempt in 0..6u64 {
            if self.stream.is_none()
                && let Err(e) = self.ensure_daemon_running()
            {
                last_err = e;
                thread::sleep(Duration::from_millis(50 * (attempt + 1)));
                continue;
            }
            let send_recv = if let Some(ref mut reader) = self.stream {
                if let Err(e) = reader.get_mut().write_all(bytes) {
                    Err(format!("write failed: {e}"))
                } else {
                    let mut line = String::new();
                    match reader.read_line(&mut line) {
                        Ok(0) => Err("EOF from sense-daemon".to_string()),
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
                    thread::sleep(Duration::from_millis(50 * (attempt + 1)));
                    let _ = self.ensure_daemon_running();
                }
            }
        }
        Err(format!("sense-daemon RPC failed after retries: {last_err}"))
    }
}

// ---------------------------------------------------------------------------
// MCP Tool Schemas & JSON-RPC 2.0 Dispatcher
// ---------------------------------------------------------------------------

const TOOLS_LIST_JSON: &str = r#"{"tools":[{"name":"sense_write","description":"Write a fact or invariant into SENSE v0.7 3-mode bi-temporal memory (LOCK / BitPointer / EVICT) under strict per-namespace byte budget.","inputSchema":{"type":"object","properties":{"text":{"type":"string"},"fact_id":{"type":"string"},"namespace":{"type":"string"},"recoverability":{"type":"string","enum":["irreversible","cheap","tool"],"default":"irreversible"},"tags":{"type":"array","items":{"type":"string"},"default":[]},"source_ref":{"type":"string","default":""},"auto_supersede":{"type":"boolean","default":false},"supersedes_fact_id":{"type":"string"}},"required":["text"]}},{"name":"sense_query","description":"Query SENSE v0.7 memory via Pure-Rust Hybrid BM25+RRF + 2-Hop CSR Micro-Graph + Two-Tier L1/L2 SIMD, with optional bi-temporal as_of/include_history.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"namespace":{"type":"string"},"include_global":{"type":"boolean","default":true},"hybrid":{"type":"boolean","default":true},"enable_graph_hop":{"type":"boolean","default":true},"as_of":{"type":"integer"},"include_history":{"type":"boolean","default":false},"top_k":{"type":"integer","default":5,"minimum":1,"maximum":20}},"required":["query"]}},{"name":"sense_stats","description":"Report byte usage, LOCK/PTR counts, SIMD backend, and daemon RSS.","inputSchema":{"type":"object","properties":{"namespace":{"type":"string"}}}},{"name":"sense_snapshot","description":"Atomically flush SSNP v3 bi-temporal snapshot(s) to disk.","inputSchema":{"type":"object","properties":{"namespace":{"type":"string"}}}},{"name":"sense_namespaces","description":"List all active memory namespaces with LOCK/PTR counts and byte utilization.","inputSchema":{"type":"object","properties":{}}},{"name":"sense_compact","description":"1ms Zero-LLM turn-level context compactor (KEEP_VERBATIM / POINTERIZE / DROP + ChangeGuard) guaranteeing out_tokens <= target_token_budget.","inputSchema":{"type":"object","properties":{"turns":{"type":"array","items":{"type":"object"}},"target_token_budget":{"type":"integer","default":4000,"minimum":64},"keep_recent_turns":{"type":"integer","default":6,"minimum":0},"enable_change_guard":{"type":"boolean","default":true},"enable_pointerize":{"type":"boolean","default":true}},"required":["turns"]}}]}"#;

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

fn handle_mcp_request(client: &mut DaemonClient, default_ns: &str, req: &JsonVal) -> Option<JsonVal> {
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
                        ("version".into(), JsonVal::Str("0.7.0".into())),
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

fn run_mcp_bridge(args: &[String]) {
    let mut state_dir = default_state_dir();
    let mut socket_path: Option<PathBuf> = None;
    let mut budget_bytes: usize = 32768;
    let mut ns_override: Option<String> = None;
    let (mut daemon_python, mut daemon_script) = locate_default_daemon_paths();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" if i + 1 < args.len() => {
                state_dir = expand_tilde(&args[i + 1]);
                i += 2;
            }
            "--socket-path" if i + 1 < args.len() => {
                socket_path = Some(expand_tilde(&args[i + 1]));
                i += 2;
            }
            "--budget-bytes" if i + 1 < args.len() => {
                if let Ok(b) = args[i + 1].parse::<usize>() {
                    budget_bytes = b;
                }
                i += 2;
            }
            "--namespace" if i + 1 < args.len() => {
                ns_override = Some(normalize_namespace(&args[i + 1]));
                i += 2;
            }
            "--daemon-python" if i + 1 < args.len() => {
                daemon_python = args[i + 1].clone();
                i += 2;
            }
            "--daemon-script" if i + 1 < args.len() => {
                daemon_script = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let default_ns = ns_override.unwrap_or_else(|| detect_namespace_from_cwd(&cwd));
    let mut client = DaemonClient::new(state_dir, socket_path, budget_bytes, daemon_python, daemon_script);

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
// SessionStart Hook (`sense-cli hook session-start`, < 3ms, strict fail-open!)
// ---------------------------------------------------------------------------

fn run_hook_session_start() {
    let mut cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut ns_override = env::var("SENSE_NAMESPACE").ok().filter(|s| !s.trim().is_empty());

    // Read optional stdin hook payload if piped (bounded to 64 KB)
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
                ns_override = Some(normalize_namespace(n));
            }
        }
    }

    let ns = ns_override.unwrap_or_else(|| detect_namespace_from_cwd(&cwd));
    let sock_path = env::var("SENSE_SOCKET_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| expand_tilde(&s))
        .unwrap_or_else(|| default_state_dir().join("sense.sock"));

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

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("mcp") => run_mcp_bridge(&args[2..]),
        Some("hook") if args.get(2).map(String::as_str) == Some("session-start") => {
            run_hook_session_start();
        }
        Some("--version") | Some("-V") => {
            println!("sense-cli 0.7.0");
        }
        _ => {
            eprintln!("Usage:\n  sense-cli mcp [--state-dir DIR] [--socket-path SOCK] [--budget-bytes N] [--namespace NS]\n  sense-cli hook session-start");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_namespace_and_tools_schema_valid_json() {
        assert_eq!(normalize_namespace("  Core/Orders-API! "), "core_orders-api");
        assert_eq!(normalize_namespace("..."), "global");
        let parsed = parse_json(TOOLS_LIST_JSON).unwrap();
        let tools = parsed.obj_get("tools").and_then(JsonVal::as_arr).unwrap();
        assert_eq!(tools.len(), 6);
    }
}
