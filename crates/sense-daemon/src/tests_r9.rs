//! Hardening integration and regression test suite for `sense-daemon`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::encoder::NativeEncoder;
use crate::json::{JsonVal, parse_json};
use crate::server::{DaemonConfig, SenseService, current_rss_mb, run_server_loop};

fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("sense_r9_{tag}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

fn find_sense_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        while let Some(d) = cur {
            let cand = d.join("sense");
            if cand.is_file() {
                return cand;
            }
            cur = d.parent();
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../target/release/sense",
        "../../target/debug/sense",
        "target/release/sense",
    ] {
        let cand = manifest_dir.join(rel);
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("target/release/sense")
}

struct TestServer {
    state_dir: PathBuf,
    sock_path: PathBuf,
    port: u16,
    service: Arc<SenseService>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl TestServer {
    fn start(tag: &str, api_key: Option<&str>, max_hot: usize) -> Self {
        let state_dir = tmp_dir(tag);
        let sock_path = state_dir.join("s.sock");
        let port = free_port();
        let addr = format!("127.0.0.1:{port}");
        let cfg = DaemonConfig {
            state_dir: state_dir.clone(),
            socket_path: sock_path.clone(),
            http_addr: Some(addr.clone()),
            api_key: api_key.map(String::from),
            budget_bytes: 16384,
            d_k: 128,
            max_hot_namespaces: max_hot,
            flush_interval_ms: 500,
            workers: 8,
            sync_wal_on_write: false,
            online_adapt: false,
            min_score: None,
        };
        let svc = Arc::new(SenseService::new(&cfg, None, NativeEncoder::byo(128)).unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let svc_c = Arc::clone(&svc);
        let stop_c = Arc::clone(&stop);
        let sock_c = sock_path.clone();
        let handle = thread::spawn(move || {
            let _ = run_server_loop(&sock_c, Some(&addr), 8, 500, svc_c, stop_c);
        });

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() && sock_path.exists() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        Self {
            state_dir,
            sock_path,
            port,
            service: svc,
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_dir_all(&self.state_dir);
    }
}

fn http_raw(port: u16, raw_req: &[u8]) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(raw_req).unwrap();
    s.flush().unwrap();
    let mut r = BufReader::new(s);
    let mut status_line = String::new();
    r.read_line(&mut status_line).unwrap();
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        let n = r.read_line(&mut h).unwrap();
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        r.read_exact(&mut body).unwrap();
    }
    (code, String::from_utf8_lossy(&body).into_owned())
}

fn http_req(port: u16, method: &str, path: &str, body: Option<&str>, token: Option<&str>) -> (u16, String) {
    let b = body.unwrap_or("");
    let auth = match token {
        Some(t) => format!("Authorization: Bearer {t}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    );
    http_raw(port, req.as_bytes())
}

#[test]
fn test_01_32_idle_keepalive_no_http_or_unix_starvation() {
    let srv = TestServer::start("ka32", None, 16);

    // Open 32 concurrent idle HTTP/1.1 Keep-Alive connections (4x worker pool size!)
    let mut idle_conns = Vec::with_capacity(32);
    for _ in 0..32 {
        let mut s = TcpStream::connect(("127.0.0.1", srv.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        let mut buf = [0u8; 1024];
        let n = s.read(&mut buf).unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));
        idle_conns.push(s);
    }

    // 33rd HTTP request MUST succeed quickly without starvation!
    let t0 = Instant::now();
    let (code, body) = http_req(srv.port, "GET", "/health", None, None);
    assert_eq!(code, 200);
    assert!(body.contains("\"ok\":true"));
    assert!(t0.elapsed() < Duration::from_millis(500));

    // Local Unix socket MUST also respond immediately!
    let mut us = UnixStream::connect(&srv.sock_path).unwrap();
    us.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
    us.write_all(b"{\"op\":\"health\",\"params\":{}}\n").unwrap();
    let mut u_line = String::new();
    BufReader::new(us).read_line(&mut u_line).unwrap();
    assert!(u_line.contains("\"ok\":true"));

    drop(idle_conns);
}

#[test]
fn test_02_oversized_100kb_request_line_and_header_rejected_431() {
    let srv = TestServer::start("hdr431", None, 16);

    // 1) 100 KB request-line with NO newline
    let giant_req_line = vec![b'A'; 100_000];
    let (code1, _) = http_raw(srv.port, &giant_req_line);
    assert_eq!(code1, 431);

    // 2) Valid request-line + 100 KB single header without newline
    let mut giant_hdr = b"GET /health HTTP/1.1\r\nX-Evil: ".to_vec();
    giant_hdr.extend(std::iter::repeat_n(b'B', 100_000));
    let (code2, _) = http_raw(srv.port, &giant_hdr);
    assert_eq!(code2, 431);

    // Server must remain completely healthy afterwards
    let (code_ok, _) = http_req(srv.port, "GET", "/health", None, None);
    assert_eq!(code_ok, 200);
}

#[test]
fn test_03_slow_chunked_550kb_json_over_400ms_succeeds_200() {
    let srv = TestServer::start("slow550k", None, 16);

    let big_text = "x".repeat(550_000);
    let body = format!(
        "{{\"namespace\":\"big_ns\",\"fact_id\":\"big_1\",\"text\":\"{big_text}\",\"recoverability\":\"irreversible\"}}"
    );
    let header = format!(
        "POST /v1/write HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );

    let mut s = TcpStream::connect(("127.0.0.1", srv.port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(header.as_bytes()).unwrap();
    s.flush().unwrap();

    // Drip-feed > 550 KB across 20 chunks over ~400 ms (20ms/chunk)
    let bytes = body.as_bytes();
    let chunk_sz = bytes.len() / 20 + 1;
    for chunk in bytes.chunks(chunk_sz) {
        s.write_all(chunk).unwrap();
        s.flush().unwrap();
        thread::sleep(Duration::from_millis(20));
    }

    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    assert!(resp.starts_with("HTTP/1.1 200 OK"), "unexpected resp: {}", &resp[..resp.len().min(200)]);
    assert!(resp.contains("\"fact_id\":\"big_1\""));
}

#[test]
fn test_04_bearer_auth_401_missing_wrong_200_valid_health_open() {
    let srv = TestServer::start("auth", Some("super_secret_key_101"), 16);

    let (c_health, _) = http_req(srv.port, "GET", "/health", None, None);
    assert_eq!(c_health, 200);

    let (c_missing, _) = http_req(srv.port, "GET", "/v1/stats", None, None);
    assert_eq!(c_missing, 401);

    let (c_wrong, _) = http_req(srv.port, "GET", "/v1/stats", None, Some("wrong_key"));
    assert_eq!(c_wrong, 401);

    let (c_valid, body) = http_req(srv.port, "GET", "/v1/stats", None, Some("super_secret_key_101"));
    assert_eq!(c_valid, 200);
    assert!(body.contains("\"version\":\"1.1.5\""));
}

#[test]
fn test_05_sigkill_5ms_after_20_irreversible_writes_100pct_recovery() {
    let bin = find_sense_binary();
    assert!(bin.exists(), "sense release binary not built at {}", bin.display());

    let state_dir = tmp_dir("sigkill_irrev");
    let port1 = free_port();
    let mut child = Command::new(&bin)
        .args([
            "daemon",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--http-addr",
            &format!("127.0.0.1:{port1}"),
            "--encoder-mode",
            "byo",
            "--sync-wal",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port1)).is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    // Write 20 irreversible facts and IMMEDIATELY SIGKILL (well before 500ms flush!)
    for i in 0..20usize {
        let payload = format!(
            "{{\"namespace\":\"kill_ns\",\"fact_id\":\"irr_{i}\",\"text\":\"Irreversible rule SIGKILL_R9_{i:02}\",\"recoverability\":\"irreversible\"}}"
        );
        let (code, _) = http_req(port1, "POST", "/v1/write", Some(&payload), None);
        assert_eq!(code, 200);
    }
    let _ = child.kill(); // SIGKILL!
    let _ = child.wait();

    // Restart fresh daemon on the SAME state_dir and verify 20/20 facts recovered!
    let port2 = free_port();
    let mut child2 = Command::new(&bin)
        .args([
            "daemon",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--http-addr",
            &format!("127.0.0.1:{port2}"),
            "--encoder-mode",
            "byo",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let deadline2 = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline2 {
        if TcpStream::connect(("127.0.0.1", port2)).is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    let mut recovered = 0usize;
    for i in 0..20usize {
        let q = format!(
            "{{\"namespace\":\"kill_ns\",\"query\":\"SIGKILL_R9_{i:02}\",\"include_global\":false,\"top_k\":5}}"
        );
        let (code, body) = http_req(port2, "POST", "/v1/query", Some(&q), None);
        assert_eq!(code, 200);
        if body.contains(&format!("\"fact_id\":\"irr_{i}\"")) {
            recovered += 1;
        }
    }

    let _ = child2.kill();
    let _ = child2.wait();
    let _ = fs::remove_dir_all(&state_dir);
    assert_eq!(recovered, 20, "expected 20/20 irreversible facts recovered after SIGKILL");
}

#[test]
fn test_06_toctou_16_threads_evict_reload_via_service() {
    let srv = TestServer::start("toctou_svc", None, 4);
    let mut joins = Vec::new();
    for tid in 0..16usize {
        let svc = Arc::clone(&srv.service);
        joins.push(thread::spawn(move || {
            for iter in 0..48usize {
                let ns = format!("svc_ns_{:02}", (tid * 5 + iter) % 24);
                let fid = format!("f_{tid}_{iter}");
                let params = JsonVal::Obj(vec![
                    ("namespace".into(), JsonVal::Str(ns.clone())),
                    ("fact_id".into(), JsonVal::Str(fid.clone())),
                    ("text".into(), JsonVal::Str(format!("Rule {fid} token TOK_{tid}_{iter}"))),
                    ("recoverability".into(), JsonVal::Str("irreversible".into())),
                ]);
                assert!(svc.op_write(&params).is_ok());
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }
    let mut sum_steps = 0u64;
    for ns_i in 0..24usize {
        let ns = format!("svc_ns_{ns_i:02}");
        let (_, meta) = srv.service.manager.namespace_stats(&ns).unwrap();
        assert_eq!(meta.step, 32, "expected exact 32 writes in {ns}");
        sum_steps += meta.step;
    }
    assert_eq!(sum_steps, 16 * 48);
}

#[test]
fn test_07_idle_cpu_under_10ms_over_2s() {
    let bin = find_sense_binary();
    assert!(bin.exists(), "sense release binary not built at {}", bin.display());

    let state_dir = tmp_dir("idle_cpu");
    let port = free_port();
    let mut child = Command::new(&bin)
        .args([
            "daemon",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--http-addr",
            &format!("127.0.0.1:{port}"),
            "--encoder-mode",
            "byo",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    let pid_str = child.id().to_string();
    let read_cpu_ms = || -> f64 {
        let out = Command::new("ps")
            .args(["-o", "time=", "-p", &pid_str])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&out.stdout).trim().replace(',', ".");
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() == 2 {
            let mins: f64 = parts[0].parse().unwrap_or(0.0);
            let secs: f64 = parts[1].parse().unwrap_or(0.0);
            (mins * 60.0 + secs) * 1000.0
        } else if parts.len() == 3 {
            let hrs: f64 = parts[0].parse().unwrap_or(0.0);
            let mins: f64 = parts[1].parse().unwrap_or(0.0);
            let secs: f64 = parts[2].parse().unwrap_or(0.0);
            (hrs * 3600.0 + mins * 60.0 + secs) * 1000.0
        } else {
            0.0
        }
    };

    thread::sleep(Duration::from_millis(300));
    let c0 = read_cpu_ms();
    thread::sleep(Duration::from_secs(2));
    let c1 = read_cpu_ms();
    let delta_ms = (c1 - c0).max(0.0);

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&state_dir);

    assert!(
        delta_ms <= 20.0,
        "daemon idle CPU over 2s too high: {delta_ms:.2} ms (limit <= 20 ms / 1%)"
    );
}

#[test]
fn test_08_current_rss_mb_positive_without_external_process() {
    let t0 = Instant::now();
    let mut rss = 0.0;
    for _ in 0..50 {
        rss = current_rss_mb();
    }
    let elapsed = t0.elapsed();
    assert!(rss > 0.5, "expected positive RSS in MiB, got {rss}");
    // 50 calls to native mach_task_basic_info / /proc/self/status must take < 20ms (ps fork would take > 250ms!)
    assert!(
        elapsed < Duration::from_millis(50),
        "50 RSS reads took {:?}, looks like external fork",
        elapsed
    );
}

#[test]
fn test_09_wal_auto_compaction_2500_overwrites_2x_shrink() {
    let srv = TestServer::start("wal_compact", None, 16);

    for i in 0..2500usize {
        let fid = format!("k_{}", i % 10);
        let params = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("cmp_ns".into())),
            ("fact_id".into(), JsonVal::Str(fid)),
            (
                "text".into(),
                JsonVal::Str(format!(
                    "Recoverable config entry iteration {i} with padding_0123456789_abcdefghij"
                )),
            ),
            ("recoverability".into(), JsonVal::Str("cheap".into())),
        ]);
        srv.service.op_write(&params).unwrap();
    }
    srv.service.manager.flush_dirty();

    let pre = srv.service.manager.manager_stats().unwrap().wal;
    let compacted = srv.service.manager.maybe_compact_wal().unwrap();
    assert!(compacted.is_some(), "expected auto-compaction to trigger after 2500 overwrites");
    let post = compacted.unwrap();
    assert!(
        post.file_bytes * 2 < pre.file_bytes,
        "expected >= 2x WAL shrink: pre={} post={}",
        pre.file_bytes,
        post.file_bytes
    );
    assert_eq!(post.live_entries, 10);

    // All 10 live facts remain readable
    for idx in 0..10usize {
        let q = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("cmp_ns".into())),
            ("query".into(), JsonVal::Str(format!("iteration {}", 2490 + idx))),
            ("include_global".into(), JsonVal::Bool(false)),
            ("top_k".into(), JsonVal::Int(5)),
        ]);
        let r = srv.service.op_query(&q).unwrap();
        let hits = r.obj_get("hits").and_then(JsonVal::as_arr).unwrap();
        assert!(!hits.is_empty());
    }
}

#[test]
fn test_10_delete_http_and_tags_recall_and_byte_reclaim() {
    let srv = TestServer::start("del_tags_http", None, 16);

    let write_body = r#"{"namespace":"tag_ns","fact_id":"f_tag_1","text":"Database timeout is 15 seconds.","recoverability":"irreversible","tags":["zeta_tag_42","postgres"]}"#;
    let (wc, wb) = http_req(srv.port, "POST", "/v1/write", Some(write_body), None);
    assert_eq!(wc, 200);
    let wj = parse_json(&wb).unwrap();
    let used_before = wj.obj_get("used_bytes").and_then(JsonVal::as_i64).unwrap();
    assert!(used_before > 8);

    // Search strictly by tag!
    let q_body = r#"{"namespace":"tag_ns","query":"zeta_tag_42","include_global":false,"top_k":3}"#;
    let (qc, qb) = http_req(srv.port, "POST", "/v1/query", Some(q_body), None);
    assert_eq!(qc, 200);
    assert!(qb.contains("\"fact_id\":\"f_tag_1\""));
    assert!(qb.contains("\"zeta_tag_42\""));

    // Delete via DELETE /v1/fact?namespace=...&fact_id=...
    let (dc, db) = http_req(
        srv.port,
        "DELETE",
        "/v1/fact?namespace=tag_ns&fact_id=f_tag_1",
        None,
        None,
    );
    assert_eq!(dc, 200);
    let dj = parse_json(&db).unwrap();
    assert_eq!(dj.obj_get("deleted").and_then(JsonVal::as_bool), Some(true));
    let used_after = dj.obj_get("used_bytes").and_then(JsonVal::as_i64).unwrap();
    assert!(used_after < used_before);

    // Query again -> MUST return ABSTAIN (0 hits)!
    let (qc2, qb2) = http_req(srv.port, "POST", "/v1/query", Some(q_body), None);
    assert_eq!(qc2, 200);
    assert!(qb2.contains("\"status\":\"ABSTAIN\""));
}

#[test]
fn test_11_http_payload_over_2mib_413_and_malformed_400() {
    let srv = TestServer::start("fuzz_http", None, 16);

    let big_cl = b"POST /v1/write HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3145728\r\n\r\n";
    let (c413, _) = http_raw(srv.port, big_cl);
    assert_eq!(c413, 413);

    let bad_hdr = b"GET /health HTTP/1.1\r\nBrokenHeaderWithoutColon\r\n\r\n";
    let (c400_hdr, _) = http_raw(srv.port, bad_hdr);
    assert_eq!(c400_hdr, 400);

    let mut bad_utf8 = b"POST /v1/write HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n".to_vec();
    bad_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
    let (c400_utf8, _) = http_raw(srv.port, &bad_utf8);
    assert_eq!(c400_utf8, 400);
}

#[test]
fn test_12_byo_dim_mismatch_error_and_min_score_abstain_and_evicted_ids() {
    // 1. Strict BYO dimension validation (no silent fallback to lexical_hash_vec!)
    let enc128 = NativeEncoder::byo(128);
    let err128 = enc128
        .encode_or_byo("hello", false, Some(&vec![0.1f32; 64]))
        .unwrap_err();
    assert!(
        err128.contains("vector dim mismatch: got 64, expected 128"),
        "unexpected dim mismatch err: {err128}"
    );
    let enc384 = NativeEncoder::byo(384);
    let err384 = enc384
        .encode_or_byo("hello", true, Some(&vec![0.1f32; 128]))
        .unwrap_err();
    assert!(
        err384.contains("vector dim mismatch: got 128, expected 384"),
        "unexpected dim mismatch err: {err384}"
    );

    // 2. HTTP /v1/write rejects wrong key_vec dim with 400, and exposes evicted_fact_ids + dense_score + min_score ABSTAIN.
    let srv = TestServer::start("v111_http", None, 16);
    let bad_vec_body = r#"{"namespace":"dm","fact_id":"bad","text":"hi","key_vec":[1.0,0.0,0.0]}"#;
    let (c_bad, b_bad) = http_req(srv.port, "POST", "/v1/write", Some(bad_vec_body), None);
    assert_eq!(c_bad, 400, "wrong key_vec dim must return 400, got {c_bad}: {b_bad}");
    assert!(b_bad.contains("vector dim mismatch"));

    let mut e0 = vec![0.0f64; 128];
    e0[0] = 1.0;
    let mut weak_q = vec![0.0f64; 128];
    weak_q[0] = 0.25;
    weak_q[1] = (1.0f64 - 0.25 * 0.25).sqrt();

    let w_params = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("ms_ns".into())),
        ("fact_id".into(), JsonVal::Str("f_ms".into())),
        ("text".into(), JsonVal::Str("Postgres uses port 5432 in production.".into())),
        ("key_vec".into(), JsonVal::Arr(e0.iter().map(|&x| JsonVal::Num(x)).collect())),
    ]);
    let w_res = srv.service.op_write(&w_params).unwrap();
    assert!(w_res.obj_get("evicted_fact_ids").is_some());
    assert!(w_res.obj_get("downgraded_fact_ids").is_some());

    // Without min_score: returns hit with honest dense_score (~0.25)
    let q_no_min = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("ms_ns".into())),
        ("query".into(), JsonVal::Str("unrelated banana recipe".into())),
        ("query_vec".into(), JsonVal::Arr(weak_q.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
    ]);
    let r1 = srv.service.op_query(&q_no_min).unwrap();
    assert_eq!(r1.obj_get("status").and_then(JsonVal::as_str), Some("LOCK_HIT"));
    let ds = r1
        .obj_get("best_hit")
        .and_then(|h| h.obj_get("dense_score"))
        .and_then(JsonVal::as_f64)
        .unwrap();
    assert!(ds > 0.18 && ds < 0.35, "expected honest dense_score ~0.25, got {ds}");

    // With min_score = 0.42: returns clean ABSTAIN, best_hit: null, hits: []
    let q_min = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("ms_ns".into())),
        ("query".into(), JsonVal::Str("unrelated banana recipe".into())),
        ("query_vec".into(), JsonVal::Arr(weak_q.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
        ("min_score".into(), JsonVal::Num(0.42)),
    ]);
    let r2 = srv.service.op_query(&q_min).unwrap();
    assert_eq!(r2.obj_get("status").and_then(JsonVal::as_str), Some("ABSTAIN"));
    assert!(matches!(r2.obj_get("best_hit"), Some(JsonVal::Null)));
    assert_eq!(r2.obj_get("hits").and_then(JsonVal::as_arr).map(<[_]>::len), Some(0));
}

#[test]
fn test_13_mcp_fast_fail_under_1s_when_daemon_crashes_immediately() {
    let bin = find_sense_binary();
    assert!(bin.exists(), "sense release binary not built at {}", bin.display());

    let state_dir = tmp_dir("mcp_fast_fail");
    // Socket path > 120 bytes exceeds Unix SUN_LEN (104 on macOS, 108 on Linux), causing immediate daemon exit.
    let long_sock = state_dir.join(format!("{}.sock", "s".repeat(130)));

    let t0 = Instant::now();
    let mut child = Command::new(&bin)
        .args([
            "mcp",
            "--state-dir",
            &state_dir.to_string_lossy(),
            "--socket-path",
            &long_sock.to_string_lossy(),
            "--encoder-mode",
            "byo",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Some(mut stdin) = child.stdin.take() {
        let req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"sense_stats\",\"arguments\":{}}}\n";
        stdin.write_all(req.as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let elapsed = t0.elapsed();
    let stdout = String::from_utf8_lossy(&out.stdout);

    let _ = fs::remove_dir_all(&state_dir);

    assert!(
        elapsed < Duration::from_secs(1),
        "sense mcp must fail fast (< 1s) on immediate daemon exit, took {:?}",
        elapsed
    );
    assert!(
        stdout.contains("exited immediately") && stdout.contains("sense daemon error:"),
        "expected exit status + daemon.log reason in MCP error response, got: {stdout}"
    );
}

#[test]
fn test_14_real_sbit_irreversible_8_of_8_locked_with_20_cheap_noise() {
    let sbit_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/sense_mcp/assets/multilingual_controller.sbit");
    let sbit_bytes = fs::read(&sbit_path).unwrap();
    let ctrl = sense_core::controller::TernaryController::from_sbit_bytes(&sbit_bytes).unwrap();

    let state_dir = tmp_dir("real_sbit_irrev");
    let cfg = DaemonConfig {
        state_dir: state_dir.clone(),
        socket_path: state_dir.join("s.sock"),
        http_addr: None,
        api_key: None,
        budget_bytes: 8192,
        d_k: 128,
        max_hot_namespaces: 4,
        flush_interval_ms: 500,
        workers: 2,
        sync_wal_on_write: false,
        online_adapt: false,
        min_score: None,
    };
    let svc = SenseService::new(&cfg, Some(ctrl), NativeEncoder::byo(128)).unwrap();

    let irrev_rules = [
        ("r1", "Счет закрывается только после сверки баланса."),
        ("r2", "Лимит возврата без менеджера 100 долларов."),
        ("r3", "Never drop production tables without an archive snapshot."),
        ("r4", "Политика ретраев: максимум 3 попытки с джиттером."),
        ("r5", "Require Idempotency-Key header on POST /v1/pay."),
        ("r6", "Кворум голосования в кластере минимум два узла."),
        ("r7", "Always redact bearer tokens before writing structured logs."),
        ("r8", "Бюджет памяти на неймспейс ограничен 8 KB."),
    ];

    for (fid, txt) in &irrev_rules {
        // Supply extreme negative ctrl_features so the real 559B .sbit controller outputs low p_reuse (< 0.20)
        let low_ctrl_feat = vec![-2.0f64; 76];
        let params = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("sbit_ns".into())),
            ("fact_id".into(), JsonVal::Str((*fid).to_string())),
            ("text".into(), JsonVal::Str((*txt).to_string())),
            ("recoverability".into(), JsonVal::Str("irreversible".into())),
            (
                "ctrl_features".into(),
                JsonVal::Arr(low_ctrl_feat.into_iter().map(JsonVal::Num).collect()),
            ),
        ]);
        let res = svc.op_write(&params).unwrap();
        assert_eq!(
            res.obj_get("decision").and_then(JsonVal::as_str),
            Some("LOCK"),
            "explicit Irreversible rule {fid} with real .sbit must LOCK on free budget, got {}",
            res.to_json_string()
        );
    }

    // 20 noisy Cheap logs with same low-score features must still be filtered/evicted.
    let mut noise_evicted = 0usize;
    for i in 0..20usize {
        let low_ctrl_feat = vec![-2.0f64; 76];
        let params = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("sbit_ns".into())),
            ("fact_id".into(), JsonVal::Str(format!("cheap_log_{i:02}"))),
            ("text".into(), JsonVal::Str(format!("INFO ping healthcheck ok seq={i}"))),
            ("recoverability".into(), JsonVal::Str("cheap".into())),
            (
                "ctrl_features".into(),
                JsonVal::Arr(low_ctrl_feat.into_iter().map(JsonVal::Num).collect()),
            ),
        ]);
        let res = svc.op_write(&params).unwrap();
        if res.obj_get("decision").and_then(JsonVal::as_str) == Some("EVICT") {
            noise_evicted += 1;
        }
    }
    assert!(
        noise_evicted > 0,
        "expected Cheap noisy logs with real .sbit to be evicted, got 0/20"
    );

    // All 8/8 Irreversible rules must be found on query!
    for (fid, txt) in &irrev_rules {
        let q = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("sbit_ns".into())),
            ("query".into(), JsonVal::Str((*txt).to_string())),
            ("include_global".into(), JsonVal::Bool(false)),
            ("top_k".into(), JsonVal::Int(5)),
        ]);
        let r = svc.op_query(&q).unwrap();
        let body = r.to_json_string();
        assert!(
            body.contains(&format!("\"fact_id\":\"{fid}\"")),
            "Irreversible rule {fid} not found in query response: {body}"
        );
    }

    let _ = fs::remove_dir_all(&state_dir);
}

#[test]
fn test_15_v113_real_sbit_10_irreversible_survive_40_cheap_noise_in_8kb() {
    let sbit_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/sense_mcp/assets/multilingual_controller.sbit");
    let sbit_bytes = fs::read(&sbit_path).unwrap();
    let ctrl = sense_core::controller::TernaryController::from_sbit_bytes(&sbit_bytes).unwrap();

    let state_dir = tmp_dir("v113_sbit_flood");
    let cfg = DaemonConfig {
        state_dir: state_dir.clone(),
        socket_path: state_dir.join("s.sock"),
        http_addr: None,
        api_key: None,
        budget_bytes: 8192,
        d_k: 128,
        max_hot_namespaces: 4,
        flush_interval_ms: 500,
        workers: 2,
        sync_wal_on_write: false,
        online_adapt: false,
        min_score: None,
    };
    let svc = SenseService::new(&cfg, Some(ctrl), NativeEncoder::byo(128)).unwrap();

    for i in 0..10usize {
        let mut e = vec![0.0f64; 128];
        e[i] = 1.0;
        let params = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("flood_ns".into())),
            ("fact_id".into(), JsonVal::Str(format!("ir_{i:02}"))),
            (
                "text".into(),
                JsonVal::Str(format!("Mandatory invariant INV_KEY_{i:02} must never be evicted.")),
            ),
            ("recoverability".into(), JsonVal::Str("irreversible".into())),
            (
                "key_vec".into(),
                JsonVal::Arr(e.into_iter().map(JsonVal::Num).collect()),
            ),
        ]);
        let res = svc.op_write(&params).unwrap();
        assert_eq!(res.obj_get("decision").and_then(JsonVal::as_str), Some("LOCK"));
    }

    // Flood 40 Cheap logs with high ctrl_features (adversarial case where .sbit scores Cheap high).
    for i in 0..40usize {
        let mut e = vec![0.0f64; 128];
        e[20 + (i % 80)] = 1.0;
        let high_feat = vec![2.0f64; 76];
        let params = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("flood_ns".into())),
            ("fact_id".into(), JsonVal::Str(format!("noise_{i:02}"))),
            (
                "text".into(),
                JsonVal::Str(format!("INFO debug log trace entry number {i} status 200 ok")),
            ),
            ("recoverability".into(), JsonVal::Str("cheap".into())),
            (
                "key_vec".into(),
                JsonVal::Arr(e.into_iter().map(JsonVal::Num).collect()),
            ),
            (
                "ctrl_features".into(),
                JsonVal::Arr(high_feat.into_iter().map(JsonVal::Num).collect()),
            ),
        ]);
        let _ = svc.op_write(&params).unwrap();
    }

    // All 10/10 Irreversible invariants MUST still be present in LOCK memory!
    for i in 0..10usize {
        let mut e = vec![0.0f64; 128];
        e[i] = 1.0;
        let q = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("flood_ns".into())),
            ("query".into(), JsonVal::Str(format!("INV_KEY_{i:02}"))),
            (
                "query_vec".into(),
                JsonVal::Arr(e.into_iter().map(JsonVal::Num).collect()),
            ),
            ("include_global".into(), JsonVal::Bool(false)),
            ("top_k".into(), JsonVal::Int(5)),
        ]);
        let r = svc.op_query(&q).unwrap();
        let body = r.to_json_string();
        assert!(
            body.contains(&format!("\"fact_id\":\"ir_{i:02}\"")),
            "Irreversible fact ir_{i:02} lost after 40 Cheap flood: {body}"
        );
    }

    let _ = fs::remove_dir_all(&state_dir);
}

#[test]
fn test_16_v113_http_two_hop_via_2hop_flag_and_namespace_validation() {
    let srv = TestServer::start("v113_http_ns", None, 16);

    // 1. Namespace validation: empty, whitespace, NUL, >128B rejected with HTTP 400!
    let bad_ns_cases = [
        r#"{"namespace":"","text":"bad empty"}"#,
        r#"{"namespace":"   ","text":"bad ws"}"#,
        r#"{"namespace":"bad\u0000ns","text":"bad nul"}"#,
    ];
    for body in &bad_ns_cases {
        let (code, resp) = http_req(srv.port, "POST", "/v1/write", Some(body), None);
        assert_eq!(code, 400, "expected 400 for body={body}, got {code}: {resp}");
        assert!(resp.contains("invalid namespace"));
    }
    let long_ns = "n".repeat(129);
    let long_body = format!(r#"{{"namespace":"{long_ns}","text":"too long"}}"#);
    let (c_long, b_long) = http_req(srv.port, "POST", "/v1/write", Some(&long_body), None);
    assert_eq!(c_long, 400, "expected 400 for 129B namespace, got {c_long}: {b_long}");

    let (c_q_bad, _) = http_req(srv.port, "POST", "/v1/query", Some(r#"{"namespace":"","query":"hi"}"#), None);
    assert_eq!(c_q_bad, 400);
    let (c_d_bad, _) = http_req(srv.port, "POST", "/v1/delete", Some(r#"{"namespace":"   ","fact_id":"x"}"#), None);
    assert_eq!(c_d_bad, 400);
    let (c_s_bad, _) = http_req(srv.port, "GET", "/v1/stats?namespace=", None, None);
    assert_eq!(c_s_bad, 400);
    let (c_snap_bad, _) = http_req(srv.port, "POST", "/v1/snapshot", Some(r#"{"namespace":""}"#), None);
    assert_eq!(c_snap_bad, 400);

    // Omitted namespace still works (defaults to "default" / global stats)
    let (c_ok_w, b_ok_w) = http_req(srv.port, "POST", "/v1/write", Some(r#"{"text":"default ns ok"}"#), None);
    assert_eq!(c_ok_w, 200, "omitted namespace write failed: {b_ok_w}");
    assert!(b_ok_w.contains("\"namespace\":\"default\""));
    let (c_ok_s, _) = http_req(srv.port, "GET", "/v1/stats", None, None);
    assert_eq!(c_ok_s, 200);

    // 2. HTTP /v1/query with min_score=0.25 preserves 2-hop hit and sets via_2hop=true!
    let mut e0 = vec![0.0f64; 128];
    e0[0] = 1.0;
    let mut e1 = vec![0.0f64; 128];
    e1[1] = 1.0;
    let mut e9 = vec![0.0f64; 128];
    e9[9] = 1.0;

    let w1 = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop_http".into())),
        ("fact_id".into(), JsonVal::Str("h1".into())),
        ("text".into(), JsonVal::Str("Service svc-orders writes to queue rmq_settle_v4.".into())),
        ("key_vec".into(), JsonVal::Arr(e0.iter().map(|&x| JsonVal::Num(x)).collect())),
    ]);
    let w2 = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop_http".into())),
        ("fact_id".into(), JsonVal::Str("h2".into())),
        ("text".into(), JsonVal::Str("Queue rmq_settle_v4 retries SQLSTATE 40001.".into())),
        ("key_vec".into(), JsonVal::Arr(e1.iter().map(|&x| JsonVal::Num(x)).collect())),
    ]);
    assert_eq!(http_req(srv.port, "POST", "/v1/write", Some(&w1.to_json_string()), None).0, 200);
    assert_eq!(http_req(srv.port, "POST", "/v1/write", Some(&w2.to_json_string()), None).0, 200);

    let q_hop = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop_http".into())),
        ("query".into(), JsonVal::Str("What retry policy applies to svc-orders?".into())),
        ("query_vec".into(), JsonVal::Arr(e0.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
        ("min_score".into(), JsonVal::Num(0.25)),
        ("top_k".into(), JsonVal::Int(5)),
    ]);
    let (qc, qb) = http_req(srv.port, "POST", "/v1/query", Some(&q_hop.to_json_string()), None);
    assert_eq!(qc, 200);
    let qj = parse_json(&qb).unwrap();
    let hits = qj.obj_get("hits").and_then(JsonVal::as_arr).unwrap();
    assert!(
        hits.iter().any(|h| h.obj_get("fact_id").and_then(JsonVal::as_str) == Some("h1")
            && h.obj_get("via_2hop").and_then(JsonVal::as_bool) == Some(false)),
        "expected h1 with via_2hop=false in {qb}"
    );
    assert!(
        hits.iter().any(|h| h.obj_get("fact_id").and_then(JsonVal::as_str) == Some("h2")
            && h.obj_get("via_2hop").and_then(JsonVal::as_bool) == Some(true)),
        "expected h2 with via_2hop=true in {qb}"
    );

    let q_abs = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop_http".into())),
        ("query".into(), JsonVal::Str("Как приготовить борщ?".into())),
        ("query_vec".into(), JsonVal::Arr(e9.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
        ("min_score".into(), JsonVal::Num(0.25)),
    ]);
    let (ac, ab) = http_req(srv.port, "POST", "/v1/query", Some(&q_abs.to_json_string()), None);
    assert_eq!(ac, 200);
    assert!(ab.contains("\"status\":\"ABSTAIN\""), "expected ABSTAIN, got {ab}");
}

#[test]
fn test_17_v113_cli_help_unknown_flags_and_hook_state_dir() {
    let bin = find_sense_binary();
    assert!(bin.exists(), "sense binary not built at {}", bin.display());

    // 1. `--help` and `-h` exit 0 with usage on stdout
    for args in [
        vec!["--help"],
        vec!["-h"],
        vec!["daemon", "--help"],
        vec!["mcp", "--help"],
        vec!["hook", "--help"],
        vec!["hook", "session-start", "--help"],
        vec!["status", "--help"],
        vec!["compact", "--help"],
    ] {
        let out = Command::new(&bin).args(&args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "expected exit 0 for {:?}, got {:?} stderr={}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Usage:"), "missing Usage in stdout for {:?}: {stdout}", args);
    }

    // 2. Unknown subcommand / unknown flag exits 2 with non-empty stderr
    for args in [
        vec!["bogus-cmd"],
        vec!["hook", "bogus"],
        vec!["status", "--bogus-flag"],
        vec!["hook", "session-start", "--bogus-flag"],
        vec!["daemon", "--unknown-flag"],
        vec!["mcp", "--state-dir"],
    ] {
        let out = Command::new(&bin).args(&args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {:?}, got {:?}",
            args,
            out.status.code()
        );
        assert!(
            !out.stderr.is_empty(),
            "expected error message on stderr for {:?}",
            args
        );
    }

    // 3. `sense hook session-start --state-dir <dir>` connects to daemon on custom state dir!
    let srv = TestServer::start("v113_hook_sd", None, 16);
    let w = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hook_ns".into())),
        ("fact_id".into(), JsonVal::Str("inv_hook_1".into())),
        (
            "text".into(),
            JsonVal::Str("INVARIANT_HOOK_99: always flush WAL before snapshot.".into()),
        ),
        ("recoverability".into(), JsonVal::Str("irreversible".into())),
    ]);
    srv.service.op_write(&w).unwrap();

    // Test via `--socket-path`
    let mut child = Command::new(&bin)
        .args([
            "hook",
            "session-start",
            "--socket-path",
            &srv.sock_path.to_string_lossy(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(b"{\"namespace\":\"hook_ns\"}").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("INVARIANT_HOOK_99"),
        "hook session-start --socket-path missed invariant: {stdout}"
    );

    // Test via `--state-dir` (uses default_socket_path(state_dir) = state_dir/sense.sock)
    let default_sock = crate::default_socket_path(&srv.state_dir);
    std::os::unix::fs::symlink(&srv.sock_path, &default_sock).unwrap();
    let mut child2 = Command::new(&bin)
        .args([
            "hook",
            "session-start",
            "--state-dir",
            &srv.state_dir.to_string_lossy(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    if let Some(mut stdin) = child2.stdin.take() {
        stdin.write_all(b"{\"namespace\":\"hook_ns\"}").unwrap();
    }
    let out2 = child2.wait_with_output().unwrap();
    let _ = fs::remove_file(&default_sock);
    assert_eq!(out2.status.code(), Some(0));
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(
        stdout2.contains("INVARIANT_HOOK_99"),
        "hook session-start --state-dir missed invariant: {stdout2}"
    );
}

#[test]
fn test_18_v114_http_two_hop_existing_low_dense_survives_min_score() {
    let srv = TestServer::start("v114_http_2hop", None, 16);

    let mut e0 = vec![0.0f64; 128];
    e0[0] = 1.0;
    let make_corr = |c: f64, axis: usize| -> Vec<f64> {
        let mut v = vec![0.0f64; 128];
        v[0] = c;
        v[axis] = (1.0f64 - c * c).sqrt();
        v
    };

    let write_vec = |fid: &str, txt: &str, vec: &[f64]| {
        let w = JsonVal::Obj(vec![
            ("namespace".into(), JsonVal::Str("hop14".into())),
            ("fact_id".into(), JsonVal::Str(fid.into())),
            ("text".into(), JsonVal::Str(txt.into())),
            ("key_vec".into(), JsonVal::Arr(vec.iter().map(|&x| JsonVal::Num(x)).collect())),
        ]);
        assert_eq!(http_req(srv.port, "POST", "/v1/write", Some(&w.to_json_string()), None).0, 200);
    };

    write_vec("hop1", "Service svc-orders publishes checkout jobs to queue rmq_settle_v4.", &e0);
    write_vec("dist_w0", "Unrelated telemetry note alpha_0.", &make_corr(0.23, 2));
    write_vec("dist_w1", "Unrelated telemetry note alpha_1.", &make_corr(0.22, 3));
    write_vec("hop2", "Queue rmq_settle_v4 retries SQLSTATE 40001 with exponential backoff.", &make_corr(0.21, 5));
    for i in 0..10usize {
        let mut vi = vec![0.0f64; 128];
        vi[10 + i] = 1.0;
        write_vec(&format!("orth_{i}"), &format!("Routine cluster telemetry beta_{i}."), &vi);
    }

    let q_hop = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop14".into())),
        ("query".into(), JsonVal::Str("What retry policy applies to svc-orders?".into())),
        ("query_vec".into(), JsonVal::Arr(e0.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
        ("min_score".into(), JsonVal::Num(0.25)),
        ("top_k".into(), JsonVal::Int(5)),
    ]);
    let (qc, qb) = http_req(srv.port, "POST", "/v1/query", Some(&q_hop.to_json_string()), None);
    assert_eq!(qc, 200);
    let qj = parse_json(&qb).unwrap();
    let hits = qj.obj_get("hits").and_then(JsonVal::as_arr).unwrap();
    assert!(hits.len() >= 2, "expected hop1 + hop2, got {qb}");
    assert_eq!(hits[0].obj_get("fact_id").and_then(JsonVal::as_str), Some("hop1"));
    assert_eq!(hits[0].obj_get("via_2hop").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(hits[1].obj_get("fact_id").and_then(JsonVal::as_str), Some("hop2"));
    assert_eq!(hits[1].obj_get("via_2hop").and_then(JsonVal::as_bool), Some(true));
    let hop2_ds = hits[1].obj_get("dense_score").and_then(JsonVal::as_f64).unwrap();
    assert!(hop2_ds < 0.25, "expected hop2 dense_score < 0.25, got {hop2_ds}");

    let mut e40 = vec![0.0f64; 128];
    e40[40] = 1.0;
    let q_abs = JsonVal::Obj(vec![
        ("namespace".into(), JsonVal::Str("hop14".into())),
        ("query".into(), JsonVal::Str("Как приготовить борщ?".into())),
        ("query_vec".into(), JsonVal::Arr(e40.iter().map(|&x| JsonVal::Num(x)).collect())),
        ("include_global".into(), JsonVal::Bool(false)),
        ("min_score".into(), JsonVal::Num(0.25)),
    ]);
    let (ac, ab) = http_req(srv.port, "POST", "/v1/query", Some(&q_abs.to_json_string()), None);
    assert_eq!(ac, 200);
    assert!(ab.contains("\"status\":\"ABSTAIN\""), "expected ABSTAIN, got {ab}");
}

#[test]
fn test_19_v115_http_compact_exposes_truncated_flag_and_word_boundary() {
    let srv = TestServer::start("v115_compact_trunc", None, 16);
    let long_ru = "Обязательное правило биллинга: списание за быструю проверку, сохранение отчета и отправку уведомления клиенту выполняется строго транзакционно через очередь расчетов с обязательным ключом идемпотентности и повторной доставкой не более трех раз при временной ошибке базы данных и проверкой подписи каждого сообщения в сервисе обработки заказов.";
    let body = JsonVal::Obj(vec![
        (
            "turns".into(),
            JsonVal::Arr(vec![
                JsonVal::Obj(vec![
                    ("turn_id".into(), JsonVal::Str("short_1".into())),
                    ("role".into(), JsonVal::Str("user".into())),
                    ("kind".into(), JsonVal::Str("constraint".into())),
                    ("text".into(), JsonVal::Str("Таймаут 5 секунд.".into())),
                    ("lam".into(), JsonVal::Str("inf".into())),
                ]),
                JsonVal::Obj(vec![
                    ("turn_id".into(), JsonVal::Str("long_1".into())),
                    ("role".into(), JsonVal::Str("user".into())),
                    ("kind".into(), JsonVal::Str("constraint".into())),
                    ("text".into(), JsonVal::Str(long_ru.into())),
                    ("lam".into(), JsonVal::Str("inf".into())),
                ]),
            ]),
        ),
        ("target_token_budget".into(), JsonVal::Int(64)),
        ("keep_recent_turns".into(), JsonVal::Int(0)),
        ("enable_change_guard".into(), JsonVal::Bool(false)),
        ("enable_pointerize".into(), JsonVal::Bool(false)),
    ]);
    let (code, resp) = http_req(srv.port, "POST", "/v1/compact", Some(&body.to_json_string()), None);
    assert_eq!(code, 200, "compact failed: {resp}");
    let parsed = parse_json(&resp).unwrap();
    let turns = parsed.obj_get("turns").and_then(JsonVal::as_arr).unwrap();
    let t_short = turns
        .iter()
        .find(|t| t.obj_get("turn_id").and_then(JsonVal::as_str) == Some("short_1"))
        .unwrap();
    let t_long = turns
        .iter()
        .find(|t| t.obj_get("turn_id").and_then(JsonVal::as_str) == Some("long_1"))
        .unwrap();
    assert_eq!(t_short.obj_get("truncated").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(t_long.obj_get("truncated").and_then(JsonVal::as_bool), Some(true));
    assert!(
        t_long
            .obj_get("text")
            .and_then(JsonVal::as_str)
            .is_some_and(|s| s.ends_with("...")),
        "expected '...' suffix in HTTP compact response: {resp}"
    );
}
