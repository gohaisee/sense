#!/usr/bin/env python3
"""KV-cache-friendly OpenAI-compatible proxy with Zero-LLM `sense compact` for local OpenAI-compatible LLM servers (llama.cpp / Ollama / vLLM / OpenCode).

Zero external dependencies (Python 3 stdlib only, 0 VRAM).
- Preserves OpenAI `assistant(tool_calls) <-> tool(tool_call_id)` pairing 100% (rewrites only `content`).
- Preserves KV-cache prefix via stepped compaction: compacts only when active tokens >= trigger_tokens,
  and replays the exact same prefix overrides on subsequent turns until the tail grows again.
- Streams SSE (`stream: true`) chunk-by-chunk with immediate flush.
- Fail-open: any `sense` error/timeout falls back to forwarding the original request untouched.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

CONSTRAINT_RE = re.compile(
    r"\b(правил|запрещ|нельзя|никогда|обязательно|не трог|rule|must not|never|forbid|do not|don't)\b",
    re.I,
)
DECISION_RE = re.compile(
    r"\b(root cause|решение|причина|итог|вывод|decision|fixed|fix:)\b",
    re.I,
)
ERROR_RE = re.compile(
    r"(FAIL\b|ERROR\b|panic:|Traceback|SQLSTATE|exit code [1-9]|Exception|compilation failed)",
    re.I,
)


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]


def est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def content_to_str(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def build_tool_call_map(messages: list[dict]) -> dict[str, tuple[str, str]]:
    """Map tool_call_id -> (tool_name, ref_hint)."""
    tc_map: dict[str, tuple[str, str]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            tc_id = tc.get("id")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "tool")
            raw_args = fn.get("arguments") or ""
            ref = ""
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        ref = str(
                            parsed.get("file_path")
                            or parsed.get("path")
                            or parsed.get("command")
                            or parsed.get("pattern")
                            or ""
                        )
                except json.JSONDecodeError:
                    ref = raw_args[:60]
            if tc_id:
                tc_map[str(tc_id)] = (name, " ".join(ref.split())[:100])
    return tc_map


def classify_message(idx: int, msg: dict, tc_map: dict[str, tuple[str, str]]) -> dict:
    role = str(msg.get("role") or "user")
    txt = content_to_str(msg.get("content"))
    kind = "chat"
    lam = 0.5
    source_ref = f"msg:{idx}"

    if role == "user":
        if CONSTRAINT_RE.search(txt[:1000]):
            kind, lam = "constraint", 1e9
        else:
            kind, lam = "chat", 0.5
    elif role == "assistant":
        if DECISION_RE.search(txt[:1000]):
            kind, lam = "decision", 1e9
        else:
            kind, lam = "chat", 0.35
    elif role == "tool":
        tc_id = str(msg.get("tool_call_id") or "")
        tname, ref = tc_map.get(tc_id, (str(msg.get("name") or "tool"), ""))
        tlow = tname.lower()
        source_ref = ref or f"{tname}:{tc_id[:8]}"
        if ERROR_RE.search(txt[:2000]):
            kind, lam = "error", 0.85
        elif any(k in tlow for k in ("read", "view", "cat", "file")):
            kind, lam = "file_read", 0.08
        elif "diff" in tlow:
            kind, lam = "diff", 0.12
        elif any(k in tlow for k in ("grep", "search", "glob", "find", "list")):
            kind, lam = "search", 0.05
        else:
            kind, lam = "log", 0.05

    return {
        "turn_id": f"m{idx}",
        "role": role if role in ("system", "user", "assistant", "tool") else "user",
        "kind": kind,
        "lam": lam,
        "source_ref": source_ref,
        "text": txt,
    }


class ProxyState:
    def __init__(self, args: argparse.Namespace):
        self.upstream_host = args.upstream_host
        self.upstream_port = args.upstream_port
        self.sense_bin = args.sense_bin
        self.sbit_path = args.sbit
        self.trigger_tokens = args.trigger_tokens
        self.target_tokens = args.target_tokens
        self.keep_recent = args.keep_recent
        self.keep_recent_tokens = args.keep_recent_tokens
        self.min_msg_chars = args.min_msg_chars
        self.state_file = os.path.expanduser(args.state_file) if args.state_file else ""

        self.lock = threading.Lock()
        # session_key -> {"cut_idx": int, "overrides": {msg_idx: (orig_sha, new_text)}}
        self.sessions: OrderedDict[str, dict] = OrderedDict()
        self.max_sessions = 32
        self._load_state()
        self.stats = {
            "requests": 0,
            "chat_requests": 0,
            "compactions": 0,
            "prefix_cache_replays": 0,
            "tokens_before_total": 0,
            "tokens_after_total": 0,
            "tokens_saved_total": 0,
            "last_sense_ms": 0.0,
            "fail_open_errors": 0,
        }

    def _load_state(self) -> None:
        if not self.state_file or not os.path.exists(self.state_file):
            return
        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for skey, entry in (raw.get("sessions") or {}).items():
                overrides = {
                    int(k): (str(v[0]), str(v[1]))
                    for k, v in (entry.get("overrides") or {}).items()
                    if isinstance(v, list) and len(v) == 2
                }
                self.sessions[str(skey)] = {"cut_idx": int(entry.get("cut_idx", 0)), "overrides": overrides}
            while len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
            sys.stderr.write(f"[sense-proxy] loaded {len(self.sessions)} persisted session(s) from {self.state_file}\n")
        except Exception as e:
            sys.stderr.write(f"[sense-proxy] ignore corrupt state file {self.state_file}: {e}\n")

    def _save_state_locked(self) -> None:
        if not self.state_file:
            return
        try:
            parent = os.path.dirname(self.state_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            data = {
                "version": 1,
                "sessions": {
                    skey: {
                        "cut_idx": entry["cut_idx"],
                        "overrides": {str(k): [v[0], v[1]] for k, v in entry["overrides"].items()},
                    }
                    for skey, entry in self.sessions.items()
                },
            }
            tmp = self.state_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_file)
        except Exception as e:
            sys.stderr.write(f"[sense-proxy] failed to save state {self.state_file}: {e}\n")

    def _session_key(self, messages: list[dict]) -> str:
        head = []
        for m in messages[:2]:
            head.append(f"{m.get('role')}:{content_to_str(m.get('content'))[:512]}")
        return sha16("\n".join(head))

    def process_messages(self, messages: list[dict]) -> tuple[list[dict], dict]:
        if not isinstance(messages, list) or len(messages) <= self.keep_recent + 2:
            return messages, {"compacted": False}

        skey = self._session_key(messages)
        msgs = [dict(m) for m in messages]
        orig_tokens = sum(est_tokens(content_to_str(m.get("content"))) for m in msgs)

        # 1) Replay cached prefix overrides so KV-cache prefix stays byte-identical!
        replayed = 0
        with self.lock:
            sess = self.sessions.get(skey)
            if sess is not None:
                self.sessions.move_to_end(skey)
                overrides = sess["overrides"]
                for idx, (orig_hash, new_text) in overrides.items():
                    if idx < len(msgs):
                        cur_txt = content_to_str(msgs[idx].get("content"))
                        if sha16(cur_txt) == orig_hash:
                            msgs[idx]["content"] = new_text
                            replayed += 1

        cur_tokens = sum(est_tokens(content_to_str(m.get("content"))) for m in msgs)
        if cur_tokens < self.trigger_tokens:
            with self.lock:
                if replayed > 0:
                    self.stats["prefix_cache_replays"] += 1
                    self.stats["tokens_before_total"] += orig_tokens
                    self.stats["tokens_after_total"] += cur_tokens
                    self.stats["tokens_saved_total"] += max(0, orig_tokens - cur_tokens)
            return msgs, {"compacted": False, "replayed": replayed, "tokens": cur_tokens}

        # 2) Trigger stepped compaction on [1 .. cut_idx)
        # Keep up to `keep_recent` tail messages, capped by `keep_recent_tokens` (always keeping >= 2 tail msgs)
        tail_tok = 0
        kept_tail = 0
        for j in range(len(msgs) - 1, 1, -1):
            t_j = est_tokens(content_to_str(msgs[j].get("content")))
            if kept_tail >= 2 and (kept_tail >= self.keep_recent or tail_tok + t_j > self.keep_recent_tokens):
                break
            tail_tok += t_j
            kept_tail += 1
        cut_idx = max(2, len(msgs) - max(2, kept_tail))
        tc_map = build_tool_call_map(msgs)
        turns = []
        idx_map: dict[str, int] = {}
        for i in range(1, cut_idx):
            txt = content_to_str(msgs[i].get("content"))
            # Skip tiny messages or pure tool_call assistant stubs
            if len(txt) < self.min_msg_chars:
                continue
            t = classify_message(i, msgs[i], tc_map)
            turns.append(t)
            idx_map[t["turn_id"]] = i

        if not turns:
            return msgs, {"compacted": False, "replayed": replayed, "tokens": cur_tokens}

        payload = json.dumps(
            {
                "turns": turns,
                "target_token_budget": self.target_tokens,
                "keep_recent_turns": 0,
                "enable_change_guard": True,
                "enable_pointerize": True,
            },
            ensure_ascii=False,
        )

        t0 = time.perf_counter()
        try:
            cmd = [self.sense_bin, "compact"]
            if self.sbit_path:
                cmd += ["--sbit", self.sbit_path]
            proc = subprocess.run(
                cmd,
                input=payload,
                text=True,
                capture_output=True,
                timeout=0.5,
                check=True,
            )
            sense_ms = (time.perf_counter() - t0) * 1000.0
            comp = json.loads(proc.stdout)
        except Exception as e:
            with self.lock:
                self.stats["fail_open_errors"] += 1
            sys.stderr.write(f"[sense-proxy] fail-open on compact: {e}\n")
            return msgs, {"compacted": False, "error": str(e)}

        new_overrides: dict[int, tuple[str, str]] = {}
        for ct in comp.get("turns") or []:
            tid = ct.get("turn_id")
            if tid not in idx_map:
                continue
            i = idx_map[tid]
            action = ct.get("action")
            orig_raw = content_to_str(messages[i].get("content"))
            orig_h = sha16(orig_raw)
            if action == "POINTERIZE":
                replacement = str(ct.get("text") or "")
            elif action == "SUPERSEDED":
                replacement = (
                    f"[SUPERSEDED by {ct.get('superseded_by')} | "
                    f"ref={ct.get('source_ref')} | saved {ct.get('orig_tokens')}t]"
                )
            elif action == "DROP":
                replacement = (
                    f"[COMPACTED low-signal {ct.get('kind')} | "
                    f"ref={ct.get('source_ref')} | saved {ct.get('orig_tokens')}t]"
                )
            else:
                continue
            if len(replacement) < len(orig_raw):
                msgs[i]["content"] = replacement
                new_overrides[i] = (orig_h, replacement)

        after_tokens = sum(est_tokens(content_to_str(m.get("content"))) for m in msgs)
        with self.lock:
            existing = self.sessions.get(skey, {"cut_idx": 0, "overrides": {}})
            merged = dict(existing["overrides"])
            merged.update(new_overrides)
            self.sessions[skey] = {"cut_idx": cut_idx, "overrides": merged}
            self.sessions.move_to_end(skey)
            while len(self.sessions) > self.max_sessions:
                self.sessions.popitem(last=False)
            self._save_state_locked()
            self.stats["compactions"] += 1
            self.stats["last_sense_ms"] = round(sense_ms, 2)
            self.stats["tokens_before_total"] += orig_tokens
            self.stats["tokens_after_total"] += after_tokens
            self.stats["tokens_saved_total"] += max(0, orig_tokens - after_tokens)

        sys.stderr.write(
            f"[sense-proxy] compacted session={skey}: {orig_tokens} -> {after_tokens} tok "
            f"(rewrote {len(new_overrides)} msgs in {sense_ms:.2f}ms)\n"
        )
        return msgs, {
            "compacted": True,
            "orig_tokens": orig_tokens,
            "after_tokens": after_tokens,
            "rewrote": len(new_overrides),
            "sense_ms": round(sense_ms, 2),
        }


def make_handler(state: ProxyState):
    class SenseProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass  # quiet access log; compaction events go to stderr

        def _proxy(self, method: str):
            with state.lock:
                state.stats["requests"] += 1

            if method == "GET" and self.path == "/sense-proxy/stats":
                with state.lock:
                    body = json.dumps(
                        {
                            **state.stats,
                            "active_sessions": len(state.sessions),
                            "trigger_tokens": state.trigger_tokens,
                            "target_tokens": state.target_tokens,
                            "keep_recent": state.keep_recent,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            content_len = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            out_body = raw_body
            meta: dict = {}

            if method == "POST" and self.path.rstrip("/").endswith("/chat/completions") and raw_body:
                with state.lock:
                    state.stats["chat_requests"] += 1
                try:
                    req_json = json.loads(raw_body.decode("utf-8"))
                    if isinstance(req_json, dict) and isinstance(req_json.get("messages"), list):
                        new_msgs, meta = state.process_messages(req_json["messages"])
                        if meta.get("compacted") or meta.get("replayed"):
                            req_json["messages"] = new_msgs
                            out_body = json.dumps(req_json, ensure_ascii=False).encode("utf-8")
                except Exception as e:
                    with state.lock:
                        state.stats["fail_open_errors"] += 1
                    sys.stderr.write(f"[sense-proxy] fail-open json parse: {e}\n")

            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "content-length", "connection", "transfer-encoding"):
                    continue
                fwd_headers[k] = v
            if out_body or method == "POST":
                fwd_headers["Content-Length"] = str(len(out_body))

            conn = http.client.HTTPConnection(state.upstream_host, state.upstream_port, timeout=1800)
            try:
                conn.request(method, self.path, body=out_body if out_body else None, headers=fwd_headers)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "")
                is_stream = "text/event-stream" in ctype.lower() or resp.getheader("Transfer-Encoding", "").lower() == "chunked"

                if is_stream:
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in ("transfer-encoding", "content-length", "connection"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.readline() if "text/event-stream" in ctype.lower() else resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        kl = k.lower()
                        if kl in ("transfer-encoding", "content-length", "connection"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
            except Exception as e:
                err = json.dumps({"error": {"message": f"sense-proxy upstream error: {e}"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            finally:
                conn.close()

        def do_GET(self):
            self._proxy("GET")

        def do_POST(self):
            self._proxy("POST")

        def do_OPTIONS(self):
            self._proxy("OPTIONS")

    return SenseProxyHandler


def main():
    ap = argparse.ArgumentParser(description="SENSE compact proxy for local OpenAI-compatible LLM servers (llama.cpp / Ollama / vLLM / OpenCode)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--upstream", default="http://127.0.0.1:18081")
    ap.add_argument("--sense-bin", default="sense")
    ap.add_argument("--sbit", default="")
    ap.add_argument("--trigger-tokens", type=int, default=24000)
    ap.add_argument("--target-tokens", type=int, default=6000)
    ap.add_argument("--keep-recent", type=int, default=8)
    ap.add_argument("--keep-recent-tokens", type=int, default=6000)
    ap.add_argument("--state-file", default="~/.local/share/sense-memory/proxy-sessions.json")
    ap.add_argument("--min-msg-chars", type=int, default=400)
    args = ap.parse_args()

    u = urlparse(args.upstream)
    args.upstream_host = u.hostname or "127.0.0.1"
    args.upstream_port = u.port or 18081

    state = ProxyState(args)
    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
    srv = ReusableHTTPServer((args.host, args.port), make_handler(state))
    sys.stderr.write(
        f"[sense-proxy] listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(trigger={args.trigger_tokens}t, target={args.target_tokens}t, keep_recent={args.keep_recent})\n"
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
