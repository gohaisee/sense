#!/usr/bin/env python3
"""sense-mcp-bridge (v0.4) - Ultra-Light Stdlib-Only Stdio JSON-RPC 2.0 MCP Bridge.

Zero heavy imports (0 numpy, 0 onnxruntime, 0 torch, startup < 40 ms, RSS ~15 MB!).
Lazily starts `sense_daemon.py` in background if the Unix socket is unavailable, and
transparently reconnects & retries if the daemon restarts or is SIGKILLed.

Exposed MCP Tools:
  - `sense_write(text, fact_id?, namespace?, recoverability?, tags?)`
  - `sense_query(query, namespace?, include_global=true, top_k=5)`
  - `sense_stats(namespace?)`
  - `sense_snapshot(namespace?)`
  - `sense_namespaces()`
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

MCP_DIR = Path(__file__).resolve().parent
REPO_ROOT = MCP_DIR.parents[1]
DAEMON_PY = MCP_DIR / "daemon.py"
_NS_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def default_state_dir() -> Path:
    env_dir = os.environ.get("SENSE_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "sense-memory"
    return Path.home() / ".local" / "share" / "sense-memory"


def default_daemon_python() -> str:
    env_py = os.environ.get("SENSE_DAEMON_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def detect_namespace_from_cwd(cwd: str | None = None) -> str:
    p = Path(cwd or os.getcwd()).resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            cleaned = _NS_SAFE_RE.sub("_", cand.name).strip("._-").lower()
            return cleaned[:64] or "global"
    return "global"


class DaemonRPCClient:
    """Persistent Unix-socket client with lazy daemon auto-start and automatic SIGKILL reconnect."""

    def __init__(
        self,
        state_dir: Path,
        socket_path: Path | None = None,
        budget_bytes: int = 32768,
        daemon_python: str | None = None,
        timeout_sec: float = 15.0,
    ):
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.socket_path = Path(socket_path).expanduser() if socket_path else (self.state_dir / "sense.sock")
        self.budget_bytes = int(budget_bytes)
        self.daemon_python = daemon_python or default_daemon_python()
        self.timeout_sec = float(timeout_sec)
        self._sock: socket.socket | None = None
        self._rfile = None

    def _close_sock(self):
        try:
            if self._rfile:
                self._rfile.close()
        except OSError:
            pass
        try:
            if self._sock:
                self._sock.close()
        except OSError:
            pass
        self._sock = None
        self._rfile = None

    def _connect(self) -> bool:
        self._close_sock()
        if not self.socket_path.exists():
            return False
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout_sec)
        try:
            s.connect(str(self.socket_path))
        except OSError:
            s.close()
            return False
        self._sock = s
        self._rfile = s.makefile("rb")
        return True

    def _ensure_daemon_running(self):
        if self._connect():
            return
        # Coordinate concurrent lazy startups across 10+ windows via autostart.lock
        start_lock = self.state_dir / "autostart.lock"
        with open(start_lock, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                if self._connect():
                    return
                log_path = self.state_dir / "daemon.log"
                env = os.environ.copy()
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                cmd = [
                    self.daemon_python,
                    str(DAEMON_PY),
                    "--state-dir", str(self.state_dir),
                    "--socket-path", str(self.socket_path),
                    "--budget-bytes", str(self.budget_bytes),
                ]
                with open(log_path, "ab") as logf:
                    subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=logf,
                        stderr=logf,
                        start_new_session=True,
                        env=env,
                        close_fds=True,
                    )
                deadline = time.monotonic() + 12.0
                while time.monotonic() < deadline:
                    if self._connect():
                        return
                    time.sleep(0.05)
                raise RuntimeError(f"sense-daemon failed to start within 12s (see {log_path})")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def request(self, op: str, params: dict | None = None) -> dict:
        payload = (json.dumps({"op": op, "params": params or {}}, ensure_ascii=False) + "\n").encode("utf-8")
        last_err = None
        for attempt in range(6):
            try:
                if self._sock is None:
                    self._ensure_daemon_running()
                self._sock.sendall(payload)
                line = self._rfile.readline()
                if not line:
                    raise ConnectionResetError("EOF from sense-daemon")
                return json.loads(line.decode("utf-8"))
            except (OSError, ConnectionError, json.JSONDecodeError) as exc:
                last_err = exc
                self._close_sock()
                time.sleep(0.05 * (attempt + 1))
                try:
                    self._ensure_daemon_running()
                except Exception:
                    pass
        raise RuntimeError(f"sense-daemon RPC failed after retries: {last_err}")

    def close(self):
        self._close_sock()


TOOLS_SCHEMA = [
    {
        "name": "sense_write",
        "description": "Write a fact or invariant into SENSE v0.5 3-mode bi-temporal memory (LOCK / BitPointer / EVICT) under strict per-namespace byte budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Fact text (RU, EN, or mixed code/domain text)"},
                "fact_id": {"type": "string", "description": "Optional stable ID (overwriting updates in-place with zero stale leaks)"},
                "namespace": {"type": "string", "description": "Isolated project namespace (defaults to current git repo or 'global')"},
                "recoverability": {"type": "string", "enum": ["irreversible", "cheap", "tool"], "default": "irreversible"},
                "tags": {"type": "array", "items": {"type": "string"}, "default": []},
                "source_ref": {"type": "string", "default": ""},
                "auto_supersede": {"type": "boolean", "default": False, "description": "Opt-in zero-LLM ChangeGuard semantic supersede for structured engineering facts"},
                "supersedes_fact_id": {"type": "string", "description": "Optional explicit fact_id archived into bi-temporal history"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "sense_query",
        "description": "Query SENSE v0.5 memory via Pure-Rust Hybrid BM25+RRF + Two-Tier L1 (INT8 LOCK) -> L2 (SIMD Ternary BitPointer), with optional bi-temporal as_of/include_history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language or exact-ID question (RU or EN)"},
                "namespace": {"type": "string", "description": "Target namespace (defaults to current git repo or 'global')"},
                "include_global": {"type": "boolean", "default": True},
                "hybrid": {"type": "boolean", "default": True, "description": "Enable Pure-Rust BM25+RRF exact-ID + semantic fusion"},
                "enable_graph_hop": {"type": "boolean", "default": True, "description": "Enable Pure-Rust 2-Hop CSR Micro-Graph associative recall"},
                "as_of": {"type": "integer", "description": "Optional bi-temporal point-in-time step for historical queries"},
                "include_history": {"type": "boolean", "default": False, "description": "Include superseded historical facts"},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "sense_stats",
        "description": "Report byte usage, LOCK/PTR counts, SIMD backend, and daemon RSS for one namespace or all namespaces.",
        "inputSchema": {
            "type": "object",
            "properties": {"namespace": {"type": "string"}},
        },
    },
    {
        "name": "sense_snapshot",
        "description": "Atomically flush SSNP v3 bi-temporal snapshot(s) to disk for one namespace or all active namespaces.",
        "inputSchema": {
            "type": "object",
            "properties": {"namespace": {"type": "string"}},
        },
    },
    {
        "name": "sense_namespaces",
        "description": "List all active memory namespaces with LOCK/PTR counts and byte utilization.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "sense_compact",
        "description": "1ms Zero-LLM turn-level context compactor (KEEP_VERBATIM / POINTERIZE / DROP + ChangeGuard) guaranteeing out_tokens <= target_token_budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "turns": {"type": "array", "items": {"type": "object"}, "description": "Chronological list of turns (turn_id, role, kind, text, token_count, source_ref, lam)"},
                "target_token_budget": {"type": "integer", "default": 4000, "minimum": 64},
                "keep_recent_turns": {"type": "integer", "default": 6, "minimum": 0},
                "enable_change_guard": {"type": "boolean", "default": True},
                "enable_pointerize": {"type": "boolean", "default": True},
            },
            "required": ["turns"],
        },
    },
]


def _send_json(msg: dict):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_rpc(client: DaemonRPCClient, default_ns: str, req: dict) -> dict | None:
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected object"}}
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected object"}}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "sense-memory", "version": "0.7.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        elif not isinstance(args, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid tool arguments"}}
        try:
            if name == "sense_write":
                if "text" not in args:
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "sense_write requires 'text'"}}
                call_p = dict(args)
                call_p.setdefault("namespace", default_ns)
                dresp = client.request("write", call_p)
            elif name == "sense_query":
                if "query" not in args and "question" not in args:
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "sense_query requires 'query'"}}
                call_p = dict(args)
                if "query" not in call_p:
                    call_p["query"] = call_p["question"]
                call_p.setdefault("namespace", default_ns)
                dresp = client.request("query", call_p)
            elif name == "sense_stats":
                dresp = client.request("stats", dict(args))
            elif name == "sense_snapshot":
                dresp = client.request("snapshot", dict(args))
            elif name == "sense_namespaces":
                dresp = client.request("namespaces", {})
            elif name == "sense_compact":
                if "turns" not in args:
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "sense_compact requires 'turns'"}}
                dresp = client.request("compact", dict(args))
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}

            if not dresp.get("ok"):
                return {"jsonrpc": "2.0", "id": req_id, "error": dresp.get("error", {"code": -32000, "message": "daemon error"})}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(dresp["result"], ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main():
    parser = argparse.ArgumentParser(description="SENSE v0.4 stdlib-only stdio MCP bridge.")
    parser.add_argument("--state-dir", type=str, default=str(default_state_dir()))
    parser.add_argument("--socket-path", type=str, default=None)
    parser.add_argument("--budget-bytes", type=int, default=32768)
    parser.add_argument("--namespace", type=str, default=None)
    parser.add_argument("--daemon-python", type=str, default=None)
    args = parser.parse_args()

    default_ns = args.namespace or detect_namespace_from_cwd()
    client = DaemonRPCClient(
        state_dir=Path(args.state_dir),
        socket_path=Path(args.socket_path) if args.socket_path else None,
        budget_bytes=args.budget_bytes,
        daemon_python=args.daemon_python,
    )
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                _send_json({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                continue
            resp = handle_rpc(client, default_ns, req)
            if resp is not None:
                _send_json(resp)
    finally:
        client.close()


if __name__ == "__main__":
    main()
