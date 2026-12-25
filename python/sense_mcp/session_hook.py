#!/usr/bin/env python3
"""SessionStart hook for injecting top LOCK invariants into a new agent session.

Stdlib-only, fail-open ({}), < 50 ms socket timeout, strict camelCase protojson output.
"""
import json
import os
from pathlib import Path
import re
import socket
import sys

_NS_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
MAX_CHARS = 900


def _state_dir() -> Path:
    env_dir = os.environ.get("SENSE_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "sense-memory"
    return Path.home() / ".local" / "share" / "sense-memory"


def _detect_namespace(cwd: str) -> str:
    p = Path(cwd).resolve()
    for cand in (p, *p.parents):
        if (cand / ".git").exists():
            cleaned = _NS_SAFE_RE.sub("_", cand.name).strip("._-").lower()
            return cleaned[:64] or "global"
    return "global"


def _query_top_locks(sock_path: Path, namespace: str, limit: int = 5) -> list[dict]:
    if not sock_path.exists():
        return []
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(0.05)
    try:
        s.connect(str(sock_path))
        req = json.dumps({
            "op": "top_locks",
            "params": {"namespace": namespace, "include_global": True, "limit": limit},
        }) + "\n"
        s.sendall(req.encode("utf-8"))
        chunks = []
        while True:
            buf = s.recv(8192)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
        if not chunks:
            return []
        resp = json.loads(b"".join(chunks).split(b"\n", 1)[0].decode("utf-8"))
        if resp.get("ok"):
            return resp.get("result", {}).get("invariants", [])
        return []
    except Exception:
        return []
    finally:
        s.close()


def main():
    cwd = os.getcwd()
    ns_override = os.environ.get("SENSE_NAMESPACE")
    if not sys.stdin.isatty():
        try:
            raw_in = sys.stdin.read(65536).strip()
            if raw_in:
                payload = json.loads(raw_in)
                if isinstance(payload, dict):
                    cwd = str(payload.get("cwd") or payload.get("workspacePath") or cwd)
                    if payload.get("namespace"):
                        ns_override = str(payload["namespace"])
        except Exception:
            pass

    ns = ns_override or _detect_namespace(cwd)
    sock_path = Path(os.environ.get("SENSE_SOCKET_PATH") or (_state_dir() / "sense.sock"))
    invs = _query_top_locks(sock_path, ns, limit=5)
    if not invs:
        sys.stdout.write("{}\n")
        return

    lines = [f"[sense memory invariants | ns:{ns}]"]
    total_len = len(lines[0])
    for item in invs:
        tag = item["namespace"]
        txt = " ".join(str(item["text"]).split())
        if len(txt) > 165:
            txt = txt[:162] + "..."
        bullet = f"- [{tag}] {txt}"
        if total_len + len(bullet) + 1 > MAX_CHARS:
            break
        lines.append(bullet)
        total_len += len(bullet) + 1

    if len(lines) == 1:
        sys.stdout.write("{}\n")
        return

    out = {"injectSteps": [{"systemMessage": {"systemMessage": "\n".join(lines)}}]}
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
