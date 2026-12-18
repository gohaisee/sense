#!/usr/bin/env python3
"""Local CPU-native MCP server (stdio JSON-RPC 2.0) backed by Rust sense_core.

Exposes four tools:
  - sense_write(fact_id, text, source_type, lam, source_ref)
  - sense_query(question, top_k=3)
  - sense_stats()
  - sense_snapshot(action="save"|"load")
"""
import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
PYTHON_ROOT = PKG_DIR.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import sense_core

from sense_mcp.encoder import CPUDenseEncoder, DEFAULT_MODEL_ID

_DATE_RE = re.compile(
    r"\b(19|20)\d{2}\b|\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b",
    re.I,
)
_CAP_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_NUM_RE = re.compile(r"\b\d+\b")

SRC_MAP = {
    "cheap": 0,
    "cheap_local": 0,
    "tool": 1,
    "costly_tool": 1,
    "irrev": 2,
    "irreversible": 2,
}
DEFAULT_LAM = {0: 0.08, 1: 0.45, 2: float("inf")}


class SenseMCPService:
    """Stateful memory service combining Rust sense_core, a CPU encoder, and SQLite."""

    def __init__(
        self,
        state_dir: Path,
        budget_bytes: int = 8192,
        d_k: int = 128,
        sbit_path: Path | None = None,
        proj_path: Path | None = None,
        model_id: str = DEFAULT_MODEL_ID,
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.budget_bytes = int(budget_bytes)
        self.d_k = int(d_k)
        self.model_id = model_id
        self.snapshot_path = self.state_dir / "engine.snapshot"
        self.db_path = self.state_dir / "payload_store.sqlite3"
        self.meta_path = self.state_dir / "service_meta.json"

        sbit = Path(sbit_path) if sbit_path else (PKG_DIR / "assets" / "default_controller.sbit")
        self.controller = sense_core.TernaryController.load_sbit(str(sbit)) if sbit.exists() else None

        pfile = Path(proj_path) if proj_path else (PKG_DIR / "assets" / "default_projector.npz")
        if pfile.exists():
            pz = np.load(pfile)
            self.W_key = pz["W_key"].astype(np.float32)
            self.W_ctrl = pz["W_ctrl"].astype(np.float32)
            self.mu_ctrl = pz["mu_ctrl"].astype(np.float32)
        else:
            self.W_key = None
            self.W_ctrl = None
            self.mu_ctrl = np.zeros(64, dtype=np.float32)

        self.engine = sense_core.SenseCoreEngine(
            budget_bytes=self.budget_bytes,
            d_k=self.d_k,
            codec="ternary_158bit",
            controller=self.controller,
        )

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS facts (
                fact_id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                source_type INTEGER NOT NULL,
                lam REAL NOT NULL,
                source_ref TEXT NOT NULL,
                est_tokens INTEGER NOT NULL
            )"""
        )
        self.conn.commit()

        self._encoder = None
        self._step = 0
        self._seen_ent: OrderedDict[str, int] = OrderedDict()
        self._max_seen_ent = 4096
        self._total_raw_tokens = 0
        self._total_refetches = 0
        self._total_refetch_cost = 0.0

        if self.snapshot_path.exists():
            self.load_snapshot()

    def _get_encoder(self) -> CPUDenseEncoder:
        if self._encoder is None:
            self._encoder = CPUDenseEncoder(self.model_id)
        return self._encoder

    def _encode(self, text: str, is_query: bool) -> tuple[np.ndarray, np.ndarray | None, float]:
        t0 = time.perf_counter()
        raw = self._get_encoder().encode([text], is_query=is_query, batch_size=1)[0]
        ms = (time.perf_counter() - t0) * 1e3
        if self.W_key is not None and raw.size == self.W_key.shape[0]:
            k = raw @ self.W_key
        else:
            k = raw[: self.d_k]
        k = (k / (np.linalg.norm(k) + 1e-8)).astype(np.float32)
        if is_query:
            return k, None, ms
        if self.W_ctrl is not None and raw.size == self.W_ctrl.shape[0]:
            s = raw @ self.W_ctrl
            s = (s / (np.linalg.norm(s) + 1e-8)).astype(np.float32) - self.mu_ctrl
        else:
            s = raw[:64].astype(np.float32)
        return k, s, ms

    def _build_ctrl_features(self, s_sem: np.ndarray, text: str, src: int, lam: float) -> np.ndarray:
        scan_text = text[:8192]
        n_chars = len(text)
        n_words = max(len(scan_text.split()), 1)
        ents = _CAP_RE.findall(scan_text)
        uniq_ents = set(ents)
        rep = sum(self._seen_ent.get(e, 0) for e in uniq_ents) / max(len(uniq_ents), 1) if uniq_ents else 0.0
        for e in uniq_ents:
            if e in self._seen_ent:
                self._seen_ent[e] += 1
                self._seen_ent.move_to_end(e)
            else:
                self._seen_ent[e] = 1
                if len(self._seen_ent) > self._max_seen_ent:
                    self._seen_ent.popitem(last=False)
        extra12 = np.array(
            [
                min(np.log1p(n_chars) / 6.0, 1.5),
                min(n_words / 40.0, 1.5),
                0.0,
                1.0 if _DATE_RE.search(scan_text) else 0.0,
                1.0 if _NUM_RE.search(scan_text) else 0.0,
                1.0 if "?" in scan_text else 0.0,
                min(len(ents) / float(n_words), 1.0),
                min(rep, 3.0) / 3.0,
                1.0,
                1.0 if src == 0 else 0.0,
                1.0 if src == 2 else 0.0,
                1.0 if not np.isfinite(lam) else min(float(lam), 1.0),
            ],
            dtype=np.float32,
        )
        return np.concatenate([s_sem, extra12]).astype(np.float32)

    def save_snapshot(self) -> dict:
        snap_tmp = self.state_dir / "engine.snapshot.tmp"
        meta_tmp = self.state_dir / "service_meta.json.tmp"
        self.engine.save_snapshot(str(snap_tmp))
        os.replace(snap_tmp, self.snapshot_path)
        meta = {
            "step": self._step,
            "total_raw_tokens": self._total_raw_tokens,
            "total_refetches": self._total_refetches,
            "total_refetch_cost": round(self._total_refetch_cost, 6),
        }
        with meta_tmp.open("w") as f:
            json.dump(meta, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(meta_tmp, self.meta_path)
        return {"saved": True, "snapshot_bytes": self.snapshot_path.stat().st_size, **meta}

    def load_snapshot(self) -> dict:
        if not self.snapshot_path.exists():
            return {"loaded": False, "reason": "no snapshot on disk"}
        self.engine.load_snapshot(str(self.snapshot_path))
        if self.meta_path.exists():
            with self.meta_path.open() as f:
                meta = json.load(f)
            self._step = int(meta.get("step", 0))
            self._total_raw_tokens = int(meta.get("total_raw_tokens", 0))
            self._total_refetches = int(meta.get("total_refetches", 0))
            self._total_refetch_cost = float(meta.get("total_refetch_cost", 0.0))
        return {"loaded": True, "used_bytes": self.engine.used_bytes()}

    def sense_write(
        self,
        fact_id: str,
        text: str,
        source_type: str = "irreversible",
        lam: float | str | None = None,
        source_ref: str = "",
    ) -> dict:
        if isinstance(source_type, str):
            if source_type not in SRC_MAP:
                raise ValueError(f"unknown source_type: {source_type!r}")
            src = SRC_MAP[source_type]
        else:
            src = int(source_type)
            if src not in DEFAULT_LAM:
                raise ValueError(f"invalid source_type integer: {src}")
        lam_val = (
            DEFAULT_LAM[src]
            if lam is None
            else (float("inf") if str(lam).lower() == "inf" else float(lam))
        )
        if np.isnan(lam_val):
            lam_val = float("inf")
        sref = source_ref or f"sqlite://facts/{fact_id}"
        est_tokens = max(1, int(len(text.split()) * 1.33))
        self._total_raw_tokens += est_tokens

        k_vec, s_sem, enc_ms = self._encode(text, is_query=False)
        ctrl_f = self._build_ctrl_features(s_sem, text, src, lam_val)

        self._step += 1
        t0 = time.perf_counter()
        decision, score = self.engine.write(
            fact_id,
            self._step,
            src,
            lam_val,
            k_vec.tolist(),
            ctrl_f.tolist(),
            text,
            sref,
        )
        write_us = (time.perf_counter() - t0) * 1e6

        # Persist only recoverable items in SQLite; irreversible facts live only in LOCK slots.
        if src != 2 and np.isfinite(lam_val):
            self.conn.execute(
                "INSERT OR REPLACE INTO facts(fact_id, text, source_type, lam, source_ref, est_tokens) VALUES (?, ?, ?, ?, ?, ?)",
                (fact_id, text, src, lam_val, sref, est_tokens),
            )
            self.conn.commit()

        self.save_snapshot()
        st = self.engine.stats()
        return {
            "fact_id": fact_id,
            "decision": decision,
            "controller_score": round(float(score), 5),
            "used_bytes": st["used_bytes"],
            "budget_bytes": st["budget_bytes"],
            "lock_count": st["lock_count"],
            "ptr_count": st["ptr_count"],
            "write_us": round(write_us, 2),
            "encode_ms": round(enc_ms, 2),
        }

    def sense_query(self, question: str, top_k: int = 3) -> dict:
        q_vec, _, enc_ms = self._encode(question, is_query=True)
        t0 = time.perf_counter()
        raw_hits = self.engine.query(q_vec.tolist(), self._step, int(top_k))
        query_us = (time.perf_counter() - t0) * 1e6

        if not raw_hits:
            return {
                "status": "ABSTAIN",
                "best_hit": None,
                "hits": [],
                "memory_query_us": round(query_us, 2),
                "encode_ms": round(enc_ms, 2),
            }

        resolved = []
        for h in raw_hits:
            if h["mode"] == "LOCK":
                resolved.append(
                    {
                        "fact_id": h["fact_id"],
                        "mode": "LOCK",
                        "text": h["payload"],
                        "score": round(float(h["score"]), 5),
                        "refetched": False,
                        "refetch_cost": 0.0,
                        "source_ref": h["source_ref"],
                    }
                )
            else:
                cur = self.conn.execute("SELECT text FROM facts WHERE fact_id = ?", (h["fact_id"],))
                row = cur.fetchone()
                lam_c = float(h["lam"])
                self._total_refetches += 1
                self._total_refetch_cost += lam_c
                resolved.append(
                    {
                        "fact_id": h["fact_id"],
                        "mode": "PTR",
                        "text": row[0] if row else None,
                        "score": round(float(h["score"]), 5),
                        "refetched": True,
                        "refetch_cost": round(lam_c, 4),
                        "source_ref": h["source_ref"],
                    }
                )

        best = resolved[0]
        status = "LOCK_HIT" if best["mode"] == "LOCK" else "PTR_HIT"
        return {
            "status": status,
            "best_hit": best,
            "hits": resolved,
            "memory_query_us": round(query_us, 2),
            "encode_ms": round(enc_ms, 2),
        }

    def sense_stats(self) -> dict:
        st = self.engine.stats()
        raw_est_bytes = max(int(st["total_writes"]) * (self.d_k + 64), 1)
        saved_ratio = max(0.0, 1.0 - float(st["used_bytes"]) / float(raw_est_bytes))
        active_lock_share = float(st["lock_count"]) / float(max(st["total_writes"], 1))
        est_tokens_saved = int(self._total_raw_tokens * max(0.0, 1.0 - active_lock_share))
        return {
            **st,
            "controller_weight_bytes": self.controller.packed_weight_bytes if self.controller else 0,
            "memory_saved_ratio": round(saved_ratio, 4),
            "total_raw_tokens_ingested": self._total_raw_tokens,
            "estimated_context_tokens_saved": est_tokens_saved,
            "total_refetches": self._total_refetches,
            "total_refetch_cost": round(self._total_refetch_cost, 4),
        }


TOOLS_SCHEMA = [
    {
        "name": "sense_write",
        "description": "Write a fact into three-mode memory (LOCK / POINTERIZE / EVICT) under a fixed byte budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fact_id": {"type": "string", "description": "Unique identifier for this fact"},
                "text": {"type": "string", "description": "Raw fact text to encode and evaluate"},
                "source_type": {
                    "type": "string",
                    "enum": ["cheap", "tool", "irreversible"],
                    "default": "irreversible",
                },
                "lam": {
                    "type": ["number", "string"],
                    "description": "Refetch cost lambda (e.g. 0.08, 0.45, or 'inf')",
                },
                "source_ref": {
                    "type": "string",
                    "description": "External pointer URI for recoverable facts",
                    "default": "",
                },
            },
            "required": ["fact_id", "text"],
        },
    },
    {
        "name": "sense_query",
        "description": "Query memory via two-tier L1 (INT8 LOCK) -> L2 (SIMD ternary BitPointer) lookup.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural-language question"},
                "top_k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
            },
            "required": ["question"],
        },
    },
    {
        "name": "sense_stats",
        "description": "Report persistent byte usage, LOCK/PTR/EVICT counts, SIMD backend, and estimated token savings.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "sense_snapshot",
        "description": "Save or reload the binary engine snapshot on disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "load"], "default": "save"},
            },
        },
    },
]


def _send_json(msg: dict):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_rpc(svc: SenseMCPService, req: dict) -> dict | None:
    if not isinstance(req, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected object"},
        }

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "sense-mcp", "version": "0.3.0"},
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
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid tool arguments: expected object"},
            }
        try:
            if name == "sense_write":
                if "fact_id" not in args or "text" not in args:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "sense_write requires fact_id and text"},
                    }
                payload = svc.sense_write(
                    fact_id=str(args["fact_id"]),
                    text=str(args["text"]),
                    source_type=args.get("source_type", "irreversible"),
                    lam=args.get("lam", None),
                    source_ref=str(args.get("source_ref", "")),
                )
            elif name == "sense_query":
                if "question" not in args:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "sense_query requires question"},
                    }
                top_k = max(1, min(int(args.get("top_k", 3)), 64))
                payload = svc.sense_query(question=str(args["question"]), top_k=top_k)
            elif name == "sense_stats":
                payload = svc.sense_stats()
            elif name == "sense_snapshot":
                act = str(args.get("action", "save"))
                if act not in ("save", "load"):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Invalid snapshot action: {act}"},
                    }
                payload = svc.save_snapshot() if act == "save" else svc.load_snapshot()
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main():
    parser = argparse.ArgumentParser(description="Local stdio MCP server backed by Rust sense_core.")
    parser.add_argument(
        "--state-dir",
        type=str,
        default=str(PKG_DIR / "state"),
        help="Directory for snapshot and SQLite store",
    )
    parser.add_argument(
        "--budget-bytes",
        type=int,
        default=8192,
        help="Strict persistent memory budget in bytes",
    )
    parser.add_argument("--d-k", type=int, default=128, help="Key dimension (64/128/256)")
    parser.add_argument("--sbit", type=str, default=None, help="Path to .sbit ternary controller weights")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HuggingFace CPU encoder model ID")
    args = parser.parse_args()

    svc = SenseMCPService(
        state_dir=Path(args.state_dir),
        budget_bytes=args.budget_bytes,
        d_k=args.d_k,
        sbit_path=Path(args.sbit) if args.sbit else None,
        model_id=args.model_id,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send_json({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        resp = handle_rpc(svc, req)
        if resp is not None:
            _send_json(resp)


if __name__ == "__main__":
    main()
