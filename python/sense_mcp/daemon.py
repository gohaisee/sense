#!/usr/bin/env python3
"""sense-daemon (v0.4) - Single Shared Thread-Safe Local Memory Daemon over Unix Domain Socket.

Eliminates the v0.3 multi-window RAM blowup (10 windows x 570 MB PyTorch = 5.7 GB ->
1 ONNX daemon ~150 MB + 10 stdlib bridges ~15 MB = ~300 MB total!) and snapshot races:
  - Holds EXACTLY ONE `MultilingualONNXEncoder` instance in RAM (ZERO PyTorch / Transformers!)
  - Manages isolated per-namespace Rust `sense_core.SenseCoreEngine` instances (default 32 KB each)
    with per-namespace locking (`threading.RLock`)
  - Shared SQLite WAL payload store keyed by `(namespace, fact_id)` (zero cross-namespace leaks)
  - Atomic per-namespace `SSNP v2` snapshots (`.tmp` + `fsync` + `os.replace`) on explicit snapshot,
    background dirty flush interval, and graceful SIGTERM/SIGINT
  - Unix Domain Socket (`0600`) + `fcntl.flock` single-instance lock file.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

import sense_core
from sense_mcp.features import CausalFeatureBuilder
from sense_mcp.onnx_encoder import ASSETS_DIR, DEFAULT_PROJECTOR_PATH, MultilingualONNXEncoder, default_model_dir

DEFAULT_SBIT_PATH = ASSETS_DIR / "multilingual_controller.sbit"
MAX_REQ_BYTES = 1_048_576  # 1 MiB safety cap per request line

SRC_MAP = {
    "cheap": 0, "cheap_local": 0, "file": 0, "repo": 0,
    "tool": 1, "costly_tool": 1, "db": 1, "api": 1,
    "irrev": 2, "irreversible": 2, "user": 2, "invariant": 2,
}
DEFAULT_LAM = {0: 0.08, 1: 0.45, 2: float("inf")}
_NS_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def default_state_dir() -> Path:
    env_dir = os.environ.get("SENSE_STATE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "sense-memory"
    return Path.home() / ".local" / "share" / "sense-memory"


def normalize_namespace(ns: str | None) -> str:
    if not ns:
        return "global"
    cleaned = _NS_SAFE_RE.sub("_", str(ns).strip()).strip("._-")
    return (cleaned[:64] or "global").lower()


def _current_rss_mb() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return round(int(out) / 1024.0, 2)
    except Exception:
        return 0.0


class _NamespaceContext:
    """Isolated per-namespace Rust engine + feature builder + lock + persistence state."""

    def __init__(self, name: str, engine: sense_core.SenseCoreEngine):
        self.name = name
        self.engine = engine
        self.fb = CausalFeatureBuilder()
        self.lock = threading.RLock()
        self.step = 0
        self.total_raw_tokens = 0
        self.total_refetches = 0
        self.total_refetch_cost = 0.0
        self.dirty = False


class SenseDaemonService:
    """Thread-safe multi-namespace memory engine service."""

    def __init__(
        self,
        state_dir: Path,
        budget_bytes: int = 32768,
        d_k: int = 128,
        model_dir: Path | None = None,
        projector_path: Path = DEFAULT_PROJECTOR_PATH,
        sbit_path: Path = DEFAULT_SBIT_PATH,
        flush_interval_sec: float = 0.5,
        intra_threads: int = 1,
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.state_dir, 0o700)
        except OSError:
            pass
        self.snap_dir = self.state_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)

        self.budget_bytes = int(budget_bytes)
        self.d_k = int(d_k)
        self.flush_interval_sec = float(flush_interval_sec)

        # Load 559 B multilingual ternary controller
        self.controller = (
            sense_core.TernaryController.load_sbit(str(sbit_path))
            if Path(sbit_path).exists()
            else None
        )
        # Single shared ONNX encoder instance (ZERO PyTorch!)
        self.encoder = MultilingualONNXEncoder(
            model_dir=model_dir or default_model_dir(),
            projector_path=projector_path,
            intra_threads=intra_threads,
        )
        assert "torch" not in sys.modules, "PyTorch MUST NOT be loaded in sense-daemon!"

        # Shared SQLite WAL payload store keyed by (namespace, fact_id)
        self.db_path = self.state_dir / "payload_store.sqlite3"
        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS facts (
                namespace TEXT NOT NULL,
                fact_id TEXT NOT NULL,
                text TEXT NOT NULL,
                source_type INTEGER NOT NULL,
                lam REAL NOT NULL,
                source_ref TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                est_tokens INTEGER NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (namespace, fact_id)
            )"""
        )
        self._conn.commit()

        self._ns_map_lock = threading.RLock()
        self._namespaces: dict[str, _NamespaceContext] = {}
        self._stop_event = threading.Event()
        self._flusher = threading.Thread(target=self._flush_loop, name="sense-flusher", daemon=True)

        # Auto-discover & restore persisted namespace snapshots from disk
        self._restore_existing_snapshots()
        self._flusher.start()

    def _snap_paths(self, ns: str) -> tuple[Path, Path]:
        return self.snap_dir / f"{ns}.snapshot", self.snap_dir / f"{ns}.meta.json"

    def _new_engine(self) -> sense_core.SenseCoreEngine:
        return sense_core.SenseCoreEngine(
            budget_bytes=self.budget_bytes,
            d_k=self.d_k,
            codec="ternary_158bit",
            sim_thresh=0.18,
            lock_thresh=0.18,
            max_refetch_budget=0.55,
            top_k=5,
            irrev_weight=3.0,
            tau_irrev_full=0.55,
            tau_rec_full=0.35,
            tau_noise_floor=0.20,
            controller=self.controller,
        )

    def _get_or_create_ns(self, raw_ns: str | None) -> _NamespaceContext:
        ns = normalize_namespace(raw_ns)
        with self._ns_map_lock:
            ctx = self._namespaces.get(ns)
            if ctx is not None:
                return ctx
            eng = self._new_engine()
            ctx = _NamespaceContext(ns, eng)
            snap_p, meta_p = self._snap_paths(ns)
            if snap_p.exists():
                try:
                    ctx.engine.load_snapshot(str(snap_p))
                    if meta_p.exists():
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        ctx.step = int(meta.get("step", 0))
                        ctx.total_raw_tokens = int(meta.get("total_raw_tokens", 0))
                        ctx.total_refetches = int(meta.get("total_refetches", 0))
                        ctx.total_refetch_cost = float(meta.get("total_refetch_cost", 0.0))
                except Exception:
                    # Corrupted snapshot on disk -> clean empty engine rather than crash
                    ctx.engine.reset()
            self._namespaces[ns] = ctx
            return ctx

    def _restore_existing_snapshots(self):
        for p in sorted(self.snap_dir.glob("*.snapshot")):
            ns = normalize_namespace(p.stem)
            self._get_or_create_ns(ns)

    def _flush_ns_locked(self, ctx: _NamespaceContext) -> dict:
        snap_p, meta_p = self._snap_paths(ctx.name)
        snap_tmp = self.snap_dir / f".{ctx.name}.snapshot.tmp.{threading.get_ident()}"
        meta_tmp = self.snap_dir / f".{ctx.name}.meta.json.tmp.{threading.get_ident()}"
        ctx.engine.save_snapshot(str(snap_tmp))
        # fsync snapshot file before atomic rename
        with snap_tmp.open("rb") as sf:
            os.fsync(sf.fileno())
        os.replace(snap_tmp, snap_p)

        meta = {
            "namespace": ctx.name,
            "step": ctx.step,
            "total_raw_tokens": ctx.total_raw_tokens,
            "total_refetches": ctx.total_refetches,
            "total_refetch_cost": round(ctx.total_refetch_cost, 6),
        }
        with meta_tmp.open("w", encoding="utf-8") as mf:
            json.dump(meta, mf)
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(meta_tmp, meta_p)
        ctx.dirty = False
        return {"namespace": ctx.name, "saved": True, "snapshot_bytes": snap_p.stat().st_size, **meta}

    def _flush_loop(self):
        while not self._stop_event.wait(self.flush_interval_sec):
            self.flush_dirty()

    def flush_dirty(self):
        with self._ns_map_lock:
            ctxs = list(self._namespaces.values())
        for ctx in ctxs:
            if ctx.dirty:
                with ctx.lock:
                    if ctx.dirty:
                        try:
                            self._flush_ns_locked(ctx)
                        except Exception:
                            pass

    def shutdown(self):
        self._stop_event.set()
        self.flush_dirty()
        with self._db_lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass

    # --- RPC Operations ---

    def op_health(self) -> dict:
        return {
            "ok": True,
            "version": "0.7.0",
            "pid": os.getpid(),
            "rss_mb": _current_rss_mb(),
            "torch_loaded": "torch" in sys.modules,
            "transformers_loaded": "transformers" in sys.modules,
            "simd_backend": sense_core.active_simd_backend(),
            "budget_bytes": self.budget_bytes,
            "namespaces_loaded": len(self._namespaces),
        }

    def op_write(self, params: dict) -> dict:
        text = params.get("text")
        if text is None or not isinstance(text, str):
            raise ValueError("sense_write requires string 'text'")
        ns = normalize_namespace(params.get("namespace"))
        fact_id = params.get("fact_id")
        if not fact_id:
            fact_id = "f_" + hashlib.sha256(f"{ns}:{text}".encode("utf-8")).hexdigest()[:16]
        else:
            fact_id = str(fact_id)[:128]

        rec_raw = params.get("recoverability", params.get("source_type", "irreversible"))
        if isinstance(rec_raw, str):
            key = rec_raw.strip().lower()
            if key not in SRC_MAP:
                raise ValueError(f"unknown recoverability/source_type: {rec_raw!r}")
            src = SRC_MAP[key]
        else:
            src = int(rec_raw)
            if src not in DEFAULT_LAM:
                raise ValueError(f"invalid source_type integer: {src}")

        lam_arg = params.get("lam", None)
        if lam_arg is None:
            lam_val = DEFAULT_LAM[src]
        else:
            lam_val = float("inf") if str(lam_arg).strip().lower() == "inf" else float(lam_arg)
            if math.isnan(lam_val):
                lam_val = float("inf")

        tags = params.get("tags") or []
        if not isinstance(tags, list):
            tags = [str(tags)]
        sref = str(params.get("source_ref") or f"sqlite://{ns}/{fact_id}")
        est_tokens = max(1, int(len(text.split()) * 1.33))

        # Encode outside per-namespace lock for maximum concurrency across namespaces!
        k_vec, s_sem, enc_ms = self.encoder.encode_one(text, is_query=False, d_k=self.d_k)

        auto_supersede = bool(params.get("auto_supersede", False))
        explicit_sup = params.get("supersedes_fact_id")
        if explicit_sup is not None:
            explicit_sup = str(explicit_sup)[:128] or None

        ctx = self._get_or_create_ns(ns)
        with ctx.lock:
            ctx.total_raw_tokens += est_tokens
            ctrl_f = ctx.fb.build(s_sem, text, src, lam_val)
            ctx.step += 1
            t0 = time.perf_counter()
            decision, score, superseded_ids, contradiction_ids = ctx.engine.write_bitemporal(
                fact_id,
                ctx.step,
                src,
                lam_val,
                k_vec.tolist(),
                ctrl_f.tolist(),
                text,
                sref,
                auto_supersede,
                explicit_sup,
            )
            write_us = (time.perf_counter() - t0) * 1e6
            ctx.dirty = True
            st = ctx.engine.stats()

        # Persist recoverable payloads AND bi-temporal history backup in SQLite WAL keyed by (namespace, fact_id)
        if (src != 2 and math.isfinite(lam_val)) or auto_supersede or explicit_sup:
            with self._db_lock:
                self._conn.execute(
                    """INSERT OR REPLACE INTO facts
                       (namespace, fact_id, text, source_type, lam, source_ref, tags, est_tokens, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (ns, fact_id, text, src, lam_val if math.isfinite(lam_val) else -1.0, sref, json.dumps(tags, ensure_ascii=False), est_tokens, time.time()),
                )
                self._conn.commit()

        return {
            "namespace": ns,
            "fact_id": fact_id,
            "decision": decision,
            "controller_score": round(float(score), 5),
            "used_bytes": st["used_bytes"],
            "budget_bytes": st["budget_bytes"],
            "lock_count": st["lock_count"],
            "ptr_count": st["ptr_count"],
            "superseded_fact_ids": superseded_ids,
            "contradiction_fact_ids": contradiction_ids,
            "step": ctx.step,
            "write_us": round(write_us, 2),
            "encode_ms": round(enc_ms, 2),
        }

    def _query_one_ns(
        self,
        ns: str,
        q_list: list[float],
        q_text: str,
        top_k: int,
        hybrid: bool = True,
        as_of: int | None = None,
        include_history: bool = False,
        enable_graph_hop: bool = True,
    ) -> tuple[list[dict], float]:
        with self._ns_map_lock:
            ctx = self._namespaces.get(ns)
        if ctx is None:
            return [], 0.0
        with ctx.lock:
            t0 = time.perf_counter()
            if as_of is not None or include_history:
                raw_hits = ctx.engine.query_bitemporal(
                    q_list, q_text if hybrid else "", ctx.step, top_k, 10.0, 0.8 if hybrid else 0.0, as_of, include_history
                )
            elif hybrid and q_text:
                raw_hits = ctx.engine.query_hybrid_graph(
                    q_list, q_text, ctx.step, top_k, 10.0, 0.8, enable_graph_hop, 0.72, 0.05, 1
                )
            else:
                raw_hits = ctx.engine.query(q_list, ctx.step, top_k)
            q_us = (time.perf_counter() - t0) * 1e6
            if not raw_hits:
                return [], q_us

            resolved = []
            for h in raw_hits:
                if h["mode"] == "LOCK":
                    resolved.append({
                        "namespace": ns,
                        "fact_id": h["fact_id"],
                        "mode": "LOCK",
                        "text": h["payload"],
                        "score": round(float(h["score"]), 5),
                        "refetched": False,
                        "refetch_cost": 0.0,
                        "source_ref": h["source_ref"],
                        "valid_from": h.get("valid_from", 0),
                        "valid_to": h.get("valid_to", 0),
                        "superseded_by": h.get("superseded_by"),
                    })
                else:
                    with self._db_lock:
                        row = self._conn.execute(
                            "SELECT text FROM facts WHERE namespace = ? AND fact_id = ?",
                            (ns, h["fact_id"]),
                        ).fetchone()
                    lam_c = float(h["lam"])
                    ctx.total_refetches += 1
                    ctx.total_refetch_cost += lam_c
                    ctx.dirty = True
                    resolved.append({
                        "namespace": ns,
                        "fact_id": h["fact_id"],
                        "mode": "PTR",
                        "text": row[0] if row else None,
                        "score": round(float(h["score"]), 5),
                        "refetched": True,
                        "refetch_cost": round(lam_c, 4),
                        "source_ref": h["source_ref"],
                        "valid_from": h.get("valid_from", 0),
                        "valid_to": h.get("valid_to", 0),
                        "superseded_by": h.get("superseded_by"),
                    })
            return resolved, q_us

    def op_query(self, params: dict) -> dict:
        q_text = params.get("query", params.get("question"))
        if q_text is None or not isinstance(q_text, str):
            raise ValueError("sense_query requires string 'query'")
        ns = normalize_namespace(params.get("namespace"))
        include_global = bool(params.get("include_global", True))
        hybrid = bool(params.get("hybrid", True))
        enable_graph_hop = bool(params.get("enable_graph_hop", True))
        include_history = bool(params.get("include_history", False))
        as_of_raw = params.get("as_of")
        as_of = int(as_of_raw) if as_of_raw is not None else None
        top_k = max(1, min(int(params.get("top_k", 5)), 64))

        q_vec, _, enc_ms = self.encoder.encode_one(q_text, is_query=True, d_k=self.d_k)
        q_list = q_vec.tolist()

        target_nss = [ns]
        if include_global and ns != "global":
            target_nss.append("global")

        merged = []
        tot_q_us = 0.0
        seen_keys = set()
        for tns in target_nss:
            hits, qus = self._query_one_ns(
                tns, q_list, q_text, top_k,
                hybrid=hybrid, as_of=as_of, include_history=include_history, enable_graph_hop=enable_graph_hop,
            )
            tot_q_us += qus
            for h in hits:
                dedup_k = (h["fact_id"], h["text"])
                if dedup_k not in seen_keys:
                    seen_keys.add(dedup_k)
                    merged.append(h)

        # Keep LOCK hits prioritized slightly over noisy PTR or pure score order
        merged.sort(key=lambda x: x["score"], reverse=True)
        merged = merged[:top_k]

        if not merged:
            return {
                "status": "ABSTAIN",
                "namespace": ns,
                "include_global": include_global,
                "best_hit": None,
                "hits": [],
                "memory_query_us": round(tot_q_us, 2),
                "encode_ms": round(enc_ms, 2),
            }
        best = merged[0]
        return {
            "status": "LOCK_HIT" if best["mode"] == "LOCK" else "PTR_HIT",
            "namespace": ns,
            "include_global": include_global,
            "best_hit": best,
            "hits": merged,
            "memory_query_us": round(tot_q_us, 2),
            "encode_ms": round(enc_ms, 2),
        }

    def op_top_locks(self, params: dict) -> dict:
        """Ultra-fast zero-encoding retrieval of top LOCK invariants for SessionStart hooks."""
        ns = normalize_namespace(params.get("namespace"))
        include_global = bool(params.get("include_global", True))
        limit = max(1, min(int(params.get("limit", 5)), 20))
        target_nss = [ns]
        if include_global and ns != "global":
            target_nss.append("global")

        items = []
        seen_txt = set()
        for tns in target_nss:
            with self._ns_map_lock:
                ctx = self._namespaces.get(tns)
            if ctx is None:
                continue
            with ctx.lock:
                locks = ctx.engine.top_locks(limit)
            for h in locks:
                txt = str(h.get("payload") or "").strip()
                if not txt or txt in seen_txt:
                    continue
                seen_txt.add(txt)
                items.append({
                    "namespace": tns,
                    "fact_id": h["fact_id"],
                    "text": txt,
                    "source_type": int(h["source_type"]),
                    "score": round(float(h["score"]), 4),
                })
        # Local namespace invariants first, then global, irreversible prioritized
        items.sort(key=lambda x: (x["namespace"] == ns, x["source_type"] == 2, x["score"]), reverse=True)
        return {"namespace": ns, "invariants": items[:limit]}

    def op_stats(self, params: dict) -> dict:
        raw_ns = params.get("namespace")
        if raw_ns:
            ns = normalize_namespace(raw_ns)
            ctx = self._get_or_create_ns(ns)
            with ctx.lock:
                st = ctx.engine.stats()
                raw_est = max(int(st["total_writes"]) * (self.d_k + 64), 1)
                return {
                    "namespace": ns,
                    **st,
                    "controller_weight_bytes": self.controller.packed_weight_bytes if self.controller else 0,
                    "memory_saved_ratio": round(max(0.0, 1.0 - float(st["used_bytes"]) / float(raw_est)), 4),
                    "total_raw_tokens_ingested": ctx.total_raw_tokens,
                    "total_refetches": ctx.total_refetches,
                    "total_refetch_cost": round(ctx.total_refetch_cost, 4),
                    "daemon_rss_mb": _current_rss_mb(),
                    "torch_loaded": "torch" in sys.modules,
                }
        with self._ns_map_lock:
            ctxs = list(self._namespaces.values())
        ns_summaries = {}
        tot_locks = tot_ptrs = tot_bytes = 0
        for ctx in ctxs:
            with ctx.lock:
                st = ctx.engine.stats()
            ns_summaries[ctx.name] = {
                "used_bytes": st["used_bytes"],
                "budget_bytes": st["budget_bytes"],
                "lock_count": st["lock_count"],
                "ptr_count": st["ptr_count"],
                "total_writes": st["total_writes"],
                "total_queries": st["total_queries"],
            }
            tot_locks += st["lock_count"]
            tot_ptrs += st["ptr_count"]
            tot_bytes += st["used_bytes"]
        return {
            "daemon_pid": os.getpid(),
            "daemon_rss_mb": _current_rss_mb(),
            "torch_loaded": "torch" in sys.modules,
            "simd_backend": sense_core.active_simd_backend(),
            "controller_weight_bytes": self.controller.packed_weight_bytes if self.controller else 0,
            "total_namespaces": len(ns_summaries),
            "total_lock_count": tot_locks,
            "total_ptr_count": tot_ptrs,
            "total_used_bytes": tot_bytes,
            "namespaces": ns_summaries,
        }

    def op_snapshot(self, params: dict) -> dict:
        raw_ns = params.get("namespace")
        if raw_ns:
            ctx = self._get_or_create_ns(raw_ns)
            with ctx.lock:
                return self._flush_ns_locked(ctx)
        with self._ns_map_lock:
            ctxs = list(self._namespaces.values())
        saved = []
        for ctx in ctxs:
            with ctx.lock:
                saved.append(self._flush_ns_locked(ctx))
        return {"saved_count": len(saved), "snapshots": saved}

    def op_namespaces(self) -> dict:
        with self._ns_map_lock:
            ctxs = list(self._namespaces.values())
        rows = []
        for ctx in sorted(ctxs, key=lambda c: c.name):
            with ctx.lock:
                st = ctx.engine.stats()
            rows.append({
                "namespace": ctx.name,
                "lock_count": st["lock_count"],
                "ptr_count": st["ptr_count"],
                "used_bytes": st["used_bytes"],
                "budget_bytes": st["budget_bytes"],
            })
        return {"namespaces": rows, "count": len(rows)}

    def op_compact(self, params: dict) -> dict:
        turns = params.get("turns")
        if not isinstance(turns, list):
            raise ValueError("sense_compact requires list 'turns'")
        target_budget = max(64, min(int(params.get("target_token_budget", 4000)), 256000))
        keep_recent = max(0, min(int(params.get("keep_recent_turns", 6)), 64))
        enable_cg = bool(params.get("enable_change_guard", True))
        enable_ptr = bool(params.get("enable_pointerize", True))
        return sense_core.compact_turns(
            turns,
            target_budget,
            keep_recent,
            enable_cg,
            enable_ptr,
            self.controller,
        )

    def dispatch(self, req: dict) -> dict:
        if not isinstance(req, dict):
            return {"ok": False, "error": {"code": -32600, "message": "Invalid Request: expected object"}}
        op = req.get("op")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return {"ok": False, "error": {"code": -32602, "message": "Invalid params: expected object"}}
        try:
            if op == "health":
                res = self.op_health()
            elif op == "write":
                res = self.op_write(params)
            elif op == "query":
                res = self.op_query(params)
            elif op == "top_locks":
                res = self.op_top_locks(params)
            elif op == "stats":
                res = self.op_stats(params)
            elif op == "snapshot":
                res = self.op_snapshot(params)
            elif op == "namespaces":
                res = self.op_namespaces()
            elif op == "compact":
                res = self.op_compact(params)
            else:
                return {"ok": False, "error": {"code": -32601, "message": f"Unknown op: {op}"}}
            return {"ok": True, "result": res}
        except ValueError as exc:
            return {"ok": False, "error": {"code": -32602, "message": str(exc)}}
        except Exception as exc:
            return {"ok": False, "error": {"code": -32000, "message": str(exc)}}


class _ThreadedUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(service: SenseDaemonService):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while True:
                raw = self.rfile.readline(MAX_REQ_BYTES + 1)
                if not raw:
                    break
                if len(raw) > MAX_REQ_BYTES:
                    resp = {"ok": False, "error": {"code": -32600, "message": "Request too large"}}
                else:
                    try:
                        req = json.loads(raw.decode("utf-8"))
                    except Exception as exc:
                        resp = {"ok": False, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                    else:
                        resp = service.dispatch(req)
                try:
                    self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                    self.wfile.flush()
                except OSError:
                    break
    return Handler


def main():
    parser = argparse.ArgumentParser(description="SENSE v0.4 local shared Unix-socket memory daemon.")
    parser.add_argument("--state-dir", type=str, default=str(default_state_dir()))
    parser.add_argument("--socket-path", type=str, default=None)
    parser.add_argument("--budget-bytes", type=int, default=32768)
    parser.add_argument("--d-k", type=int, default=128)
    parser.add_argument("--model-dir", type=str, default=str(default_model_dir()))
    parser.add_argument("--projector", type=str, default=str(DEFAULT_PROJECTOR_PATH))
    parser.add_argument("--sbit", type=str, default=str(DEFAULT_SBIT_PATH))
    parser.add_argument("--flush-interval", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    state_dir = Path(args.state_dir).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(args.socket_path).expanduser() if args.socket_path else (state_dir / "sense.sock")
    lock_path = state_dir / "daemon.lock"
    pid_path = state_dir / "daemon.pid"

    # Single-instance guard via non-blocking flock
    lock_fd = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.stderr.write(f"sense-daemon already running for state_dir={state_dir}\n")
        sys.exit(0)
    lock_fd.write(str(os.getpid()))
    lock_fd.flush()
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    # Remove stale socket file safely after acquiring exclusive lock
    if sock_path.exists():
        try:
            sock_path.unlink()
        except OSError:
            pass

    service = SenseDaemonService(
        state_dir=state_dir,
        budget_bytes=args.budget_bytes,
        d_k=args.d_k,
        model_dir=Path(args.model_dir),
        projector_path=Path(args.projector),
        sbit_path=Path(args.sbit),
        flush_interval_sec=args.flush_interval,
        intra_threads=args.threads,
    )

    server = _ThreadedUnixServer(str(sock_path), _make_handler(service))
    try:
        os.chmod(sock_path, 0o600)
    except OSError:
        pass

    def _graceful_stop(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _graceful_stop)
    signal.signal(signal.SIGINT, _graceful_stop)

    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        service.shutdown()
        try:
            if sock_path.exists():
                sock_path.unlink()
            if pid_path.exists():
                pid_path.unlink()
        except OSError:
            pass
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()
        except OSError:
            pass


if __name__ == "__main__":
    main()
