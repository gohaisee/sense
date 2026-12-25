"""Zero-PyTorch multilingual ONNX encoder (intfloat/multilingual-e5-small, split mmap INT8).

Uses C++ SentencePiece tokenization, read-only OS memmap for the 250K-vocab uint8 word
embedding table, and ONNX Runtime CPUExecutionProvider for the 12-layer INT8 transformer.
Runtime dependencies: numpy, onnxruntime, sentencepiece (no torch, no transformers).
"""
import json
import os
from pathlib import Path
import threading
import time
import numpy as np
import onnxruntime as ort
import sentencepiece as spm

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_PROJECTOR_PATH = ASSETS_DIR / "multilingual_projector_128d.npz"


def default_model_dir() -> Path:
    env_dir = os.environ.get("SENSE_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() / "sense-memory" if xdg else Path.home() / ".local" / "share" / "sense-memory"
    return base / "models" / "multilingual-e5-small-onnx"


class MultilingualONNXEncoder:
    """Thread-safe low-RSS multilingual CPU encoder with E5 query/passage prefixes."""

    def __init__(
        self,
        model_dir: Path | None = None,
        projector_path: Path | None = None,
        intra_threads: int = 1,
        max_length: int = 256,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self.max_length = int(max_length)
        self._lock = threading.Lock()

        meta_path = self.model_dir / "word_emb_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"ONNX model assets not found in {self.model_dir}. "
                "Run: python -m sense_mcp.prepare_onnx"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.vocab_size = int(meta["vocab_size"])
        self.raw_dim = int(meta["dim"])
        self._scale = float(meta["scale"])
        self._zp = float(meta["zero_point"])

        self._emb_mm = np.memmap(
            str(self.model_dir / "word_emb_u8.bin"),
            dtype=np.uint8,
            mode="r",
            shape=(self.vocab_size, self.raw_dim),
        )
        self._sp = spm.SentencePieceProcessor(model_file=str(self.model_dir / "sentencepiece.bpe.model"))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(
            str(self.model_dir / "transformer_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._in_names = {i.name for i in self._sess.get_inputs()}

        self.W_key = None
        self.mu_key = None
        self.W_ctrl = None
        self.mu_ctrl = None
        pfile = Path(projector_path) if projector_path is not None else DEFAULT_PROJECTOR_PATH
        if pfile.exists():
            self.load_projector(pfile)

    def load_projector(self, path: Path):
        pz = np.load(str(path))
        self.W_key = pz["W_key"].astype(np.float32)
        self.mu_key = pz["mu_key"].astype(np.float32) if "mu_key" in pz else np.zeros(self.raw_dim, dtype=np.float32)
        self.W_ctrl = pz["W_ctrl"].astype(np.float32) if "W_ctrl" in pz else None
        self.mu_ctrl = pz["mu_ctrl"].astype(np.float32) if "mu_ctrl" in pz else np.zeros(64, dtype=np.float32)

    def _tokenize_xlmr(self, text: str) -> list[int]:
        # Fairseq/XLM-R token ID mapping from SentencePiece:
        # sp 0 (<unk>) -> 3, sp 1 (<s>) -> 0, sp 2 (</s>) -> 2, sp >= 3 -> sp + 1 (pad=1)
        pieces = self._sp.encode(text, out_type=int)[: self.max_length - 2]
        out = [0]
        for p in pieces:
            if p >= 3:
                out.append(p + 1)
            elif p == 0:
                out.append(3)
            elif p == 1:
                out.append(0)
            else:
                out.append(2)
        out.append(2)
        return out

    def encode_raw(self, texts: list[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.raw_dim), dtype=np.float32)
        pref = "query: " if is_query else "passage: "
        outs = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            seqs = [self._tokenize_xlmr(pref + str(t)[:4096]) for t in batch]
            ml = max(len(s) for s in seqs)
            ids = np.ones((len(seqs), ml), dtype=np.int64)
            mask = np.zeros((len(seqs), ml), dtype=np.int64)
            for i, seq in enumerate(seqs):
                ids[i, : len(seq)] = seq
                mask[i, : len(seq)] = 1
            word_emb = (self._emb_mm[ids].astype(np.float32) - self._zp) * self._scale
            feed = {
                "input_ids": ids,
                "attention_mask": mask,
                "/embeddings/word_embeddings/Gather_output_0": word_emb,
            }
            if "token_type_ids" in self._in_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            last_h = self._sess.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            pooled = (last_h * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-6)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8)
            outs.append(pooled.astype(np.float32))
        return np.concatenate(outs, axis=0)

    def project_key(self, raw: np.ndarray, d_k: int = 128) -> np.ndarray:
        if self.W_key is not None and raw.shape[-1] == self.W_key.shape[0]:
            z = (raw - self.mu_key) @ self.W_key
        else:
            z = raw[..., :d_k]
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        return (z / np.maximum(norms, 1e-8)).astype(np.float32)

    def project_ctrl(self, raw: np.ndarray) -> np.ndarray:
        if self.W_ctrl is not None and raw.shape[-1] == self.W_ctrl.shape[0]:
            z = (raw - self.mu_key) @ self.W_ctrl
            norms = np.linalg.norm(z, axis=-1, keepdims=True)
            return ((z / np.maximum(norms, 1e-8)) - self.mu_ctrl).astype(np.float32)
        return raw[..., :64].astype(np.float32)

    def encode_one(self, text: str, is_query: bool = False, d_k: int = 128) -> tuple[np.ndarray, np.ndarray | None, float]:
        t0 = time.perf_counter()
        raw = self.encode_raw([text], is_query=is_query, batch_size=1)[0]
        ms = (time.perf_counter() - t0) * 1e3
        k = self.project_key(raw, d_k=d_k)
        if is_query:
            return k, None, ms
        s = self.project_ctrl(raw)
        return k, s, ms
