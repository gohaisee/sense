#!/usr/bin/env python3
"""Download and split MIT-licensed intfloat/multilingual-e5-small INT8 ONNX into:
  1. word_emb_u8.bin (read-only OS mmap table so only active tokens stay resident in RAM)
  2. transformer_int8.onnx (12-layer INT8 transformer)
  3. sentencepiece.bpe.model (C++ SentencePiece tokenizer)

Verifies numerical equivalence (max_abs_diff < 1e-5) against the monolithic ONNX graph.
Requires: huggingface_hub, onnx, onnxruntime, numpy.
"""
import argparse
import json
from pathlib import Path
import urllib.request
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from sense_mcp.onnx_encoder import default_model_dir

HF_ONNX_URL = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx"
HF_SPM_URL = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/sentencepiece.bpe.model"


def _download(url: str, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst}")
    urllib.request.urlretrieve(url, str(dst))


def split_onnx(model_dir: Path):
    src_onnx = model_dir / "onnx" / "model_quantized.onnx"
    spm_path = model_dir / "sentencepiece.bpe.model"
    dst_onnx = model_dir / "transformer_int8.onnx"
    emb_bin = model_dir / "word_emb_u8.bin"
    emb_meta = model_dir / "word_emb_meta.json"

    _download(HF_ONNX_URL, src_onnx)
    _download(HF_SPM_URL, spm_path)

    m = onnx.load(str(src_onnx))
    init_map = {t.name: t for t in m.graph.initializer}
    w_q = numpy_helper.to_array(init_map["embeddings.word_embeddings.weight_quantized"])
    w_scale = numpy_helper.to_array(init_map["embeddings.word_embeddings.weight_scale"])
    w_zp = numpy_helper.to_array(init_map["embeddings.word_embeddings.weight_zero_point"])
    assert w_q.dtype == np.uint8 and w_q.ndim == 2

    w_q.tofile(str(emb_bin))
    emb_meta.write_text(json.dumps({
        "vocab_size": int(w_q.shape[0]),
        "dim": int(w_q.shape[1]),
        "dtype": "uint8",
        "scale": float(np.asarray(w_scale).reshape(-1)[0]),
        "zero_point": int(np.asarray(w_zp).reshape(-1)[0]),
    }, indent=2))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess_orig = ort.InferenceSession(str(src_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    test_ids = np.array([[0, 1234, 56789, 25000, 2]], dtype=np.int64)
    test_mask = np.ones_like(test_ids)
    test_tt = np.zeros_like(test_ids)
    orig_out = sess_orig.run(None, {"input_ids": test_ids, "attention_mask": test_mask, "token_type_ids": test_tt})[0]
    del sess_orig

    drop_nodes = {"/embeddings/word_embeddings/Gather", "/embeddings/word_embeddings/Gather_output_0_DequantizeLinear"}
    drop_inits = {
        "embeddings.word_embeddings.weight_quantized",
        "embeddings.word_embeddings.weight_scale",
        "embeddings.word_embeddings.weight_zero_point",
    }
    kept_nodes = [n for n in m.graph.node if n.name not in drop_nodes]
    del m.graph.node[:]
    m.graph.node.extend(kept_nodes)

    kept_inits = [t for t in m.graph.initializer if t.name not in drop_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)

    vi = helper.make_tensor_value_info(
        "/embeddings/word_embeddings/Gather_output_0",
        TensorProto.FLOAT,
        ["batch_size", "sequence_length", int(w_q.shape[1])],
    )
    m.graph.input.append(vi)
    onnx.save(m, str(dst_onnx))

    mm = np.memmap(str(emb_bin), dtype=np.uint8, mode="r", shape=tuple(w_q.shape))
    scale_f = float(np.asarray(w_scale).reshape(-1)[0])
    zp_f = float(np.asarray(w_zp).reshape(-1)[0])
    word_emb = (mm[test_ids].astype(np.float32) - zp_f) * scale_f

    sess_new = ort.InferenceSession(str(dst_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    new_out = sess_new.run(None, {
        "input_ids": test_ids,
        "attention_mask": test_mask,
        "token_type_ids": test_tt,
        "/embeddings/word_embeddings/Gather_output_0": word_emb,
    })[0]

    max_diff = float(np.max(np.abs(orig_out - new_out)))
    print(f"Split complete: transformer_int8.onnx={dst_onnx.stat().st_size / 1e6:.2f} MB, word_emb_u8.bin={emb_bin.stat().st_size / 1e6:.2f} MB")
    print(f"Numerical equivalence check: max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-5, f"Equivalence check failed: {max_diff}"


def main():
    parser = argparse.ArgumentParser(description="Prepare split mmap INT8 ONNX assets for sense-daemon.")
    parser.add_argument("--model-dir", type=str, default=str(default_model_dir()))
    args = parser.parse_args()
    split_onnx(Path(args.model_dir).expanduser())


if __name__ == "__main__":
    main()
