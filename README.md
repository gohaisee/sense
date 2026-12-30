# sense

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616829.svg)](https://doi.org/10.5281/zenodo.25616829)

CPU-native bounded memory engine for AI agents. Single ~1.4 MB Pure-Rust binary (`sense`), zero external Cargo dependencies, zero Python in production, and zero GPU requirements.

When an agent runs across long sessions, flat sliding windows drop early user constraints while repeated LLM compaction costs tens of thousands of tokens and stalls for tens of seconds. `sense` keeps persistent memory inside a strict byte budget (for example 4 KB to 32 KB per namespace) and scales from a single local IDE to 10,000 concurrent users on one CPU core.

## How it works

Every incoming item is scored by a 559-byte 1.58-bit ternary controller (`{-1, 0, +1}`, multiplication-free add/sub inference) and routed to one of three states:

- `LOCK` (L1, INT8 key + payload): high-value irreversible facts that cannot be re-fetched if lost.
- `POINTERIZE` (L2, compact 1.58-bit ternary bitmask key + external pointer): useful facts that can be re-read from a cheap local file, database, or tool for cost `lambda`. When a namespace exceeds 90% fill, elastic pointer overflow expands the L2 pool up to 50% of budget instead of dropping recoverable facts.
- `EVICT`: low-value chatter, CI logs, and distractors dropped before polluting the index.

Everything runs in pure safe Rust (`#![deny(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!()`, zero external search/graph/HTTP/ML Cargo crates, with FFI and SIMD isolated to `simd.rs` and `ort_ffi.rs`):

- **Single hardened binary (`crates/sense-daemon` -> `sense`):** combines `sense daemon` (Unix Socket + HTTP/1.1 REST API with Bearer auth, `poll()` idle keep-alive parking bay, isolated Unix-socket worker pool, strict header/body limits, 0.0% idle CPU), `sense mcp` (auto-starting stdio MCP server with 7 tools), `sense hook session-start` (< 3 ms), `sense compact` (< 1 ms), and `sense status`.
- **Two-tier SIMD + sparse BM25 hybrid retrieval (`lexical.rs`):** combines L1 INT8 cosine and L2 SIMD ternary `AND + POPCNT` with an in-memory FNV-1a BM25 index (including tag indexing) via Reciprocal Rank Fusion (100% Exact-ID Top-1 for error codes, ticket keys, SQL identifiers, and hashes at +2.3 us).
- **Bi-temporal versioning (`valid_from` / `valid_to` / `as_of` / `SSNP v3/v4`):** supports point-in-time historical queries, opt-in zero-LLM `ChangeGuard` (`auto_supersede`), and explicit deletion (`sense_delete` / `DELETE /v1/fact` + WAL tombstone).
- **2-Hop CSR micro-graph (`graph.rs`):** IDF-filtered entity-slot associative graph for 2-hop recall (+81.7 pp on multi-hop chains at +0.75 us) with zero degradation on 1-hop queries.
- **Sub-millisecond context compactor (`compactor.rs`, `sense_compact()`):** applies the same 3-mode recoverability model (`KEEP_VERBATIM` / `POINTERIZE` / `DROP`) + `ChangeGuard` directly to long conversation histories in 0.73 ms p50 ($0 tokens).
- **Crash-safe WAL + Hot/Cold multi-tenant storage (`wal.rs`, `storage.rs`):** self-contained `SWAL v1` append-only WAL with per-record FNV-1a checksums, `OP_JOURNAL_WRITE` journaling + idempotent replay for 100% `SIGKILL` durability on irreversible writes, background auto-compaction, TOCTOU-safe eviction rescue (`dir.evicting`), and 256-way sharded `SSNP` snapshots (10,000 namespaces in 87.6 MB RSS and 17,452 QPS).
- **Opt-in online 1.58-bit self-adaptation (`online.rs`, `--online-adapt`):** closed-loop Ghost-Counterfactual Straight-Through Estimator (STE) that updates the 559-byte ternary weights directly on CPU in 3.17 us/step (0 GPU, 0 LLM, bit-exact zero leakage). Off by default so stationary batch workloads pay 0 extra RAM and 0.00% regression; enable with `--online-adapt` for streaming regime-shift, domain-shift, or noisy-burst workloads.
- **Native Rust ONNX & BYO-vector modes (`tokenizer.rs`, `ort_ffi.rs`, `encoder.rs`, `sproj.rs`):** Pure-Rust SentencePiece Unigram Viterbi + Darts normalizer + read-only `mmap` quantized word embeddings (`word_emb_u8.bin`) + dynamic `dlopen` ORT C-API v17 (`cos = 1.000000` parity with Python), or `--encoder-mode byo` (2.64 MB RSS) when callers supply their own vectors. Pass `--d-k 384` to trade per-slot RAM for full centered 384D E5 precision without retraining `.sbit`/`.sproj` weights, and `--min-score` (or per-query `min_score`) to return clean `ABSTAIN` on out-of-memory questions based on raw `dense_score`.
  - Practical `--min-score` calibration for centered `multilingual-e5-small` (`--d-k 384`): use `~0.25` for broad recall on paraphrased queries, or `~0.38-0.42` for strict domain-adjacent `ABSTAIN`. Exact IDs and ticket keys with `lexical_score > 0` (`>= 4.0`) still pass `min_score` filtering.
- **Scope note:** `sense` focuses on bounded per-namespace semantic/bi-temporal memory. File/Git freshness tracking and cross-window agent coherence live in the companion project [`sense-mesh`](https://github.com/gohaisee/sense-mesh).

## Repository layout

- `crates/sense-core`: safe Rust engine (`engine.rs`, `online.rs`, `lexical.rs`, `graph.rs`, `compactor.rs`, `features.rs`, `wal.rs`, `storage.rs`, `sproj.rs`, `codec.rs`, `controller.rs`, `sbit.rs`), isolated ARM64 NEON / x86_64 AVX2 kernels (`simd.rs`), and native benchmarks.
- `crates/sense-daemon`: unified zero-dependency Rust binary (`sense`: `daemon`, `mcp`, `hook session-start`, `compact`, `status`) and 12 hardening integration tests (`tests_r9.rs`).
- `crates/sense-capi`: C ABI (`extern "C"`) static/shared library for embedding in Go, C, C++, Swift, or Node.
- `crates/sense-py`: PyO3 bindings (`import sense_core`).
- `crates/sense-cli`: lightweight legacy CLI shim (`sense-cli`).
- `sdk/go/sense`: native Go SDK with both in-process `cgo` (`libsense_capi.a`) and zero-dep `net/http` `HTTPClient`, verified under `go test -race`.
- `sdk/ts`: zero-dependency TypeScript SDK (`sense.ts`) using standard Web `fetch` (Node 18+, Bun, Deno, browsers).
- `python/sense_mcp`: one-time ONNX model downloader/splitter (`prepare_onnx.py`), bundled 559-byte ternary controllers (`.sbit`), 128d binary projector (`.sproj`), and legacy Python tests.
- `tests/`: Python core, fuzz, snapshot-corruption, MCP, and daemon tests.

## Benchmarks

### Evolution from v0.3 to v1.1.0 (Apple M4 Pro, CPU only)

| Metric | v0.3 (Python + PyTorch) | v1.0.0 (Pure-Rust) | v1.1.0 (Hardened + Online STE) |
|---|---:|---:|---:|
| External Cargo deps / Python runtime | PyTorch venv | 0 deps / 0 Python | **0 deps / 0 Python** |
| Idle daemon CPU (2.0 s measurement) | N/A | 3.7% (250 us sleep) | **0.0% (`poll()` + native RSS)** |
| Server RSS in `--encoder-mode byo` | N/A | 3.42 MB | **2.64 MB** |
| Total RSS for 10 agent windows (ONNX) | 5,700 MB | 131.9 MB | **~110-132 MB** (-43x vs v0.3) |
| `SIGKILL` <= 5 ms after 20 irreversible writes | N/A | 0/20 (500 ms flush) | **20/20 (100%, WAL replay)** |
| 32 idle Keep-Alive HTTP -> 33rd HTTP / Unix | N/A | Blocked | **0.29 ms / 0.10 ms** |
| 10,000 tenants (160K facts, 10K Zipf, `byo`) | OOM / N/A | 125.7 MB / 10,418 QPS | **87.6 MB / 17,452 QPS** (0 leaks) |
| 10,000 tenants with `--online-adapt` ON | N/A | N/A | **104.7 MB / 18,917 QPS** (0 leaks) |
| Exact-ID Top-1 recall (codes, IDs, hashes) | 45.0% | 100.0% | **100.0%** (BM25 + SIMD RRF, +2.3 us) |
| Multilingual RU+EN Top-1 / Top-3 (75% noise) | EN only | 97.9% / 100.0% | **97.9% / 100.0%** (0.0% stale) |
| Unseen 2-hop chain Pair Recall@5 (60 chains) | 6.7% | 88.3% | **88.3%** (CSR micro-graph, +0.75 us) |
| Context compactor (35K -> 4K tokens) | 0.0% irrev | 0.73 ms p50, 24.3x | **0.73 ms p50 / 0.87 ms p95, 24.3x** |

### Online 1.58-bit STE self-adaptation (`--online-adapt`, B = 8 KB, unseen test, lower J is better)

Each STE micro-step runs on CPU in **3.17 us p50 / 3.25 us p99** with bit-exact zero future leakage.

| Model | Regime-Shift (Full / Phase-2) | Unseen Domain (Finance Alerts) | Noisy-TV Attack (800 CI logs -> Post-Attack J / Noise Evict) |
|---|---:|---:|---:|
| LRU | 0.4416 / 0.4373 | 0.5378 | 0.2335 / - |
| GDSF | 0.3101 / 0.3161 | 0.4060 | 0.1500 / - |
| ARC | 0.5702 / 0.6812 | 0.5601 | 0.3938 / - |
| Frozen `sense` (default) | 0.3655 / 0.4158 | 0.5342 | 0.2497 / 15.3% |
| `GhostOnly` ablation (no weight updates) | 0.3655 / 0.4158 (0.0%) | 0.5342 (0.0%) | - |
| **`sense --online-adapt` (1.58-bit STE)** | **0.2384 (-34.8%) / 0.2251 (-45.9%)** | **0.2523 (-52.8%)** | **0.1140 (-54.3%) / 93.7%** |

Why `--online-adapt` is opt-in (default OFF): on batch-ingest workloads where all writes arrive up front and queries arrive only at the very end of an episode (such as LongMemEval 32 KB), unused `LOCK` slots age out of the 32-slot ghost buffer before queries arrive (Delayed-Query Horizon), causing a +9.16% regression vs the frozen controller. Keeping `--online-adapt` opt-in preserves 0.00% regression and 0 extra RAM for stationary/batch workloads while giving streaming and domain-shift workloads up to -52.8% lower cost.

### Native Rust SIMD scan (Apple M4 Pro, CPU only, d_k = 128 ternary pointers)

| Pointers | Key buffer | RSS | 1T Scalar (p50) | 1T NEON (p50) | 4T NEON (p50) | 8T NEON (p50) | Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.31 MB | 2.0 MB | 70.3 us | 61.5 us | 74.7 us | 91.1 us | 162.7M ptr/s (1T) |
| 100,000 | 3.05 MB | 5.3 MB | 704.1 us | 183.5 us | 100.7 us | 114.0 us | 993.4M ptr/s (4T) |
| 500,000 | 15.26 MB | 20.6 MB | 3,509.3 us | 947.9 us | 308.0 us | 280.1 us | 1,785M ptr/s (8T) |
| 1,000,000 | 30.52 MB | 51.2 MB | 7,031.7 us | 1,923.3 us | 565.1 us | 472.1 us | 2,118M ptr/s (8T, 67.8 GB/s) |

Engine write / query p50 at 8 KB budget: `3.17 us / 1.50 us` in native Rust (`4.2 us / 3.9 us` through PyO3).

### Retrieval cost J = TaskError + RefetchCost (100% raw questions, BAAI/bge-small-en-v1.5, CPU)

| Dataset / Budget | LRU | GDSF (c=5) | GDSF + BitPtr | sense (559 B BitLinear) |
|---|---:|---:|---:|---:|
| LoCoMo 5-fold, 4 KB | 0.9559 | 0.9559 | 0.9375 | **0.8297** |
| LoCoMo 5-fold, 8 KB | 0.8210 | 0.8783 | 0.8693 | **0.7402** |
| LoCoMo 5-fold, 16 KB | 0.6392 | 0.7883 | 0.8012 | **0.6366** |
| LoCoMo 5-fold, 32 KB | 0.5396 | 0.6919 | 0.7708 | **0.5387** |
| LongMemEval, 4 KB | 0.9445 | 0.7932 | 0.8905 | **0.6596** |
| LongMemEval, 8 KB | 0.8457 | 0.6512 | 0.7694 | **0.4893** |
| LongMemEval, 16 KB | 0.6543 | 0.4691 | 0.6268 | **0.3318** |
| LongMemEval, 32 KB | 0.4228 | 0.2963 | 0.4340 | **0.2621** |

## Build and test

```bash
# 1. Build unified Rust binary `target/release/sense`, C ABI, strict clippy, and all 35 workspace tests
cargo build --release -p sense-core -p sense-capi -p sense-daemon
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic

# 2. Go SDK (cgo + live HTTP client tests under race detector)
(cd sdk/go/sense && go test -race -v ./...)

# 3. TypeScript SDK (zero-dep fetch client tests against live Rust daemon)
(cd sdk/ts && bun test)

# 4. Optional: one-time download of MIT-licensed multilingual-e5-small INT8 ONNX weights
# (only needed for `--encoder-mode onnx`; `--encoder-mode byo` needs no model files)
python3 -m venv .venv && source .venv/bin/activate
pip install numpy onnxruntime sentencepiece onnx
PYTHONPATH=python python -m sense_mcp.prepare_onnx
```

## Running as a microservice (HTTP/1.1 REST API)

```bash
# Lightweight BYO-vector mode (~2.6 MB RSS, 0.0% idle CPU, 17K+ QPS)
./target/release/sense daemon \
  --state-dir ~/.local/share/sense-memory \
  --http-addr 127.0.0.1:7878 \
  --api-key "your-secret-token" \
  --budget-bytes 32768 \
  --max-hot-namespaces 512 \
  --encoder-mode byo

# Add `--online-adapt` for streaming regime-shift / domain-shift workloads
# Or switch to `--encoder-mode onnx` for local RU+EN encoding (0 Python)
```

HTTP endpoints (Bearer auth on `/v1/*`, open `/health`, 2 MiB max request body):

- `GET /health`
- `POST /v1/write`
- `POST /v1/delete` / `DELETE /v1/fact?namespace=...&fact_id=...`
- `POST /v1/query`
- `POST /v1/compact`
- `GET /v1/stats?namespace=...`
- `POST /v1/snapshot`
- `GET /v1/namespaces`

## MCP server setup (zero Python, single binary)

Point any stdio-compatible MCP client (Antigravity, Claude Code, Cursor) to `target/release/sense`. Multiple windows share one local Pure-Rust daemon over `~/.local/share/sense-memory/sense.sock` (auto-started on first call, 0.0% idle CPU):

```json
{
  "mcpServers": {
    "sense-memory": {
      "command": "/path/to/sense/target/release/sense",
      "args": ["mcp", "--budget-bytes", "32768"],
      "env": {
        "SENSE_STATE_DIR": "~/.local/share/sense-memory"
      }
    }
  }
}
```

Optional `SessionStart` hook (~2.6 ms p50, injects top 5 LOCK invariants for the current repo namespace + `global`):

```json
{
  "sense-memory-session-start": {
    "SessionStart": [
      {
        "type": "command",
        "command": "/path/to/sense/target/release/sense hook session-start",
        "timeout": 2
      }
    ]
  }
}
```

## SDK examples

### Go (`cgo` embedded or `HTTPClient`)

```go
cli := sense.NewHTTPClient("http://127.0.0.1:7878", "your-secret-token")
_, err := cli.Write(ctx, sense.WriteRequest{
    Namespace:      "user_42",
    FactID:         "rule_1",
    Text:           "Never break backward compatibility on public API responses.",
    Recoverability: "irreversible",
    Tags:           []string{"api", "policy"},
})
hits, err := cli.Query(ctx, sense.QueryRequest{
    Namespace: "user_42",
    Query:     "backward compatibility API",
    TopK:      5,
})
_, err = cli.Delete(ctx, "user_42", "rule_1")
```

### TypeScript (zero npm dependencies)

```ts
import { SenseClient } from "./sdk/ts/sense";

const client = new SenseClient({
  baseUrl: "http://127.0.0.1:7878",
  apiKey: "your-secret-token",
});

await client.write({
  namespace: "user_42",
  fact_id: "rule_1",
  text: "Never break backward compatibility on public API responses.",
  recoverability: "irreversible",
  tags: ["api", "policy"],
});

const res = await client.query({
  namespace: "user_42",
  query: "backward compatibility API",
  top_k: 5,
});

await client.delete("user_42", "rule_1");
```

## Paper and citation

Preprint PDF and full evaluation details are archived on Zenodo (latest version: [doi.org/10.5281/zenodo.25616829](https://doi.org/10.5281/zenodo.25616829), v1.1.5: [doi.org/10.5281/zenodo.25789389](https://doi.org/10.5281/zenodo.25789389)).

```bibtex
@misc{bondarev2026sense,
  author    = {Nikita Bondarev},
  title     = {{SENSE}: Recoverability-Aware Three-Mode Bounded Memory with 1.58-Bit Ternary Control on {CPU}},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.1.5},
  doi       = {10.5281/zenodo.25789389},
  url       = {https://doi.org/10.5281/zenodo.25789389}
}
```

## License

Licensed under the **MIT License (`MIT`)**. See [LICENSE](LICENSE).
