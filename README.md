# sense

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616830.svg)](https://doi.org/10.5281/zenodo.25616830)

CPU-native bounded memory engine for AI agents.

When an agent runs across long sessions, flat sliding windows drop early user constraints while repeated LLM compaction costs tens of thousands of tokens and stalls for tens of seconds. `sense` keeps persistent memory inside a strict byte budget (for example 4 KB to 32 KB per namespace) and runs entirely on CPU without a GPU, external database, or PyTorch.

## How it works

Every incoming item is scored by a 559-byte 1.58-bit ternary controller (`{-1, 0, +1}`, multiplication-free add/sub inference) and routed to one of three states:

- `LOCK` (L1, INT8 key + payload): high-value irreversible facts that cannot be re-fetched if lost.
- `POINTERIZE` (L2, compact 1.58-bit ternary bitmask key + external pointer): useful facts that can be re-read from a cheap local file, database, or tool for cost `lambda`. When a namespace exceeds 90% fill, elastic pointer overflow expands the L2 pool up to 50% of budget instead of dropping recoverable facts.
- `EVICT`: low-value chatter, CI logs, and distractors dropped before polluting the index.

Core capabilities built into pure safe Rust (`#![deny(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!()`, zero external search/graph/ML crates):

- **Two-tier SIMD + sparse BM25 hybrid retrieval (`lexical.rs`):** combines L1 INT8 cosine and L2 SIMD ternary `AND + POPCNT` with an in-memory FNV-1a BM25 index via Reciprocal Rank Fusion (100% Exact-ID Top-1 for error codes, ticket keys, SQL identifiers, and hashes at +2.3 us).
- **Bi-temporal versioning (`valid_from` / `valid_to` / `as_of` / `SSNP v3`):** supports historical point-in-time queries (`as_of`) and opt-in zero-LLM `ChangeGuard` (`auto_supersede`), which automatically archives superseded rules from 192 B `LOCK` into 40 B historical pointers.
- **2-Hop CSR micro-graph (`graph.rs`):** IDF-filtered entity-slot associative graph for 2-hop recall (+81.7 pp on multi-hop chains at +0.75 us) with zero degradation on 1-hop queries.
- **Sub-millisecond context compactor (`compactor.rs`, `sense_compact()`):** applies the same 3-mode recoverability model (`KEEP_VERBATIM` / `POINTERIZE` / `DROP`) + `ChangeGuard` directly to long agent conversation histories in 0.73 ms p50 ($0 tokens).
- **Zero-dependency Rust CLI (`sense-cli`):** 564 KB native MCP bridge (~2.2 MB RSS per window) and `SessionStart` hook (2.5 ms p50) sharing one local Unix-socket daemon (`daemon.py`) backed by split mmap INT8 ONNX (`intfloat/multilingual-e5-small`, MIT license, zero PyTorch).

## Repository layout

- `crates/sense-core`: safe Rust engine (`engine.rs`, `lexical.rs`, `graph.rs`, `compactor.rs`, `codec.rs`, `controller.rs`, `sbit.rs`), isolated ARM64 NEON / x86_64 AVX2 kernels (`simd.rs`), `SSNP v3` checksummed snapshots, and native benchmarks.
- `crates/sense-cli`: zero-dependency Rust binary (`sense-cli mcp`, `sense-cli hook session-start`).
- `crates/sense-capi`: C ABI (`extern "C"`) static/shared library for embedding in Go, C, C++, Swift, or Node.
- `crates/sense-py`: PyO3 bindings (`import sense_core`).
- `sdk/go/sense`: native thread-safe Go SDK (`cgo` over `libsense_capi.a`) verified under `go test -race`.
- `python/sense_mcp`: shared Unix-socket daemon (`daemon.py`), split mmap INT8 ONNX encoder (`onnx_encoder.py`, `prepare_onnx.py`), bundled 559-byte ternary controllers (`.sbit`), and 128d projectors (`.npz`).
- `tests/`: Python core, fuzz, snapshot-corruption, MCP, and daemon tests.

## Benchmarks

### Multi-window daemon, hybrid retrieval, 2-hop graph, and compactor (v0.7, Apple M4 Pro, CPU only)

| Metric | Previous | v0.7 | Delta |
|---|---:|---:|---:|
| Total RSS for 10 agent windows | 5,700 MB (v0.3) / 357 MB (v0.4) | **194.2 MB** (172.7 MB daemon + 2.2 MB/window Rust CLI) | **-29.4x vs v0.3** |
| `SessionStart` hook latency (p50 / p95) | 22.1 / 22.6 ms (Python) | **2.73 / 3.35 ms** (Rust `sense-cli`) | **8x faster** |
| Exact-ID Top-1 recall (error codes, IDs, hashes) | 45.0% (vector only) | **100.0%** (BM25 + SIMD RRF, +2.3 us) | **+55.0 pp** |
| Multilingual RU+EN Top-1 / Top-3 (75% CI noise) | 95.8% / 100.0% | **97.9% / 100.0%** (0.0% stale) | **+2.1 pp R@1** |
| Unseen 2-hop chain Pair Recall@5 (60 chains) | 6.7% (flat) | **88.3%** (CSR micro-graph, +0.75 us) | **+81.7 pp** |
| Context compactor (35K -> 4K tokens, 20 sessions) | 0.0% irrev (sliding window) | **100% irrev, 0% stale, 100% ptrs, 24.3x** | **0.73 ms p50 / 0.87 ms p95** |
| Rule updates without `fact_id` (`auto_supersede`) | 53.3% stale / 46.7% fresh@1 | **8.3% stale / 90.0% fresh@1** | **6.4x less stale** |

### Native Rust SIMD scan (Apple M4 Pro, CPU only, d_k = 128 ternary pointers)

| Pointers | Key buffer | RSS | 1T Scalar (p50) | 1T NEON (p50) | 4T NEON (p50) | 8T NEON (p50) | Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.31 MB | 2.0 MB | 70.3 us | 61.5 us | 74.7 us | 91.1 us | 162.7M ptr/s (1T) |
| 100,000 | 3.05 MB | 5.3 MB | 704.1 us | 183.5 us | 100.7 us | 114.0 us | 993.4M ptr/s (4T) |
| 500,000 | 15.26 MB | 20.6 MB | 3,509.3 us | 947.9 us | 308.0 us | 280.1 us | 1,785M ptr/s (8T) |
| 1,000,000 | 30.52 MB | 51.2 MB | 7,031.7 us | 1,923.3 us | 565.1 us | 467.0 us | 2,141M ptr/s (8T, 68.5 GB/s) |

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
# 1. Rust core, C ABI, CLI binary, strict clippy, and native benchmarks
cargo build --release -p sense-core -p sense-capi -p sense-cli
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic
cargo run --release -p sense-core --bin sense-bench
cargo run --release -p sense-core --bin sense-scale-bench

# 2. Native Go SDK (requires libsense_capi.a built in step 1)
(cd sdk/go/sense && go test -race -v ./...)

# 3. Python extension + zero-PyTorch ONNX daemon runtime (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy onnxruntime sentencepiece onnx
(cd crates/sense-py && maturin develop --release)

# One-time download and split of the MIT-licensed multilingual-e5-small INT8 ONNX model
PYTHONPATH=python python -m sense_mcp.prepare_onnx

# Run Python tests
PYTHONPATH=python python -m unittest discover -s tests -v
```

## MCP server setup (v0.7 pure-Rust CLI + shared daemon)

Point any stdio-compatible MCP client (Antigravity, Claude Code, Cursor) to the compiled `target/release/sense-cli` binary (~2.2 MB RSS per window; multiple windows share one local daemon over `~/.local/share/sense-memory/sense.sock`):

```json
{
  "mcpServers": {
    "sense-memory": {
      "command": "/path/to/sense/target/release/sense-cli",
      "args": ["mcp", "--budget-bytes", "32768"],
      "env": {
        "SENSE_DAEMON_PYTHON": "/path/to/sense/.venv/bin/python",
        "SENSE_STATE_DIR": "~/.local/share/sense-memory"
      }
    }
  }
}
```

Optional `SessionStart` hook (~2.5 ms p50, injects top 5 LOCK invariants for the current repo namespace + `global`):

```json
{
  "sense-memory-session-start": {
    "SessionStart": [
      {
        "type": "command",
        "command": "/path/to/sense/target/release/sense-cli hook session-start",
        "timeout": 2
      }
    ]
  }
}
```

## Go SDK example

```go
eng, err := sense.New(sense.Config{BudgetBytes: 32768, Dim: 128, Codec: sense.CodecTernary158Bit})
if err != nil {
    return err
}
defer eng.Close()

dec, score, err := eng.Write("rule_1", 1, sense.SourceIrreversible, math.Inf(1), keyVec, featVec,
    "Never break backward compatibility on public API responses.", "policy://api")
hits, err := eng.QueryHybrid(queryVec, "backward compatibility public API", 2, 5, 0)
```

## Paper and citation

Preprint PDF and full evaluation details are archived on Zenodo: [doi.org/10.5281/zenodo.25616830](https://doi.org/10.5281/zenodo.25616830).

```bibtex
@misc{bondarev2026sense,
  author    = {Nikita Bondarev},
  title     = {{SENSE}: Recoverability-Aware Three-Mode Bounded Memory with 1.58-Bit Ternary Control on {CPU}},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {0.7.0},
  doi       = {10.5281/zenodo.25616830},
  url       = {https://doi.org/10.5281/zenodo.25616830}
}
```

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**. See [LICENSE](LICENSE).

If you integrate `sense` into a proprietary or closed-source networked service without releasing your service under AGPL-3.0, reach out on Telegram (`@morethanjun`) for a commercial license.
