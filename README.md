# sense

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616830.svg)](https://doi.org/10.5281/zenodo.25616830)

CPU-native bounded memory engine for AI agents.

When an agent runs across long sessions, flat sliding windows drop early user constraints while repeated LLM compaction costs tens of thousands of tokens and stalls for tens of seconds. `sense` keeps persistent memory inside a strict byte budget (for example 4 KB to 32 KB per namespace) and runs entirely on CPU without a GPU or PyTorch.

## How it works

Every incoming item is scored by a 559-byte 1.58-bit ternary controller (`{-1, 0, +1}`, multiplication-free add/sub inference) and routed to one of three states:

- `LOCK` (L1, INT8 key + payload): high-value irreversible facts that cannot be re-fetched if lost.
- `POINTERIZE` (L2, compact 1.58-bit ternary bitmask key + external pointer): useful facts that can be re-read from a cheap local file, database, or tool for cost `lambda`. When a namespace exceeds 90% fill, elastic pointer overflow expands the L2 pool up to 50% of budget instead of dropping recoverable facts.
- `EVICT`: low-value chatter, CI logs, and distractors dropped before polluting the index.

Queries run in two tiers: L1 (`INT8` cosine) first at zero refetch cost, then L2 (SIMD ternary `AND + POPCNT` bit-scan) gated by a cost-aware refetch budget.

In v0.4, multiple agent windows share a single local Unix-socket daemon (`python/sense_mcp/daemon.py`) backed by a split mmap INT8 ONNX multilingual encoder (`intfloat/multilingual-e5-small`, MIT license, zero PyTorch at runtime), isolated per-project namespaces plus a shared `global` layer, and a lightweight stdlib-only stdio MCP bridge (`python/sense_mcp/bridge.py`).

## Repository layout

- `crates/sense-core`: Rust engine, elastic pointer overflow, `top_locks` invariant export, 5-trit `.sbit` codec, checksummed snapshots (`SSNP v2`), ARM64 NEON / x86_64 AVX2 SIMD kernels (isolated in `simd.rs`, `#![deny(unsafe_code)]` everywhere else), and native benchmarks.
- `crates/sense-capi`: C ABI (`extern "C"`) shared/static library for embedding in C, C++, Go, Swift, or Node.
- `crates/sense-py`: PyO3 bindings (`import sense_core`).
- `python/sense_mcp`:
  - `daemon.py`: shared local Unix-socket daemon with one ONNX encoder in RAM, per-namespace Rust engines, SQLite WAL store, and atomic `SSNP v2` snapshots.
  - `bridge.py`: stdlib-only stdio JSON-RPC 2.0 MCP bridge (`sense_write`, `sense_query`, `sense_stats`, `sense_snapshot`, `sense_namespaces`), < 40 ms startup, lazy daemon auto-start, transparent reconnect after `SIGKILL`.
  - `onnx_encoder.py` + `prepare_onnx.py`: zero-PyTorch split mmap INT8 ONNX encoder (EN + RU + mixed code/domain text) and one-time asset splitter.
  - `session_hook.py`: < 25 ms `SessionStart` hook injecting top LOCK invariants into a new agent session.
  - `server.py` + `encoder.py`: legacy standalone single-process stdio MCP server.
  - `assets/`: bundled 559-byte ternary controllers (`.sbit`) and 128d projectors (`.npz`).
- `tests/`: Python core, fuzz, snapshot-corruption, stdio MCP, and daemon/hook tests.

## Benchmarks

### Shared daemon v0.4 (10 concurrent agent windows, Apple M4 Pro, CPU only, 0 PyTorch)

| Metric | v0.3 (10 standalone PyTorch MCPs) | v0.4 (1 mmap ONNX daemon + 10 stdlib bridges) |
|---|---:|---:|
| Total RSS across 10 agent windows | ~5,700 MB | **357.2 MB** (175.1 MB daemon + 182.3 MB bridges, -16.0x) |
| `sense_query` latency (10 windows, 2,000 ops) | snapshot race | **7.19 ms p50 / 15.09 ms p95** |
| `SIGKILL` recovery + namespace isolation | no daemon | **0 errors, 0.0% cross-namespace leaks** |
| Multilingual RU+EN Top-3 Recall (75% CI noise) | EN only | **100.0%** across RU->RU, EN->EN, RU->EN, EN->RU (0.0% stale) |
| Overload stress (85 facts in 8 KB budget) | 10 PTR cap (76.9% recall) | **29 PTRs (100.0% recoverable recall)** |
| `SessionStart` invariant hook latency | none | **22.1 ms p50 / 22.6 ms p95** |

### Native Rust SIMD scan (Apple M4 Pro, CPU only, d_k = 128 ternary pointers)

| Pointers | Key buffer | RSS | 1T Scalar (p50) | 1T NEON (p50) | 4T NEON (p50) | 8T NEON (p50) | Throughput |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.31 MB | 2.0 MB | 70.3 us | 61.5 us | 74.7 us | 91.1 us | 162.7M ptr/s (1T) |
| 100,000 | 3.05 MB | 5.3 MB | 704.1 us | 183.5 us | 100.7 us | 114.0 us | 993.4M ptr/s (4T) |
| 500,000 | 15.26 MB | 20.6 MB | 3,509.3 us | 947.9 us | 308.0 us | 280.1 us | 1,785M ptr/s (8T) |
| 1,000,000 | 30.52 MB | 51.2 MB | 7,031.7 us | 2,042.5 us | 565.1 us | 493.7 us | 2,026M ptr/s (8T, 64.8 GB/s) |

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

Switching the CPU encoder from `BAAI/bge-small-en-v1.5` (5.92 ms/query) to `intfloat/e5-small-v2` (5.06 ms/query) improves LoCoMo 8 KB further to `0.7069` without changing the Rust core.

## Build and test

```bash
# Rust tests, clippy, and native benchmarks
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p sense-core --bin sense-bench
cargo run --release -p sense-core --bin sense-scale-bench

# Python extension + zero-PyTorch ONNX daemon runtime (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy onnxruntime sentencepiece onnx
(cd crates/sense-py && maturin develop --release)

# One-time download and split of the MIT-licensed multilingual-e5-small INT8 ONNX model
PYTHONPATH=python python -m sense_mcp.prepare_onnx

# Run tests
PYTHONPATH=python python -m unittest discover -s tests -v
```

## MCP server setup (v0.4 shared daemon)

Point any stdio-compatible MCP client (Antigravity, Claude Code, Cursor) to `python/sense_mcp/bridge.py`. Multiple agent windows automatically share one local daemon over `~/.local/share/sense-memory/sense.sock`:

```json
{
  "mcpServers": {
    "sense-memory": {
      "command": "python3",
      "args": [
        "-u",
        "/path/to/sense/python/sense_mcp/bridge.py",
        "--budget-bytes",
        "32768"
      ],
      "env": {
        "SENSE_DAEMON_PYTHON": "/path/to/sense/.venv/bin/python",
        "SENSE_STATE_DIR": "~/.local/share/sense-memory"
      }
    }
  }
}
```

Optional `SessionStart` hook (injects top 5 LOCK invariants for the current repo namespace + `global` in ~22 ms):

```json
{
  "sense-memory-session-start": {
    "SessionStart": [
      {
        "type": "command",
        "command": "python3 /path/to/sense/python/sense_mcp/session_hook.py",
        "timeout": 2
      }
    ]
  }
}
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
  version   = {0.4.0},
  doi       = {10.5281/zenodo.25616830},
  url       = {https://doi.org/10.5281/zenodo.25616830}
}
```

## License

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)**. See [LICENSE](LICENSE).

If you integrate `sense` into a proprietary or closed-source networked service without releasing your service under AGPL-3.0, reach out on Telegram (`@morethanjun`) for a commercial license.
