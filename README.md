# OctoVec — Fano-Octonion & Klein Bottle Vector Search Engine

[![x86-64 NASM Build & Test](https://github.com)](https://github.com)
![Architecture](https://shields.io)
![Assembler](https://shields.io)
![License](https://shields.io)

A zero-dependency, low-level vector search engine written in pure **x86-64 assembly (NASM + AVX2/FMA)** with a lightweight Python `ctypes` interface.

## Architecture

1. **4-Octonion Fano Folding (`src/fano_octonion.asm`)**:
   - Splits high-dimensional embeddings (e.g., 384D, 768D, 1536D) into 4 quadrants and folds each via depth-1 non-commutative octonion multiplication over the oriented Fano plane (`PSL(2,7)`), producing a compact **32D signature** (128 bytes = 4 YMM registers).
2. **3D Klein Bottle / Möbius Torus Router (`src/klein_index.asm`)**:
   - Maps index clusters onto a `5 × 5 × 5` (125 cells) 3D Klein bottle with a Möbius twist along the X-axis boundary (`y → 4 - y`), preventing greedy search from getting trapped in local minima.
   - Fits entirely inside **L1 CPU cache** (125 × 256 bytes = 32 KB).
3. **AVX2 FMA Batch Top-K Scanner (`src/simd_dot.asm`)**:
   - Evaluates candidate vectors and maintains the sorted Top-K buffer directly in L1 cache without Python loop overhead.

## Quick Start

```bash
make
PYTHONPATH=. python3 tests/test_octovec.py
```

## Benchmark (macOS x86-64, 10,000 vectors @ 384D, zero external dependencies)

| Metric | Result |
| :--- | :--- |
| **Recall@10** | **85.3%** |
| **Throughput** | **~1,914 QPS** |
| **Latency** | **0.523 ms / query** |

## License

Apache License 2.0 — see `LICENSE` for details.
