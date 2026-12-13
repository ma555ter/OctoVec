# OctoVec v0.5.0 — Fano-Octonion & 125^N Fractal Klein Bottle Vector Search Engine

> *«Вселенная не играет в кости. Не её масштаб.»*  
> *To the memory of my grandpa — a mechanic with absolute pitch, my pedantic romantic, an archive of meaning.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25023158.svg)](https://doi.org/10.5281/zenodo.25023158)
[![x86-64 NASM Build & Test](https://github.com/ma555ter/OctoVec/actions/workflows/ci.yml/badge.svg)](https://github.com/ma555ter/OctoVec/actions/workflows/ci.yml)
![Architecture](https://img.shields.io/badge/Architecture-x86--64%20(AVX2%2FFMA)-blue)
![Assembler](https://img.shields.io/badge/Assembler-NASM-orange)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

A zero-dependency, high-throughput vector search engine implemented in pure **x86-64 assembly (NASM, AVX2/FMA)** with a lightweight Python `ctypes` interface and binary `.octo` disk persistence.

## Core Architecture

- **4-Octonion Fano Folding (`src/fano_octonion.asm`)**: Splits high-dimensional embeddings into 4 quadrants and folds each via depth-1 non-commutative octonion multiplication over the oriented Fano plane (`PSL(2,7)`), producing a compact 32D signature (4 YMM registers).
- **125^N Fractal Klein Bottle Arena (`src/fractal_klein.asm`, `src/klein_index.asm`)**: Recursively subdivides overloaded `5 x 5 x 5` 3D Klein bottle clusters (with Mobius twist `y -> 4 - y` along the X-axis boundary) inside a linear bump arena.
- **Zero-Saturation AVX2 `int8` Quantizer & Scanner (`src/simd_int8.asm`)**: Symmetric 7-bit (`[-63..63]`) quantization with `vpmaddubsw` + `vpmaddwd` dot-product scoring and L1-cached Top-K selection, cutting vector RAM by **4.0x**.
- **AVX2 FMA `float32` Top-K Engine (`src/simd_dot.asm`)**: Unrolled FMA dot products with in-register deduplicated Top-K heap maintenance.
- **Binary `.octo` Persistence (`octovec/__init__.py`)**: Direct memory dump and zero-rebuild loading of the x86-64 fractal arena and quantized matrices in **6 ms**.

## Quick Start

```bash
make
PYTHONPATH=. python3 tests/test_octovec.py
PYTHONPATH=. python3 tests/test_fractal_hybrid.py
PYTHONPATH=. python3 tests/test_int8.py
PYTHONPATH=. python3 tests/test_persistence.py
```

## Benchmarks (macOS x86-64, 384D Embeddings, Zero External Dependencies)

| Index Variant | Dataset | Precision | Vector RAM | Recall@10 | Throughput | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OctoIndex`** | 10,000 | `float32` | 14.65 MB | **85.3%** | **1,914 QPS** | **0.523 ms** |
| **`OctoFractalIndex`** | 50,000 | `float32` | 73.24 MB | **85.5%** | **412 QPS** | **2.428 ms** |
| **`OctoInt8Index`** | 50,000 | `int8` | **18.31 MB (4x)** | **76.0%** | **685 QPS** | **1.460 ms** |

### Binary `.octo` Disk Serialization (10,000 vectors @ 384D)

| Format | File Size | Save Time | Load Time |
| :--- | :---: | :---: | :---: |
| **`float32` `.octo`** | 15.43 MB | 59.98 ms | **18.17 ms** |
| **`int8` `.octo`** | **4.52 MB** | 31.89 ms | **6.02 ms** |


## Dedication

To the memory of my grandpa — **Mikhail Vasilyevich Goryunov**, a mechanic with absolute pitch, my pedantic romantic, an archive of meaning.

## License

Apache License 2.0 — see `LICENSE` for details.
