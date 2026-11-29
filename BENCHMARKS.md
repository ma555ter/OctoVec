# OctoVec Development Sprint & Benchmark Record

- **Author:** Sergey Loginov (`ma555ter`)
- **Date:** November 29, 2026
- **Build Sprint Time:** ~15 minutes (from `git init` to working x86-64 AVX2 engine)
- **Architecture:** Pure x86-64 NASM (AVX2/FMA) + Zero-Dependency Python `ctypes`

## Sprint Evolution (10,000 vectors @ 384D, macOS x86-64)

| Iteration | Key Optimization | Recall@10 | Throughput | Latency |
| :--- | :--- | :---: | :---: | :---: |
| **v0.1-alpha** | Single 8D Octonion + Python loop | 26.3% | 32 QPS | 31.23 ms |
| **v0.1-beta** | 32D 4-Octonion + Batch AVX2 dot | 46.6% | 565 QPS | 1.77 ms |
| **v0.1-rc1** | Depth-1 Pairwise Fano Folding | 85.3% | 485 QPS | 2.06 ms |
| **v0.1.0** | In-register L1 AVX2 Top-K Scanner | **85.3%** | **1,914 QPS** | **0.523 ms** |
