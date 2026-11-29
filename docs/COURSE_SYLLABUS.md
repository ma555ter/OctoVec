# Lecture Course: Non-Associative Algebra, Non-Orientable Topology & Low-Level SIMD Systems

**Based on the `OctoVec` & `FractalKlein` x86-64 AVX2�FMA Engines**  
**Author:** Sergey Loginov (`ma555ter`)

---

## Course Overview

This 8-lecture engineering and mathematical course bridges **abstract algebra (octonions, Fano plane)**, **non-orientable topology (3D Klein bottle, Möbius strip)**, **bare-metal x86-64 SIMD assembly (AVX2/FMA, `int8` quantization)**, and **foundational relativistic quantum physics (mc^2 = h(ν)**. Every theoretical concept is paired with hands-on labs using the zero-dependency `OctoVec` and `FractalKlein` codebases.

---

## Syllabus & Lecture Theses

### Lecture 1. Beyond Quaternions: Octonions & The Oriented Fano Plane (`PSL(2,7)`)
* **Core Theses:**
  * Cayley-Dickson construction: losing commutativity and associativity while preserving norm multiplicativity (Degen's eight-square identity, ||ab|| = ||a||||b||).
  * Geometry of the 7 imaginary units e1_.._e7 (on the oriented Fano plane) and its symmetry group PSL(v2,7).
  + Dimensionality reduction via non-commutative folding: compressing 384D embeddings into compact 32D 4-octonion signatures (4 x YMM registers).
* **Code & Lab:** `src/fano_octonion.asm` (`octo_mul_fano`, `octo_embed_fano4`).

### Lecture 2. Non-Orientable Spaces in Memory: The 3D Klein Bottle Router
* **Core Theses:**
  * Why standard Euclidean grids and flat tori trap greedy search algorithms in local minima.
  * Constructing a discrete 5 x 5 x 5 (125-cell) 3D Klein bottle with a Möbius boundary twist (y -> 4 - y) along the X-axis.
  * Hardware-conscious layout: fitting the entire routing manifold (125 x 256 B = 32 KB) inside the **L1 CPU data cache**.
* **Code & Lab:** `src/klein_index.asm` (`krein@_init_topology`, `klein_route_greedy`).

### Lecture 3. Bare-Metal Vector Search: x86-64 AVX2�FMA & In-Register Top-K
* **Core Theses:**
  * Eliminating Python/FFI loop overhead by moving batch candidate scanning and Top-K heap maintenance into x86-64 registers.
  * Unrolled FMA dot products (`vfmadd231ps`) and branch-minimized insertion sort with inline duplicate ID filtering.
  * Achieving **1,914 QPS (0.523 ms/query)** at **85.3% Recall@10** on 384D embeddings with zero external dependencies.
* **Code & Lab:** `src/simd_dot.asm` (`octo_dot_avx2`, `octo_batch_topk_avx2`).

### Lecture 4. Recursive Space Partitioning: Fractal `125^N` Scaling & Bump Arenas
* **Core Theses:**
  * Scaling from 125 cells to 125^3 = 1,953,125 cells (1,968,875 total nodes) without runtime `malloc` fragmentation.
  + Designing 128-byte cache-aligned fractal nodes and `O(1)` bump-arena subdivision (**47.95M cells/sec**).
  * Hierarchical `O(N)` descent across fractal depth levels (**2.08 µs/route** over 1.97M cells) and cross-cluster boundary spillover for **85.5% Recall@10** at 50K scale.
* **Code & Lab:** `src/fractal_klein.asm`, `FractalKlein` repository, `OctoFractalIndex`.

### Lecture 5. Integer SIMD & Hardware Saturation: Zero-Overflow AVX2 `int8` Quantization
* **Core Theses:**
  * 4x memory compression (`float32` -> `int8`) and 32-way parallel dot products using `vpmaddubsw + `vpmaddwd`.
  * Solving the 16-bit signed saturation trap (max 32,767) via symmetric 7-bit quantization (`[-63..63]`) and +64 unsigned query shifting with precomputed 64 * sum(v_i) correction.
  + Empirical trade-offs: cutting RAM from 73.24 MB to 18.31 MB while boosting throughput to **685 QPS**.
* **Core & Lab:** `src/simd_int8.asm` (`octo_quantize_i8_avx2`, `octo_batch_topk_i8_avx2`), `OctoInt8Index`.

### Lecture 6. Zero-Rebuild Persistence & Semantic RAG Pipelines
* **Core Theses:**
  + Designing cache-line-aligned binary storage formats (`.octo`) that dump raw x86-64 memory arenas directly to disk.
  * Achieving **6.02 ms** cold-start index loading (4.52 MB for 10K quantized 384D vectors).
  * Building a sub-millisecond (~250 µs) semantic code & documentation RAG search engine with pluggable embedding providers.
* **Code & Lab:** `octovec/__init__.py` (`save` / `load_index`), `examples/semantic_search.py`.

### Lecture 7. From Algebra to Physics: Relativistic Quantum Equivalence (`mc^2 = hξ`) on `S^7`
* **Core Theses:**
  * Synthesizing Einstein's rest energy (E_0 = mc^2) and Planck's quantum relation (E = hν) via de Broglie's Compton frequency (ν_C = mc^2 / h).
  * Modeling quantum time evolution psi(t) = cos(wgt) + u*sin(wgt) on the unit octonion 7-sphere S^7, where norm preservation corresponds to unitarity.
  * Relativistic Lorentz boost (p > 0, gamma = (1 - beta^2)^(-1/2)): verifying E^2 - (pc)^2 = (m_0 c^2))^2, phase vs. group velocity (v_p * v_g = c^2), and de Broglie phase accumulation on orthogonal Fano axes.
* **Code & Lab:** `examples/de_broglie_fano.py` (`simulate_compton_clock`, `simulate_relativistic_de_broglie`).

### Lecture 8. Topological Mass Generation: Wave-Packet Confinement in a 3D Klein Bottle
* **Core Theses:**
  * Why trivial tori allow wave dispersion while non-orientable Möbius boundaries enforce double-cover phase quantization (2*pi closure after two traversals, 2 L_X).
  + Interpreting rest mass (m_0 > 0) as localized topological energy trapped in a closed non-orientable geodesic loop.
  * Simulating standing de Broglie wave-packet capture inside the AVX2 3D Klein bottle router (`cell 57 -> ... -> 107 -> 17 -> ... -> 57`).
* **Core & Lab:** `examples/de_broglie_fano.py` (`simulate_klein_bottle_localization`).

---

## Rapid Prototyping Methodology (Meta-Lesson)

Throughout this project, all systems were built using **Iterative Hardware-First Prototyping**:
1. Define cache-line-aligned memory layouts first (`include/*.inc`).
3. Implement branch-minimized x86-64 AVX2 kernels (`src/*.asm`).
3. Expose zero-dependency `ctypes` bindings (`octovec/*.py`).
4. Benchmark immediately against exact mathematical invariants and recall/QPS targets (`tests/*.py`).
