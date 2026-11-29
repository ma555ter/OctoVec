from array import array
import math
import random
import time
from octovec import OctoInt8Index, quantize_i8, dot_avx2, _normalize


def test_int8_quantization():
    rng = random.Random(99)
    v1 = _normalize([rng.gauss(0, 1) for _ in range(384)])
    v2 = _normalize([rng.gauss(0, 1) for _ in range(384)])

    q1, s1, sc1 = quantize_i8(v1)
    q2, s2, sc2 = quantize_i8(v2)
    approx_dot = sum(a * b for a, b in zip(q1, q2)) * sc1 * sc2
    exact_dot = dot_avx2(v1, v2)
    assert math.isclose(approx_dot, exact_dot, abs_tol=0.015), f"{approx_dot} vs {exact_dot}"
    print(f"[PASS] AVX2 int8 symmetric quantization verified (err={abs(approx_dot - exact_dot):.5f})")


def test_int8_50k_benchmark():
    rng = random.Random(2026)
    N, D = 50_000, 384

    centers = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(100)]
    data = []
    for _ in range(N):
        c = centers[rng.randrange(100)]
        data.append(array("f", [x + 0.30 * rng.gauss(0, 1) for x in c]))

    idx = OctoInt8Index(dim=D, capacity_cells=50_000, split_threshold=350)
    t0 = time.perf_counter()
    idx.build(data)
    t_build = time.perf_counter() - t0

    mem_f32_mb = (N * D * 4) / (1024 * 1024)
    mem_i8_mb = len(idx._matrix_i8) / (1024 * 1024)
    print(f"[INFO] Built OctoInt8Index ({N:,} x {D}D) in {t_build:.2f}s | Vector RAM: {mem_i8_mb:.2f} MB (vs {mem_f32_mb:.2f} MB float32, 4.0x compression)")

    queries = [
        array("f", [x + 0.12 * rng.gauss(0, 1) for x in data[i * 100]])
        for i in range(100)
    ]
    norm_data = [_normalize(v) for v in data]
    ground_truths = []
    for q in queries:
        qn = _normalize(q)
        gt_scores = [(dot_avx2(qn, v), vid) for vid, v in enumerate(norm_data)]
        gt_scores.sort(key=lambda x: x, reverse=True)
        ground_truths.append({vid for _, vid in gt_scores[:10]})

    recalls = []
    t0 = time.perf_counter()
    for q, gt in zip(queries, ground_truths):
        res_ids, _ = idx.search(q, k=10, expand_neighbors=True)
        recalls.append(len(set(res_ids) & gt) / 10.0)
    t_search = time.perf_counter() - t0

    qps = len(queries) / t_search
    print(f"[BENCH] int8 50K @ 384D | Recall@10: {sum(recalls)/len(recalls)*100:.1f}% | Throughput: {qps:,.0f} QPS ({t_search/len(queries)*1000:.3f} ms/query)")


if __name__ == "__main__":
    test_int8_quantization()
    test_int8_50k_benchmark()
