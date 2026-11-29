from array import array
import math
import random
import time
from octovec import dot_avx2, mul_octonion, embed_fano4, OctoIndex, _normalize


def test_math():
    rng = random.Random(42)
    a = array("f", [rng.gauss(0, 1) for _ in range(8)])
    b = array("f", [rng.gauss(0, 1) for _ in range(8)])

    ab = mul_octonion(a, b)
    ba = mul_octonion(b, a)
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    norm_ab = math.sqrt(sum(x * x for x in ab))
    assert math.isclose(norm_ab, norm_a * norm_b, rel_tol=1e-5), "Norm preservation failed!"
    assert any(not math.isclose(x, y, rel_tol=1e-5) for x, y in zip(ab, ba)), "Must be non-commutative!"

    v1 = array("f", [rng.gauss(0, 1) for _ in range(384)])
    v2 = array("f", [rng.gauss(0, 1) for _ in range(384)])
    expected_dot = sum(x * y for x, y in zip(v1, v2))
    assert math.isclose(dot_avx2(v1, v2), expected_dot, rel_tol=1e-4), "AVX2 dot mismatch!"

    print("[PASS] Octonion Fano norm preservation & non-commutativity verified.")
    print("[PASS] AVX2 384D dot product verified.")


def test_index_benchmark():
    rng = random.Random(123)
    N, D = 10_000, 384

    # Create 40 semantic clusters
    centers = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(40)]
    data = []
    for _ in range(N):
        c = centers[rng.randrange(40)]
        data.append(array("f", [x + 0.30 * rng.gauss(0, 1) for x in c]))

    idx = OctoIndex(dim=D)
    cell_012 = (0 * 5 + 1) * 5 + 2
    assert idx.get_neighbors(cell_012)[1] == 117
    print("[PASS] Klein bottle Mobius twist topology verified (cell 7 -X -> 117).")

    t0 = time.perf_counter()
    idx.build(data)
    t_build = time.perf_counter() - t0
    print(f"[INFO] Built OctoIndex for {N} vectors ({D}D) in {t_build:.3f}s")

    # Prepare 200 queries & precompute Ground Truth separately
    queries = [
        array("f", [x + 0.12 * rng.gauss(0, 1) for x in data[i * 5]])
        for i in range(200)
    ]
    norm_data = [_normalize(v) for v in data]
    ground_truths = []
    for q in queries:
        qn = _normalize(q)
        gt_scores = [(dot_avx2(qn, v), vid) for vid, v in enumerate(norm_data)]
        gt_scores.sort(key=lambda x: x, reverse=True)
        ground_truths.append({vid for _, vid in gt_scores[:10]})

    # Pure search benchmark
    recalls = []
    t0 = time.perf_counter()
    for q, gt in zip(queries, ground_truths):
        res_ids, _ = idx.search(q, k=10, expand_neighbors=True)
        recalls.append(len(set(res_ids) & gt) / 10.0)
    t_search = time.perf_counter() - t0

    qps = len(queries) / t_search
    print(f"[BENCH] Recall@10: {sum(recalls)/len(recalls)*100:.1f}% | Pure Search Throughput: {qps:,.0f} QPS ({t_search/len(queries)*1000:.3f} ms/query)")


if __name__ == "__main__":
    test_math()
    test_index_benchmark()
