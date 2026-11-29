from array import array
import random
import time
from octovec import OctoFractalIndex, dot_avx2, _normalize


def test_hybrid_50k():
    rng = random.Random(2026)
    N, D = 50_000, 384

    centers = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(100)]
    data = []
    for _ in range(N):
        c = centers[rng.randrange(100)]
        data.append(array("f", [x + 0.30 * rng.gauss(0, 1) for x in c]))

    idx = OctoFractalIndex(dim=D, capacity_cells=50_000, split_threshold=350)
    t0 = time.perf_counter()
    idx.build(data)
    t_build = time.perf_counter() - t0

    print(f"[INFO] Built OctoFractalIndex for {N:,} vectors ({D}D) in {t_build:.2f}s")
    print(f"[INFO] Fractal Arena expanded to {idx.allocated_cells:,} cells (max_depth={idx.max_depth})")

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
    print(f"[BENCH] 50,000 vectors @ 384D | Recall@10: {sum(recalls)/len(recalls)*100:.1f}% | Throughput: {qps:,.0f} QPS ({t_search/len(queries)*1000:.3f} ms/query)")


if __name__ == "__main__":
    test_hybrid_50k()
