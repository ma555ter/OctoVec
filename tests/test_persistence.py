from array import array
import os
import random
import tempfile
import time
from octovec import OctoInt8Index, OctoFractalIndex, load_index


def test_save_and_load():
    rng = random.Random(2026)
    N, D = 10_000, 384
    centers = [[rng.gauss(0, 1) for _ in range(D)] for _ in range(40)]
    data = [
        array("f", [x + 0.30 * rng.gauss(0, 1) for x in centers[rng.randrange(40)]])
        for _ in range(N)
    ]

    for cls, name in [(OctoFractalIndex, "float32"), (OctoInt8Index, "int8")]:
        idx = cls(dim=D, capacity_cells=20_000, split_threshold=250)
        idx.build(data)
        q = data[42]
        orig_ids, orig_scores = idx.search(q, k=10)

        with tempfile.NamedTemporaryFile(suffix=".octo", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            t0 = time.perf_counter()
            idx.save(tmp_path)
            t_save = (time.perf_counter() - t0) * 1000
            file_mb = os.path.getsize(tmp_path) / (1024 * 1024)

            t0 = time.perf_counter()
            loaded = load_index(tmp_path)
            t_load = (time.perf_counter() - t0) * 1000

            load_ids, load_scores = loaded.search(q, k=10)
            assert orig_ids == load_ids, f"ID mismatch after load for {name}!"
            assert all(abs(a - b) < 1e-6 for a, b in zip(orig_scores, load_scores))
            print(
                f"[PASS] {name:7s} .octo persistence ({file_mb:.2f} MB) | "
                f"Save: {t_save:.2f} ms | Load: {t_load:.2f} ms | Exact search match verified"
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    test_save_and_load()
