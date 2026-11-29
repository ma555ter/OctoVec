from array import array
import hashlib
import json
import math
import os
import re
import time
import urllib.request

from octovec import OctoInt8Index, OctoFractalIndex, load_index


class EmbeddingProvider:
    """Auto-detects SentenceTransformers, local Ollama, or built-in 384D subword projector."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.backend = "builtin-subword-384d"
        self._st_model = None

        # 1. Try sentence-transformers if installed
        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
            self.dim = 384
            self.backend = "sentence-transformers (all-MiniLM-L6-v2)"
            return
        except Exception:
            pass

        # 2. Try local Ollama API if running
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    models = [m["name"] for m in data.get("models", [])]
                    for cand in ("all-minilm", "nomic-embed-text", "mxbai-embed-large"):
                        matched = [m for m in models if cand in m]
                        if matched:
                            self._ollama_model = matched[0]
                            self.backend = f"ollama ({self._ollama_model})"
                            test_vec = self.encode(["ping"])[0]
                            self.dim = len(test_vec)
                            return
        except Exception:
            pass

    def _encode_builtin(self, text: str) -> array:
        vec = [0.0] * self.dim
        clean = re.sub(r"[^\w\s]", " ", text.lower())
        tokens = clean.split()
        features = []
        for tok in tokens:
            features.append(("w", tok, 2.0))
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                features.append(("c3", padded[i : i + 3], 1.0))

        for kind, feat, weight in features:
            digest = hashlib.blake2b(f"{kind}:{feat}".encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(x * x for x in vec)) + 1e-8
        return array("f", (x / norm for x in vec))

    def encode(self, texts: list) -> list:
        if self._st_model is not None:
            embs = self._st_model.encode(texts, normalize_embeddings=True)
            return [array("f", row.tolist()) for row in embs]

        if self.backend.startswith("ollama"):
            out = []
            for t in texts:
                payload = json.dumps({"model": self._ollama_model, "prompt": t}).encode("utf-8")
                req = urllib.request.Request(
                    "http://localhost:11434/api/embeddings",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    emb = json.loads(resp.read().decode("utf-8"))["embedding"]
                    # Pad/truncate to multiple of 32 for AVX2 alignment
                    aligned_dim = ((len(emb) + 31) // 32) * 32
                    if len(emb) < aligned_dim:
                        emb = emb + [0.0] * (aligned_dim - len(emb))
                    out.append(array("f", emb))
            return out

        return [self._encode_builtin(t) for t in texts]


def index_repository_files(root_dir: str = ".") -> list:
    """Collects all source, assembly, and documentation chunks from the repository."""
    docs = []
    exts = {".asm", ".inc", ".py", ".md", ".yml"}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        for fname in sorted(filenames):
            if os.path.splitext(fname)[1] in exts:
                full_path = os.path.join(dirpath, fname)
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = f.readlines()
                # Split into 25-line overlapping code/doc chunks
                step = 15
                for start in range(0, max(1, len(lines)), step):
                    chunk = "".join(lines[start : start + 25]).strip()
                    if len(chunk) >= 30:
                        docs.append({
                            "path": os.path.relpath(full_path, root_dir),
                            "line": start + 1,
                            "text": chunk,
                        })
    return docs


def main():
    embedder = EmbeddingProvider(dim=384)
    print(f"[INFO] Embedding Backend: {embedder.backend} (dim={embedder.dim})")

    docs = index_repository_files(".")
    print(f"[INFO] Extracted {len(docs)} code & documentation chunks from repository.")

    t0 = time.perf_counter()
    vectors = embedder.encode([f"{d['path']}:\n{d['text']}" for d in docs])
    t_emb = (time.perf_counter() - t0) * 1000

    idx = OctoInt8Index(dim=embedder.dim, capacity_cells=5_000, split_threshold=64)
    t0 = time.perf_counter()
    idx.build(vectors)
    t_build = (time.perf_counter() - t0) * 1000

    index_file = "/tmp/octovec_repo.octo"
    idx.save(index_file)
    idx_loaded = load_index(index_file)
    print(f"[INFO] Encoded in {t_emb:.1f} ms | Indexed in {t_build:.1f} ms | Saved & reloaded .octo")

    queries = [
        "Mobius twist boundary crossing along X axis in Klein bottle",
        "AVX2 int8 quantization vpmaddubsw without 16-bit saturation",
        "Fano plane non-commutative octonion multiplication",
        "save and load binary octo index file from disk",
    ]

    for q in queries:
        q_vec = embedder.encode([q])[0]
        t0 = time.perf_counter()
        ids, scores = idx_loaded.search(q_vec, k=3)
        dt_us = (time.perf_counter() - t0) * 1e6
        print(f"\nQuery: \"{q}\" ({dt_us:.1f} us)")
        for rank, (doc_id, score) in enumerate(zip(ids, scores), start=1):
            d = docs[doc_id]
            preview = d["text"].splitlines()[0][:72]
            print(f"  #{rank} [{score:.3f}] {d['path']}:{d['line']} -> {preview}")


if __name__ == "__main__":
    main()
