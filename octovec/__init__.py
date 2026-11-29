from array import array
import ctypes
import math
import os
import platform

_ext = ".dylib" if platform.system() == "Darwin" else ".so"
_lib_path = os.path.join(os.path.dirname(__file__), f"liboctovec{_ext}")
_lib = ctypes.CDLL(_lib_path)

_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_INT32_P = ctypes.POINTER(ctypes.c_int32)

_lib.octo_dot_avx2.argtypes = [_FLOAT_P, _FLOAT_P, ctypes.c_size_t]
_lib.octo_dot_avx2.restype = ctypes.c_float

_lib.octo_batch_topk_avx2.argtypes = [
    _FLOAT_P, _FLOAT_P, _INT32_P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _INT32_P, _FLOAT_P
]
_lib.octo_batch_topk_avx2.restype = ctypes.c_size_t

_lib.octo_mul_fano.argtypes = [_FLOAT_P, _FLOAT_P, _FLOAT_P]
_lib.octo_mul_fano.restype = None

_lib.octo_embed_fano.argtypes = [_FLOAT_P, ctypes.c_size_t, _FLOAT_P]
_lib.octo_embed_fano.restype = None

_lib.octo_embed_fano4.argtypes = [_FLOAT_P, ctypes.c_size_t, _FLOAT_P]
_lib.octo_embed_fano4.restype = None

_lib.klein_init_topology.argtypes = [ctypes.c_void_p]
_lib.klein_init_topology.restype = None

_lib.klein_route_greedy.argtypes = [ctypes.c_void_p, _FLOAT_P, ctypes.c_uint64]
_lib.klein_route_greedy.restype = ctypes.c_uint64


def _as_float_ptr(buf: array) -> _FLOAT_P:
    addr, _ = buf.buffer_info()
    return ctypes.cast(addr, _FLOAT_P)


def _as_int32_ptr(buf: array) -> _INT32_P:
    addr, _ = buf.buffer_info()
    return ctypes.cast(addr, _INT32_P)


def _normalize(vec) -> array:
    arr = vec if isinstance(vec, array) and vec.typecode == "f" else array("f", vec)
    norm = math.sqrt(sum(x * x for x in arr)) + 1e-8
    return array("f", (x / norm for x in arr))


def dot_avx2(a: array, b: array) -> float:
    return float(_lib.octo_dot_avx2(_as_float_ptr(a), _as_float_ptr(b), len(a)))


def mul_octonion(a, b) -> array:
    arr_a = a if isinstance(a, array) else array("f", a)
    arr_b = b if isinstance(b, array) else array("f", b)
    out = array("f", [0.0] * 8)
    _lib.octo_mul_fano(_as_float_ptr(arr_a), _as_float_ptr(arr_b), _as_float_ptr(out))
    return out


def embed_fano4(vec) -> array:
    arr = vec if isinstance(vec, array) else array("f", vec)
    out = array("f", [0.0] * 32)
    _lib.octo_embed_fano4(_as_float_ptr(arr), len(arr), _as_float_ptr(out))
    return out


class OctoIndex:
    """Zero-dependency Vector Search Engine backed by x86-64 AVX2 4-Octonion & Klein Bottle."""

    def __init__(self, dim: int):
        if dim % 32 != 0:
            raise ValueError("Dimension must be a multiple of 32 for 4-Octonion AVX2 alignment.")
        self.dim = dim
        self.cluster = (ctypes.c_uint8 * (125 * 256))()
        self._cluster_ptr = ctypes.cast(self.cluster, ctypes.c_void_p)
        _lib.klein_init_topology(self._cluster_ptr)

        self.buckets = [array("i") for _ in range(125)]
        self._neighbors_cache = [self.get_neighbors(cid) for cid in range(125)]
        self._matrix = array("f")
        self._matrix_ptr = None
        self.num_vectors = 0

    def _set_cell_sig(self, cell_id: int, sig: array):
        base = ctypes.addressof(self.cluster) + cell_id * 256
        ctypes.memmove(base, sig.buffer_info()[0], 128)

    def get_neighbors(self, cell_id: int) -> list:
        base = ctypes.addressof(self.cluster) + cell_id * 256 + 136
        arr = (ctypes.c_uint64 * 6).from_address(base)
        return list(arr)

    def _route_multistart(self, sig_ptr: _FLOAT_P) -> list:
        c0 = _lib.klein_route_greedy(self._cluster_ptr, sig_ptr, 0)
        c1 = _lib.klein_route_greedy(self._cluster_ptr, sig_ptr, 62)
        c2 = _lib.klein_route_greedy(self._cluster_ptr, sig_ptr, 124)
        res = []
        for c in (c1, c0, c2):
            if c not in res:
                res.append(c)
        return res

    def build(self, vectors):
        norm_vecs = [_normalize(v) for v in vectors]
        self.num_vectors = len(norm_vecs)

        self._matrix = array("f")
        for v in norm_vecs:
            self._matrix.extend(v)
        self._matrix_ptr = _as_float_ptr(self._matrix)

        sigs = [embed_fano4(v) for v in norm_vecs]

        step = max(1, self.num_vectors // 125)
        for cid in range(125):
            idx = (cid * step) % self.num_vectors
            self._set_cell_sig(cid, sigs[idx])

        for _ in range(2):
            raw_buckets = [[] for _ in range(125)]
            for i in range(self.num_vectors):
                cid = _lib.klein_route_greedy(self._cluster_ptr, _as_float_ptr(sigs[i]), 62)
                raw_buckets[cid].append(i)

            for cid in range(125):
                b = raw_buckets[cid]
                if b:
                    mean_sig = [sum(sigs[vid][j] for vid in b) / len(b) for j in range(32)]
                    self._set_cell_sig(cid, _normalize(mean_sig))

        self.buckets = [array("i") for _ in range(125)]
        for i in range(self.num_vectors):
            cid = _lib.klein_route_greedy(self._cluster_ptr, _as_float_ptr(sigs[i]), 62)
            self.buckets[cid].append(i)

    def search(self, query, k: int = 10, expand_neighbors: bool = True):
        q = _normalize(query)
        q_ptr = _as_float_ptr(q)

        q_sig = embed_fano4(q)
        best_cells = self._route_multistart(_as_float_ptr(q_sig))

        cand_ids = array("i")
        seen_cells = set()
        for cid in best_cells:
            if cid not in seen_cells:
                seen_cells.add(cid)
                cand_ids.extend(self.buckets[cid])
            if expand_neighbors:
                for ncid in self._neighbors_cache[cid]:
                    if ncid not in seen_cells:
                        seen_cells.add(ncid)
                        cand_ids.extend(self.buckets[ncid])

        count = len(cand_ids)
        if count == 0:
            return [], []

        top_ids = array("i", [-1] * k)
        top_scores = array("f", [0.0] * k)

        actual = _lib.octo_batch_topk_avx2(
            q_ptr,
            self._matrix_ptr,
            _as_int32_ptr(cand_ids),
            count,
            self.dim,
            k,
            _as_int32_ptr(top_ids),
            _as_float_ptr(top_scores),
        )
        return list(top_ids[:actual]), list(top_scores[:actual])
