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


_lib.fk_arena_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.fk_arena_init.restype = ctypes.c_int64

_lib.fk_subdivide_cell.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.fk_subdivide_cell.restype = ctypes.c_int64

_lib.fk_route_fractal32.argtypes = [ctypes.c_void_p, _FLOAT_P, ctypes.c_uint64]
_lib.fk_route_fractal32.restype = ctypes.c_uint64


class OctoFractalIndex:
    """Hybrid 125^N Fractal Klein Bottle + 4-Octonion Fano Vector Search Engine."""

    def __init__(self, dim: int, capacity_cells: int = 50_000, split_threshold: int = 350):
        if dim % 32 != 0:
            raise ValueError("Dimension must be a multiple of 32.")
        self.dim = dim
        self.capacity_cells = capacity_cells
        self.split_threshold = split_threshold

        self.arena = (ctypes.c_uint8 * (64 + capacity_cells * 256))()
        self._arena_ptr = ctypes.cast(self.arena, ctypes.c_void_p)
        if _lib.fk_arena_init(self._arena_ptr, capacity_cells) < 0:
            raise RuntimeError("Failed to initialize fractal arena.")

        self.buckets = {}
        self._matrix = array("f")
        self._matrix_ptr = None
        self.num_vectors = 0

    @property
    def allocated_cells(self) -> int:
        return ctypes.c_uint64.from_address(ctypes.addressof(self.arena) + 8).value

    @property
    def max_depth(self) -> int:
        return ctypes.c_uint64.from_address(ctypes.addressof(self.arena) + 16).value

    def _set_cell_sig(self, cell_id: int, sig: array):
        offset = 64 + cell_id * 256
        ctypes.memmove(ctypes.addressof(self.arena) + offset, ctypes.cast(_as_float_ptr(sig), ctypes.c_void_p), 128)

    def get_neighbors(self, cell_id: int) -> list:
        offset = 64 + cell_id * 256 + 144
        arr = (ctypes.c_uint64 * 6).from_address(ctypes.addressof(self.arena) + offset)
        return list(arr)

    def _fit_cluster(self, base_id: int, vec_ids: list, sigs: list):
        n = len(vec_ids)
        step = max(1, n // 125)
        for loc in range(125):
            vid = vec_ids[(loc * step) % n]
            self._set_cell_sig(base_id + loc, sigs[vid])

        for _ in range(2):
            local_buckets = [[] for _ in range(125)]
            for vid in vec_ids:
                best_loc = 62
                best_sc = -1e9
                q_sig = sigs[vid]
                cur = 62
                for _hop in range(8):
                    base_off = 64 + (base_id + cur) * 256
                    c_sig = (ctypes.c_float * 32).from_address(ctypes.addressof(self.arena) + base_off)
                    sc = sum(q_sig[j] * c_sig[j] for j in range(32))
                    if sc > best_sc:
                        best_sc = sc
                        best_loc = cur
                    improved = False
                    for nb_global in self.get_neighbors(base_id + cur):
                        nb_loc = nb_global - base_id
                        nb_off = 64 + nb_global * 256
                        n_sig = (ctypes.c_float * 32).from_address(ctypes.addressof(self.arena) + nb_off)
                        nsc = sum(q_sig[j] * n_sig[j] for j in range(32))
                        if nsc > best_sc:
                            best_sc = nsc
                            best_loc = nb_loc
                            cur = nb_loc
                            improved = True
                    if not improved:
                        break
                local_buckets[best_loc].append(vid)

            for loc in range(125):
                b = local_buckets[loc]
                if b:
                    mean_sig = [sum(sigs[vid][j] for vid in b) / len(b) for j in range(32)]
                    self._set_cell_sig(base_id + loc, _normalize(mean_sig))

        return local_buckets

    def build(self, vectors):
        norm_vecs = [_normalize(v) for v in vectors]
        self.num_vectors = len(norm_vecs)

        self._matrix = array("f")
        for v in norm_vecs:
            self._matrix.extend(v)
        self._matrix_ptr = _as_float_ptr(self._matrix)

        sigs = [embed_fano4(v) for v in norm_vecs]
        root_buckets = self._fit_cluster(0, list(range(self.num_vectors)), sigs)
        self.buckets = {}

        for loc, vec_ids in enumerate(root_buckets):
            if len(vec_ids) > self.split_threshold:
                child_base = _lib.fk_subdivide_cell(self._arena_ptr, loc)
                if child_base > 0:
                    child_buckets = self._fit_cluster(child_base, vec_ids, sigs)
                    for cloc, c_vids in enumerate(child_buckets):
                        if c_vids:
                            self.buckets[child_base + cloc] = array("i", c_vids)
                    continue
            if vec_ids:
                self.buckets[loc] = array("i", vec_ids)

    def search(self, query, k: int = 10, expand_neighbors: bool = True):
        q = _normalize(query)
        q_ptr = _as_float_ptr(q)
        q_sig = embed_fano4(q)
        q_sig_ptr = _as_float_ptr(q_sig)

        leaves = []
        for start_off in (62, 0, 124, 24, 100):
            leaf = _lib.fk_route_fractal32(self._arena_ptr, q_sig_ptr, start_off)
            if leaf not in leaves:
                leaves.append(leaf)

        cand_ids = array("i")
        seen_cells = set()
        for cid in leaves:
            if cid not in seen_cells:
                seen_cells.add(cid)
                if cid in self.buckets:
                    cand_ids.extend(self.buckets[cid])
            if expand_neighbors:
                for ncid in self.get_neighbors(cid):
                    if ncid not in seen_cells:
                        seen_cells.add(ncid)
                        if ncid in self.buckets:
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
