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
_lib.fk_route_subcluster32.argtypes = [ctypes.c_void_p, ctypes.c_uint64, _FLOAT_P, ctypes.c_uint64]
_lib.fk_route_subcluster32.restype = ctypes.c_uint64



class OctoFractalIndex:
    """Hybrid 125^N Fractal Klein Bottle + 4-Octonion Fano Vector Search Engine (High-Recall v0.3)."""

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

    def _get_sub_cluster(self, cell_id: int) -> int:
        offset = 64 + cell_id * 256 + 136
        return ctypes.c_uint64.from_address(ctypes.addressof(self.arena) + offset).value

    def get_neighbors(self, cell_id: int) -> list:
        offset = 64 + cell_id * 256 + 144
        arr = (ctypes.c_uint64 * 6).from_address(ctypes.addressof(self.arena) + offset)
        return list(arr)

    def _fit_cluster(self, base_id: int, vec_ids: list, sigs: list, spillover: bool = False):
        n = len(vec_ids)
        step = max(1, n // 125)
        for loc in range(125):
            vid = vec_ids[(loc * step) % n]
            self._set_cell_sig(base_id + loc, sigs[vid])

        for _ in range(2):
            local_buckets = [[] for _ in range(125)]
            for vid in vec_ids:
                win_global = _lib.fk_route_subcluster32(self._arena_ptr, base_id, _as_float_ptr(sigs[vid]), 62)
                local_buckets[win_global - base_id].append(vid)

            for loc in range(125):
                b = local_buckets[loc]
                if b:
                    mean_sig = [sum(sigs[vid][j] for vid in b) / len(b) for j in range(32)]
                    self._set_cell_sig(base_id + loc, _normalize(mean_sig))

        if spillover:
            final_buckets = [[] for _ in range(125)]
            for vid in vec_ids:
                sig_ptr = _as_float_ptr(sigs[vid])
                w1 = _lib.fk_route_subcluster32(self._arena_ptr, base_id, sig_ptr, 62)
                w2 = _lib.fk_route_subcluster32(self._arena_ptr, base_id, sig_ptr, 0)
                final_buckets[w1 - base_id].append(vid)
                if w2 != w1:
                    final_buckets[w2 - base_id].append(vid)
            return final_buckets

        return local_buckets

    def build(self, vectors):
        norm_vecs = [_normalize(v) for v in vectors]
        self.num_vectors = len(norm_vecs)

        self._matrix = array("f")
        for v in norm_vecs:
            self._matrix.extend(v)
        self._matrix_ptr = _as_float_ptr(self._matrix)

        sigs = [embed_fano4(v) for v in norm_vecs]
        root_buckets = self._fit_cluster(0, list(range(self.num_vectors)), sigs, spillover=True)
        self.buckets = {}

        for loc, vec_ids in enumerate(root_buckets):
            if len(vec_ids) > self.split_threshold:
                child_base = _lib.fk_subdivide_cell(self._arena_ptr, loc)
                if child_base > 0:
                    child_buckets = self._fit_cluster(child_base, vec_ids, sigs, spillover=False)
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

        # 1. Find top root cells across 5 Klein poles
        root_hits = []
        for start_off in (62, 0, 124, 24, 100):
            rc = _lib.fk_route_subcluster32(self._arena_ptr, 0, q_sig_ptr, start_off)
            if rc not in root_hits:
                root_hits.append(rc)

        # Expand root hits with 1-hop Klein neighbors on root level
        root_candidates = list(root_hits)
        if expand_neighbors:
            for rc in root_hits[:2]:
                for nb in self.get_neighbors(rc):
                    if nb not in root_candidates:
                        root_candidates.append(nb)

        # 2. Descend into subdivided clusters or collect leaf root cells
        target_leaves = []
        for rc in root_candidates:
            sub_base = self._get_sub_cluster(rc)
            if sub_base > 0:
                for sub_off in (62, 0, 124):
                    leaf = _lib.fk_route_subcluster32(self._arena_ptr, sub_base, q_sig_ptr, sub_off)
                    if leaf not in target_leaves:
                        target_leaves.append(leaf)
                    if expand_neighbors:
                        for lnb in self.get_neighbors(leaf):
                            if lnb not in target_leaves:
                                target_leaves.append(lnb)
            else:
                if rc not in target_leaves:
                    target_leaves.append(rc)

        # 3. Fast C-level array concatenation of candidate leaf buckets
        cand_ids = array("i")
        for cid in target_leaves:
            b = self.buckets.get(cid)
            if b:
                cand_ids.extend(b)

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


_INT8_P = ctypes.POINTER(ctypes.c_int8)
_UINT8_P = ctypes.POINTER(ctypes.c_uint8)

_lib.octo_quantize_i8_avx2.argtypes = [_FLOAT_P, ctypes.c_size_t, _INT8_P, _INT32_P]
_lib.octo_quantize_i8_avx2.restype = ctypes.c_float

_lib.octo_dot_i8_avx2.argtypes = [_UINT8_P, _INT8_P, ctypes.c_size_t, ctypes.c_int32]
_lib.octo_dot_i8_avx2.restype = ctypes.c_int32

_lib.octo_batch_topk_i8_avx2.argtypes = [
    _UINT8_P, _INT8_P, _INT32_P, _FLOAT_P, _INT32_P,
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, _INT32_P, _FLOAT_P
]
_lib.octo_batch_topk_i8_avx2.restype = ctypes.c_size_t


def quantize_i8(vec: array):
    arr = _normalize(vec)
    dim = len(arr)
    dst = array("b", [0] * dim)
    v_sum = ctypes.c_int32(0)
    addr_d, _ = dst.buffer_info()
    scale = _lib.octo_quantize_i8_avx2(
        _as_float_ptr(arr), dim, ctypes.cast(addr_d, _INT8_P), ctypes.byref(v_sum)
    )
    return dst, v_sum.value, float(scale)


class OctoInt8Index(OctoFractalIndex):
    """4x Memory-Compressed AVX2 int8 (vpmaddubsw) + 125^N Fractal Klein Vector Index."""

    def __init__(self, dim: int, capacity_cells: int = 50_000, split_threshold: int = 350):
        super().__init__(dim=dim, capacity_cells=capacity_cells, split_threshold=split_threshold)
        self._matrix_i8 = array("b")
        self._matrix_i8_ptr = None
        self._v_sums = array("i")
        self._v_sums_ptr = None
        self._v_scales = array("f")
        self._v_scales_ptr = None

    def build(self, vectors):
        norm_vecs = [_normalize(v) for v in vectors]
        self.num_vectors = len(norm_vecs)

        self._matrix_i8 = array("b", [0] * (self.num_vectors * self.dim))
        self._v_sums = array("i", [0] * self.num_vectors)
        self._v_scales = array("f", [0.0] * self.num_vectors)

        base_i8_addr, _ = self._matrix_i8.buffer_info()
        sum_tmp = ctypes.c_int32(0)

        for i, v in enumerate(norm_vecs):
            dst_ptr = ctypes.cast(base_i8_addr + i * self.dim, _INT8_P)
            sc = _lib.octo_quantize_i8_avx2(_as_float_ptr(v), self.dim, dst_ptr, ctypes.byref(sum_tmp))
            self._v_sums[i] = sum_tmp.value
            self._v_scales[i] = sc

        self._matrix_i8_ptr = ctypes.cast(base_i8_addr, _INT8_P)
        self._v_sums_ptr = _as_int32_ptr(self._v_sums)
        self._v_scales_ptr = _as_float_ptr(self._v_scales)

        sigs = [embed_fano4(v) for v in norm_vecs]
        root_buckets = self._fit_cluster(0, list(range(self.num_vectors)), sigs, spillover=True)
        self.buckets = {}

        for loc, vec_ids in enumerate(root_buckets):
            if len(vec_ids) > self.split_threshold:
                child_base = _lib.fk_subdivide_cell(self._arena_ptr, loc)
                if child_base > 0:
                    child_buckets = self._fit_cluster(child_base, vec_ids, sigs, spillover=False)
                    for cloc, c_vids in enumerate(child_buckets):
                        if c_vids:
                            self.buckets[child_base + cloc] = array("i", c_vids)
                    continue
            if vec_ids:
                self.buckets[loc] = array("i", vec_ids)

    def search(self, query, k: int = 10, expand_neighbors: bool = True):
        q = _normalize(query)
        q_sig = embed_fano4(q)
        q_sig_ptr = _as_float_ptr(q_sig)

        # Quantize query int8 -> shift +128 to uint8 for vpmaddubsw
        q_i8, _, q_scale = quantize_i8(q)
        q_u8 = array("B", ((x + 64) & 0xFF for x in q_i8))
        q_u8_addr, _ = q_u8.buffer_info()
        q_u8_ptr = ctypes.cast(q_u8_addr, _UINT8_P)

        root_hits = []
        for start_off in (62, 0, 124, 24, 100):
            rc = _lib.fk_route_subcluster32(self._arena_ptr, 0, q_sig_ptr, start_off)
            if rc not in root_hits:
                root_hits.append(rc)

        root_candidates = list(root_hits)
        if expand_neighbors:
            for rc in root_hits[:2]:
                for nb in self.get_neighbors(rc):
                    if nb not in root_candidates:
                        root_candidates.append(nb)

        target_leaves = []
        for rc in root_candidates:
            sub_base = self._get_sub_cluster(rc)
            if sub_base > 0:
                for sub_off in (62, 0, 124):
                    leaf = _lib.fk_route_subcluster32(self._arena_ptr, sub_base, q_sig_ptr, sub_off)
                    if leaf not in target_leaves:
                        target_leaves.append(leaf)
                    if expand_neighbors:
                        for lnb in self.get_neighbors(leaf):
                            if lnb not in target_leaves:
                                target_leaves.append(lnb)
            else:
                if rc not in target_leaves:
                    target_leaves.append(rc)

        cand_ids = array("i")
        for cid in target_leaves:
            b = self.buckets.get(cid)
            if b:
                cand_ids.extend(b)

        count = len(cand_ids)
        if count == 0:
            return [], []

        top_ids = array("i", [-1] * k)
        top_scores = array("f", [0.0] * k)

        actual = _lib.octo_batch_topk_i8_avx2(
            q_u8_ptr,
            self._matrix_i8_ptr,
            self._v_sums_ptr,
            self._v_scales_ptr,
            _as_int32_ptr(cand_ids),
            count,
            self.dim,
            k,
            _as_int32_ptr(top_ids),
            _as_float_ptr(top_scores),
        )
        return list(top_ids[:actual]), [s * q_scale for s in top_scores[:actual]]

import struct

_OCTO_MAGIC = b"OCTOVEC5"


def _save_fractal_index(idx, path: str):
    is_i8 = isinstance(idx, OctoInt8Index)
    mode = 2 if is_i8 else 1
    alloc_cells = idx.allocated_cells
    arena_bytes = 64 + alloc_cells * 256
    active_buckets = [(cid, arr) for cid, arr in idx.buckets.items() if len(arr) > 0]

    header = struct.pack(
        "<8sIIIIII32x",
        _OCTO_MAGIC,
        mode,
        idx.dim,
        idx.num_vectors,
        alloc_cells,
        idx.split_threshold,
        len(active_buckets),
    )

    with open(path, "wb") as f:
        f.write(header)
        # 1. Dump raw x86-64 fractal Klein arena directly
        f.write(memoryview(idx.arena)[:arena_bytes])

        # 2. Dump vector payload
        if is_i8:
            f.write(idx._matrix_i8.tobytes())
            f.write(idx._v_sums.tobytes())
            f.write(idx._v_scales.tobytes())
        else:
            f.write(idx._matrix.tobytes())

        # 3. Dump leaf buckets
        for cid, arr in active_buckets:
            f.write(struct.pack("<II", cid, len(arr)))
            f.write(arr.tobytes())


def load_index(path: str):
    """Loads OctoFractalIndex or OctoInt8Index from a binary .octo file."""
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, mode, dim, num_vectors, alloc_cells, split_threshold, num_buckets = struct.unpack(
            "<8sIIIIII32x", hdr
        )
        if magic != _OCTO_MAGIC:
            raise ValueError("Invalid .octo index file header.")

        cap = max(alloc_cells + 125, 50_000)
        if mode == 2:
            idx = OctoInt8Index(dim=dim, capacity_cells=cap, split_threshold=split_threshold)
        else:
            idx = OctoFractalIndex(dim=dim, capacity_cells=cap, split_threshold=split_threshold)

        idx.num_vectors = num_vectors

        # 1. Restore fractal arena directly into C buffer
        arena_bytes = 64 + alloc_cells * 256
        arena_raw = f.read(arena_bytes)
        ctypes.memmove(idx._arena_ptr, arena_raw, arena_bytes)

        # 2. Restore vector payload & bind C pointers
        if mode == 2:
            idx._matrix_i8 = array("b")
            idx._matrix_i8.frombytes(f.read(num_vectors * dim))
            idx._v_sums = array("i")
            idx._v_sums.frombytes(f.read(num_vectors * 4))
            idx._v_scales = array("f")
            idx._v_scales.frombytes(f.read(num_vectors * 4))

            base_i8_addr, _ = idx._matrix_i8.buffer_info()
            idx._matrix_i8_ptr = ctypes.cast(base_i8_addr, _INT8_P)
            idx._v_sums_ptr = _as_int32_ptr(idx._v_sums)
            idx._v_scales_ptr = _as_float_ptr(idx._v_scales)
        else:
            idx._matrix = array("f")
            idx._matrix.frombytes(f.read(num_vectors * dim * 4))
            idx._matrix_ptr = _as_float_ptr(idx._matrix)

        # 3. Restore leaf buckets
        idx.buckets = {}
        for _ in range(num_buckets):
            cid, count = struct.unpack("<II", f.read(8))
            arr = array("i")
            arr.frombytes(f.read(count * 4))
            idx.buckets[cid] = arr

    return idx


OctoFractalIndex.save = lambda self, path: _save_fractal_index(self, path)
OctoFractalIndex.load = staticmethod(load_index)
