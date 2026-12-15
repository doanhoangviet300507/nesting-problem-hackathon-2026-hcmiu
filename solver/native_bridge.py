"""ctypes bridge to the compiled C++20 native engine (solver/_native.{so,dylib,dll})."""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path

import numpy as np

from solver.models import Placement
from solver.tier0_geometry import PreparedPiece


class _CTypeDesc(ctypes.Structure):
    _fields_ = [
        ("is_circle", ctypes.c_int),
        ("radius", ctypes.c_double),
        ("bounding_radius", ctypes.c_double),
        ("sdf_grid", ctypes.POINTER(ctypes.c_float)),
        ("sdf_w", ctypes.c_int),
        ("sdf_h", ctypes.c_int),
        ("sdf_ox", ctypes.c_double),
        ("sdf_oy", ctypes.c_double),
        ("sdf_res", ctypes.c_double),
        ("samples_xy", ctypes.POINTER(ctypes.c_double)),
        ("num_samples", ctypes.c_int),
        ("hull_xy", ctypes.POINTER(ctypes.c_double)),
        ("num_hull", ctypes.c_int),
        ("angles", ctypes.POINTER(ctypes.c_double)),
        ("num_angles", ctypes.c_int),
        ("pockets_xy", ctypes.POINTER(ctypes.c_double)),
        ("num_pockets", ctypes.c_int),
    ]


class _CExactPieceDesc(ctypes.Structure):
    _fields_ = [
        ("is_circle", ctypes.c_int),
        ("radius", ctypes.c_double),
        ("area", ctypes.c_double),
        ("quantity", ctypes.c_int),
        ("local_xy", ctypes.POINTER(ctypes.c_double)),
        ("num_verts", ctypes.c_int),
        ("angles", ctypes.POINTER(ctypes.c_double)),
        ("num_angles", ctypes.c_int),
    ]


_LIB: ctypes.CDLL | None = None
_LOADED_TRIED = False


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _LOADED_TRIED
    if _LOADED_TRIED:
        return _LIB
    _LOADED_TRIED = True
    sys_name = platform.system()
    ext = ".dll" if sys_name == "Windows" else (".dylib" if sys_name == "Darwin" else ".so")
    lib_path = Path(__file__).resolve().parent / f"_native{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.cdgls_run.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_CTypeDesc),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.cdgls_run.restype = ctypes.c_double

        if hasattr(lib, "raster_pack_n_sets"):
            lib.raster_pack_n_sets.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(_CExactPieceDesc),
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.raster_pack_n_sets.restype = ctypes.c_int

        if hasattr(lib, "lattice_pack_n_sets"):
            lib.lattice_pack_n_sets.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(_CExactPieceDesc),
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.lattice_pack_n_sets.restype = ctypes.c_int

        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return _load_lib() is not None


def is_native_raster_available() -> bool:
    lib = _load_lib()
    return lib is not None and hasattr(lib, "raster_pack_n_sets")


def is_native_lattice_available() -> bool:
    lib = _load_lib()
    return lib is not None and hasattr(lib, "lattice_pack_n_sets")


def run_lattice_pack_native(
    prepared_list: list[PreparedPiece],
    n_target: int,
    L: float,
    W: float,
    target_gap: float,
    max_maxrects_trials: int = 240,
    top_k_nearmiss: int = 8,
    time_budget_s: float = 10.0,
    seed: int = 2026,
) -> tuple[int, list[Placement]]:
    """Run C++20 Pair-Interlocking + Staggered-Lattice MaxRects + Exact Compaction + Bitset Hole-Fill."""
    lib = _load_lib()
    if lib is None or not hasattr(lib, "lattice_pack_n_sets"):
        raise RuntimeError("Native lattice_pack_n_sets is not available")

    num_types = len(prepared_list)
    c_pieces = (_CExactPieceDesc * num_types)()
    keep_alive: list[np.ndarray] = []
    per_set = 0

    for idx, pp in enumerate(prepared_list):
        d = c_pieces[idx]
        d.quantity = int(pp.spec.quantity)
        per_set += d.quantity
        d.area = float(pp.spec.area)
        if pp.spec.kind == "circle":
            d.is_circle = 1
            d.radius = float(pp.spec.radius or 0.0)
            d.local_xy = None
            d.num_verts = 0
        else:
            d.is_circle = 0
            d.radius = 0.0
            lv_c = np.ascontiguousarray(pp.local_verts, dtype=np.float64)
            keep_alive.append(lv_c)
            d.local_xy = lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            d.num_verts = int(lv_c.shape[0])

        ang_c = np.ascontiguousarray(pp.candidate_angles, dtype=np.float64)
        keep_alive.append(ang_c)
        d.angles = ang_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if ang_c.size else None
        d.num_angles = int(ang_c.size)

    max_out = max(1, n_target * per_set)
    out_sids = np.zeros(max_out, dtype=np.int32)
    out_tids = np.zeros(max_out, dtype=np.int32)
    out_x = np.zeros(max_out, dtype=np.float64)
    out_y = np.zeros(max_out, dtype=np.float64)
    out_th = np.zeros(max_out, dtype=np.float64)
    out_count = ctypes.c_int(0)

    n_packed = lib.lattice_pack_n_sets(
        num_types,
        c_pieces,
        int(n_target),
        float(L),
        float(W),
        float(target_gap),
        int(max_maxrects_trials),
        int(top_k_nearmiss),
        float(time_budget_s),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        max_out,
        out_sids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_tids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_count),
    )

    cnt = int(out_count.value)
    placements = [
        Placement(
            set_id=int(out_sids[i]),
            piece_id=prepared_list[int(out_tids[i])].spec.id,
            tx=float(out_x[i]),
            ty=float(out_y[i]),
            theta=float(out_th[i]),
        )
        for i in range(cnt)
    ]
    return int(n_packed), placements


def run_raster_pack_native(
    prepared_list: list[PreparedPiece],
    n_target: int,
    L: float,
    W: float,
    target_gap: float,
    res: float = 2.0,
    max_trials: int = 8,
    time_budget_s: float = 3.0,
    seed: int = 2026,
) -> tuple[int, list[Placement]]:
    """Run C++20 packed 64-bit bitset true-shape Raster-BLF + exact Float64 slide.

    Returns (n_sets_packed, placements) where n_sets_packed == n_target on full success,
    or 0 on partial (placements still holds the best partial layout).
    """
    lib = _load_lib()
    if lib is None or not hasattr(lib, "raster_pack_n_sets"):
        raise RuntimeError("Native raster_pack_n_sets is not available")

    num_types = len(prepared_list)
    c_pieces = (_CExactPieceDesc * num_types)()
    keep_alive: list[np.ndarray] = []
    per_set = 0

    for idx, pp in enumerate(prepared_list):
        d = c_pieces[idx]
        d.quantity = int(pp.spec.quantity)
        per_set += d.quantity
        d.area = float(pp.spec.area)
        if pp.spec.kind == "circle":
            d.is_circle = 1
            d.radius = float(pp.spec.radius or 0.0)
            d.local_xy = None
            d.num_verts = 0
        else:
            d.is_circle = 0
            d.radius = 0.0
            lv_c = np.ascontiguousarray(pp.local_verts, dtype=np.float64)
            keep_alive.append(lv_c)
            d.local_xy = lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            d.num_verts = int(lv_c.shape[0])

        ang_c = np.ascontiguousarray(pp.candidate_angles, dtype=np.float64)
        keep_alive.append(ang_c)
        d.angles = ang_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if ang_c.size else None
        d.num_angles = int(ang_c.size)

    max_out = max(1, n_target * per_set)
    out_sids = np.zeros(max_out, dtype=np.int32)
    out_tids = np.zeros(max_out, dtype=np.int32)
    out_x = np.zeros(max_out, dtype=np.float64)
    out_y = np.zeros(max_out, dtype=np.float64)
    out_th = np.zeros(max_out, dtype=np.float64)
    out_count = ctypes.c_int(0)

    n_packed = lib.raster_pack_n_sets(
        num_types,
        c_pieces,
        int(n_target),
        float(L),
        float(W),
        float(target_gap),
        float(res),
        int(max_trials),
        float(time_budget_s),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        max_out,
        out_sids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_tids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_count),
    )

    cnt = int(out_count.value)
    placements = [
        Placement(
            set_id=int(out_sids[i]),
            piece_id=prepared_list[int(out_tids[i])].spec.id,
            tx=float(out_x[i]),
            ty=float(out_y[i]),
            theta=float(out_th[i]),
        )
        for i in range(cnt)
    ]
    return int(n_packed), placements


def run_cdgls_native(
    prepared_list: list[PreparedPiece],
    type_ids: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    thetas: np.ndarray,
    L: float,
    W: float,
    target_gap: float,
    max_iters: int,
    time_budget_s: float,
    seed: int,
) -> tuple[float, float, int]:
    """Run C++20 CD-GLS core in-place on (xs, ys, thetas).

    Returns (final_phi, max_pair_pen, iterations_run).
    """
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("Native library is not available")

    num_types = len(prepared_list)
    c_types = (_CTypeDesc * num_types)()
    keep_alive: list[np.ndarray] = []

    for idx, pp in enumerate(prepared_list):
        d = c_types[idx]
        if pp.spec.kind == "circle":
            d.is_circle = 1
            d.radius = float(pp.spec.radius or 0.0)
            d.bounding_radius = pp.bounding_radius
            d.sdf_grid = None
            d.sdf_w = 0
            d.sdf_h = 0
            d.sdf_ox = 0.0
            d.sdf_oy = 0.0
            d.sdf_res = 1.0
            d.samples_xy = None
            d.num_samples = 0
            d.hull_xy = None
            d.num_hull = 0
        else:
            d.is_circle = 0
            d.radius = 0.0
            d.bounding_radius = pp.bounding_radius
            assert pp.sdf is not None
            grid_c = np.ascontiguousarray(pp.sdf.grid, dtype=np.float32)
            samples_c = np.ascontiguousarray(pp.boundary_samples, dtype=np.float64)
            hull_c = np.ascontiguousarray(pp.convex_hull_verts, dtype=np.float64)
            keep_alive.extend([grid_c, samples_c, hull_c])
            d.sdf_grid = grid_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            d.sdf_h, d.sdf_w = grid_c.shape
            d.sdf_ox = float(pp.sdf.origin_x)
            d.sdf_oy = float(pp.sdf.origin_y)
            d.sdf_res = float(pp.sdf.res)
            d.samples_xy = samples_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            d.num_samples = int(samples_c.shape[0])
            d.hull_xy = hull_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            d.num_hull = int(hull_c.shape[0])

        ang_c = np.ascontiguousarray(pp.candidate_angles, dtype=np.float64)
        pock_c = np.ascontiguousarray(pp.concave_pockets, dtype=np.float64)
        keep_alive.extend([ang_c, pock_c])
        d.angles = ang_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if ang_c.size else None
        d.num_angles = int(ang_c.size)
        d.pockets_xy = (
            pock_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if pock_c.size else None
        )
        d.num_pockets = int(pock_c.shape[0]) if pock_c.ndim == 2 else 0

    tids_c = np.ascontiguousarray(type_ids, dtype=np.int32)
    xs_c = np.ascontiguousarray(xs, dtype=np.float64)
    ys_c = np.ascontiguousarray(ys, dtype=np.float64)
    th_c = np.ascontiguousarray(thetas, dtype=np.float64)

    out_max_pen = ctypes.c_double(0.0)
    out_iters = ctypes.c_int(0)

    phi = lib.cdgls_run(
        num_types,
        c_types,
        int(xs_c.size),
        tids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        xs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ys_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        th_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(L),
        float(W),
        float(target_gap),
        int(max_iters),
        float(time_budget_s),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        ctypes.byref(out_max_pen),
        ctypes.byref(out_iters),
    )

    xs[:] = xs_c
    ys[:] = ys_c
    thetas[:] = th_c
    return float(phi), float(out_max_pen.value), int(out_iters.value)
