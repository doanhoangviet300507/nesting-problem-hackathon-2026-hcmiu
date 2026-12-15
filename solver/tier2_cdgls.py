"""Tier 2: Collision-Driven Guided Local Search (CD-GLS) + Oversized-Sheet Shrink Continuation.

Uses the C++20 native core (solver/_native.so) when available, with an automatic
vectorized NumPy fallback when no C++ compiler is present.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from solver.config import SolverConfig
from solver.models import Placement, Problem
from solver.native_bridge import is_native_available, run_cdgls_native
from solver.tier0_geometry import PreparedPiece, rotated_bbox
from solver.tier3_slp import polish_layout_slp


@dataclass
class FrontierResult:
    feasible: bool
    placements: list[Placement]
    min_feasible_L: float
    final_phi: float
    slp_calls: int = 0
    slp_rescues: int = 0
    used_native: bool = False


def _pair_penetration_py(
    xa: float,
    ya: float,
    tha: float,
    pa: PreparedPiece,
    xb: float,
    yb: float,
    thb: float,
    pb: PreparedPiece,
    target_gap: float,
) -> float:
    """Vectorized NumPy fallback for symmetric SDF/analytic penetration."""
    if math.hypot(xb - xa, yb - ya) >= pa.bounding_radius + pb.bounding_radius + target_gap:
        return 0.0

    if pa.spec.kind == "circle" and pb.spec.kind == "circle":
        req = float(pa.spec.radius or 0.0) + float(pb.spec.radius or 0.0) + target_gap
        d = math.hypot(xb - xa, yb - ya)
        return max(0.0, req - d)

    if pa.spec.kind == "circle" and pb.sdf is not None:
        cb, sb = math.cos(thb), math.sin(thb)
        dx, dy = xa - xb, ya - yb
        lx = dx * cb + dy * sb
        ly = -dx * sb + dy * cb
        sd = float(pb.sdf.query_points(np.array([[lx, ly]]))[0])
        return max(0.0, float(pa.spec.radius or 0.0) + 0.5 * target_gap - sd)

    if pb.spec.kind == "circle" and pa.sdf is not None:
        ca, sa = math.cos(tha), math.sin(tha)
        dx, dy = xb - xa, yb - ya
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        sd = float(pa.sdf.query_points(np.array([[lx, ly]]))[0])
        return max(0.0, float(pb.spec.radius or 0.0) + 0.5 * target_gap - sd)

    assert pa.sdf is not None and pb.sdf is not None
    ca, sa = math.cos(tha), math.sin(tha)
    cb, sb = math.cos(thb), math.sin(thb)
    half_g = 0.5 * target_gap

    # A samples -> B local
    sa_pts = pa.boundary_samples
    wx_a = sa_pts[:, 0] * ca - sa_pts[:, 1] * sa + xa
    wy_a = sa_pts[:, 0] * sa + sa_pts[:, 1] * ca + ya
    dx_a = wx_a - xb
    dy_a = wy_a - yb
    loc_a_in_b = np.column_stack((dx_a * cb + dy_a * sb, -dx_a * sb + dy_a * cb))
    sd_a = pb.sdf.query_points(loc_a_in_b)
    pen_a = float(np.max(half_g - sd_a)) if sd_a.size else 0.0

    # B samples -> A local
    sb_pts = pb.boundary_samples
    wx_b = sb_pts[:, 0] * cb - sb_pts[:, 1] * sb + xb
    wy_b = sb_pts[:, 0] * sb + sb_pts[:, 1] * cb + yb
    dx_b = wx_b - xa
    dy_b = wy_b - ya
    loc_b_in_a = np.column_stack((dx_b * ca + dy_b * sa, -dx_b * sa + dy_b * ca))
    sd_b = pa.sdf.query_points(loc_b_in_a)
    pen_b = float(np.max(half_g - sd_b)) if sd_b.size else 0.0

    return max(0.0, pen_a, pen_b)


def _clamp_py(
    x: float, y: float, th: float, pp: PreparedPiece, L: float, W: float
) -> tuple[float, float]:
    mnx, mny, mxx, mxy = rotated_bbox(pp, th)
    if x + mnx < 0.0:
        x = -mnx
    elif x + mxx > L:
        x = L - mxx
    if y + mny < 0.0:
        y = -mny
    elif y + mxy > W:
        y = W - mxy
    return x, y


def _run_cdgls_python_fallback(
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
    """Pure NumPy fallback for CD-GLS when native C++20 binary is unavailable."""
    N = xs.size
    if N <= 1:
        return 0.0, 0.0, 0
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    for i in range(N):
        xs[i], ys[i] = _clamp_py(xs[i], ys[i], thetas[i], prepared_list[type_ids[i]], L, W)

    w = np.ones((N, N), dtype=np.float64)
    pen = np.zeros((N, N), dtype=np.float64)
    item_phi = np.zeros(N, dtype=np.float64)

    def recompute() -> float:
        item_phi.fill(0.0)
        tot = 0.0
        for i in range(N):
            pi = prepared_list[type_ids[i]]
            for j in range(i + 1, N):
                p = _pair_penetration_py(
                    xs[i], ys[i], thetas[i], pi, xs[j], ys[j], thetas[j], prepared_list[type_ids[j]], target_gap
                )
                pen[i, j] = pen[j, i] = p
                if p > 0.0:
                    e = w[i, j] * p * p
                    item_phi[i] += e
                    item_phi[j] += e
                    tot += e
        return tot

    total_phi = recompute()
    steps_xy = (40.0, 12.0, 3.5, 0.8, 0.2)
    steps_th = (0.3, 0.1, 0.03, 0.008, 0.002)
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (0.707, 0.707), (-0.707, 0.707), (0.707, -0.707), (-0.707, -0.707))

    iters_run = 0
    for it in range(max_iters):
        iters_run = it + 1
        if total_phi <= 1e-9 or (time.perf_counter() - t0) >= time_budget_s:
            break
        colliding = np.flatnonzero(item_phi > 1e-9)
        if colliding.size == 0:
            break
        pick = int(colliding[int(rng.integers(0, colliding.size))])
        pp = prepared_list[type_ids[pick]]

        bx, by, bth = float(xs[pick]), float(ys[pick]), float(thetas[pick])
        be = float(item_phi[pick])

        def eval_cand(cx: float, cy: float, cth: float) -> float:
            e = 0.0
            for j in range(N):
                if j == pick:
                    continue
                p = _pair_penetration_py(
                    cx, cy, cth, pp, xs[j], ys[j], thetas[j], prepared_list[type_ids[j]], target_gap
                )
                if p > 0.0:
                    e += w[pick, j] * p * p
            return e

        for s_xy, s_th in zip(steps_xy, steps_th):
            for dx, dy in dirs:
                cx, cy = _clamp_py(bx + dx * s_xy, by + dy * s_xy, bth, pp, L, W)
                e = eval_cand(cx, cy, bth)
                if e + 1e-12 < be:
                    be, bx, by = e, cx, cy
                    if be <= 1e-9:
                        break
            if be <= 1e-9:
                break
            if pp.spec.kind == "polygon":
                for sgn in (-1.0, 1.0):
                    cth = (bth + sgn * s_th) % (2.0 * math.pi)
                    cx, cy = _clamp_py(bx, by, cth, pp, L, W)
                    e = eval_cand(cx, cy, cth)
                    if e + 1e-12 < be:
                        be, bx, by, bth = e, cx, cy, cth
                        if be <= 1e-9:
                            break
            if be <= 1e-9:
                break

        if be + 1e-12 < item_phi[pick]:
            xs[pick], ys[pick], thetas[pick] = bx, by, bth
            total_phi = recompute()
        else:
            for j in range(N):
                if j != pick and pen[pick, j] > 1e-6:
                    inc = 0.25 * (1.0 + pen[pick, j])
                    w[pick, j] += inc
                    w[j, pick] += inc
            total_phi = recompute()

    raw_phi = float(np.sum(np.triu(pen * pen, k=1)))
    max_pen = float(np.max(pen)) if pen.size else 0.0
    return raw_phi, max_pen, iters_run


def _build_initial_state_for_n_target(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    warm_placements: list[Placement],
    n_target: int,
    L_init: float,
    rng: np.random.Generator,
) -> list[Placement]:
    """Warm-start n_target sets on oversized sheet [0, L_init] x [0, W]."""
    out = [p.copy() for p in warm_placements]
    existing_sets = len({p.set_id for p in out})
    for sid in range(existing_sets + 1, n_target + 1):
        for p in problem.pieces:
            pp = prepared_map[p.id]
            for _ in range(p.quantity):
                theta = (
                    float(pp.candidate_angles[int(rng.integers(0, pp.candidate_angles.size))])
                    if pp.spec.kind == "polygon"
                    else 0.0
                )
                # Place new set pieces near the newly opened right strip or random spots
                x = float(rng.uniform(0.75 * problem.L, L_init))
                y = float(rng.uniform(0.0, problem.W))
                x, y = _clamp_py(x, y, theta, pp, L_init, problem.W)
                out.append(Placement(sid, p.id, x, y, theta))
    return out


def search_frontier_n_target(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    warm_placements: list[Placement],
    n_target: int,
    config: SolverConfig,
    budget_s: float,
    seed_offset: int = 0,
) -> FrontierResult:
    """Attempt to pack n_target complete sets via Shrink Continuation + CD-GLS + Tier 3 SLP."""
    t0 = time.perf_counter()
    deadline = t0 + budget_s
    rng = np.random.default_rng(config.seed + seed_offset * 9973 + n_target * 31)

    prepared_list = [prepared_map[p.id] for p in problem.pieces]
    id_to_idx = {p.id: idx for idx, p in enumerate(problem.pieces)}
    use_native = config.use_native and is_native_available()

    init_pls = _build_initial_state_for_n_target(
        problem, prepared_map, warm_placements, n_target, problem.L * config.shrink_schedule[0], rng
    )
    N = len(init_pls)
    type_ids = np.array([id_to_idx[pl.piece_id] for pl in init_pls], dtype=np.int32)
    xs = np.array([pl.tx for pl in init_pls], dtype=np.float64)
    ys = np.array([pl.ty for pl in init_pls], dtype=np.float64)
    thetas = np.array([pl.theta for pl in init_pls], dtype=np.float64)

    min_feasible_L = problem.L * 1.25
    slp_calls = 0
    slp_rescues = 0
    final_phi = float("inf")

    schedule = config.shrink_schedule
    n_stages = len(schedule)

    for st_idx, ratio in enumerate(schedule):
        rem = deadline - time.perf_counter()
        if rem <= 0.05:
            break
        L_cur = problem.L * ratio
        # Allocate more time to the final L' = 1.0*L stage
        weight = 2.5 if st_idx == n_stages - 1 else 1.0
        rem_weight = sum(2.5 if j == n_stages - 1 else 1.0 for j in range(st_idx, n_stages))
        stage_budget = rem * (weight / max(rem_weight, 1e-6))

        # Scale coordinates proportionally into L_cur to avoid crushing only the right edge
        if st_idx > 0:
            prev_L = problem.L * schedule[st_idx - 1]
            xs *= (L_cur / prev_L)

        if use_native:
            phi, max_pen, _ = run_cdgls_native(
                prepared_list,
                type_ids,
                xs,
                ys,
                thetas,
                L_cur,
                problem.W,
                config.target_gap_mm,
                config.cdgls_iters_per_stage,
                stage_budget,
                config.seed + seed_offset * 131 + st_idx * 17,
            )
        else:
            phi, max_pen, _ = _run_cdgls_python_fallback(
                prepared_list,
                type_ids,
                xs,
                ys,
                thetas,
                L_cur,
                problem.W,
                config.target_gap_mm,
                min(config.cdgls_iters_per_stage, 350),
                stage_budget,
                config.seed + seed_offset * 131 + st_idx * 17,
            )
        final_phi = phi

        cur_pls = [
            Placement(init_pls[i].set_id, init_pls[i].piece_id, float(xs[i]), float(ys[i]), float(thetas[i]))
            for i in range(N)
        ]

        # If SDF penetration is small, run Tier 3 Rotation-Aware SLP to lock exact feasibility
        if max_pen <= 2.5 and (deadline - time.perf_counter()) > 0.05:
            slp_calls += 1
            polished, ok = polish_layout_slp(
                problem, prepared_map, cur_pls, config, L_override=L_cur
            )
            if ok:
                min_feasible_L = min(min_feasible_L, L_cur)
                for i in range(N):
                    xs[i], ys[i], thetas[i] = polished[i].tx, polished[i].ty, polished[i].theta
                if ratio <= 1.0 + 1e-9:
                    slp_rescues += 1
                    return FrontierResult(
                        feasible=True,
                        placements=polished,
                        min_feasible_L=L_cur,
                        final_phi=0.0,
                        slp_calls=slp_calls,
                        slp_rescues=slp_rescues,
                        used_native=use_native,
                    )
        elif max_pen <= 1e-6:
            min_feasible_L = min(min_feasible_L, L_cur)

    # Final SLP rescue attempt at exact L if we are very close
    cur_pls = [
        Placement(init_pls[i].set_id, init_pls[i].piece_id, float(xs[i]), float(ys[i]), float(thetas[i]))
        for i in range(N)
    ]
    if final_phi < 25.0 and (deadline - time.perf_counter()) > 0.05:
        slp_calls += 1
        polished, ok = polish_layout_slp(problem, prepared_map, cur_pls, config, L_override=problem.L)
        if ok:
            slp_rescues += 1
            return FrontierResult(
                feasible=True,
                placements=polished,
                min_feasible_L=problem.L,
                final_phi=0.0,
                slp_calls=slp_calls,
                slp_rescues=slp_rescues,
                used_native=use_native,
            )

    return FrontierResult(
        feasible=False,
        placements=cur_pls,
        min_feasible_L=min_feasible_L,
        final_phi=final_phi,
        slp_calls=slp_calls,
        slp_rescues=slp_rescues,
        used_native=use_native,
    )
