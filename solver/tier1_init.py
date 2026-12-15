"""Tier 1: Ultra-fast Multi-Strategy Initializer (Periodic Super-Tile, Ribbon, True-Shape BLF).

Produces a verified, high-density feasible layout in < 1.2s — often reaching n_UB immediately.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from solver.config import SolverConfig
from solver.models import Placement, Problem
from solver.tier0_geometry import (
    PreparedPiece,
    circle_circle_distance_and_points,
    circle_polygon_distance_and_points,
    polygon_polygon_distance_and_points,
    rotated_bbox,
)


@dataclass
class _PlacedGeom:
    placement: Placement
    pp: PreparedPiece
    world_verts: np.ndarray | None  # None for circle
    minx: float
    miny: float
    maxx: float
    maxy: float


def _make_placed(pl: Placement, pp: PreparedPiece) -> _PlacedGeom:
    if pp.spec.kind == "circle":
        r = float(pp.spec.radius or 0.0)
        return _PlacedGeom(pl, pp, None, pl.tx - r, pl.ty - r, pl.tx + r, pl.ty + r)
    wv = pl.world_vertices(pp.spec)
    return _PlacedGeom(
        pl,
        pp,
        wv,
        float(wv[:, 0].min()),
        float(wv[:, 1].min()),
        float(wv[:, 0].max()),
        float(wv[:, 1].max()),
    )


def _exact_pair_dist(a: _PlacedGeom, b: _PlacedGeom) -> float:
    if a.pp.spec.kind == "circle" and b.pp.spec.kind == "circle":
        d, _, _ = circle_circle_distance_and_points(
            a.placement.tx,
            a.placement.ty,
            float(a.pp.spec.radius or 0.0),
            b.placement.tx,
            b.placement.ty,
            float(b.pp.spec.radius or 0.0),
        )
        return d
    if a.pp.spec.kind == "circle":
        assert b.world_verts is not None
        d, _, _ = circle_polygon_distance_and_points(
            a.placement.tx,
            a.placement.ty,
            float(a.pp.spec.radius or 0.0),
            b.world_verts,
        )
        return d
    if b.pp.spec.kind == "circle":
        assert a.world_verts is not None
        d, _, _ = circle_polygon_distance_and_points(
            b.placement.tx,
            b.placement.ty,
            float(b.pp.spec.radius or 0.0),
            a.world_verts,
        )
        return d
    assert a.world_verts is not None and b.world_verts is not None
    d, _, _ = polygon_polygon_distance_and_points(a.world_verts, b.world_verts)
    return d


def is_feasible_against(
    cand: _PlacedGeom,
    placed: list[_PlacedGeom],
    L: float,
    W: float,
    target_gap: float,
) -> bool:
    """Exact float64 check of sheet bounds and pairwise gap >= target_gap."""
    if cand.minx < -1e-9 or cand.miny < -1e-9 or cand.maxx > L + 1e-9 or cand.maxy > W + 1e-9:
        return False
    for other in placed:
        if (
            cand.maxx + target_gap <= other.minx
            or other.maxx + target_gap <= cand.minx
            or cand.maxy + target_gap <= other.miny
            or other.maxy + target_gap <= cand.miny
        ):
            continue
        if _exact_pair_dist(cand, other) < target_gap:
            return False
    return True


def _slide_left_and_down(
    pl: Placement,
    pp: PreparedPiece,
    placed: list[_PlacedGeom],
    L: float,
    W: float,
    target_gap: float,
) -> _PlacedGeom:
    """Exact binary-search continuous slide along -X then -Y (true-shape BLF compaction)."""
    minx_r, miny_r, maxx_r, maxy_r = rotated_bbox(pp, pl.theta)
    cur = _make_placed(pl, pp)

    # Slide Left (-X)
    lo = -minx_r
    hi = cur.placement.tx
    if lo < hi - 1e-3:
        test_pl = Placement(pl.set_id, pl.piece_id, lo, cur.placement.ty, pl.theta)
        test_g = _make_placed(test_pl, pp)
        if is_feasible_against(test_g, placed, L, W, target_gap):
            cur = test_g
        else:
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                cand_pl = Placement(pl.set_id, pl.piece_id, mid, cur.placement.ty, pl.theta)
                cand_g = _make_placed(cand_pl, pp)
                if is_feasible_against(cand_g, placed, L, W, target_gap):
                    cur = cand_g
                    hi = mid
                else:
                    lo = mid

    # Slide Down (-Y)
    lo = -miny_r
    hi = cur.placement.ty
    if lo < hi - 1e-3:
        test_pl = Placement(pl.set_id, pl.piece_id, cur.placement.tx, lo, pl.theta)
        test_g = _make_placed(test_pl, pp)
        if is_feasible_against(test_g, placed, L, W, target_gap):
            cur = test_g
        else:
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                cand_pl = Placement(pl.set_id, pl.piece_id, cur.placement.tx, mid, pl.theta)
                cand_g = _make_placed(cand_pl, pp)
                if is_feasible_against(cand_g, placed, L, W, target_gap):
                    cur = cand_g
                    hi = mid
                else:
                    lo = mid

    return cur


def _place_piece_true_shape(
    set_id: int,
    pp: PreparedPiece,
    placed: list[_PlacedGeom],
    L: float,
    W: float,
    target_gap: float,
    angles_subset: np.ndarray | None = None,
) -> _PlacedGeom | None:
    """Place a single piece using true-shape BLF + concave pocket probing."""
    angles = angles_subset if angles_subset is not None else pp.candidate_angles[:8]
    best_g: _PlacedGeom | None = None
    best_score = (float("inf"), float("inf"))

    # 1. Probe concave pockets of existing larger pieces first
    for host in placed:
        if host.pp.concave_pockets.shape[0] == 0:
            continue
        if host.pp.spec.area <= pp.spec.area * 1.1:
            continue
        c = math.cos(host.placement.theta)
        s = math.sin(host.placement.theta)
        for pk in host.pp.concave_pockets:
            wx = float(pk[0] * c - pk[1] * s + host.placement.tx)
            wy = float(pk[0] * s + pk[1] * c + host.placement.ty)
            for theta in angles[:4]:
                pl = Placement(set_id, pp.spec.id, wx, wy, float(theta))
                cand = _make_placed(pl, pp)
                if is_feasible_against(cand, placed, L, W, target_gap):
                    slid = _slide_left_and_down(pl, pp, placed, L, W, target_gap)
                    score = (slid.maxx, slid.miny)
                    if score < best_score:
                        best_score = score
                        best_g = slid
    if best_g is not None:
        return best_g

    # 2. Candidate Y anchors: bottom edge 0.0, top of each existing piece + gap, and top edge W
    y_anchors_set = {0.0}
    for g in placed:
        y_anchors_set.add(g.maxy + target_gap)
    y_anchors = sorted(y_anchors_set)

    # Candidate X start anchors: left edge 0.0 and right of each existing piece + gap
    x_right_max = max((g.maxx + target_gap for g in placed), default=0.0)

    for theta in angles:
        minx_r, miny_r, maxx_r, maxy_r = rotated_bbox(pp, float(theta))
        w = maxx_r - minx_r
        h = maxy_r - miny_r
        if w > L + 1e-6 or h > W + 1e-6:
            continue

        # Also include top-hugging Y anchor (touching top edge W has 0 gap!)
        cand_ys = list(y_anchors)
        top_y = W - h
        if top_y >= 0.0:
            cand_ys.append(top_y)

        for y_base in cand_ys:
            if y_base + h > W + 1e-6:
                continue
            ty = y_base - miny_r
            # Compute blocking X positions among pieces overlapping this Y band
            x_cands = [0.0]
            for g in placed:
                if g.maxy + target_gap > y_base and g.miny < y_base + h + target_gap:
                    x_cands.append(g.maxx + target_gap)
            x_cands.append(x_right_max)
            x_cands = sorted(set(x_cands))

            for x_base in x_cands:
                if x_base + w > L + 1e-6:
                    break
                if x_base + w >= best_score[0] + 1e-6:
                    break
                tx = x_base - minx_r
                pl = Placement(set_id, pp.spec.id, tx, ty, float(theta))
                cand = _make_placed(pl, pp)
                if is_feasible_against(cand, placed, L, W, target_gap):
                    slid = _slide_left_and_down(pl, pp, placed, L, W, target_gap)
                    score = (slid.maxx, slid.miny)
                    if score < best_score:
                        best_score = score
                        best_g = slid
                    break  # earliest feasible X for this Y band found

    return best_g


def pack_single_set_tight(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    target_gap: float,
    L_strip: float,
    order_mode: str = "area_desc",
) -> list[_PlacedGeom] | None:
    """Pack exactly 1 complete set as far left as possible on [0, L_strip] x [0, W]."""
    items: list[PreparedPiece] = []
    for p in problem.pieces:
        pp = prepared_map[p.id]
        for _ in range(p.quantity):
            items.append(pp)

    if order_mode == "area_desc":
        items.sort(key=lambda pp: (-pp.spec.area, -pp.bounding_radius))
    elif order_mode == "width_desc":
        items.sort(key=lambda pp: (-max(pp.obb_w, pp.obb_h), -pp.spec.area))
    elif order_mode == "concave_first":
        items.sort(
            key=lambda pp: (
                0 if pp.concave_pockets.shape[0] > 0 else 1,
                -pp.spec.area,
            )
        )

    placed: list[_PlacedGeom] = []
    for pp in items:
        g = _place_piece_true_shape(1, pp, placed, L_strip, problem.W, target_gap)
        if g is None:
            return None
        placed.append(g)
    return placed


def _find_min_tile_pitch(
    tile: list[_PlacedGeom],
    L: float,
    W: float,
    target_gap: float,
    flip_180: bool = False,
) -> float:
    """Find minimum horizontal translation pitch p_x so copy 2 interlocks with copy 1."""
    tile_minx = min(g.minx for g in tile)
    tile_maxx = max(g.maxx for g in tile)
    tile_w = tile_maxx - tile_minx

    def shifted_tile(dx: float) -> list[_PlacedGeom]:
        out: list[_PlacedGeom] = []
        for g in tile:
            if not flip_180:
                pl = Placement(2, g.placement.piece_id, g.placement.tx + dx, g.placement.ty, g.placement.theta)
            else:
                # Rotate entire tile 180 deg around (tile_minx + tile_w/2, W/2), then shift by dx
                cx_t = tile_minx + 0.5 * tile_w
                cy_t = 0.5 * W
                nx = 2.0 * cx_t - g.placement.tx + dx
                ny = 2.0 * cy_t - g.placement.ty
                nth = (g.placement.theta + math.pi) % (2.0 * math.pi) if g.pp.spec.kind == "polygon" else 0.0
                pl = Placement(2, g.placement.piece_id, nx, ny, nth)
            out.append(_make_placed(pl, g.pp))
        return out

    def tile_fits(dx: float) -> bool:
        copy2 = shifted_tile(dx)
        for g2 in copy2:
            if not is_feasible_against(g2, tile, L * 2.0, W, target_gap):
                return False
        return True

    hi = tile_w + target_gap + 1.0
    lo = 0.0
    if not tile_fits(hi):
        return hi
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if tile_fits(mid):
            hi = mid
        else:
            lo = mid
    return hi


def strategy_periodic_super_tile(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    target_gap: float,
    n_ub: int,
    deadline: float,
) -> list[Placement]:
    """Strategy 1A: Pack 1-set super-tile, compute interlocking pitch p_x, tile + tail fill."""
    best_placements: list[Placement] = []
    best_n = 0

    for order_mode in ("area_desc", "concave_first", "width_desc"):
        if time.perf_counter() >= deadline:
            break
        tile = pack_single_set_tight(
            problem, prepared_map, target_gap, problem.L, order_mode=order_mode
        )
        if not tile:
            continue

        # Normalize tile to touch x = 0
        minx_t = min(g.minx for g in tile)
        norm_tile: list[_PlacedGeom] = []
        for g in tile:
            pl = Placement(1, g.placement.piece_id, g.placement.tx - minx_t, g.placement.ty, g.placement.theta)
            norm_tile.append(_make_placed(pl, g.pp))
        tile_w = max(g.maxx for g in norm_tile)

        pitch_0 = _find_min_tile_pitch(norm_tile, problem.L, problem.W, target_gap, flip_180=False)
        pitch_180 = _find_min_tile_pitch(norm_tile, problem.L, problem.W, target_gap, flip_180=True)

        # Build tiled layout for 0-deg repetition (guaranteed valid for all k >= 1 since pitch >= single pitch)
        placed_all: list[_PlacedGeom] = list(norm_tile)
        n_sets = 1
        cur_dx = pitch_0
        while n_sets < n_ub and cur_dx + tile_w <= problem.L + 1e-6:
            cand_set: list[_PlacedGeom] = []
            ok = True
            for g in norm_tile:
                pl = Placement(
                    n_sets + 1,
                    g.placement.piece_id,
                    g.placement.tx + cur_dx,
                    g.placement.ty,
                    g.placement.theta,
                )
                cg = _make_placed(pl, g.pp)
                if not is_feasible_against(cg, placed_all, problem.L, problem.W, target_gap):
                    ok = False
                    break
                cand_set.append(cg)
            if not ok:
                cur_dx += target_gap
                continue
            placed_all.extend(cand_set)
            n_sets += 1
            cur_dx += pitch_0

        # Try alternating 0/180 super-pair if pitch_180 < pitch_0
        if pitch_180 + 0.5 < pitch_0 and time.perf_counter() < deadline:
            alt_placed: list[_PlacedGeom] = list(norm_tile)
            alt_n = 1
            cx_t = 0.5 * tile_w
            cy_t = 0.5 * problem.W
            cur_x = 0.0
            while alt_n < n_ub:
                flip = (alt_n % 2) == 1
                step = pitch_180 if flip else pitch_0
                cur_x += step
                if cur_x + tile_w > problem.L + 1e-6:
                    break
                cand_set = []
                ok = True
                for g in norm_tile:
                    if not flip:
                        pl = Placement(
                            alt_n + 1,
                            g.placement.piece_id,
                            g.placement.tx + cur_x,
                            g.placement.ty,
                            g.placement.theta,
                        )
                    else:
                        nx = 2.0 * cx_t - g.placement.tx + cur_x
                        ny = 2.0 * cy_t - g.placement.ty
                        nth = (
                            (g.placement.theta + math.pi) % (2.0 * math.pi)
                            if g.pp.spec.kind == "polygon"
                            else 0.0
                        )
                        pl = Placement(alt_n + 1, g.placement.piece_id, nx, ny, nth)
                    cg = _make_placed(pl, g.pp)
                    if not is_feasible_against(cg, alt_placed, problem.L, problem.W, target_gap):
                        ok = False
                        break
                    cand_set.append(cg)
                if not ok:
                    break
                alt_placed.extend(cand_set)
                alt_n += 1
            if alt_n > n_sets:
                placed_all = alt_placed
                n_sets = alt_n

        # Tail fill: try squeezing extra complete sets into remaining strip & pockets
        while n_sets < n_ub and time.perf_counter() < deadline:
            next_id = n_sets + 1
            trial = list(placed_all)
            items = []
            for p in problem.pieces:
                for _ in range(p.quantity):
                    items.append(prepared_map[p.id])
            items.sort(key=lambda pp: (-pp.spec.area, -pp.bounding_radius))
            ok = True
            for pp in items:
                cg = _place_piece_true_shape(next_id, pp, trial, problem.L, problem.W, target_gap)
                if cg is None:
                    ok = False
                    break
                trial.append(cg)
            if not ok:
                break
            placed_all = trial
            n_sets += 1

        if n_sets > best_n:
            best_n = n_sets
            best_placements = [g.placement for g in placed_all]
            if best_n >= n_ub:
                break

    return best_placements


def strategy_global_multi_order_blf(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    target_gap: float,
    n_ub: int,
    deadline: float,
) -> list[Placement]:
    """Strategy 1B/1C: Homogeneous ribbon / global multi-set true-shape BLF."""
    if n_ub <= 0 or time.perf_counter() >= deadline:
        return []

    best_placements: list[Placement] = []
    best_n = 0

    # Try packing k sets globally (largest pieces of all k sets first -> ribbon effect!)
    # Start from a fast estimate and step up/down
    per_set_items = []
    for p in problem.pieces:
        for _ in range(p.quantity):
            per_set_items.append(prepared_map[p.id])
    per_set_items.sort(key=lambda pp: (-pp.spec.area, -pp.bounding_radius))

    # Incremental set-by-set global BLF
    placed: list[_PlacedGeom] = []
    n_sets = 0
    while n_sets < n_ub and time.perf_counter() < deadline:
        next_id = n_sets + 1
        trial = list(placed)
        ok = True
        for pp in per_set_items:
            g = _place_piece_true_shape(next_id, pp, trial, problem.L, problem.W, target_gap)
            if g is None:
                ok = False
                break
            trial.append(g)
        if not ok:
            break
        placed = trial
        n_sets += 1

    if n_sets > best_n:
        best_n = n_sets
        best_placements = [g.placement for g in placed]

    # Try homogeneous ribbon for target n_target = min(n_ub, best_n + 1)
    target_n = min(n_ub, best_n + 1)
    if target_n > best_n and time.perf_counter() < deadline:
        trial_r: list[_PlacedGeom] = []
        ok = True
        # Group all copies of each piece type together (largest types first)
        types_sorted = sorted(
            problem.pieces,
            key=lambda p: (-prepared_map[p.id].spec.area, -prepared_map[p.id].bounding_radius),
        )
        for p in types_sorted:
            pp = prepared_map[p.id]
            for sid in range(1, target_n + 1):
                for _ in range(p.quantity):
                    if time.perf_counter() >= deadline:
                        ok = False
                        break
                    g = _place_piece_true_shape(sid, pp, trial_r, problem.L, problem.W, target_gap)
                    if g is None:
                        ok = False
                        break
                    trial_r.append(g)
                if not ok:
                    break
            if not ok:
                break
        if ok:
            best_n = target_n
            best_placements = [g.placement for g in trial_r]

    return best_placements


def run_tier1_initializer(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    n_ub: int,
    config: SolverConfig,
) -> tuple[int, list[Placement], str, float]:
    """Run Tier 1 multi-strategy initializer within tier1_budget_s.

    Returns (best_n, best_placements, winning_strategy, elapsed_s).
    """
    t0 = time.perf_counter()
    if n_ub <= 0:
        return 0, [], "ub_zero", 0.0

    deadline = t0 + config.tier1_budget_s
    target_gap = config.target_gap_mm

    best_n = 0
    best_placements: list[Placement] = []
    best_strat = "none"

    # Strategy 1A: Periodic Super-Tile + Interlocking Pitch
    pl_tile = strategy_periodic_super_tile(
        problem, prepared_map, target_gap, n_ub, t0 + 0.65 * config.tier1_budget_s
    )
    n_tile = len({p.set_id for p in pl_tile})
    if n_tile > best_n:
        best_n = n_tile
        best_placements = pl_tile
        best_strat = "periodic_super_tile"

    if best_n >= n_ub:
        return best_n, best_placements, best_strat, time.perf_counter() - t0

    # Strategy 1B/1C: Global Multi-Order BLF & Homogeneous Ribbon
    if time.perf_counter() < deadline:
        pl_blf = strategy_global_multi_order_blf(
            problem, prepared_map, target_gap, n_ub, deadline
        )
        n_blf = len({p.set_id for p in pl_blf})
        if n_blf > best_n:
            best_n = n_blf
            best_placements = pl_blf
            best_strat = "homogeneous_ribbon_blf"

    return best_n, best_placements, best_strat, time.perf_counter() - t0
