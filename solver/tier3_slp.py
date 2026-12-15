"""Tier 3: Rotation-Aware Sequential LP (SciPy HiGHS + Trust-Region + Exact Float64 Distance).

Resolves microscopic overlaps or tight gap deficits by simultaneously adjusting
(dx_i, dy_i, dtheta_i) for all pieces subject to exact linearized distance & sheet bounds.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from solver.config import SolverConfig
from solver.models import Placement, Problem
from solver.tier0_geometry import (
    PreparedPiece,
    circle_circle_distance_and_points,
    circle_polygon_distance_and_points,
    polygon_polygon_distance_and_points,
)


def _exact_pair_dist_and_normal(
    pl_i: Placement,
    pp_i: PreparedPiece,
    wv_i: np.ndarray | None,
    pl_j: Placement,
    pp_j: PreparedPiece,
    wv_j: np.ndarray | None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return (dist, normal_j_to_i, p_i, p_j) for exact pair (i, j)."""
    if pp_i.spec.kind == "circle" and pp_j.spec.kind == "circle":
        d, pi, pj = circle_circle_distance_and_points(
            pl_i.tx, pl_i.ty, float(pp_i.spec.radius or 0.0),
            pl_j.tx, pl_j.ty, float(pp_j.spec.radius or 0.0),
        )
    elif pp_i.spec.kind == "circle":
        assert wv_j is not None
        d, pi, pj = circle_polygon_distance_and_points(
            pl_i.tx, pl_i.ty, float(pp_i.spec.radius or 0.0), wv_j
        )
    elif pp_j.spec.kind == "circle":
        assert wv_i is not None
        d, pj, pi = circle_polygon_distance_and_points(
            pl_j.tx, pl_j.ty, float(pp_j.spec.radius or 0.0), wv_i
        )
    else:
        assert wv_i is not None and wv_j is not None
        d, pi, pj = polygon_polygon_distance_and_points(wv_i, wv_j)

    diff = pi - pj
    norm = float(np.hypot(diff[0], diff[1]))
    if norm > 1e-12:
        n_vec = diff / norm
    else:
        # Fallback separating normal along center-to-center vector when overlapping
        cdx = pl_i.tx - pl_j.tx
        cdy = pl_i.ty - pl_j.ty
        cn = math.hypot(cdx, cdy)
        if cn > 1e-9:
            n_vec = np.array([cdx / cn, cdy / cn], dtype=np.float64)
        else:
            n_vec = np.array([1.0, 0.0], dtype=np.float64)
    return d, n_vec, pi, pj


def polish_layout_slp(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    placements: list[Placement],
    config: SolverConfig,
    L_override: float | None = None,
) -> tuple[list[Placement], bool]:
    """Run Rotation-Aware Sequential LP to eliminate small gap violations.

    Returns (polished_placements, all_exact_constraints_satisfied).
    """
    N = len(placements)
    if N == 0:
        return [], True

    L = L_override if L_override is not None else problem.L
    W = problem.W
    target_gap = config.target_gap_mm
    near_cut = target_gap + config.slp_near_dist_mm

    cur = [p.copy() for p in placements]
    pps = [prepared_map[p.piece_id] for p in cur]

    trust_xy = config.slp_trust_xy_mm
    trust_th = config.slp_trust_theta_rad

    for _it in range(config.slp_max_iters):
        # Compute world vertices & bboxes
        wvs: list[np.ndarray | None] = []
        bboxes = np.empty((N, 4), dtype=np.float64)
        max_bound_viol = 0.0
        for i in range(N):
            pp = pps[i]
            if pp.spec.kind == "circle":
                r = float(pp.spec.radius or 0.0)
                wvs.append(None)
                bboxes[i] = (cur[i].tx - r, cur[i].ty - r, cur[i].tx + r, cur[i].ty + r)
            else:
                wv = cur[i].world_vertices(pp.spec)
                wvs.append(wv)
                bboxes[i] = (
                    float(wv[:, 0].min()),
                    float(wv[:, 1].min()),
                    float(wv[:, 0].max()),
                    float(wv[:, 1].max()),
                )
            max_bound_viol = max(
                max_bound_viol,
                -bboxes[i, 0],
                -bboxes[i, 1],
                bboxes[i, 2] - L,
                bboxes[i, 3] - W,
            )

        # Find all near/violating pairs
        near_pairs: list[tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray]] = []
        max_gap_viol = 0.0
        for i in range(N):
            for j in range(i + 1, N):
                if (
                    bboxes[i, 2] + near_cut < bboxes[j, 0]
                    or bboxes[j, 2] + near_cut < bboxes[i, 0]
                    or bboxes[i, 3] + near_cut < bboxes[j, 1]
                    or bboxes[j, 3] + near_cut < bboxes[i, 1]
                ):
                    continue
                d, n_vec, pi, pj = _exact_pair_dist_and_normal(
                    cur[i], pps[i], wvs[i], cur[j], pps[j], wvs[j]
                )
                if d < near_cut:
                    near_pairs.append((i, j, d, n_vec, pi, pj))
                    if d < target_gap:
                        max_gap_viol = max(max_gap_viol, target_gap - d)

        if max_gap_viol <= 0.0 and max_bound_viol <= 1e-9:
            return cur, True

        # Build sparse LP:
        # Variables: [dx_0, dy_0, dth_0, ..., dx_{N-1}, dy_{N-1}, dth_{N-1}, s_0, ..., s_{K-1}]
        K = len(near_pairs)
        n_vars = 3 * N + K
        # Estimate number of inequality rows: K pair rows + boundary rows
        bound_rows_meta: list[tuple[int, float, float, float, float]] = []
        # For each piece, enforce containment of extremal vertices (or all hull vertices)
        for i in range(N):
            pp = pps[i]
            if pp.spec.kind == "circle":
                r = float(pp.spec.radius or 0.0)
                # x - r >= 0, x + r <= L, y - r >= 0, y + r <= W
                bound_rows_meta.append((i, 0.0, 0.0, r, 0.0))  # special marker
            else:
                wv = wvs[i]
                assert wv is not None
                # Use convex hull vertices (fewest rows, exact containment)
                c = math.cos(cur[i].theta)
                s = math.sin(cur[i].theta)
                hv = pp.convex_hull_verts
                rx = hv[:, 0] * c - hv[:, 1] * s
                ry = hv[:, 0] * s + hv[:, 1] * c
                for k_v in range(hv.shape[0]):
                    bound_rows_meta.append((i, float(rx[k_v]), float(ry[k_v]), -1.0, 0.0))

        # Count total rows
        n_bound_rows = 4 * len(bound_rows_meta)
        n_rows = K + n_bound_rows

        A = lil_matrix((n_rows, n_vars), dtype=np.float64)
        b = np.zeros(n_rows, dtype=np.float64)

        # Pairwise linearized separation constraints:
        # -(n . d_i - n . d_j) - s_k <= d_ij - target_gap
        for row, (i, j, d, n_vec, pi, pj) in enumerate(near_pairs):
            nx, ny = float(n_vec[0]), float(n_vec[1])
            # Piece i: + (nx*dx_i + ny*dy_i + (nx*(-ry_i) + ny*rx_i)*dth_i)
            A[row, 3 * i] = -nx
            A[row, 3 * i + 1] = -ny
            if pps[i].spec.kind == "polygon":
                rxi = float(pi[0] - cur[i].tx)
                ryi = float(pi[1] - cur[i].ty)
                A[row, 3 * i + 2] = -(nx * (-ryi) + ny * rxi)

            # Piece j: - (nx*dx_j + ny*dy_j + (nx*(-ry_j) + ny*rx_j)*dth_j)
            A[row, 3 * j] = nx
            A[row, 3 * j + 1] = ny
            if pps[j].spec.kind == "polygon":
                rxj = float(pj[0] - cur[j].tx)
                ryj = float(pj[1] - cur[j].ty)
                A[row, 3 * j + 2] = nx * (-ryj) + ny * rxj

            # Slack variable s_row >= 0
            A[row, 3 * N + row] = -1.0
            b[row] = d - target_gap

        # Sheet boundary containment constraints
        r_idx = K
        for i, rx, ry, circ_r, _ in bound_rows_meta:
            if circ_r >= 0.0:
                # -dx <= tx - r
                A[r_idx, 3 * i] = -1.0
                b[r_idx] = cur[i].tx - circ_r
                r_idx += 1
                # dx <= L - r - tx
                A[r_idx, 3 * i] = 1.0
                b[r_idx] = L - circ_r - cur[i].tx
                r_idx += 1
                # -dy <= ty - r
                A[r_idx, 3 * i + 1] = -1.0
                b[r_idx] = cur[i].ty - circ_r
                r_idx += 1
                # dy <= W - r - ty
                A[r_idx, 3 * i + 1] = 1.0
                b[r_idx] = W - circ_r - cur[i].ty
                r_idx += 1
            else:
                wx = cur[i].tx + rx
                wy = cur[i].ty + ry
                # wx + dx - ry*dth >= 0  =>  -dx + ry*dth <= wx
                A[r_idx, 3 * i] = -1.0
                A[r_idx, 3 * i + 2] = ry
                b[r_idx] = wx
                r_idx += 1
                # wx + dx - ry*dth <= L  =>  dx - ry*dth <= L - wx
                A[r_idx, 3 * i] = 1.0
                A[r_idx, 3 * i + 2] = -ry
                b[r_idx] = L - wx
                r_idx += 1
                # wy + dy + rx*dth >= 0  =>  -dy - rx*dth <= wy
                A[r_idx, 3 * i + 1] = -1.0
                A[r_idx, 3 * i + 2] = -rx
                b[r_idx] = wy
                r_idx += 1
                # wy + dy + rx*dth <= W  =>  dy + rx*dth <= W - wy
                A[r_idx, 3 * i + 1] = 1.0
                A[r_idx, 3 * i + 2] = rx
                b[r_idx] = W - wy
                r_idx += 1

        c_obj = np.zeros(n_vars, dtype=np.float64)
        c_obj[3 * N :] = 1.0

        bounds = []
        for i in range(N):
            bounds.append((-trust_xy, trust_xy))
            bounds.append((-trust_xy, trust_xy))
            if pps[i].spec.kind == "circle":
                bounds.append((0.0, 0.0))
            else:
                bounds.append((-trust_th, trust_th))
        for _ in range(K):
            bounds.append((0.0, None))

        res = linprog(c_obj, A_ub=A.tocsc(), b_ub=b, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            trust_xy *= 0.5
            trust_th *= 0.5
            if trust_xy < 1e-4:
                break
            continue

        sol = res.x
        step_norm = float(np.max(np.abs(sol[: 3 * N])))
        if step_norm < 1e-7:
            break

        # Apply step & clamp slightly for any second-order rotation drift
        for i in range(N):
            cur[i].tx += float(sol[3 * i])
            cur[i].ty += float(sol[3 * i + 1])
            if pps[i].spec.kind == "polygon":
                cur[i].theta = (cur[i].theta + float(sol[3 * i + 2])) % (2.0 * math.pi)
                wv = cur[i].world_vertices(pps[i].spec)
                mnx, mny = float(wv[:, 0].min()), float(wv[:, 1].min())
                mxx, mxy = float(wv[:, 0].max()), float(wv[:, 1].max())
                if mnx < 0.0:
                    cur[i].tx -= mnx
                elif mxx > L:
                    cur[i].tx -= (mxx - L)
                if mny < 0.0:
                    cur[i].ty -= mny
                elif mxy > W:
                    cur[i].ty -= (mxy - W)
            else:
                r = float(pps[i].spec.radius or 0.0)
                cur[i].tx = min(max(cur[i].tx, r), L - r)
                cur[i].ty = min(max(cur[i].ty, r), W - r)

        # Tighten trust region gradually as we converge
        trust_xy = max(0.05, trust_xy * 0.78)
        trust_th = max(0.002, trust_th * 0.78)

    # Final exact check
    wvs = [
        None if pps[i].spec.kind == "circle" else cur[i].world_vertices(pps[i].spec)
        for i in range(N)
    ]
    for i in range(N):
        if pps[i].spec.kind == "circle":
            r = float(pps[i].spec.radius or 0.0)
            if cur[i].tx - r < -1e-9 or cur[i].tx + r > L + 1e-9 or cur[i].ty - r < -1e-9 or cur[i].ty + r > W + 1e-9:
                return cur, False
        else:
            wv = wvs[i]
            assert wv is not None
            if wv[:, 0].min() < -1e-9 or wv[:, 0].max() > L + 1e-9 or wv[:, 1].min() < -1e-9 or wv[:, 1].max() > W + 1e-9:
                return cur, False
    for i in range(N):
        for j in range(i + 1, N):
            d, _, _, _ = _exact_pair_dist_and_normal(
                cur[i], pps[i], wvs[i], cur[j], pps[j], wvs[j]
            )
            if d < target_gap:
                return cur, False
    return cur, True
