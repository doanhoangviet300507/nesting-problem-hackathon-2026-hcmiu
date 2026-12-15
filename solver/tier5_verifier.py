"""Tier 5: Strict Float64 Vector Verification Gate replicating the official checker 1-to-1."""

from __future__ import annotations

import cmath
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from solver.models import PieceSpec, Placement, Problem
from solver.tier0_geometry import (
    circle_circle_distance_and_points,
    circle_polygon_distance_and_points,
    polygon_polygon_distance_and_points,
)


@dataclass
class VerificationResult:
    valid: bool
    n_sets: int
    waste_area: float
    utilization: float
    min_gap_observed: float
    max_vertex_fit_error: float
    errors: list[str] = field(default_factory=list)


def best_rigid_fit_polygon(
    src_verts: np.ndarray, dst_verts: np.ndarray
) -> tuple[np.ndarray, float]:
    """Replicate official checker rigid fit using vertex mean and complex rotation.

    Returns (fitted_vertices, max_vertex_residual_mm).
    """
    src_mean = np.mean(src_verts, axis=0)
    dst_mean = np.mean(dst_verts, axis=0)
    p = src_verts - src_mean
    q = dst_verts - dst_mean

    # Complex inner product z = sum(conj(p_k) * q_k)
    re = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1]))
    im = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))
    theta = cmath.phase(complex(re, im)) if (re != 0.0 or im != 0.0) else 0.0
    c = math.cos(theta)
    s = math.sin(theta)
    fitted = np.column_stack(
        (p[:, 0] * c - p[:, 1] * s + dst_mean[0], p[:, 0] * s + p[:, 1] * c + dst_mean[1])
    )
    errs = np.hypot(fitted[:, 0] - dst_verts[:, 0], fitted[:, 1] - dst_verts[:, 1])
    return fitted, float(np.max(errs)) if errs.size else 0.0


def verify_solution_dict(
    problem: Problem,
    payload: dict[str, Any],
    gap_mm: float = 1.0,
    eps_mm: float = 1e-6,
    strict_gap_mm: float | None = None,
) -> VerificationResult:
    """Verify an output JSON dictionary against all IT Hackathon 2026 rules.

    When strict_gap_mm is provided (e.g. 1.00001 mm for internal gate), pairwise
    distance must be >= strict_gap_mm; otherwise >= gap_mm - eps_mm (official checker).
    """
    errors: list[str] = []
    sheet_area = problem.sheet_area
    if "placements" not in payload or not isinstance(payload["placements"], list):
        return VerificationResult(
            valid=False,
            n_sets=0,
            waste_area=sheet_area,
            utilization=0.0,
            min_gap_observed=0.0,
            max_vertex_fit_error=0.0,
            errors=["Missing or invalid 'placements' list"],
        )

    raw_placements = payload["placements"]
    if len(raw_placements) == 0:
        return VerificationResult(
            valid=True,
            n_sets=0,
            waste_area=sheet_area,
            utilization=0.0,
            min_gap_observed=float("inf"),
            max_vertex_fit_error=0.0,
            errors=[],
        )

    spec_map: dict[str, PieceSpec] = {p.id: p for p in problem.pieces}
    set_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Fitted geometry items: (kind, geom_data, bbox_minx, bbox_miny, bbox_maxx, bbox_maxy, label)
    items: list[tuple[str, Any, float, float, float, float, str]] = []
    max_fit_err = 0.0

    for idx, entry in enumerate(raw_placements):
        if "set_id" not in entry or "piece_id" not in entry:
            errors.append(f"Placement #{idx} missing set_id or piece_id")
            continue
        sid = entry["set_id"]
        if not isinstance(sid, int) or isinstance(sid, bool):
            errors.append(f"Placement #{idx} set_id must be integer, got {sid!r}")
            continue
        pid = str(entry["piece_id"])
        if pid not in spec_map:
            errors.append(f"Placement #{idx} unknown piece_id {pid!r}")
            continue

        spec = spec_map[pid]
        set_counts[sid][pid] += 1
        label = f"#{idx}(set={sid},piece={pid})"

        if spec.kind == "circle":
            if "center" not in entry or len(entry["center"]) != 2:
                errors.append(f"{label} missing valid 'center'")
                continue
            cx = float(entry["center"][0])
            cy = float(entry["center"][1])
            r = float(spec.radius or 0.0)
            if not (math.isfinite(cx) and math.isfinite(cy)):
                errors.append(f"{label} non-finite center")
                continue
            minx, miny, maxx, maxy = cx - r, cy - r, cx + r, cy + r
            if (
                minx < -eps_mm
                or miny < -eps_mm
                or maxx > problem.L + eps_mm
                or maxy > problem.W + eps_mm
            ):
                errors.append(
                    f"{label} circle out of bounds: bbox=({minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f})"
                )
            items.append(("circle", (cx, cy, r), minx, miny, maxx, maxy, label))
        else:
            if "vertices" not in entry:
                errors.append(f"{label} missing 'vertices'")
                continue
            dst = np.asarray(entry["vertices"], dtype=np.float64)
            assert spec.vertices is not None
            if dst.shape != spec.vertices.shape or not np.all(np.isfinite(dst)):
                errors.append(
                    f"{label} invalid vertices shape {dst.shape} != {spec.vertices.shape}"
                )
                continue
            fitted, fit_err = best_rigid_fit_polygon(spec.vertices, dst)
            max_fit_err = max(max_fit_err, fit_err)
            if fit_err > eps_mm:
                errors.append(
                    f"{label} rigid transform error {fit_err:.9f} mm > eps {eps_mm}"
                )
            minx = float(fitted[:, 0].min())
            miny = float(fitted[:, 1].min())
            maxx = float(fitted[:, 0].max())
            maxy = float(fitted[:, 1].max())
            if (
                minx < -eps_mm
                or miny < -eps_mm
                or maxx > problem.L + eps_mm
                or maxy > problem.W + eps_mm
            ):
                errors.append(
                    f"{label} polygon out of bounds: bbox=({minx:.6f},{miny:.6f},{maxx:.6f},{maxy:.6f})"
                )
            items.append(("polygon", fitted, minx, miny, maxx, maxy, label))

    # Set completeness check
    for sid, counts in set_counts.items():
        for spec in problem.pieces:
            got = counts.get(spec.id, 0)
            if got != spec.quantity:
                errors.append(
                    f"Set {sid} piece {spec.id}: expected quantity {spec.quantity}, got {got}"
                )

    # Pairwise exact Euclidean distance check with sweep-and-prune along X
    required_gap = strict_gap_mm if strict_gap_mm is not None else (gap_mm - eps_mm)
    min_gap_obs = float("inf")

    order = sorted(range(len(items)), key=lambda k: items[k][2])  # sort by minx
    n_items = len(order)
    for ii in range(n_items):
        a = items[order[ii]]
        a_kind, a_geom, a_minx, a_miny, a_maxx, a_maxy, a_lbl = a
        x_cut = a_maxx + required_gap + 1e-4
        for jj in range(ii + 1, n_items):
            b = items[order[jj]]
            b_kind, b_geom, b_minx, b_miny, b_maxx, b_maxy, b_lbl = b
            if b_minx > x_cut:
                break
            if b_miny > a_maxy + required_gap + 1e-4 or a_miny > b_maxy + required_gap + 1e-4:
                continue

            if a_kind == "circle" and b_kind == "circle":
                dist, _, _ = circle_circle_distance_and_points(
                    a_geom[0], a_geom[1], a_geom[2], b_geom[0], b_geom[1], b_geom[2]
                )
            elif a_kind == "circle" and b_kind == "polygon":
                dist, _, _ = circle_polygon_distance_and_points(
                    a_geom[0], a_geom[1], a_geom[2], b_geom
                )
            elif a_kind == "polygon" and b_kind == "circle":
                dist, _, _ = circle_polygon_distance_and_points(
                    b_geom[0], b_geom[1], b_geom[2], a_geom
                )
            else:
                dist, _, _ = polygon_polygon_distance_and_points(a_geom, b_geom)

            if dist < min_gap_obs:
                min_gap_obs = dist
            if dist < required_gap:
                errors.append(
                    f"Gap violation between {a_lbl} and {b_lbl}: dist={dist:.9f} < {required_gap:.9f}"
                )
                if len(errors) >= 20:
                    break
        if len(errors) >= 20:
            break

    if errors:
        return VerificationResult(
            valid=False,
            n_sets=0,
            waste_area=sheet_area,
            utilization=0.0,
            min_gap_observed=min_gap_obs,
            max_vertex_fit_error=max_fit_err,
            errors=errors,
        )

    n_sets = len(set_counts)
    used_area = n_sets * problem.set_area
    wa = sheet_area - used_area
    util = used_area / max(sheet_area, 1e-9)
    return VerificationResult(
        valid=True,
        n_sets=n_sets,
        waste_area=wa,
        utilization=util,
        min_gap_observed=min_gap_obs,
        max_vertex_fit_error=max_fit_err,
        errors=[],
    )


def verify_solution(
    problem: Problem,
    placements: list[Placement],
    gap_mm: float = 1.0,
    eps_mm: float = 1e-6,
    strict_gap_mm: float | None = None,
    decimals: int = 10,
) -> VerificationResult:
    """Serialize placements to exact rounded JSON coordinates and verify 1-to-1."""
    from solver.io_json import solution_to_dict

    payload = solution_to_dict(problem, placements, decimals=decimals)
    return verify_solution_dict(
        problem,
        payload,
        gap_mm=gap_mm,
        eps_mm=eps_mm,
        strict_gap_mm=strict_gap_mm,
    )
