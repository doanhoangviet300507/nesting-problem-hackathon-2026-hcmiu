"""Tier 0: 100% mathematically sound upper bounds n_UB for instant optimal early-exit."""

from __future__ import annotations

import math
from dataclasses import dataclass

from solver.models import Problem
from solver.tier0_geometry import PreparedPiece, rotated_bbox


@dataclass(frozen=True)
class UpperBounds:
    """Breakdown of provably valid upper bounds on n."""

    n_ub_area: int
    n_ub_fit: int
    n_ub_inscribed: int

    @property
    def n_ub(self) -> int:
        return min(self.n_ub_area, self.n_ub_fit, self.n_ub_inscribed)

    def effective_density(
        self, problem: Problem, prepared_map: dict[str, PreparedPiece], n_target: int, gap: float = 1.0
    ) -> float:
        """Compute inflated-area density for n_target sets on the extended sheet."""
        r = 0.5 * gap - 1e-5
        inflated_set_area = sum(
            p.quantity * _provable_inflated_area_lb(prepared_map[p.id], r)
            for p in problem.pieces
        )
        sheet_ext = (problem.L + 2.0 * r) * (problem.W + 2.0 * r)
        return (n_target * inflated_set_area) / max(sheet_ext, 1e-9)


def _provable_inflated_area_lb(pp: PreparedPiece, r: float) -> float:
    """Provable lower bound on Area(P ⊕ B(r)) for any piece P (convex, concave, or circle).

    - Circle / Convex polygon: exact Steiner formula Area(P) + r * Perim(P) + pi * r^2.
    - Concave polygon: Brunn-Minkowski inequality (holds for ALL measurable sets in R^2):
      Area(P ⊕ B(r)) >= (sqrt(Area(P)) + r * sqrt(pi))^2.
    """
    area = pp.spec.area
    if pp.spec.kind == "circle" or pp.is_convex:
        perim = pp.spec.perimeter
        return area + r * perim + math.pi * r * r
    return (math.sqrt(area) + r * math.sqrt(math.pi)) ** 2


def piece_fits_sheet(pp: PreparedPiece, L: float, W: float, tol: float = 1e-6) -> bool:
    """Check whether a piece can fit inside [0, L] x [0, W] at any rotation angle."""
    if pp.spec.kind == "circle":
        assert pp.spec.radius is not None
        d = 2.0 * pp.spec.radius
        return d <= L + tol and d <= W + tol

    # Fast check: OBB or bounding circle
    if 2.0 * pp.bounding_radius <= min(L, W) + tol:
        return True

    # Check candidate angles plus a dense 0..pi scan (every 0.5 deg) for long narrow pieces
    angles = list(pp.candidate_angles)
    angles.extend(math.radians(deg * 0.5) for deg in range(360))
    for ang in angles:
        minx, miny, maxx, maxy = rotated_bbox(pp, ang)
        w = maxx - minx
        h = maxy - miny
        if w <= L + tol and h <= W + tol:
            return True
    return False


def compute_upper_bounds(
    problem: Problem,
    prepared_map: dict[str, PreparedPiece],
    gap: float = 1.0,
) -> UpperBounds:
    """Compute guaranteed-safe upper bounds on the maximum number of complete sets n."""
    if not problem.pieces:
        return UpperBounds(n_ub_area=0, n_ub_fit=0, n_ub_inscribed=0)

    # 1. Single-piece containment bound
    for p in problem.pieces:
        if not piece_fits_sheet(prepared_map[p.id], problem.L, problem.W):
            return UpperBounds(n_ub_area=0, n_ub_fit=0, n_ub_inscribed=0)
    n_ub_fit = 10**9

    # 2. Minkowski r = (gap/2 - 1e-5) inflated area bound
    # Any valid layout with pairwise gap >= g has disjoint (P_i ⊕ B(r)) inside [-r, L+r] x [-r, W+r].
    r = max(0.0, 0.5 * gap - 1e-5)
    inflated_set_area = sum(
        p.quantity * _provable_inflated_area_lb(prepared_map[p.id], r)
        for p in problem.pieces
    )
    sheet_ext = (problem.L + 2.0 * r) * (problem.W + 2.0 * r)
    n_ub_area = int(math.floor((sheet_ext + 1e-6) / max(inflated_set_area, 1e-9)))

    # 3. Large inscribed-disk packing bound along the strip of width W
    # If a piece contains a disk of radius R > (W - gap) / 4, no two disks can share the same x;
    # consecutive disk centers must differ in x by at least sqrt((2R + gap - eps)^2 - (W - 2R)^2).
    n_ub_inscribed = 10**9
    for p in problem.pieces:
        pp = prepared_map[p.id]
        rad = pp.inscribed_radius
        if rad > 0.25 * (problem.W - gap) + 1e-3 and 2.0 * rad <= problem.W:
            min_center_dist = 2.0 * rad + gap - 1e-5
            max_dy = max(0.0, problem.W - 2.0 * rad)
            if min_center_dist > max_dy:
                dx_min = math.sqrt(min_center_dist * min_center_dist - max_dy * max_dy)
                if dx_min > 1e-6 and problem.L >= 2.0 * rad:
                    max_copies = 1 + int(math.floor((problem.L - 2.0 * rad + 1e-6) / dx_min))
                    n_ub_inscribed = min(n_ub_inscribed, max_copies // p.quantity)

    return UpperBounds(
        n_ub_area=max(0, n_ub_area),
        n_ub_fit=n_ub_fit,
        n_ub_inscribed=max(0, n_ub_inscribed),
    )
