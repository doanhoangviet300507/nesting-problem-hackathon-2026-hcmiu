"""Tier 0: Exact Float64 geometry primitives, data-driven angles, concave pockets, and Local SDF."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from solver.models import PieceSpec


# ---------------------------------------------------------------------------
# Exact Float64 2D Geometry Primitives (shared by Tier 0, Tier 3 SLP, Tier 5)
# ---------------------------------------------------------------------------


def point_segment_closest(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float]:
    """Return (dist_sq, closest_x, closest_y) from point P to segment AB."""
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-24:
        dx = px - ax
        dy = py - ay
        return dx * dx + dy * dy, ax, ay
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * abx
    cy = ay + t * aby
    dx = px - cx
    dy = py - cy
    return dx * dx + dy * dy, cx, cy


def segments_intersect(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> bool:
    """Exact closed segment-segment intersection test."""
    if max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx):
        return False
    if max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by):
        return False

    def cross(ux: float, uy: float, vx: float, vy: float) -> float:
        return ux * vy - uy * vx

    o1 = cross(bx - ax, by - ay, cx - ax, cy - ay)
    o2 = cross(bx - ax, by - ay, dx - ax, dy - ay)
    o3 = cross(dx - cx, dy - cy, ax - cx, ay - cy)
    o4 = cross(dx - cx, dy - cy, bx - cx, by - cy)

    if (o1 > 0.0 and o2 < 0.0 or o1 < 0.0 and o2 > 0.0) and (
        o3 > 0.0 and o4 < 0.0 or o3 < 0.0 and o4 > 0.0
    ):
        return True

    eps = 1e-12

    def on_seg(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> bool:
        return (
            min(sx, ex) - eps <= px <= max(sx, ex) + eps
            and min(sy, ey) - eps <= py <= max(sy, ey) + eps
        )

    if abs(o1) <= eps and on_seg(cx, cy, ax, ay, bx, by):
        return True
    if abs(o2) <= eps and on_seg(dx, dy, ax, ay, bx, by):
        return True
    if abs(o3) <= eps and on_seg(ax, ay, cx, cy, dx, dy):
        return True
    if abs(o4) <= eps and on_seg(bx, by, cx, cy, dx, dy):
        return True
    return False


def point_in_polygon(px: float, py: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test (handles arbitrary concave polygons)."""
    n = poly.shape[0]
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi) + xi
        ):
            inside = not inside
        j = i
    return inside


def point_to_polygon_distance(
    px: float, py: float, poly: np.ndarray
) -> tuple[float, float, float]:
    """Return (dist, closest_x, closest_y) from point P to polygon boundary (0 if inside)."""
    if point_in_polygon(px, py, poly):
        return 0.0, px, py
    n = poly.shape[0]
    best_d2 = float("inf")
    best_x = px
    best_y = py
    for i in range(n):
        j = (i + 1) % n
        d2, cx, cy = point_segment_closest(
            px, py, float(poly[i, 0]), float(poly[i, 1]), float(poly[j, 0]), float(poly[j, 1])
        )
        if d2 < best_d2:
            best_d2 = d2
            best_x = cx
            best_y = cy
    return math.sqrt(best_d2), best_x, best_y


def polygon_polygon_distance_and_points(
    poly_a: np.ndarray, poly_b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Euclidean distance and closest points (p_a, p_b) between two simple polygons.

    Returns (0.0, p_a, p_b) if polygons intersect, touch, or one contains the other.
    """
    na = poly_a.shape[0]
    nb = poly_b.shape[0]

    # 1. Edge-edge intersection check (with bbox pre-filter per edge)
    ax0 = poly_a[:, 0]
    ay0 = poly_a[:, 1]
    ax1 = np.roll(ax0, -1)
    ay1 = np.roll(ay0, -1)

    bx0 = poly_b[:, 0]
    by0 = poly_b[:, 1]
    bx1 = np.roll(bx0, -1)
    by1 = np.roll(by0, -1)

    for i in range(na):
        a_minx = ax0[i] if ax0[i] < ax1[i] else ax1[i]
        a_maxx = ax1[i] if ax0[i] < ax1[i] else ax0[i]
        a_miny = ay0[i] if ay0[i] < ay1[i] else ay1[i]
        a_maxy = ay1[i] if ay0[i] < ay1[i] else ay0[i]
        for j in range(nb):
            if (
                max(bx0[j], bx1[j]) < a_minx
                or min(bx0[j], bx1[j]) > a_maxx
                or max(by0[j], by1[j]) < a_miny
                or min(by0[j], by1[j]) > a_maxy
            ):
                continue
            if segments_intersect(
                float(ax0[i]),
                float(ay0[i]),
                float(ax1[i]),
                float(ay1[i]),
                float(bx0[j]),
                float(by0[j]),
                float(bx1[j]),
                float(by1[j]),
            ):
                mid = 0.5 * (poly_a[i] + poly_b[j])
                return 0.0, mid, mid

    # 2. Containment check (since no edges intersect, testing one vertex suffices)
    if point_in_polygon(float(poly_a[0, 0]), float(poly_a[0, 1]), poly_b):
        return 0.0, poly_a[0].copy(), poly_a[0].copy()
    if point_in_polygon(float(poly_b[0, 0]), float(poly_b[0, 1]), poly_a):
        return 0.0, poly_b[0].copy(), poly_b[0].copy()

    # 3. Minimum distance between disjoint polygons is always achieved by vertex-to-edge
    # Vectorized vertex-to-segment distance for speed
    def min_verts_to_edges(
        verts: np.ndarray, e0: np.ndarray, e1: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        # verts: (N, 2), e0/e1: (M, 2)
        ab = e1 - e0  # (M, 2)
        ab_len_sq = np.einsum("ij,ij->i", ab, ab)  # (M,)
        ab_len_sq_safe = np.where(ab_len_sq > 1e-24, ab_len_sq, 1.0)
        # diff: (N, M, 2)
        diff = verts[:, None, :] - e0[None, :, :]
        t = np.einsum("ijk,jk->ij", diff, ab) / ab_len_sq_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        t = np.where(ab_len_sq[None, :] > 1e-24, t, 0.0)
        closest = e0[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", verts[:, None, :] - closest, verts[:, None, :] - closest)
        idx = int(np.argmin(d2))
        vi, ej = divmod(idx, e0.shape[0])
        return float(d2[vi, ej]), verts[vi].copy(), closest[vi, ej].copy()

    e_a1 = np.roll(poly_a, -1, axis=0)
    e_b1 = np.roll(poly_b, -1, axis=0)
    d2_ab, pa1, pb1 = min_verts_to_edges(poly_a, poly_b, e_b1)
    d2_ba, pb2, pa2 = min_verts_to_edges(poly_b, poly_a, e_a1)
    if d2_ab <= d2_ba:
        return math.sqrt(d2_ab), pa1, pb1
    return math.sqrt(d2_ba), pa2, pb2


def circle_polygon_distance_and_points(
    cx: float, cy: float, r: float, poly: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Euclidean distance between circle (cx, cy, r) and simple polygon."""
    d_center, px, py = point_to_polygon_distance(cx, cy, poly)
    if d_center <= r:
        p = np.array([px, py], dtype=np.float64)
        return 0.0, p, p
    dx = px - cx
    dy = py - cy
    inv = r / d_center
    p_circle = np.array([cx + dx * inv, cy + dy * inv], dtype=np.float64)
    p_poly = np.array([px, py], dtype=np.float64)
    return d_center - r, p_circle, p_poly


def circle_circle_distance_and_points(
    cx1: float, cy1: float, r1: float, cx2: float, cy2: float, r2: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact Euclidean distance between two circles."""
    dx = cx2 - cx1
    dy = cy2 - cy1
    dist_c = math.hypot(dx, dy)
    if dist_c <= r1 + r2:
        mid = np.array([0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)], dtype=np.float64)
        return 0.0, mid, mid
    nx = dx / dist_c
    ny = dy / dist_c
    p1 = np.array([cx1 + r1 * nx, cy1 + r1 * ny], dtype=np.float64)
    p2 = np.array([cx2 - r2 * nx, cy2 - r2 * ny], dtype=np.float64)
    return dist_c - r1 - r2, p1, p2


# ---------------------------------------------------------------------------
# Convex Hull, OBB, Concavity, Data-Driven Angles, and Local Float32 SDF
# ---------------------------------------------------------------------------


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain convex hull in CCW order."""
    pts = sorted({(float(p[0]), float(p[1])) for p in points})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=np.float64)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def polygon_area(verts: np.ndarray) -> float:
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def minimum_obb(verts: np.ndarray) -> tuple[float, float, float, float]:
    """Compute minimum-area OBB via convex hull edges.

    Returns (angle_rad, width_x, height_y, area) where rotating verts by angle_rad
    aligns the OBB with coordinate axes.
    """
    hull = convex_hull(verts)
    n = hull.shape[0]
    best_area = float("inf")
    best_tuple = (0.0, 0.0, 0.0, float("inf"))
    for i in range(n):
        j = (i + 1) % n
        ex = hull[j, 0] - hull[i, 0]
        ey = hull[j, 1] - hull[i, 1]
        if ex * ex + ey * ey <= 1e-18:
            continue
        ang = -math.atan2(ey, ex)
        c = math.cos(ang)
        s = math.sin(ang)
        rx = hull[:, 0] * c - hull[:, 1] * s
        ry = hull[:, 0] * s + hull[:, 1] * c
        w = float(rx.max() - rx.min())
        h = float(ry.max() - ry.min())
        area = w * h
        if area < best_area:
            best_area = area
            best_tuple = (ang % (2.0 * math.pi), w, h, area)
    return best_tuple


def resample_boundary(verts: np.ndarray, max_samples: int = 48) -> np.ndarray:
    """Uniformly sample points along polygon boundary (always including key vertices)."""
    n = verts.shape[0]
    diffs = np.roll(verts, -1, axis=0) - verts
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    perim = float(np.sum(seg_lens))
    if perim <= 1e-12:
        return verts.copy()
    if n <= max_samples // 2:
        # Add midpoints along longer edges
        step = perim / max(max_samples, n)
        pts = []
        for i in range(n):
            k = max(1, int(math.ceil(seg_lens[i] / step)))
            p0 = verts[i]
            p1 = verts[(i + 1) % n]
            for j in range(k):
                pts.append(p0 + (j / k) * (p1 - p0))
        return np.asarray(pts[: max_samples * 2], dtype=np.float64)
    # Arc-length uniform sampling
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    targets = np.linspace(0.0, perim, max_samples, endpoint=False)
    pts = np.empty((max_samples, 2), dtype=np.float64)
    for idx, t in enumerate(targets):
        ei = int(np.searchsorted(cum, t, side="right")) - 1
        ei = min(max(ei, 0), n - 1)
        frac = (t - cum[ei]) / max(seg_lens[ei], 1e-12)
        pts[idx] = verts[ei] + frac * diffs[ei]
    return pts


def extract_concave_pockets(local_verts: np.ndarray) -> np.ndarray:
    """Find candidate pocket centers inside (convex_hull(P) \\ P) for nesting small pieces."""
    hull = convex_hull(local_verts)
    hull_area = polygon_area(hull)
    poly_area = polygon_area(local_verts)
    if hull_area <= poly_area * 1.03:
        return np.zeros((0, 2), dtype=np.float64)

    # Identify vertices of local_verts that lie strictly inside the convex hull
    # Group consecutive non-hull vertices into concave bays and compute their centroid.
    n = local_verts.shape[0]
    on_hull = np.zeros(n, dtype=bool)
    for i in range(n):
        d, _, _ = point_to_polygon_distance(
            float(local_verts[i, 0]), float(local_verts[i, 1]), hull
        )
        # Check distance to hull boundary (not interior)
        best_d2 = float("inf")
        hn = hull.shape[0]
        for hi in range(hn):
            hj = (hi + 1) % hn
            d2, _, _ = point_segment_closest(
                float(local_verts[i, 0]),
                float(local_verts[i, 1]),
                float(hull[hi, 0]),
                float(hull[hi, 1]),
                float(hull[hj, 0]),
                float(hull[hj, 1]),
            )
            if d2 < best_d2:
                best_d2 = d2
        if best_d2 < 1e-4:
            on_hull[i] = True

    if np.all(on_hull):
        return np.zeros((0, 2), dtype=np.float64)

    # Find contiguous runs of interior vertices
    pockets: list[np.ndarray] = []
    start_idx = int(np.argmax(on_hull))
    i = 0
    while i < n:
        idx = (start_idx + i) % n
        if not on_hull[idx]:
            run = [(idx - 1) % n]
            while i < n and not on_hull[(start_idx + i) % n]:
                run.append((start_idx + i) % n)
                i += 1
            run.append((start_idx + i) % n)
            bay_pts = local_verts[run]
            cand = np.mean(bay_pts, axis=0)
            if not point_in_polygon(float(cand[0]), float(cand[1]), local_verts):
                pockets.append(cand)
        else:
            i += 1

    if not pockets:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pockets, dtype=np.float64)


@dataclass
class LocalSDF:
    """Precomputed Local Float32 Signed Distance Field in piece-local coordinates.

    Convention:
        sdf(x, y) < 0  inside the inflated piece (boundary shifted outward by half_gap)
        sdf(x, y) == 0 on the inflated boundary
        sdf(x, y) > 0  outside the inflated piece
    """

    grid: np.ndarray  # shape (H, W), float32
    origin_x: float
    origin_y: float
    res: float
    max_inscribed_radius: float

    def query_points(self, pts: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of SDF at local points (K, 2)."""
        fx = (pts[:, 0] - self.origin_x) / self.res
        fy = (pts[:, 1] - self.origin_y) / self.res
        h, w = self.grid.shape
        out = np.full(pts.shape[0], 1e6, dtype=np.float64)
        mask = (fx >= 0.0) & (fx < w - 1) & (fy >= 0.0) & (fy < h - 1)
        if not np.any(mask):
            return out
        xm = fx[mask]
        ym = fy[mask]
        x0 = xm.astype(np.int32)
        y0 = ym.astype(np.int32)
        dx = xm - x0
        dy = ym - y0
        g00 = self.grid[y0, x0]
        g10 = self.grid[y0, x0 + 1]
        g01 = self.grid[y0 + 1, x0]
        g11 = self.grid[y0 + 1, x0 + 1]
        out[mask] = (
            (1.0 - dx) * (1.0 - dy) * g00
            + dx * (1.0 - dy) * g10
            + (1.0 - dx) * dy * g01
            + dx * dy * g11
        )
        return out


def build_local_sdf(
    local_verts: np.ndarray, resolution: float = 1.0, half_gap: float = 0.5
) -> LocalSDF:
    """Build Local Float32 SDF for a polygon using vectorized distance-to-edges."""
    minx, miny = local_verts.min(axis=0)
    maxx, maxy = local_verts.max(axis=0)
    pad = max(4.0, 2.0 * resolution + half_gap + 2.0)
    ox = float(minx - pad)
    oy = float(miny - pad)
    w = int(math.ceil((maxx - minx + 2.0 * pad) / resolution)) + 1
    h = int(math.ceil((maxy - miny + 2.0 * pad) / resolution)) + 1
    # Cap grid size for very large pieces to keep Tier 0 under 50ms
    if w * h > 160_000:
        scale = math.sqrt((w * h) / 160_000.0)
        resolution *= scale
        w = int(math.ceil((maxx - minx + 2.0 * pad) / resolution)) + 1
        h = int(math.ceil((maxy - miny + 2.0 * pad) / resolution)) + 1

    xs = ox + np.arange(w, dtype=np.float64) * resolution
    ys = oy + np.arange(h, dtype=np.float64) * resolution
    gx, gy = np.meshgrid(xs, ys)  # (H, W)
    pts = np.column_stack((gx.ravel(), gy.ravel()))  # (P, 2)

    # Vectorized point-in-polygon (ray casting)
    n = local_verts.shape[0]
    inside = np.zeros(pts.shape[0], dtype=bool)
    px = pts[:, 0]
    py = pts[:, 1]
    j = n - 1
    for i in range(n):
        xi, yi = float(local_verts[i, 0]), float(local_verts[i, 1])
        xj, yj = float(local_verts[j, 0]), float(local_verts[j, 1])
        cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cond
        j = i

    # Vectorized distance to all edges (chunked to keep peak RAM tiny)
    e0 = local_verts
    e1 = np.roll(local_verts, -1, axis=0)
    ab = e1 - e0
    ab_len_sq = np.einsum("ij,ij->i", ab, ab)
    ab_safe = np.where(ab_len_sq > 1e-24, ab_len_sq, 1.0)

    min_d2 = np.full(pts.shape[0], np.inf, dtype=np.float64)
    chunk = 4096
    for s in range(0, pts.shape[0], chunk):
        e = min(s + chunk, pts.shape[0])
        p_sub = pts[s:e]  # (C, 2)
        diff = p_sub[:, None, :] - e0[None, :, :]  # (C, N, 2)
        t = np.einsum("ijk,jk->ij", diff, ab) / ab_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        t = np.where(ab_len_sq[None, :] > 1e-24, t, 0.0)
        proj = e0[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", p_sub[:, None, :] - proj, p_sub[:, None, :] - proj)
        min_d2[s:e] = np.min(d2, axis=1)

    dist = np.sqrt(min_d2)
    signed_dist = np.where(inside, -dist, dist)
    # Max inscribed circle radius is the deepest interior point (verified later)
    max_inscribed = float(-np.min(signed_dist)) if np.any(inside) else 0.0
    # Shift by half_gap so <= 0 means within half_gap of piece
    sdf_grid = (signed_dist - half_gap).reshape(h, w).astype(np.float32)
    return LocalSDF(
        grid=sdf_grid,
        origin_x=ox,
        origin_y=oy,
        res=resolution,
        max_inscribed_radius=max_inscribed,
    )


@dataclass
class PreparedPiece:
    """Precomputed Tier 0 geometric representation of a PieceSpec."""

    spec: PieceSpec
    local_verts: np.ndarray          # (M, 2) centered at spec.centroid (or empty for circle)
    convex_hull_verts: np.ndarray    # (H, 2)
    is_convex: bool
    bounding_radius: float
    obb_angle: float
    obb_w: float
    obb_h: float
    candidate_angles: np.ndarray     # (K,) radians
    boundary_samples: np.ndarray     # (S, 2) local boundary sample points
    concave_pockets: np.ndarray      # (P, 2) local pocket centers
    sdf: LocalSDF | None             # None for circles (analytic O(1))
    inscribed_radius: float          # Verified lower bound on max inscribed circle radius


def prepare_piece(
    spec: PieceSpec,
    sdf_resolution: float = 1.0,
    max_boundary_samples: int = 48,
    max_candidate_angles: int = 16,
    half_gap: float = 0.5,
) -> PreparedPiece:
    """Build Tier 0 PreparedPiece for either a polygon or a circle."""
    if spec.kind == "circle":
        assert spec.radius is not None
        r = float(spec.radius)
        return PreparedPiece(
            spec=spec,
            local_verts=np.zeros((0, 2), dtype=np.float64),
            convex_hull_verts=np.zeros((0, 2), dtype=np.float64),
            is_convex=True,
            bounding_radius=r,
            obb_angle=0.0,
            obb_w=2.0 * r,
            obb_h=2.0 * r,
            candidate_angles=np.array([0.0], dtype=np.float64),
            boundary_samples=np.zeros((0, 2), dtype=np.float64),
            concave_pockets=np.zeros((0, 2), dtype=np.float64),
            sdf=None,
            inscribed_radius=r,
        )

    assert spec.vertices is not None
    local_verts = spec.vertices - spec.centroid
    hull = convex_hull(local_verts)
    area_p = spec.area
    area_h = polygon_area(hull)
    is_convex = area_h <= area_p * 1.0001 + 1e-6
    bounding_r = float(np.max(np.hypot(local_verts[:, 0], local_verts[:, 1])))

    obb_ang, obb_w, obb_h, _ = minimum_obb(local_verts)

    # Data-driven candidate angles (ordered by interlocking priority):
    # 1) OBB 0/180 + Top-2 longest edges aligned with X-axis (0 & 180 deg) for flush interlocking
    diffs = np.roll(local_verts, -1, axis=0) - local_verts
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    top_edges = np.argsort(lens)[::-1][:4]

    raw_angles = [
        obb_ang,
        obb_ang + math.pi,
    ]
    for ei in top_edges[:2]:
        if lens[ei] > 1e-6:
            ea = -math.atan2(float(diffs[ei, 1]), float(diffs[ei, 0]))
            raw_angles.append(ea)
            raw_angles.append(ea + math.pi)
    raw_angles.extend([
        obb_ang + 0.5 * math.pi,
        obb_ang + 1.5 * math.pi,
        0.0,
        math.pi,
        0.5 * math.pi,
        1.5 * math.pi,
    ])
    for ei in top_edges[2:]:
        if lens[ei] > 1e-6:
            ea = -math.atan2(float(diffs[ei, 1]), float(diffs[ei, 0]))
            raw_angles.append(ea)
            raw_angles.append(ea + math.pi)
    # 3) Small tilt angles around OBB for tapered garment pieces
    for deg in (5.0, -5.0, 12.0, -12.0, 45.0, 135.0):
        raw_angles.append(obb_ang + math.radians(deg))

    # Deduplicate modulo 2*pi within 1.5 degrees
    dedup: list[float] = []
    tol = math.radians(1.5)
    for a in raw_angles:
        am = a % (2.0 * math.pi)
        if all(
            min(abs(am - b), 2.0 * math.pi - abs(am - b)) > tol for b in dedup
        ):
            dedup.append(am)
        if len(dedup) >= max_candidate_angles:
            break

    samples = resample_boundary(local_verts, max_samples=max_boundary_samples)
    pockets = extract_concave_pockets(local_verts)
    sdf = build_local_sdf(local_verts, resolution=sdf_resolution, half_gap=half_gap)

    # Conservative verified inscribed radius (subtract grid diagonal / 2)
    inscribed_r = max(0.0, sdf.max_inscribed_radius - 0.75 * sdf.res)

    return PreparedPiece(
        spec=spec,
        local_verts=local_verts,
        convex_hull_verts=hull,
        is_convex=is_convex,
        bounding_radius=bounding_r,
        obb_angle=obb_ang,
        obb_w=obb_w,
        obb_h=obb_h,
        candidate_angles=np.asarray(dedup, dtype=np.float64),
        boundary_samples=samples,
        concave_pockets=pockets,
        sdf=sdf,
        inscribed_radius=inscribed_r,
    )


def rotated_bbox(
    prepared: PreparedPiece, theta: float
) -> tuple[float, float, float, float]:
    """Return (minx, miny, maxx, maxy) of piece centered at origin rotated by theta."""
    if prepared.spec.kind == "circle":
        r = float(prepared.spec.radius or 0.0)
        return -r, -r, r, r
    c = math.cos(theta)
    s = math.sin(theta)
    v = prepared.convex_hull_verts
    rx = v[:, 0] * c - v[:, 1] * s
    ry = v[:, 0] * s + v[:, 1] * c
    return float(rx.min()), float(ry.min()), float(rx.max()), float(ry.max())
