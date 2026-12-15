"""Unit tests for Tier 0 exact geometry primitives (concave polygons, circles, containment)."""

from __future__ import annotations

import math
import numpy as np

from solver.tier0_geometry import (
    circle_circle_distance_and_points,
    circle_polygon_distance_and_points,
    extract_concave_pockets,
    point_in_polygon,
    polygon_polygon_distance_and_points,
)


def test_disjoint_squares_exact_distance() -> None:
    sq1 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    sq2 = np.array([[11.0, 0.0], [21.0, 0.0], [21.0, 10.0], [11.0, 10.0]])
    d, _, _ = polygon_polygon_distance_and_points(sq1, sq2)
    assert abs(d - 1.0) < 1e-12


def test_overlapping_and_nested_polygons_distance_zero() -> None:
    outer = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    inner = np.array([[20.0, 20.0], [40.0, 20.0], [40.0, 40.0], [20.0, 40.0]])
    d, _, _ = polygon_polygon_distance_and_points(outer, inner)
    assert d == 0.0


def test_concave_l_shape_pocket_nesting() -> None:
    # L-shape with concave bay [40,100] x [40,100]
    l_shape = np.array([
        [0.0, 0.0], [100.0, 0.0], [100.0, 40.0],
        [40.0, 40.0], [40.0, 100.0], [0.0, 100.0],
    ])
    pockets = extract_concave_pockets(l_shape)
    assert pockets.shape[0] >= 1
    assert not point_in_polygon(float(pockets[0, 0]), float(pockets[0, 1]), l_shape)

    # Small square placed cleanly inside the concave bay with 1.0 mm gap
    small = np.array([[41.0, 41.0], [90.0, 41.0], [90.0, 90.0], [41.0, 90.0]])
    d, _, _ = polygon_polygon_distance_and_points(l_shape, small)
    assert abs(d - 1.0) < 1e-12


def test_circle_distances() -> None:
    d_cc, _, _ = circle_circle_distance_and_points(0.0, 0.0, 50.0, 101.0, 0.0, 50.0)
    assert abs(d_cc - 1.0) < 1e-12

    sq = np.array([[0.0, 0.0], [60.0, 0.0], [60.0, 80.0], [0.0, 80.0]])
    d_cp, _, _ = circle_polygon_distance_and_points(111.0, 40.0, 50.0, sq)
    assert abs(d_cp - 1.0) < 1e-12

    # Circle overlapping polygon
    d_ov, _, _ = circle_polygon_distance_and_points(30.0, 40.0, 10.0, sq)
    assert d_ov == 0.0
