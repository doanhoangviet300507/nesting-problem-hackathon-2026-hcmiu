"""Unit tests for Tier 0 mathematically provable upper bounds n_UB."""

from __future__ import annotations

from solver.io_json import problem_from_dict
from solver.tier0_bounds import compute_upper_bounds
from solver.tier0_geometry import prepare_piece


def test_ub_zero_when_piece_exceeds_sheet() -> None:
    prob = problem_from_dict({
        "L": 500,
        "W": 200,
        "pieces": [{"id": "BIG", "quantity": 1, "radius": 120}],
    })
    pmap = {p.id: prepare_piece(p) for p in prob.pieces}
    ub = compute_upper_bounds(prob, pmap)
    assert ub.n_ub == 0


def test_ub_exact_fit_squares_never_underestimates() -> None:
    # 10x2 exact grid of 99x99 squares with 1mm gap fits inside L=999, W=199 -> n = 20
    prob = problem_from_dict({
        "L": 999,
        "W": 199,
        "pieces": [
            {"id": "S", "quantity": 1, "vertices": [[0, 0], [99, 0], [99, 99], [0, 99]]}
        ],
    })
    pmap = {p.id: prepare_piece(p) for p in prob.pieces}
    ub = compute_upper_bounds(prob, pmap)
    assert ub.n_ub >= 20


def test_ub_inscribed_large_circles() -> None:
    # Circle radius 400mm (diam 800mm) on W=1500, L=6000:
    # Since 400 > (1500-1)/4 = 374.75, inscribed-disk bound activates and tightens n_UB.
    prob = problem_from_dict({
        "L": 6000,
        "W": 1500,
        "pieces": [{"id": "C400", "quantity": 1, "radius": 400}],
    })
    pmap = {p.id: prepare_piece(p) for p in prob.pieces}
    ub = compute_upper_bounds(prob, pmap)
    assert ub.n_ub_inscribed <= ub.n_ub_area
    assert ub.n_ub == ub.n_ub_inscribed
