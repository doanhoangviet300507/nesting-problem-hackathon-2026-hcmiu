"""Unit tests for Tier 5 Verifier (1-to-1 match with official IT Hackathon 2026 checker)."""

from __future__ import annotations

from solver.io_json import problem_from_dict
from solver.tier5_verifier import verify_solution_dict


def _spec_example_problem():
    return problem_from_dict({
        "L": 6000,
        "W": 1500,
        "pieces": [
            {"id": "R1", "quantity": 2, "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
            {"id": "C1", "quantity": 1, "radius": 50},
        ],
    })


def test_official_spec_example_n2_valid() -> None:
    prob = _spec_example_problem()
    payload = {
        "placements": [
            {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
            {"set_id": 1, "piece_id": "R1", "vertices": [[180, 0], [180, 60], [100, 60], [100, 0]]},
            {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
            {"set_id": 2, "piece_id": "R1", "vertices": [[400, 0], [460, 0], [460, 80], [400, 80]]},
            {"set_id": 2, "piece_id": "R1", "vertices": [[580, 0], [580, 60], [500, 60], [500, 0]]},
            {"set_id": 2, "piece_id": "C1", "center": [660, 50]},
        ]
    }
    res = verify_solution_dict(prob, payload)
    assert res.valid
    assert res.n_sets == 2


def test_mirror_flip_rejected() -> None:
    prob = problem_from_dict({
        "L": 1000,
        "W": 1000,
        "pieces": [
            {"id": "L", "quantity": 1, "vertices": [[0, 0], [100, 0], [100, 30], [30, 30], [30, 80], [0, 80]]}
        ],
    })
    # Reflected across Y axis (mirror flip, not a rigid rotation!)
    mirrored = [[200 - x, y] for x, y in [[0, 0], [100, 0], [100, 30], [30, 30], [30, 80], [0, 80]]]
    res = verify_solution_dict(prob, {"placements": [{"set_id": 1, "piece_id": "L", "vertices": mirrored}]})
    assert not res.valid
    assert res.n_sets == 0


def test_partial_set_rejected() -> None:
    prob = _spec_example_problem()
    payload = {
        "placements": [
            {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
            {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
        ]
    }
    res = verify_solution_dict(prob, payload)
    assert not res.valid
    assert res.n_sets == 0


def test_gap_violation_rejected() -> None:
    prob = _spec_example_problem()
    # Two R1 pieces separated by only 0.99 mm (< 1.0 - 1e-6)
    payload = {
        "placements": [
            {"set_id": 1, "piece_id": "R1", "vertices": [[0, 0], [60, 0], [60, 80], [0, 80]]},
            {"set_id": 1, "piece_id": "R1", "vertices": [[60.99, 0], [120.99, 0], [120.99, 80], [60.99, 80]]},
            {"set_id": 1, "piece_id": "C1", "center": [260, 50]},
        ]
    }
    res = verify_solution_dict(prob, payload)
    assert not res.valid
    assert res.n_sets == 0
