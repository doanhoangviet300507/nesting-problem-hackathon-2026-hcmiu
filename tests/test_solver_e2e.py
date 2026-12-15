"""End-to-end tests for the Hybrid SOTA 5-Tier Solver."""

from __future__ import annotations

from solver.config import SolverConfig
from solver.io_json import problem_from_dict
from solver.tier4_controller import solve_problem
from solver.tier5_verifier import verify_solution


def test_e2e_mixed_polygon_and_circle() -> None:
    prob = problem_from_dict(
        {
            "L": 1200,
            "W": 600,
            "pieces": [
                {"id": "R1", "quantity": 2, "vertices": [[0, 0], [120, 0], [120, 160], [0, 160]]},
                {"id": "C1", "quantity": 1, "radius": 70},
            ],
        },
        name="mixed_poly_circle",
    )
    cfg = SolverConfig(time_limit_s=4.0, watchdog_buffer_s=0.5, tier1_budget_s=0.8)
    sol = solve_problem(prob, cfg)
    assert sol.valid
    assert sol.n_sets >= 8
    ver = verify_solution(prob, sol.placements)
    assert ver.valid
    assert ver.n_sets == sol.n_sets


def test_e2e_concave_l_and_small_square() -> None:
    prob = problem_from_dict(
        {
            "L": 900,
            "W": 450,
            "pieces": [
                {
                    "id": "L_BIG",
                    "quantity": 1,
                    "vertices": [[0, 0], [200, 0], [200, 70], [70, 70], [70, 200], [0, 200]],
                },
                {
                    "id": "SQ_IN",
                    "quantity": 1,
                    "vertices": [[0, 0], [110, 0], [110, 110], [0, 110]],
                },
            ],
        },
        name="concave_pocket",
    )
    cfg = SolverConfig(time_limit_s=4.0, watchdog_buffer_s=0.5, tier1_budget_s=0.8)
    sol = solve_problem(prob, cfg)
    assert sol.valid
    assert sol.n_sets >= 6
    ver = verify_solution(prob, sol.placements)
    assert ver.valid


def test_e2e_infeasible_returns_valid_zero_instantly() -> None:
    prob = problem_from_dict(
        {
            "L": 500,
            "W": 500,
            "pieces": [{"id": "GIANT", "quantity": 1, "radius": 300}],
        },
        name="infeasible_zero",
    )
    sol = solve_problem(prob, SolverConfig(time_limit_s=5.0))
    assert sol.valid
    assert sol.n_sets == 0
    assert sol.stats.total_time_s < 0.5
