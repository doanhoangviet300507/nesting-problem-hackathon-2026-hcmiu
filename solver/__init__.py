"""Hybrid SOTA 5-Tier 2D Irregular Nesting Solver (IT Hackathon 2026)."""

from solver.config import SolverConfig
from solver.models import PieceSpec, Placement, Problem, Solution, SolveStats
from solver.tier4_controller import solve_problem
from solver.tier5_verifier import VerificationResult, verify_solution

__all__ = [
    "SolverConfig",
    "PieceSpec",
    "Placement",
    "Problem",
    "Solution",
    "SolveStats",
    "VerificationResult",
    "solve_problem",
    "verify_solution",
]
