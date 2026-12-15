#!/usr/bin/env python3
"""Hybrid SOTA 5-Tier 2D Irregular Nesting Solver — CLI Entry-Point (IT Hackathon 2026)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from solver.config import SolverConfig
from solver.io_json import load_problem, save_solution
from solver.tier4_controller import solve_problem


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hybrid SOTA 5-Tier 2D Irregular Nesting Solver (IT Hackathon 2026)"
    )
    parser.add_argument("input_json", type=Path, help="Path to input problem JSON")
    parser.add_argument("output_json", type=Path, help="Path to output placements JSON")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=120.0,
        help="Total time limit in seconds (default: 120.0, watchdog stops 8s early)",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument(
        "--no-native",
        action="store_true",
        help="Force pure Python/NumPy fallback even if C++20 native library is built",
    )
    parser.add_argument(
        "--stats-json",
        type=Path,
        default=None,
        help="Optional path to save per-tier telemetry JSON",
    )
    args = parser.parse_args(argv)

    problem = load_problem(args.input_json)
    cfg = SolverConfig(
        time_limit_s=args.time_limit,
        watchdog_buffer_s=min(8.0, 0.15 * args.time_limit),
        seed=args.seed,
        use_native=not args.no_native,
    )
    sol = solve_problem(problem, cfg)
    save_solution(args.output_json, problem, sol, decimals=cfg.output_decimals)

    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        with args.stats_json.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "problem": problem.name,
                    "n_sets": sol.n_sets,
                    "waste_area": sol.waste_area,
                    "utilization": sol.utilization,
                    "valid": sol.valid,
                    "stats": asdict(sol.stats),
                },
                f,
                indent=2,
            )

    print(
        f"[{problem.name}] valid={sol.valid} n={sol.n_sets} (n_UB={sol.stats.n_ub}) "
        f"WA={sol.waste_area:,.2f} mm^2 util={sol.utilization*100:.2f}% "
        f"time={sol.stats.total_time_s:.3f}s native={sol.stats.used_native} "
        f"reason={sol.stats.stop_reason}"
    )
    return 0 if sol.valid else 1


if __name__ == "__main__":
    sys.exit(main())
