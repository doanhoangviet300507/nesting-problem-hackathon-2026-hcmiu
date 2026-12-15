#!/usr/bin/env python3
"""Independent checker script replicating IT Hackathon 2026 official validation rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.io_json import load_problem
from solver.tier5_verifier import verify_solution_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a nesting solution JSON against input JSON")
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_json", type=Path)
    args = parser.parse_args(argv)

    problem = load_problem(args.input_json)
    with args.output_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    res = verify_solution_dict(problem, payload)
    print(
        f"VERIFY [{problem.name}]: valid={res.valid} n={res.n_sets} "
        f"WA={res.waste_area:,.2f} mm^2 util={res.utilization*100:.2f}% "
        f"min_gap={res.min_gap_observed:.6f} mm max_fit_err={res.max_vertex_fit_error:.9f} mm"
    )
    if res.errors:
        for err in res.errors:
            print("  ERROR:", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
