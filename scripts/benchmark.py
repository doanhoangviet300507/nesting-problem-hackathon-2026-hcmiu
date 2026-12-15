#!/usr/bin/env python3
"""Benchmark runner measuring WA (Priority 1) and Runtime (Priority 2) across a dataset folder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.config import SolverConfig
from solver.io_json import load_problem, save_solution
from solver.tier4_controller import solve_problem
from solver.tier5_verifier import verify_solution_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Hybrid SOTA solver on JSON test files")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "dataset" / "sample",
        help="Directory containing input .json files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "code_sample_test" / "results",
        help="Directory to write *_output.json files",
    )
    parser.add_argument("--time-limit", type=float, default=15.0, help="Per-case time limit (s)")
    parser.add_argument("--limit", type=int, default=0, help="Max number of files to run (0=all)")
    args = parser.parse_args(argv)

    files = sorted(args.input_dir.glob("*.json"))
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        print(f"No .json files found in {args.input_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    timings: list[dict] = []
    total_wa = 0.0
    total_time = 0.0
    all_valid = True

    for fpath in files:
        problem = load_problem(fpath)
        cfg = SolverConfig(
            time_limit_s=args.time_limit,
            watchdog_buffer_s=min(8.0, 0.15 * args.time_limit),
        )
        sol = solve_problem(problem, cfg)
        out_path = args.output_dir / f"{fpath.stem}_output.json"
        save_solution(out_path, problem, sol, decimals=cfg.output_decimals)

        with out_path.open("r", encoding="utf-8") as f:
            ver = verify_solution_dict(problem, json.load(f))
        if not ver.valid:
            all_valid = False

        total_wa += ver.waste_area
        total_time += sol.stats.total_time_s
        row = {
            "case": fpath.stem,
            "valid": ver.valid,
            "n_sets": ver.n_sets,
            "n_ub": sol.stats.n_ub,
            "waste_area_mm2": round(ver.waste_area, 4),
            "utilization_pct": round(ver.utilization * 100.0, 2),
            "min_gap_mm": round(ver.min_gap_observed, 6) if ver.n_sets > 0 else "inf",
            "time_s": round(sol.stats.total_time_s, 4),
            "native": sol.stats.used_native,
            "stop_reason": sol.stats.stop_reason,
        }
        rows.append(row)
        timings.append({"case": fpath.stem, **asdict(sol.stats)})
        print(
            f"  {fpath.stem:22s} | valid={str(ver.valid):5s} | n={ver.n_sets:3d}/{sol.stats.n_ub:3d} "
            f"| WA={ver.waste_area:11,.2f} | util={ver.utilization*100:5.2f}% "
            f"| {sol.stats.total_time_s:6.3f}s | {sol.stats.stop_reason}"
        )

    # Save summary reports
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "num_cases": len(rows),
        "all_valid": all_valid,
        "total_waste_area_mm2": round(total_wa, 4),
        "total_time_s": round(total_time, 4),
        "avg_utilization_pct": round(
            sum(r["utilization_pct"] for r in rows) / max(len(rows), 1), 2
        ),
    }
    with (reports_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (reports_dir / "timings.json").open("w", encoding="utf-8") as f:
        json.dump(timings, f, indent=2)

    print("-" * 92)
    print(
        f"TOTAL ({len(rows)} cases): all_valid={all_valid} | "
        f"Total WA={total_wa:,.2f} mm^2 | Avg Util={summary['avg_utilization_pct']:.2f}% | "
        f"Total Time={total_time:.3f}s"
    )
    print(f"Reports saved to {csv_path} and {reports_dir / 'summary.json'}")
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
