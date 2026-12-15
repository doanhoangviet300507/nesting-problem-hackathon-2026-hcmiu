#!/usr/bin/env python3
"""One-shot pipeline runner: build native C++20 -> run pytest -> run benchmark -> render SVGs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(label: str, cmd: list[str], allow_fail: bool = False) -> None:
    print(f"\n=== {label} ===")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0 and not allow_fail:
        raise SystemExit(res.returncode)


def main() -> int:
    run_step("1. Build C++20 Native Core (optional)", [sys.executable, "native/build_native.py"], allow_fail=True)
    run_step("2. Run Pytest Unit & E2E Suite", [sys.executable, "-m", "pytest"])
    run_step("3. Run Benchmark on Sample Suite", [sys.executable, "scripts/benchmark.py", "--time-limit", "10"])

    sample_dir = ROOT / "dataset" / "sample"
    res_dir = ROOT / "reports" / "code_sample_test" / "results"
    fig_dir = ROOT / "figures"
    for f in sorted(sample_dir.glob("*.json"))[:2]:
        out_json = res_dir / f"{f.stem}_output.json"
        if out_json.exists():
            run_step(
                f"4. Render SVG ({f.stem})",
                [sys.executable, "scripts/illustrate.py", str(f), str(out_json), str(fig_dir / f"{f.stem}.svg")],
            )
    print("\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
