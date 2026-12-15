#!/usr/bin/env python3
"""Generate clean SVG visualizations of any input + output JSON nesting layout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solver.io_json import load_problem


PALETTE = [
    "#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2",
    "#dc2626", "#ca8a04", "#4f46e5", "#0d9488", "#db2777",
]


def render_svg(input_json: Path, output_json: Path, svg_out: Path) -> None:
    problem = load_problem(input_json)
    with output_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    spec_map = {p.id: p for p in problem.pieces}
    L, W = problem.L, problem.W
    scale = 1200.0 / max(L, 1.0)
    w_px = L * scale
    h_px = W * scale

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_px:.1f} {h_px:.1f}" '
        f'width="{w_px:.0f}" height="{h_px:.0f}">',
        f'  <rect x="0" y="0" width="{w_px:.1f}" height="{h_px:.1f}" fill="#f8fafc" stroke="#0f172a" stroke-width="2"/>',
    ]
    for pl in data.get("placements", []):
        sid = int(pl["set_id"])
        pid = pl["piece_id"]
        color = PALETTE[(sid - 1) % len(PALETTE)]
        spec = spec_map[pid]
        if spec.kind == "circle":
            cx, cy = pl["center"]
            r = float(spec.radius or 0.0)
            lines.append(
                f'  <circle cx="{cx*scale:.2f}" cy="{(W-cy)*scale:.2f}" r="{r*scale:.2f}" '
                f'fill="{color}" fill-opacity="0.55" stroke="#0f172a" stroke-width="0.8"/>'
            )
        else:
            pts = " ".join(f"{x*scale:.2f},{(W-y)*scale:.2f}" for x, y in pl["vertices"])
            lines.append(
                f'  <polygon points="{pts}" fill="{color}" fill-opacity="0.55" '
                f'stroke="#0f172a" stroke-width="0.8"/>'
            )
    lines.append("</svg>")
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved SVG illustration to {svg_out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render SVG of nesting solution")
    parser.add_argument("input_json", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("svg_out", type=Path)
    args = parser.parse_args(argv)
    render_svg(args.input_json, args.output_json, args.svg_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
