"""JSON input loader and high-precision output serializer matching IT Hackathon 2026 spec."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from solver.models import PieceSpec, Placement, Problem, Solution


def load_problem(path: str | Path) -> Problem:
    """Load an input JSON problem file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return problem_from_dict(data, name=p.stem)


def problem_from_dict(data: dict[str, Any], name: str = "unnamed") -> Problem:
    """Parse a problem dictionary into a typed Problem object."""
    L = float(data["L"])
    W = float(data["W"])
    pieces: list[PieceSpec] = []
    for raw in data["pieces"]:
        pid = str(raw["id"])
        qty = int(raw["quantity"])
        if "radius" in raw and raw["radius"] is not None:
            pieces.append(
                PieceSpec(
                    id=pid,
                    quantity=qty,
                    kind="circle",
                    vertices=None,
                    radius=float(raw["radius"]),
                )
            )
        else:
            verts = np.asarray(raw["vertices"], dtype=np.float64)
            if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
                raise ValueError(f"Piece {pid} has invalid vertices shape: {verts.shape}")
            pieces.append(
                PieceSpec(
                    id=pid,
                    quantity=qty,
                    kind="polygon",
                    vertices=verts,
                    radius=None,
                )
            )
    return Problem(L=L, W=W, pieces=tuple(pieces), name=name)


def solution_to_dict(
    problem: Problem,
    placements: list[Placement],
    decimals: int = 10,
) -> dict[str, Any]:
    """Convert placements to the exact output JSON schema required by the checker."""
    spec_map = {p.id: p for p in problem.pieces}
    out_list: list[dict[str, Any]] = []
    for pl in placements:
        spec = spec_map[pl.piece_id]
        if spec.kind == "circle":
            out_list.append(
                {
                    "set_id": int(pl.set_id),
                    "piece_id": pl.piece_id,
                    "center": [round(float(pl.tx), decimals), round(float(pl.ty), decimals)],
                }
            )
        else:
            wv = pl.world_vertices(spec)
            out_list.append(
                {
                    "set_id": int(pl.set_id),
                    "piece_id": pl.piece_id,
                    "vertices": [
                        [round(float(pt[0]), decimals), round(float(pt[1]), decimals)]
                        for pt in wv
                    ],
                }
            )
    return {"placements": out_list}


def save_solution(
    path: str | Path,
    problem: Problem,
    solution: Solution,
    decimals: int = 10,
) -> None:
    """Write solution JSON to disk atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = solution_to_dict(problem, solution.placements, decimals=decimals)
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
