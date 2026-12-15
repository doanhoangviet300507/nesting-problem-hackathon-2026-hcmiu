"""Core data structures for 2D Irregular Nesting (polygons + circles)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class PieceSpec:
    """Specification of a single piece type (polygon or circle) in one set."""

    id: str
    quantity: int
    kind: Literal["polygon", "circle"]
    vertices: np.ndarray | None = None  # shape (M, 2), float64, CCW
    radius: float | None = None         # integer >= 1 mm for circles

    @property
    def area(self) -> float:
        if self.kind == "circle":
            assert self.radius is not None
            return math.pi * self.radius * self.radius
        assert self.vertices is not None
        x = self.vertices[:, 0]
        y = self.vertices[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @property
    def perimeter(self) -> float:
        if self.kind == "circle":
            assert self.radius is not None
            return 2.0 * math.pi * self.radius
        assert self.vertices is not None
        diffs = np.roll(self.vertices, -1, axis=0) - self.vertices
        return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

    @property
    def centroid(self) -> np.ndarray:
        """Vertex-average centroid for polygons (matching checker rigid fit), or (0,0) for circles."""
        if self.kind == "circle":
            return np.zeros(2, dtype=np.float64)
        assert self.vertices is not None
        return np.mean(self.vertices, axis=0, dtype=np.float64)


@dataclass(frozen=True)
class Problem:
    """Full nesting problem instance."""

    L: float
    W: float
    pieces: tuple[PieceSpec, ...]
    name: str = "unnamed"

    @property
    def sheet_area(self) -> float:
        return float(self.L * self.W)

    @property
    def set_area(self) -> float:
        return sum(p.quantity * p.area for p in self.pieces)

    @property
    def total_pieces_per_set(self) -> int:
        return sum(p.quantity for p in self.pieces)

    def piece_by_id(self, piece_id: str) -> PieceSpec:
        for p in self.pieces:
            if p.id == piece_id:
                return p
        raise KeyError(f"Unknown piece_id: {piece_id}")


@dataclass
class Placement:
    """Rigid placement of a single piece instance on [0, L] x [0, W].

    For polygons:
        world_vertices = [tx, ty] + Rot(theta) @ (local_vertices - local_centroid)
    For circles:
        center = [tx, ty], theta = 0.0
    """

    set_id: int
    piece_id: str
    tx: float
    ty: float
    theta: float = 0.0

    def world_vertices(self, spec: PieceSpec) -> np.ndarray:
        """Compute exact float64 transformed vertices for a polygon piece."""
        assert spec.kind == "polygon" and spec.vertices is not None
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        centered = spec.vertices - spec.centroid
        x = centered[:, 0] * c - centered[:, 1] * s + self.tx
        y = centered[:, 0] * s + centered[:, 1] * c + self.ty
        return np.column_stack((x, y))

    def copy(self) -> Placement:
        return Placement(self.set_id, self.piece_id, self.tx, self.ty, self.theta)


@dataclass
class SolveStats:
    """Per-tier telemetry for WA and Time benchmarking."""

    n_ub: int = 0
    n_ub_area: int = 0
    n_ub_fit: int = 0
    n_ub_inscribed: int = 0
    tier1_n: int = 0
    tier1_strategy: str = "none"
    tier1_time_s: float = 0.0
    tier2_attempts: int = 0
    tier2_improved_to_n: int = 0
    tier2_time_s: float = 0.0
    tier3_slp_calls: int = 0
    tier3_slp_rescues: int = 0
    tier3_time_s: float = 0.0
    stop_reason: str = "init"
    used_native: bool = False
    total_time_s: float = 0.0


@dataclass
class Solution:
    """Verified nesting solution."""

    problem_name: str
    n_sets: int
    waste_area: float
    utilization: float
    placements: list[Placement] = field(default_factory=list)
    valid: bool = True
    stats: SolveStats = field(default_factory=SolveStats)
