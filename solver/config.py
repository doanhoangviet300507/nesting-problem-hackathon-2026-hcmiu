"""Global configuration for the Hybrid SOTA 5-Tier Nesting Solver."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SolverConfig:
    """Configuration tuned for IT Hackathon 2026 scoring:
    Priority 1: Minimize WA (maximize complete sets n).
    Priority 2: Minimize runtime on WA ties (< 0.01 mm^2).
    Hard penalty: Any violation or timeout (> 120s) => n = 0.
    """

    # Geometry & checker safety margins
    gap_mm: float = 1.0
    safety_margin_mm: float = 1e-5          # 10x checker epsilon (1e-6 mm), safe for exact-fit
    checker_eps_mm: float = 1e-6
    output_decimals: int = 10               # >= 9 decimals recommended by problem statement

    # Timing & Anytime 3-mode controller
    time_limit_s: float = 120.0
    watchdog_buffer_s: float = 8.0          # Hard stop at time_limit_s - watchdog_buffer_s (112s)
    tier1_budget_s: float = 1.2             # Fast multi-strategy initializer
    probe_budget_s: float = 6.0             # Frontier probe window to detect clear infeasibility
    early_exit_l_ratio: float = 1.07        # If min feasible L' > 1.07*L after probe -> early exit
    early_exit_rho_eff: float = 0.975       # Effective inflated-area density threshold

    # Tier 0: Local SDF & angles
    sdf_resolution_mm: float = 1.0          # Resolution for Local Float32 SDF (0.5-1.0 mm)
    max_boundary_samples: int = 48          # Boundary sample points per polygon for fast SDF query
    max_candidate_angles: int = 16          # Data-driven angles for init/teleport (continuous in CD-GLS/SLP)

    # Tier 2: CD-GLS + Shrink Continuation
    shrink_schedule: tuple[float, ...] = (1.05, 1.025, 1.01, 1.003, 1.0)
    cdgls_iters_per_stage: int = 2500
    lns_interval: int = 400
    gls_decay_interval: int = 200
    gls_decay_factor: float = 0.99

    # Tier 3: Rotation-Aware Sequential LP
    slp_max_iters: int = 12
    slp_near_dist_mm: float = 6.0           # Active constraint cutoff distance (beyond gap)
    slp_trust_xy_mm: float = 3.0
    slp_trust_theta_rad: float = 0.05       # ~2.86 degrees per SLP step

    # Determinism & parallelism
    seed: int = 2026
    use_native: bool = True
    verbose: bool = False

    @property
    def target_gap_mm(self) -> float:
        return self.gap_mm + self.safety_margin_mm

    @property
    def hard_deadline_s(self) -> float:
        return max(0.5, self.time_limit_s - self.watchdog_buffer_s)
