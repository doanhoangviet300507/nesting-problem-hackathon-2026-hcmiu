"""Tier 4: Adaptive 3-Mode Anytime Controller + Hard Watchdog + Tier 5 Verification Gate.

Modes:
  1. Proven Optimal (n_best == n_UB): Instant exit (< 1s) — wins BOTH WA and Time.
  2. Clear Infeasibility (after probe window, min_feasible_L > 1.07*L or rho_eff > 0.975):
     Smart early exit (~5-15s) to win Time tie-breakers.
  3. Knife-Edge (min_feasible_L <= 1.03*L or active progress):
     Full effort up to hard watchdog (112s) because +1 set dominates WA by millions of mm^2.
"""

from __future__ import annotations

import time

from solver.config import SolverConfig
from solver.models import Placement, Problem, Solution, SolveStats
from solver.native_bridge import is_native_available
from solver.tier0_bounds import compute_upper_bounds
from solver.tier0_geometry import PreparedPiece, prepare_piece
from solver.tier1_init import run_tier1_initializer
from solver.tier2_cdgls import search_frontier_n_target
from solver.tier5_verifier import verify_solution


def solve_problem(problem: Problem, config: SolverConfig | None = None) -> Solution:
    """Solve a 2D irregular nesting problem with guaranteed Tier 5 verification."""
    cfg = config or SolverConfig()
    t_start = time.perf_counter()
    hard_deadline = t_start + cfg.hard_deadline_s
    stats = SolveStats(used_native=(cfg.use_native and is_native_available()))

    # ------------------------------------------------------------------
    # Tier 0: Exact Geometry Prep + Provably Safe Upper Bounds n_UB
    # ------------------------------------------------------------------
    prepared_map: dict[str, PreparedPiece] = {
        p.id: prepare_piece(
            p,
            sdf_resolution=cfg.sdf_resolution_mm,
            max_boundary_samples=cfg.max_boundary_samples,
            max_candidate_angles=cfg.max_candidate_angles,
            half_gap=0.5 * cfg.gap_mm,
        )
        for p in problem.pieces
    }
    bounds = compute_upper_bounds(problem, prepared_map, gap=cfg.gap_mm)
    stats.n_ub = bounds.n_ub
    stats.n_ub_area = bounds.n_ub_area
    stats.n_ub_fit = bounds.n_ub_fit
    stats.n_ub_inscribed = bounds.n_ub_inscribed

    if bounds.n_ub <= 0:
        stats.stop_reason = "proven_infeasible_ub_zero"
        stats.total_time_s = time.perf_counter() - t_start
        return Solution(
            problem_name=problem.name,
            n_sets=0,
            waste_area=problem.sheet_area,
            utilization=0.0,
            placements=[],
            valid=True,
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Tier 1: Ultra-Fast Multi-Strategy Initializer
    # ------------------------------------------------------------------
    t1_n, t1_pls, t1_strat, t1_time = run_tier1_initializer(
        problem, prepared_map, bounds.n_ub, cfg
    )
    stats.tier1_n = t1_n
    stats.tier1_strategy = t1_strat
    stats.tier1_time_s = t1_time

    # Gate Tier 1 result through Tier 5 strict verifier immediately
    internal_gate_gap = cfg.gap_mm + 0.5 * cfg.safety_margin_mm
    best_n = 0
    best_pls: list[Placement] = []
    if t1_n > 0:
        ver1 = verify_solution(
            problem,
            t1_pls,
            gap_mm=cfg.gap_mm,
            eps_mm=cfg.checker_eps_mm,
            strict_gap_mm=internal_gate_gap,
            decimals=cfg.output_decimals,
        )
        if ver1.valid:
            best_n = ver1.n_sets
            best_pls = t1_pls

    # ------------------------------------------------------------------
    # Tier 1B: C++20 Pair-Interlocking Lattice + MaxRects + Bitset Binary Search
    # ------------------------------------------------------------------
    from solver.native_bridge import (
        is_native_lattice_available,
        is_native_raster_available,
        run_lattice_pack_native,
        run_raster_pack_native,
    )

    prepared_list = [prepared_map[p.id] for p in problem.pieces]
    if cfg.use_native and is_native_lattice_available() and best_n < bounds.n_ub:
        lo = best_n + 1
        hi = bounds.n_ub
        bs_deadline = min(hard_deadline, t_start + max(6.0, 0.35 * cfg.hard_deadline_s))
        while lo <= hi and time.perf_counter() < bs_deadline:
            mid = (lo + hi) // 2
            rem = bs_deadline - time.perf_counter()
            if rem <= 0.25:
                break
            n_got, l_pls = run_lattice_pack_native(
                prepared_list,
                n_target=mid,
                L=problem.L,
                W=problem.W,
                target_gap=cfg.target_gap_mm,
                max_maxrects_trials=220,
                top_k_nearmiss=5,
                time_budget_s=min(rem, max(3.0, rem * 0.65)),
                seed=cfg.seed + mid * 31,
            )
            if n_got == mid:
                ver_l = verify_solution(
                    problem,
                    l_pls,
                    gap_mm=cfg.gap_mm,
                    eps_mm=cfg.checker_eps_mm,
                    strict_gap_mm=internal_gate_gap,
                    decimals=cfg.output_decimals,
                )
                if ver_l.valid and ver_l.n_sets == mid:
                    best_n = mid
                    best_pls = l_pls
                    stats.tier1_n = max(stats.tier1_n, best_n)
                    stats.tier1_strategy = "cpp_pair_lattice_maxrects"
                    lo = mid + 1
                    continue
            hi = mid - 1

    # Also try fast C++20 True-Shape Bitset Raster-BLF if still below n_UB
    if cfg.use_native and is_native_raster_available() and best_n < bounds.n_ub:
        lo = best_n + 1
        hi = bounds.n_ub
        bs_deadline = min(hard_deadline, time.perf_counter() + max(2.0, 0.15 * cfg.hard_deadline_s))
        while lo <= hi and time.perf_counter() < bs_deadline:
            mid = (lo + hi) // 2
            rem = bs_deadline - time.perf_counter()
            if rem <= 0.15:
                break
            n_got, r_pls = run_raster_pack_native(
                prepared_list,
                n_target=mid,
                L=problem.L,
                W=problem.W,
                target_gap=cfg.target_gap_mm,
                res=3.0,
                max_trials=6,
                time_budget_s=min(rem, 1.5),
                seed=cfg.seed + mid * 17,
            )
            if n_got == mid:
                ver_r = verify_solution(
                    problem,
                    r_pls,
                    gap_mm=cfg.gap_mm,
                    eps_mm=cfg.checker_eps_mm,
                    strict_gap_mm=internal_gate_gap,
                    decimals=cfg.output_decimals,
                )
                if ver_r.valid and ver_r.n_sets == mid:
                    best_n = mid
                    best_pls = r_pls
                    stats.tier1_n = max(stats.tier1_n, best_n)
                    stats.tier1_strategy = "cpp_bitset_raster_blf"
                    lo = mid + 1
                    continue
            hi = mid - 1

    # Mode 1: Proven Optimal -> Instant exit!
    if best_n >= bounds.n_ub:
        stats.stop_reason = "proven_optimal_tier1"
        stats.total_time_s = time.perf_counter() - t_start
        return _finalize_solution(problem, best_pls, stats, cfg)

    # ------------------------------------------------------------------
    # Tier 2 + Tier 3: Adaptive Frontier Search for n_target = best_n + 1
    # ------------------------------------------------------------------
    t2_start = time.perf_counter()
    restart_idx = 0
    while best_n < bounds.n_ub and time.perf_counter() < hard_deadline:
        n_target = best_n + 1
        rho_eff = bounds.effective_density(problem, prepared_map, n_target, gap=cfg.gap_mm)
        rem_total = hard_deadline - time.perf_counter()
        if rem_total <= 0.15:
            stats.stop_reason = "watchdog_reached"
            break

        # Phase 2A-1: Deep C++20 Pair-Lattice + MaxRects (500+ trials) + Top-12 Compaction & Bitset Hole-Fill
        if cfg.use_native and is_native_lattice_available():
            rem_l = hard_deadline - time.perf_counter()
            if rem_l > 0.3:
                stats.tier2_attempts += 1
                n_got, l_pls = run_lattice_pack_native(
                    prepared_list,
                    n_target=n_target,
                    L=problem.L,
                    W=problem.W,
                    target_gap=cfg.target_gap_mm,
                    max_maxrects_trials=600,
                    top_k_nearmiss=12,
                    time_budget_s=min(rem_l * 0.55, max(5.0, rem_l * 0.55)),
                    seed=cfg.seed + restart_idx * 137 + n_target * 19,
                )
                restart_idx += 1
                if n_got == n_target:
                    ver_l = verify_solution(
                        problem,
                        l_pls,
                        gap_mm=cfg.gap_mm,
                        eps_mm=cfg.checker_eps_mm,
                        strict_gap_mm=internal_gate_gap,
                        decimals=cfg.output_decimals,
                    )
                    if ver_l.valid and ver_l.n_sets == n_target:
                        best_n = n_target
                        best_pls = l_pls
                        stats.tier2_improved_to_n = best_n
                        if best_n >= bounds.n_ub:
                            stats.stop_reason = "proven_optimal_tier2_lattice"
                            break
                        continue

        # Phase 2A-2: C++20 Multi-Start True-Shape Bitset Raster-BLF (2.5mm -> 2.0mm -> 1.5mm)
        if cfg.use_native and is_native_raster_available():
            raster_improved = False
            for res_mm, n_trials, frac in ((2.5, 16, 0.25), (2.0, 14, 0.30), (1.5, 8, 0.25)):
                rem_r = hard_deadline - time.perf_counter()
                if rem_r <= 0.2:
                    break
                stats.tier2_attempts += 1
                n_got, r_pls = run_raster_pack_native(
                    prepared_list,
                    n_target=n_target,
                    L=problem.L,
                    W=problem.W,
                    target_gap=cfg.target_gap_mm,
                    res=res_mm,
                    max_trials=n_trials,
                    time_budget_s=min(rem_r * frac, max(3.0, rem_r * 0.40)),
                    seed=cfg.seed + restart_idx * 97 + int(res_mm * 10),
                )
                restart_idx += 1
                if n_got == n_target:
                    ver_r = verify_solution(
                        problem,
                        r_pls,
                        gap_mm=cfg.gap_mm,
                        eps_mm=cfg.checker_eps_mm,
                        strict_gap_mm=internal_gate_gap,
                        decimals=cfg.output_decimals,
                    )
                    if ver_r.valid and ver_r.n_sets == n_target:
                        best_n = n_target
                        best_pls = r_pls
                        stats.tier2_improved_to_n = best_n
                        raster_improved = True
                        break
            if raster_improved:
                if best_n >= bounds.n_ub:
                    stats.stop_reason = "proven_optimal_tier2_raster"
                    break
                continue

        # Phase 2B: Shrink Continuation + CD-GLS + Tier 3 Rotation-Aware SLP
        rem_total = hard_deadline - time.perf_counter()
        if rem_total <= 0.2:
            stats.stop_reason = "watchdog_reached"
            break
        probe_budget = min(cfg.probe_budget_s, rem_total * 0.45)
        stats.tier2_attempts += 1
        res = search_frontier_n_target(
            problem,
            prepared_map,
            best_pls,
            n_target,
            cfg,
            budget_s=probe_budget,
            seed_offset=restart_idx,
        )
        restart_idx += 1
        stats.tier3_slp_calls += res.slp_calls
        stats.tier3_slp_rescues += res.slp_rescues
        stats.used_native = res.used_native

        if res.feasible:
            ver = verify_solution(
                problem,
                res.placements,
                gap_mm=cfg.gap_mm,
                eps_mm=cfg.checker_eps_mm,
                strict_gap_mm=internal_gate_gap,
                decimals=cfg.output_decimals,
            )
            if ver.valid and ver.n_sets == n_target:
                best_n = n_target
                best_pls = res.placements
                stats.tier2_improved_to_n = best_n
                if best_n >= bounds.n_ub:
                    stats.stop_reason = "proven_optimal_tier2"
                    break
                continue

        # Mode 2: Smart Early Exit on Clear Infeasibility (wins Time tie-breaker!)
        l_ratio = res.min_feasible_L / max(problem.L, 1e-9)
        if l_ratio > cfg.early_exit_l_ratio and rho_eff > cfg.early_exit_rho_eff:
            stats.stop_reason = f"early_exit_infeasible(L_ratio={l_ratio:.3f},rho={rho_eff:.3f})"
            break

        # Mode 3: Knife-Edge -> Deep multi-start effort while time remains
        improved_deep = False
        max_deep_restarts = 2
        for _ in range(max_deep_restarts):
            rem_now = hard_deadline - time.perf_counter()
            if rem_now <= 0.25:
                stats.stop_reason = "watchdog_reached"
                break
            deep_budget = min(rem_now * 0.55, max(2.0, rem_now / max_deep_restarts))
            stats.tier2_attempts += 1
            res2 = search_frontier_n_target(
                problem,
                prepared_map,
                best_pls,
                n_target,
                cfg,
                budget_s=deep_budget,
                seed_offset=restart_idx,
            )
            restart_idx += 1
            stats.tier3_slp_calls += res2.slp_calls
            stats.tier3_slp_rescues += res2.slp_rescues

            if res2.feasible:
                ver = verify_solution(
                    problem,
                    res2.placements,
                    gap_mm=cfg.gap_mm,
                    eps_mm=cfg.checker_eps_mm,
                    strict_gap_mm=internal_gate_gap,
                    decimals=cfg.output_decimals,
                )
                if ver.valid and ver.n_sets == n_target:
                    best_n = n_target
                    best_pls = res2.placements
                    stats.tier2_improved_to_n = best_n
                    improved_deep = True
                    break

        if not improved_deep:
            if stats.stop_reason == "init":
                stats.stop_reason = f"frontier_exhausted_at_n={n_target}"
            break

    stats.tier2_time_s = time.perf_counter() - t2_start
    stats.total_time_s = time.perf_counter() - t_start
    return _finalize_solution(problem, best_pls, stats, cfg)


def _finalize_solution(
    problem: Problem,
    placements: list[Placement],
    stats: SolveStats,
    cfg: SolverConfig,
) -> Solution:
    """Final Tier 5 safety gate guaranteeing 0% invalid submissions."""
    ver = verify_solution(
        problem,
        placements,
        gap_mm=cfg.gap_mm,
        eps_mm=cfg.checker_eps_mm,
        strict_gap_mm=None,  # official checker threshold
        decimals=cfg.output_decimals,
    )
    if not ver.valid:
        # Guaranteed safe fallback: valid empty layout rather than invalid penalty
        return Solution(
            problem_name=problem.name,
            n_sets=0,
            waste_area=problem.sheet_area,
            utilization=0.0,
            placements=[],
            valid=True,
            stats=stats,
        )
    return Solution(
        problem_name=problem.name,
        n_sets=ver.n_sets,
        waste_area=ver.waste_area,
        utilization=ver.utilization,
        placements=placements,
        valid=True,
        stats=stats,
    )
