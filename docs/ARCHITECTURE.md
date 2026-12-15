# Hybrid SOTA 5-Tier Architecture

## Module Map
- `nesting_solver.py`: Thin CLI entrypoint (`input_json output_json [--time-limit 120]`).
- `solver/config.py`: Central tuning knobs (`target_gap_mm = 1.00001`, `hard_deadline_s = 112.0`).
- `solver/models.py`: Typed dataclasses (`PieceSpec`, `Problem`, `Placement`, `Solution`, `SolveStats`).
- `solver/io_json.py`: JSON parser and 10-decimal high-precision serializer.
- `solver/tier0_geometry.py`: Exact Float64 geometry, OBB, concave pocket detection, Local Float32 SDF.
- `solver/tier0_bounds.py`: Provably valid upper bounds (`n_UB_area`, `n_UB_fit`, `n_UB_inscribed`).
- `solver/tier1_init.py`: Fast Periodic Super-Tile + Interlocking Pitch + Ribbon + True-Shape BLF.
- `solver/tier2_cdgls.py`: Shrink Continuation + CD-GLS (C++20 native via `native_bridge.py` + NumPy fallback).
- `solver/tier3_slp.py`: Rotation-Aware Sequential LP (SciPy HiGHS).
- `solver/tier4_controller.py`: Adaptive 3-mode anytime scheduler + hard watchdog.
- `solver/tier5_verifier.py`: 1-to-1 official checker replica.
- `native/`: Zero-dependency C++20 shared library (`sdf_grid.hpp`, `exact_geom.hpp`, `cdgls_engine.hpp`, `bindings.cpp`).
