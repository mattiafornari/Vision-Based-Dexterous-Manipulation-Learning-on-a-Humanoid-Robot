#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║  RH56DFTP System Identification — Grid Search Optimizer          ║
║                                                                  ║
║  Two-stage grid search: coarse sweep → refined sweep around      ║
║  the best point. Useful as a sanity check against CMA-ES.        ║
╚══════════════════════════════════════════════════════════════════╝

Usage:
  pip install numpy matplotlib

  python sysid_optimize_grid.py \
      --data-dir ./sysid_left_fingers/npz \
      --output ./sysid_results_grid

  # Finer grid (slower but more precise)
  python sysid_optimize_grid.py \
      --data-dir ./sysid_left_fingers/npz \
      --coarse-steps 8 --fine-steps 10 \
      --output ./sysid_results_grid

  # Only main parameters (faster — fixes delay and friction)
  python sysid_optimize_grid.py \
      --data-dir ./sysid_left_fingers/npz \
      --fast \
      --output ./sysid_results_grid
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

from sysid_model import (
    DOF_NAMES, PARAM_NAMES, DEFAULT_BOUNDS, ParamBounds,
    load_sweeps, simulate_actuator, cost_all_sweeps, cost_single_sweep,
    to_isaac_sim, DOFResult, export_results, plot_results, print_summary,
)


def grid_search_full(sweeps: list, dof: int, bounds: ParamBounds,
                      coarse_steps: int = 6, fine_steps: int = 8,
                      fast_mode: bool = False) -> DOFResult:
    """
    Two-stage grid search for a single DOF.

    Stage 1: coarse grid over all (or selected) parameters
    Stage 2: refined grid in a neighborhood around the best coarse point
    """
    lo, hi = bounds.as_array()

    if fast_mode:
        # Fast: grid over Kp, Kd, J only; fix delay=10ms, fc=10
        return grid_search_fast(sweeps, dof, bounds, coarse_steps, fine_steps)

    # ── Stage 1: Coarse grid ──
    print(f"    Stage 1: coarse grid ({coarse_steps}^5 = "
          f"{coarse_steps**5} evaluations)...")

    grids = [np.linspace(lo[i], hi[i], coarse_steps) for i in range(5)]
    best_cost = np.inf
    best_params = None
    n_eval = 0
    t0 = time.time()

    # Progress tracking
    total = coarse_steps ** 5
    report_every = max(1, total // 10)

    for combo in itertools.product(*grids):
        params = np.array(combo)
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        n_eval += 1
        if c < best_cost:
            best_cost = c
            best_params = params.copy()
        if n_eval % report_every == 0:
            pct = 100 * n_eval / total
            print(f"      {pct:5.1f}%  |  best RMSE = {np.sqrt(best_cost):.2f}  "
                  f"({time.time()-t0:.0f}s)")

    elapsed_1 = time.time() - t0
    print(f"    Stage 1 done: {n_eval} evals in {elapsed_1:.1f}s  |  "
          f"best RMSE = {np.sqrt(best_cost):.2f}")
    print(f"    Coarse best: Kp={best_params[0]:.2f} Kd={best_params[1]:.4f} "
          f"J={best_params[2]:.5f} fc={best_params[3]:.1f} "
          f"delay={best_params[4]*1000:.1f}ms")

    # ── Stage 2: Refined grid around coarse best ──
    print(f"    Stage 2: refined grid ({fine_steps}^5 = "
          f"{fine_steps**5} evaluations)...")

    # Neighborhood: ±1 coarse step in each dimension
    coarse_spacing = (hi - lo) / max(1, coarse_steps - 1)
    fine_lo = np.maximum(lo, best_params - coarse_spacing)
    fine_hi = np.minimum(hi, best_params + coarse_spacing)

    fine_grids = [np.linspace(fine_lo[i], fine_hi[i], fine_steps)
                  for i in range(5)]

    t0 = time.time()
    total_fine = fine_steps ** 5
    report_every = max(1, total_fine // 5)
    n_eval_fine = 0

    for combo in itertools.product(*fine_grids):
        params = np.array(combo)
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        n_eval += 1
        n_eval_fine += 1
        if c < best_cost:
            best_cost = c
            best_params = params.copy()
        if n_eval_fine % report_every == 0:
            pct = 100 * n_eval_fine / total_fine
            print(f"      {pct:5.1f}%  |  best RMSE = {np.sqrt(best_cost):.2f}")

    elapsed_2 = time.time() - t0
    print(f"    Stage 2 done: {n_eval_fine} evals in {elapsed_2:.1f}s")

    # Final result
    best_params = bounds.clip(best_params)
    final_cost = cost_all_sweeps(best_params, sweeps, freq_weight=True)

    sweep_costs = {}
    for sw in sweeps:
        sweep_costs[sw.freq_hz] = cost_single_sweep(best_params, sw)

    return DOFResult(
        dof=dof, dof_name=DOF_NAMES[dof], params=best_params,
        cost=final_cost, isaac_sim=to_isaac_sim(best_params, dof),
        sweep_costs=sweep_costs,
    )


def grid_search_fast(sweeps: list, dof: int, bounds: ParamBounds,
                      coarse_steps: int = 6, fine_steps: int = 8) -> DOFResult:
    """
    Fast grid search: only Kp, Kd, J.
    Delay and friction are scanned in a separate 1D pass.
    """
    lo, hi = bounds.as_array()

    # ── Phase A: Fix delay=0.01, fc=10, grid over Kp, Kd, J ──
    fixed_fc = 10.0
    fixed_delay = 0.01

    print(f"    Phase A: Kp × Kd × J grid ({coarse_steps}^3 = "
          f"{coarse_steps**3} evals, fc={fixed_fc}, delay={fixed_delay*1000:.0f}ms)...")

    grids_3 = [
        np.linspace(lo[0], hi[0], coarse_steps),   # Kp
        np.linspace(lo[1], hi[1], coarse_steps),   # Kd
        np.linspace(lo[2], hi[2], coarse_steps),   # J
    ]

    best_cost = np.inf
    best_3 = np.array([lo[0], lo[1], lo[2]])
    t0 = time.time()

    for Kp, Kd, J in itertools.product(*grids_3):
        params = np.array([Kp, Kd, J, fixed_fc, fixed_delay])
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        if c < best_cost:
            best_cost = c
            best_3 = np.array([Kp, Kd, J])

    print(f"    Phase A done ({time.time()-t0:.1f}s): "
          f"Kp={best_3[0]:.2f} Kd={best_3[1]:.4f} J={best_3[2]:.5f}  "
          f"RMSE={np.sqrt(best_cost):.2f}")

    # ── Phase B: Scan fc and delay with fixed Kp, Kd, J ──
    print(f"    Phase B: scanning friction and delay...")

    fc_vals = np.linspace(lo[3], hi[3], coarse_steps * 2)
    delay_vals = np.linspace(lo[4], hi[4], coarse_steps * 2)

    for fc_val in fc_vals:
        for delay_val in delay_vals:
            params = np.array([best_3[0], best_3[1], best_3[2],
                               fc_val, delay_val])
            c = cost_all_sweeps(params, sweeps, freq_weight=True)
            if c < best_cost:
                best_cost = c
                fixed_fc = fc_val
                fixed_delay = delay_val

    print(f"    Phase B done: fc={fixed_fc:.1f} delay={fixed_delay*1000:.1f}ms  "
          f"RMSE={np.sqrt(best_cost):.2f}")

    # ── Phase C: Refined Kp × Kd × J around best ──
    coarse_sp = (hi[:3] - lo[:3]) / max(1, coarse_steps - 1)
    r_lo = np.maximum(lo[:3], best_3 - coarse_sp)
    r_hi = np.minimum(hi[:3], best_3 + coarse_sp)

    print(f"    Phase C: refined Kp × Kd × J ({fine_steps}^3 = "
          f"{fine_steps**3} evals)...")

    fine_grids = [np.linspace(r_lo[i], r_hi[i], fine_steps) for i in range(3)]
    t0 = time.time()

    for Kp, Kd, J in itertools.product(*fine_grids):
        params = np.array([Kp, Kd, J, fixed_fc, fixed_delay])
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        if c < best_cost:
            best_cost = c
            best_3 = np.array([Kp, Kd, J])

    print(f"    Phase C done ({time.time()-t0:.1f}s)")

    # ── Phase D: Final fc + delay refinement ──
    fc_fine = np.linspace(max(lo[3], fixed_fc - 10), min(hi[3], fixed_fc + 10), fine_steps)
    delay_fine = np.linspace(max(lo[4], fixed_delay - 0.005),
                              min(hi[4], fixed_delay + 0.005), fine_steps)

    for fc_val in fc_fine:
        for delay_val in delay_fine:
            params = np.array([best_3[0], best_3[1], best_3[2],
                               fc_val, delay_val])
            c = cost_all_sweeps(params, sweeps, freq_weight=True)
            if c < best_cost:
                best_cost = c
                fixed_fc = fc_val
                fixed_delay = delay_val

    # Assemble final
    best_params = np.array([best_3[0], best_3[1], best_3[2],
                             fixed_fc, fixed_delay])
    best_params = bounds.clip(best_params)
    final_cost = cost_all_sweeps(best_params, sweeps, freq_weight=True)

    sweep_costs = {}
    for sw in sweeps:
        sweep_costs[sw.freq_hz] = cost_single_sweep(best_params, sw)

    return DOFResult(
        dof=dof, dof_name=DOF_NAMES[dof], params=best_params,
        cost=final_cost, isaac_sim=to_isaac_sim(best_params, dof),
        sweep_costs=sweep_costs,
    )


def main():
    parser = argparse.ArgumentParser(
        description="RH56DFTP SysID — Grid Search Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", required=True,
                        help="Path to directory containing .npz sweep files")
    parser.add_argument("--output", "-o", default="./sysid_results_grid",
                        help="Output directory")
    parser.add_argument("--dofs", type=int, nargs="+", default=None,
                        help="DOFs to optimize (default: all found in data)")
    parser.add_argument("--coarse-steps", type=int, default=6,
                        help="Grid points per param in coarse stage (default: 6)")
    parser.add_argument("--fine-steps", type=int, default=8,
                        help="Grid points per param in fine stage (default: 8)")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: grid Kp/Kd/J first, then scan fc/delay")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output)

    # Load data
    print("── Loading sweep data ──")
    sweeps_by_dof = load_sweeps(args.data_dir)
    print(f"  Found {sum(len(v) for v in sweeps_by_dof.values())} sweeps "
          f"across DOFs: {sorted(sweeps_by_dof.keys())}")

    # Select DOFs
    dofs = args.dofs if args.dofs else sorted(sweeps_by_dof.keys())

    # Estimate time
    if args.fast:
        n_per_dof = (args.coarse_steps ** 3 + (args.coarse_steps * 2) ** 2
                     + args.fine_steps ** 3 + args.fine_steps ** 2)
        mode = "FAST"
    else:
        n_per_dof = args.coarse_steps ** 5 + args.fine_steps ** 5
        mode = "FULL"

    total_evals = n_per_dof * len(dofs)
    print(f"\n  Mode: {mode}  |  ~{n_per_dof} evals/DOF  "
          f"|  ~{total_evals} total evaluations")

    # Optimize each DOF
    results: dict[int, DOFResult] = {}
    bounds = DEFAULT_BOUNDS

    for dof in dofs:
        if dof not in sweeps_by_dof:
            print(f"\n  ⚠ No data for DOF {dof} — skipping")
            continue

        sw_list = sweeps_by_dof[dof]
        freqs = [s.freq_hz for s in sw_list]
        print(f"\n{'─'*60}")
        print(f"  DOF {dof} ({DOF_NAMES[dof]})  —  "
              f"{len(sw_list)} sweeps at {freqs} Hz")
        print(f"{'─'*60}")

        t_start = time.time()
        res = grid_search_full(
            sw_list, dof, bounds,
            coarse_steps=args.coarse_steps,
            fine_steps=args.fine_steps,
            fast_mode=args.fast,
        )
        elapsed = time.time() - t_start

        results[dof] = res
        rmse = np.sqrt(res.cost)
        print(f"  ✓ Kp={res.params[0]:.2f}  Kd={res.params[1]:.4f}  "
              f"J={res.params[2]:.5f}  fc={res.params[3]:.1f}  "
              f"delay={res.params[4]*1000:.1f}ms")
        print(f"    RMSE={rmse:.2f} hand units  |  {elapsed:.1f}s")
        print(f"    ωn={res.isaac_sim.omega_n:.1f} rad/s  "
              f"ζ={res.isaac_sim.zeta:.3f}  "
              f"BW≈{res.isaac_sim.bandwidth_hz:.1f} Hz")

    if not results:
        print("\n  No DOFs optimized. Check your data directory.")
        return

    # Summary
    print_summary(results, "Grid Search")

    # Export
    print("\n── Exporting results ──")
    export_results(results, output_dir, method="grid")

    # Plots
    if not args.no_plots:
        print("\n── Generating plots ──")
        plot_results(results, sweeps_by_dof, output_dir, method="grid")

    print(f"\n  Done! Results in: {output_dir}/")


if __name__ == "__main__":
    main()
