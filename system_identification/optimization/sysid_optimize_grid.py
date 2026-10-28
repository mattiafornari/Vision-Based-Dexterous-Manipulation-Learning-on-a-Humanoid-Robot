#!/usr/bin/env python3
"""
RH56DFTP System Identification — Grid Search Optimizer

Two strategies:
  --fast   (default): grid Kp×Kd×J, then scan fc+delay separately  (~20s/DOF)
  --full            : full 5D grid, coarse then refined             (~5min/DOF)

Usage:
  pip install numba numpy matplotlib

  python sysid_optimize_grid.py \
      --data-dir ./sysid_left_fingers/npz \
      --output ./results_grid

  python sysid_optimize_grid.py \
      --data-dir ./sysid_left_fingers/npz \
      --full --coarse-steps 6 --fine-steps 7 \
      --output ./results_grid_full
"""
from __future__ import annotations
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sysid_model import (
    DOF_NAMES, PARAM_NAMES, DEFAULT_BOUNDS, ParamBounds,
    load_sweeps, simulate_actuator, cost_all_sweeps, cost_single_sweep,
    to_isaac_sim, DOFResult, export_results, plot_results, print_summary,
)


def warmup_numba(sweeps):
    sw = sweeps[0]
    p = DEFAULT_BOUNDS.initial_guess()
    _ = simulate_actuator(sw.t[:10], sw.cmd[:10], p, q0=sw.actual[0])


def grid_search_fast(sweeps, dof, bounds, steps_3d=8, steps_1d=12):
    """Fast: grid Kp×Kd×J, then sweep fc and delay separately."""
    lo, hi = bounds.as_array()

    # Phase A: Kp × Kd × J
    fixed_fc, fixed_delay = 10.0, 0.01
    g = [np.linspace(lo[i], hi[i], steps_3d) for i in range(3)]
    total_a = steps_3d ** 3
    print(f"    Phase A: Kp×Kd×J ({total_a} evals)...", end=" ", flush=True)
    t0 = time.time()

    best_cost = np.inf
    best_3 = np.array([lo[0], lo[1], lo[2]])

    for Kp, Kd, J in itertools.product(*g):
        c = cost_all_sweeps(np.array([Kp, Kd, J, fixed_fc, fixed_delay]),
                            sweeps, freq_weight=True)
        if c < best_cost:
            best_cost = c
            best_3[:] = [Kp, Kd, J]

    print(f"done ({time.time()-t0:.1f}s)  RMSE={np.sqrt(best_cost):.2f}")

    # Phase B: scan fc and delay
    fc_vals = np.linspace(lo[3], hi[3], steps_1d)
    dl_vals = np.linspace(lo[4], hi[4], steps_1d)
    print(f"    Phase B: fc×delay ({steps_1d**2} evals)...", end=" ", flush=True)
    t0 = time.time()

    for fc_v in fc_vals:
        for dl_v in dl_vals:
            c = cost_all_sweeps(np.array([best_3[0], best_3[1], best_3[2],
                                          fc_v, dl_v]),
                                sweeps, freq_weight=True)
            if c < best_cost:
                best_cost = c
                fixed_fc, fixed_delay = fc_v, dl_v

    print(f"done ({time.time()-t0:.1f}s)  fc={fixed_fc:.1f} delay={fixed_delay*1000:.1f}ms")

    # Phase C: refined Kp × Kd × J
    sp = (hi[:3] - lo[:3]) / max(1, steps_3d - 1)
    r_lo = np.maximum(lo[:3], best_3 - sp)
    r_hi = np.minimum(hi[:3], best_3 + sp)
    fg = [np.linspace(r_lo[i], r_hi[i], steps_3d) for i in range(3)]
    print(f"    Phase C: refined Kp×Kd×J ({steps_3d**3} evals)...", end=" ", flush=True)
    t0 = time.time()

    for Kp, Kd, J in itertools.product(*fg):
        c = cost_all_sweeps(np.array([Kp, Kd, J, fixed_fc, fixed_delay]),
                            sweeps, freq_weight=True)
        if c < best_cost:
            best_cost = c
            best_3[:] = [Kp, Kd, J]

    print(f"done ({time.time()-t0:.1f}s)  RMSE={np.sqrt(best_cost):.2f}")

    # Phase D: refine fc + delay
    fc_f = np.linspace(max(lo[3], fixed_fc - 10), min(hi[3], fixed_fc + 10), steps_1d)
    dl_f = np.linspace(max(lo[4], fixed_delay - 0.005),
                        min(hi[4], fixed_delay + 0.005), steps_1d)
    for fc_v in fc_f:
        for dl_v in dl_f:
            c = cost_all_sweeps(np.array([best_3[0], best_3[1], best_3[2],
                                          fc_v, dl_v]),
                                sweeps, freq_weight=True)
            if c < best_cost:
                best_cost = c
                fixed_fc, fixed_delay = fc_v, dl_v

    best = bounds.clip(np.array([best_3[0], best_3[1], best_3[2],
                                  fixed_fc, fixed_delay]))
    fc = cost_all_sweeps(best, sweeps, freq_weight=True)
    sc = {sw.freq_hz: cost_single_sweep(best, sw) for sw in sweeps}

    return DOFResult(dof=dof, dof_name=DOF_NAMES[dof], params=best,
                     cost=fc, isaac_sim=to_isaac_sim(best, dof), sweep_costs=sc)


def grid_search_full(sweeps, dof, bounds, coarse_steps=5, fine_steps=6):
    """Full 5D grid: coarse → refined."""
    lo, hi = bounds.as_array()

    # Stage 1: coarse
    grids = [np.linspace(lo[i], hi[i], coarse_steps) for i in range(5)]
    total = coarse_steps ** 5
    print(f"    Stage 1: coarse ({total} evals)...")
    t0 = time.time()
    best_cost = np.inf
    best_params = bounds.initial_guess()
    n = 0
    rpt = max(1, total // 5)

    for combo in itertools.product(*grids):
        params = np.array(combo)
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        n += 1
        if c < best_cost:
            best_cost = c
            best_params = params.copy()
        if n % rpt == 0:
            print(f"      {100*n/total:.0f}%  RMSE={np.sqrt(best_cost):.2f}  "
                  f"({time.time()-t0:.0f}s)")

    print(f"    Stage 1 done ({time.time()-t0:.1f}s)  RMSE={np.sqrt(best_cost):.2f}")

    # Stage 2: refined
    sp = (hi - lo) / max(1, coarse_steps - 1)
    f_lo = np.maximum(lo, best_params - sp)
    f_hi = np.minimum(hi, best_params + sp)
    fgrids = [np.linspace(f_lo[i], f_hi[i], fine_steps) for i in range(5)]
    total2 = fine_steps ** 5
    print(f"    Stage 2: refined ({total2} evals)...")
    t0 = time.time()

    for combo in itertools.product(*fgrids):
        params = np.array(combo)
        c = cost_all_sweeps(params, sweeps, freq_weight=True)
        if c < best_cost:
            best_cost = c
            best_params = params.copy()

    print(f"    Stage 2 done ({time.time()-t0:.1f}s)")

    best_params = bounds.clip(best_params)
    fc = cost_all_sweeps(best_params, sweeps, freq_weight=True)
    sc = {sw.freq_hz: cost_single_sweep(best_params, sw) for sw in sweeps}
    return DOFResult(dof=dof, dof_name=DOF_NAMES[dof], params=best_params,
                     cost=fc, isaac_sim=to_isaac_sim(best_params, dof), sweep_costs=sc)


def main():
    p = argparse.ArgumentParser(description="RH56DFTP SysID — Grid Search")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", "-o", default="./results_grid")
    p.add_argument("--dofs", type=int, nargs="+", default=None)
    p.add_argument("--full", action="store_true",
                   help="Full 5D grid (slower). Default is fast 3D+1D mode.")
    p.add_argument("--coarse-steps", type=int, default=6)
    p.add_argument("--fine-steps", type=int, default=7)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    print("── Loading sweep data ──")
    sbd = load_sweeps(args.data_dir)
    print(f"  Found {sum(len(v) for v in sbd.values())} sweeps "
          f"across DOFs: {sorted(sbd.keys())}")

    first_sweeps = next(iter(sbd.values()))
    print("  Compiling simulation (numba JIT)...", end=" ", flush=True)
    warmup_numba(first_sweeps)
    print("done")

    dofs = args.dofs or sorted(sbd.keys())
    results = {}
    bounds = DEFAULT_BOUNDS

    for dof in dofs:
        if dof not in sbd:
            print(f"\n  ⚠ No data for DOF {dof}")
            continue
        sw = sbd[dof]
        freqs = [s.freq_hz for s in sw]
        print(f"\n{'─'*60}")
        print(f"  DOF {dof} ({DOF_NAMES[dof]}) — {len(sw)} sweeps at {freqs} Hz")
        print(f"{'─'*60}")

        t0 = time.time()
        if args.full:
            res = grid_search_full(sw, dof, bounds,
                                    coarse_steps=args.coarse_steps,
                                    fine_steps=args.fine_steps)
        else:
            res = grid_search_fast(sw, dof, bounds)
        elapsed = time.time() - t0

        results[dof] = res
        rmse = np.sqrt(res.cost)
        print(f"  ✓ Kp={res.params[0]:.2f}  Kd={res.params[1]:.4f}  "
              f"J={res.params[2]:.5f}  fc={res.params[3]:.1f}  "
              f"delay={res.params[4]*1000:.1f}ms")
        print(f"    RMSE={rmse:.2f}  |  {elapsed:.1f}s")

    if not results:
        print("  No DOFs optimized.")
        return

    print_summary(results, "Grid Search")
    print("\n── Exporting ──")
    export_results(results, Path(args.output), method="grid")
    if not args.no_plots:
        print("\n── Plots ──")
        plot_results(results, sbd, Path(args.output), method="grid")
    print(f"\n  Done! → {args.output}/")

if __name__ == "__main__":
    main()
