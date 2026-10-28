#!/usr/bin/env python3
"""
RH56DFTP System Identification — CMA-ES Optimizer

Usage:
  pip install cma numba numpy matplotlib

  python sysid_optimize_cmaes.py \
      --data-dir ./sysid_left_fingers/npz \
      --output ./results_cmaes
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

# ── Fix import: add script directory to path ──
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sysid_model import (
    DOF_NAMES, PARAM_NAMES, DEFAULT_BOUNDS, ParamBounds,
    load_sweeps, simulate_actuator, cost_all_sweeps, cost_single_sweep,
    to_isaac_sim, DOFResult, export_results, plot_results, print_summary,
)


def warmup_numba(sweeps):
    """Run one dummy simulation to trigger numba JIT compilation."""
    sw = sweeps[0]
    p = DEFAULT_BOUNDS.initial_guess()
    _ = simulate_actuator(sw.t[:10], sw.cmd[:10], p, q0=sw.actual[0])


def optimize_dof_cmaes(sweeps, dof, bounds,
                        max_evals=2000, popsize=14, sigma0=0.3,
                        seed=42, restarts=1):
    try:
        import cma
    except ImportError:
        print("  ⚠ 'cma' not installed — falling back to scipy")
        return optimize_dof_scipy(sweeps, dof, bounds, max_evals)

    lo, hi = bounds.as_array()

    def to_unit(x):   return (x - lo) / (hi - lo)
    def from_unit(u): return lo + u * (hi - lo)

    def objective(u):
        u_c = np.clip(u, 0, 1)
        x = from_unit(u_c)
        pen = 1e6 * np.sum(np.maximum(0, -u)**2 + np.maximum(0, u - 1)**2)
        return cost_all_sweeps(x, sweeps, freq_weight=True) + pen

    best_cost = np.inf
    best_params = bounds.initial_guess()

    opts = {"bounds": [0, 1], "maxfevals": max_evals, "popsize": popsize,
            "seed": seed, "verbose": -1, "tolfun": 1e-6, "tolx": 1e-8}

    for restart in range(restarts + 1):
        if restart > 0:
            opts["popsize"] = popsize * (2 ** restart)
            opts["seed"] = seed + restart * 1000

        x0 = np.random.RandomState(seed + restart).uniform(0.15, 0.85, len(lo))
        try:
            es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
            gen = 0
            while not es.stop():
                sols = es.ask()
                fits = [objective(s) for s in sols]
                es.tell(sols, fits)
                gen += 1
                if gen % 20 == 0:
                    print(f"    gen {gen:>4}  best RMSE = {np.sqrt(min(fits)):.2f}")

            if es.result.fbest < best_cost:
                best_cost = es.result.fbest
                best_params = from_unit(np.clip(es.result.xbest, 0, 1))
        except Exception as e:
            print(f"    ⚠ restart {restart} failed: {e}")

    best_params = bounds.clip(best_params)
    final_cost = cost_all_sweeps(best_params, sweeps, freq_weight=True)
    sweep_costs = {sw.freq_hz: cost_single_sweep(best_params, sw) for sw in sweeps}

    return DOFResult(dof=dof, dof_name=DOF_NAMES[dof], params=best_params,
                     cost=final_cost, isaac_sim=to_isaac_sim(best_params, dof),
                     sweep_costs=sweep_costs)


def optimize_dof_scipy(sweeps, dof, bounds, max_evals=2000):
    from scipy.optimize import differential_evolution
    lo, hi = bounds.as_array()

    def objective(x):
        return cost_all_sweeps(x, sweeps, freq_weight=True)

    result = differential_evolution(objective, list(zip(lo, hi)),
                                     maxiter=max_evals // 15,
                                     seed=42, tol=1e-6, polish=True)
    best = bounds.clip(result.x)
    fc = cost_all_sweeps(best, sweeps, freq_weight=True)
    sc = {sw.freq_hz: cost_single_sweep(best, sw) for sw in sweeps}
    return DOFResult(dof=dof, dof_name=DOF_NAMES[dof], params=best,
                     cost=fc, isaac_sim=to_isaac_sim(best, dof), sweep_costs=sc)


def main():
    p = argparse.ArgumentParser(description="RH56DFTP SysID — CMA-ES")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", "-o", default="./results_cmaes")
    p.add_argument("--dofs", type=int, nargs="+", default=None)
    p.add_argument("--max-evals", type=int, default=2000)
    p.add_argument("--popsize", type=int, default=14)
    p.add_argument("--restarts", type=int, default=1)
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    print("── Loading sweep data ──")
    sbd = load_sweeps(args.data_dir)
    print(f"  Found {sum(len(v) for v in sbd.values())} sweeps "
          f"across DOFs: {sorted(sbd.keys())}")

    # Warm up numba JIT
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
        res = optimize_dof_cmaes(sw, dof, bounds, max_evals=args.max_evals,
                                  popsize=args.popsize, restarts=args.restarts)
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

    print_summary(results, "CMA-ES")
    print("\n── Exporting ──")
    export_results(results, Path(args.output), method="cmaes")
    if not args.no_plots:
        print("\n── Plots ──")
        plot_results(results, sbd, Path(args.output), method="cmaes")
    print(f"\n  Done! → {args.output}/")

if __name__ == "__main__":
    main()
