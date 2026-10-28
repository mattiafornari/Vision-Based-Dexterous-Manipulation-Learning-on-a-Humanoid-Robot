"""
sysid_model.py — Shared actuator model for RH56DFTP system identification.

Simulates a PD-controlled actuator with:
  - Stiffness (Kp): position gain
  - Damping (Kd): velocity gain
  - Inertia (J): total effective rotational inertia (link + armature)
  - Coulomb friction (fc): constant opposing torque
  - Transport delay (delay_s): communication + processing latency

Uses numba JIT for ~100x speedup over pure Python.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ── Try numba, fall back to a pure-numpy fast path ──
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        """Dummy decorator when numba is not installed."""
        def wrapper(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return wrapper

# ───────────────────────────────────────────────────────────────────
# Constants
# ───────────────────────────────────────────────────────────────────

DOF_NAMES = [
    "little_finger", "ring_finger", "middle_finger",
    "index_finger", "thumb_bend", "thumb_rotation",
]

DOF_ANGLE_RANGES_DEG = {
    0: (20.0, 176.0), 1: (20.0, 176.0), 2: (20.0, 176.0),
    3: (20.0, 176.0), 4: (-13.0, 70.0), 5: (90.0, 165.0),
}

def angle_range_rad(dof: int) -> float:
    lo, hi = DOF_ANGLE_RANGES_DEG[dof]
    return np.deg2rad(hi - lo)

PARAM_NAMES = ["Kp", "Kd", "J", "fc", "delay_s"]

# ───────────────────────────────────────────────────────────────────
# Parameter bounds
# ───────────────────────────────────────────────────────────────────

@dataclass
class ParamBounds:
    Kp:      tuple[float, float] = (0.5,   500.0)    # era 200
    Kd:      tuple[float, float] = (0.005,  50.0)    # era 20
    J:       tuple[float, float] = (0.0005,  10.0)   # era 2
    fc:      tuple[float, float] = (0.0,    150.0)   # era 80
    delay_s: tuple[float, float] = (0.0,     0.10)   # era 0.06

    def as_array(self):
        lo = np.array([self.Kp[0], self.Kd[0], self.J[0], self.fc[0], self.delay_s[0]])
        hi = np.array([self.Kp[1], self.Kd[1], self.J[1], self.fc[1], self.delay_s[1]])
        return lo, hi

    def initial_guess(self):
        lo, hi = self.as_array()
        return (lo + hi) / 2

    def clip(self, x):
        lo, hi = self.as_array()
        return np.clip(x, lo, hi)

DEFAULT_BOUNDS = ParamBounds()

# ───────────────────────────────────────────────────────────────────
# Data loading
# ───────────────────────────────────────────────────────────────────

@dataclass
class Sweep:
    dof:       int
    freq_hz:   float
    t:         np.ndarray
    cmd:       np.ndarray
    actual:    np.ndarray
    forces:    Optional[np.ndarray] = None
    currents:  Optional[np.ndarray] = None


def load_sweeps(npz_dir) -> dict:
    npz_dir = Path(npz_dir)
    if not npz_dir.exists():
        raise FileNotFoundError(f"Directory not found: {npz_dir}")
    sweeps = {}
    for fpath in sorted(npz_dir.glob("*.npz")):
        data = np.load(fpath, allow_pickle=True)
        dof = int(data["dof"])
        freq = float(data["freq_hz"])
        t = data["t"].astype(np.float64)
        cmd = data["cmd_angle"].astype(np.float64)
        angle_act = data["angle_act"].astype(np.float64)
        actual = angle_act[:, dof] if angle_act.ndim == 2 else angle_act
        forces = None
        currents = None
        if "force_act" in data:
            fa = data["force_act"].astype(np.float64)
            forces = fa[:, dof] if fa.ndim == 2 else fa
        if "current_act" in data:
            ca = data["current_act"].astype(np.float64)
            currents = ca[:, dof] if ca.ndim == 2 else ca
        sweep = Sweep(dof=dof, freq_hz=freq, t=t, cmd=cmd,
                      actual=actual, forces=forces, currents=currents)
        sweeps.setdefault(dof, []).append(sweep)
    for dof in sweeps:
        sweeps[dof].sort(key=lambda s: s.freq_hz)
    return sweeps


# ───────────────────────────────────────────────────────────────────
# Actuator simulation — numba-accelerated core
# ───────────────────────────────────────────────────────────────────

@njit(cache=True)
def _simulate_core(t, cmd, Kp, Kd, J, fc, delay_samples, q0):
    """
    Inner simulation loop — compiled with numba for speed.
    Semi-implicit Euler with adaptive sub-stepping.
    """
    N = len(t)
    q_sim = np.empty(N)
    q = q0
    v = 0.0
    q_sim[0] = q
    v_max = 2000.0

    for i in range(1, N):
        dt = t[i] - t[i - 1]
        if dt <= 0.0:
            q_sim[i] = q
            continue

        # Delayed command
        j = i - delay_samples
        if j < 0:
            j = 0
        cmd_d = cmd[j]

        # Sub-stepping for stability
        dt_crit = 0.5 * min(2.0 * (J / Kp) ** 0.5, 2.0 * J / Kd)
        n_sub = int(dt / dt_crit) + 1
        if n_sub > 20:
            n_sub = 20
        dt_sub = dt / n_sub

        for _ in range(n_sub):
            torque = Kp * (cmd_d - q) - Kd * v

            # Coulomb friction
            if v > 1e-3:
                torque -= fc
            elif v < -1e-3:
                torque += fc
            else:
                if torque > fc:
                    torque -= fc
                elif torque < -fc:
                    torque += fc
                else:
                    torque = 0.0

            a = torque / J
            v = v + a * dt_sub
            if v > v_max:
                v = v_max
            elif v < -v_max:
                v = -v_max
            q = q + v * dt_sub
            if q > 1000.0:
                q = 1000.0
                v = 0.0
            elif q < 0.0:
                q = 0.0
                v = 0.0

        q_sim[i] = q

    return q_sim


def simulate_actuator(t, cmd, params, q0=None):
    """Simulate PD actuator. Uses numba if available."""
    Kp, Kd, J, fc, delay_s = params
    Kp = max(Kp, 1e-6)
    Kd = max(Kd, 1e-6)
    J = max(J, 1e-6)
    fc = max(fc, 0.0)
    delay_s = max(delay_s, 0.0)

    dt_med = float(np.median(np.diff(t)))
    delay_samples = int(round(delay_s / dt_med))

    if q0 is None:
        q0 = float(cmd[0])
    else:
        q0 = float(q0)

    return _simulate_core(t, cmd, Kp, Kd, J, fc, delay_samples, q0)


# ───────────────────────────────────────────────────────────────────
# Cost function
# ───────────────────────────────────────────────────────────────────

def cost_single_sweep(params, sweep):
    q_sim = simulate_actuator(sweep.t, sweep.cmd, params, q0=sweep.actual[0])
    return float(np.mean((q_sim - sweep.actual) ** 2))


def cost_all_sweeps(params, sweeps, freq_weight=True):
    total = 0.0
    wsum = 0.0
    for sw in sweeps:
        w = sw.freq_hz if freq_weight else 1.0
        total += w * cost_single_sweep(params, sw)
        wsum += w
    return total / max(wsum, 1e-12)


# ───────────────────────────────────────────────────────────────────
# Isaac Sim conversion
# ───────────────────────────────────────────────────────────────────

@dataclass
class IsaacSimParams:
    stiffness: float
    damping: float
    armature: float
    friction: float
    delay_s: float
    omega_n: float = 0.0
    zeta: float = 0.0
    bandwidth_hz: float = 0.0

def to_isaac_sim(params, dof):
    Kp, Kd, J, fc, delay_s = params
    alpha = angle_range_rad(dof) / 1000.0
    omega_n = np.sqrt(Kp / J)
    zeta = Kd / (2.0 * np.sqrt(Kp * J))
    return IsaacSimParams(
        stiffness=Kp, damping=Kd, armature=J,
        friction=fc * alpha, delay_s=delay_s,
        omega_n=omega_n, zeta=zeta,
        bandwidth_hz=omega_n / (2.0 * np.pi),
    )


# ───────────────────────────────────────────────────────────────────
# Results export
# ───────────────────────────────────────────────────────────────────

@dataclass
class DOFResult:
    dof: int
    dof_name: str
    params: np.ndarray
    cost: float
    isaac_sim: IsaacSimParams
    sweep_costs: dict = field(default_factory=dict)


def export_results(results, output_dir, method="cmaes"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    export = {"method": method, "param_names": PARAM_NAMES, "dofs": {}}
    for dof, res in sorted(results.items()):
        export["dofs"][str(dof)] = {
            "dof_name": res.dof_name,
            "params": {n: float(v) for n, v in zip(PARAM_NAMES, res.params)},
            "cost_mse": float(res.cost),
            "per_frequency_mse": {f"{f:.2f}Hz": float(c) for f, c in res.sweep_costs.items()},
            "isaac_sim": {
                "stiffness": res.isaac_sim.stiffness,
                "damping": res.isaac_sim.damping,
                "armature": res.isaac_sim.armature,
                "friction": res.isaac_sim.friction,
                "omega_n_rad_s": res.isaac_sim.omega_n,
                "zeta": res.isaac_sim.zeta,
                "bandwidth_hz": res.isaac_sim.bandwidth_hz,
                "delay_s": res.isaac_sim.delay_s,
            },
        }
    json_path = output_dir / f"sysid_results_{method}.json"
    with open(json_path, "w") as f:
        json.dump(export, f, indent=2)
    print(f"\n  📄 {json_path}")

    snippet_path = output_dir / f"isaac_sim_actuator_config_{method}.py"
    with open(snippet_path, "w") as f:
        f.write('"""Isaac Sim actuator parameters — paste into your robot config."""\n\n')
        f.write(f"# Method: {method}\n")
        f.write("# armature = J_identified. Subtract URDF link inertia if needed.\n\n")
        f.write("ACTUATOR_PARAMS = {\n")
        for dof, res in sorted(results.items()):
            isa = res.isaac_sim
            f.write(f"    # DOF {dof}: {res.dof_name}  "
                    f"(wn={isa.omega_n:.1f} rad/s, zeta={isa.zeta:.3f}, "
                    f"BW={isa.bandwidth_hz:.1f} Hz)\n")
            f.write(f"    {dof}: {{\n")
            f.write(f'        "stiffness": {isa.stiffness:.4f},\n')
            f.write(f'        "damping":   {isa.damping:.4f},\n')
            f.write(f'        "armature":  {isa.armature:.6f},\n')
            f.write(f'        "friction":  {isa.friction:.6f},\n')
            f.write(f"    }},\n")
        f.write("}\n")
    print(f"  📄 {snippet_path}")
    return json_path


# ───────────────────────────────────────────────────────────────────
# Plotting
# ───────────────────────────────────────────────────────────────────

def plot_results(results, sweeps_by_dof, output_dir, method="cmaes"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip] matplotlib not installed")
        return
    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for dof, res in sorted(results.items()):
        if dof not in sweeps_by_dof:
            continue
        sw_list = sweeps_by_dof[dof]
        n = len(sw_list)
        fig, axes = plt.subplots(n, 2, figsize=(14, 3.5 * n),
                                  squeeze=False, constrained_layout=True)
        fig.suptitle(
            f"DOF {dof} — {DOF_NAMES[dof]}  |  {method.upper()}  |  "
            f"Kp={res.params[0]:.2f}  Kd={res.params[1]:.3f}  "
            f"J={res.params[2]:.4f}  fc={res.params[3]:.1f}  "
            f"delay={res.params[4]*1000:.1f}ms", fontsize=11, fontweight="bold")

        for row, sw in enumerate(sw_list):
            q_sim = simulate_actuator(sw.t, sw.cmd, res.params, q0=sw.actual[0])
            rmse = np.sqrt(np.mean((q_sim - sw.actual) ** 2))
            ax = axes[row, 0]
            ax.plot(sw.t, sw.cmd, "b-", lw=0.7, alpha=0.5, label="commanded")
            ax.plot(sw.t, sw.actual, "r-", lw=1.0, label="real")
            ax.plot(sw.t, q_sim, "g--", lw=1.0, label="simulated")
            ax.set_ylabel("Angle (units)")
            ax.set_title(f"freq={sw.freq_hz:.2f}Hz  RMSE={rmse:.1f}")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.3)

            ax = axes[row, 1]
            ax.plot(sw.t, sw.cmd - sw.actual, "r-", lw=0.7, alpha=0.7, label="real err")
            ax.plot(sw.t, sw.cmd - q_sim, "g--", lw=0.7, alpha=0.7, label="sim err")
            ax.axhline(0, color="gray", ls="--", lw=0.5)
            ax.set_ylabel("cmd − actual")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        fpath = plot_dir / f"dof{dof}_{DOF_NAMES[dof]}_{method}.png"
        fig.savefig(fpath, dpi=150)
        plt.close(fig)
        print(f"  📊 {fpath}")


def print_summary(results, method):
    print(f"\n╔{'═'*70}╗")
    print(f"║  System Identification Results — {method.upper():<36} ║")
    print(f"╠{'═'*70}╣")
    print(f"║  {'DOF':<20} {'Kp':>8} {'Kd':>8} {'J':>8} "
          f"{'fc':>6} {'delay':>7} {'RMSE':>7} ║")
    print(f"╠{'─'*70}╣")
    for dof, res in sorted(results.items()):
        Kp, Kd, J, fc, dl = res.params
        rmse = np.sqrt(res.cost)
        print(f"║  {dof} {DOF_NAMES[dof]:<17} {Kp:8.2f} {Kd:8.4f} "
              f"{J:8.5f} {fc:6.1f} {dl*1000:6.1f}ms {rmse:6.1f} ║")
    print(f"╚{'═'*70}╝")
