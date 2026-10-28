#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║  RH56DFTP — Convert SysID results to Isaac Sim actuator config      ║
║                                                                      ║
║  Takes the REAL identified quantities (ωn, ζ, delay) and combines   ║
║  them with your URDF link inertias to produce correct Kp/Kd/        ║
║  armature values for Isaac Sim.                                      ║
║                                                                      ║
║  Why not use Kp/Kd/J directly from the optimizer?                   ║
║  Because the model is degenerate: multiplying Kp, Kd, J by the     ║
║  same factor k doesn't change the response. Only ωn and ζ are      ║
║  physically meaningful and uniquely identified.                      ║
║                                                                      ║
║  ωn = sqrt(Kp/J)              → natural frequency                   ║
║  ζ  = Kd / (2·sqrt(Kp·J))    → damping ratio                       ║
║                                                                      ║
║  Given J_total from your URDF:                                       ║
║  Kp = ωn² · J_total                                                 ║
║  Kd = 2 · ζ · ωn · J_total                                          ║
╚══════════════════════════════════════════════════════════════════════╝

Usage:
  # Edit J_LINK values below from your URDF, then:
  python sysid_to_isaac.py

  # Or pass a JSON with link inertias:
  python sysid_to_isaac.py --urdf-inertias my_inertias.json

  # With custom armature:
  python sysid_to_isaac.py --armature 0.05
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ───────────────────────────────────────────────────────────────────
# Identified parameters (from CMA-ES on real RH56DFTP data)
# These are the REAL physical quantities — uniquely determined.
# ───────────────────────────────────────────────────────────────────

DOF_NAMES = [
    "little_finger", "ring_finger", "middle_finger",
    "index_finger", "thumb_bend", "thumb_rotation",
]

# (omega_n [rad/s], zeta [-], delay [s])
IDENTIFIED = {
    0: (8.17,  0.577, 0.0177),   # little finger
    1: (8.23,  0.591, 0.0191),   # ring finger
    2: (8.31,  0.599, 0.0185),   # middle finger
    3: (8.18,  0.604, 0.0178),   # index finger
    4: (16.18, 0.480, 0.0454),   # thumb bend
    5: (8.79,  0.564, 0.0151),   # thumb rotation
}


# ───────────────────────────────────────────────────────────────────
# URDF link inertias — EDIT THESE from your robot URDF/USD
# ───────────────────────────────────────────────────────────────────
# These are the rotational inertias of each finger link about its
# joint axis, in kg·m². Find them in your URDF under <inertial>.
#
# If your URDF uses <inertia ixx="..." iyy="..." izz="..."/>,
# pick the component corresponding to the joint rotation axis.
#
# Typical values for small finger links: 1e-5 to 1e-3 kg·m²
# ───────────────────────────────────────────────────────────────────

J_LINK = {
    0: 3.423361e-05,   # little finger — from URDF (little_1 + little_2 chain)
    1: 5.117141e-05,   # ring finger
    2: 6.424325e-05,   # middle finger
    3: 4.905149e-05,   # index finger
    4: 1.154382e-04,   # thumb bend (thumb_2 + thumb_3 + thumb_4 chain)
    5: 1.292255e-04,   # thumb rotation (thumb_1 + full thumb chain)
}


# ───────────────────────────────────────────────────────────────────
# Conversion
# ───────────────────────────────────────────────────────────────────

@dataclass
class IsaacActuatorConfig:
    dof:        int
    dof_name:   str
    stiffness:  float     # Kp (N·m/rad)
    damping:    float     # Kd (N·m·s/rad)
    armature:   float     # J_armature (kg·m²) — added to link inertia in sim
    j_link:     float     # from URDF (for reference)
    j_total:    float     # j_link + armature
    omega_n:    float     # identified (rad/s)
    zeta:       float     # identified (-)
    delay_s:    float     # identified (s)
    bandwidth_hz: float


def compute_isaac_params(dof: int, j_link: float,
                          j_armature: float = 0.01) -> IsaacActuatorConfig:
    """
    Compute Isaac Sim actuator parameters from identified ωn/ζ.

    Parameters
    ----------
    dof        : DOF index (0-5)
    j_link     : link inertia from URDF (kg·m²)
    j_armature : reflected motor inertia to add (kg·m²)
                 Tune this if the sim response is too fast/slow.
    """
    omega_n, zeta, delay = IDENTIFIED[dof]
    j_total = j_link + j_armature

    stiffness = omega_n ** 2 * j_total
    damping = 2.0 * zeta * omega_n * j_total

    return IsaacActuatorConfig(
        dof=dof,
        dof_name=DOF_NAMES[dof],
        stiffness=stiffness,
        damping=damping,
        armature=j_armature,
        j_link=j_link,
        j_total=j_total,
        omega_n=omega_n,
        zeta=zeta,
        delay_s=delay,
        bandwidth_hz=omega_n / (2.0 * np.pi),
    )


# ───────────────────────────────────────────────────────────────────
# Output
# ───────────────────────────────────────────────────────────────────

def print_table(configs: list[IsaacActuatorConfig]):
    print(f"\n╔{'═'*78}╗")
    print(f"║  Isaac Sim Actuator Parameters — from SysID + URDF{' '*27}║")
    print(f"╠{'═'*78}╣")
    print(f"║  {'DOF':<18} {'stiffness':>10} {'damping':>10} "
          f"{'armature':>10} {'ωn':>7} {'ζ':>6} {'delay':>8} ║")
    print(f"║  {'':18} {'(Kp)':>10} {'(Kd)':>10} "
          f"{'(kg·m²)':>10} {'(rad/s)':>7} {'':>6} {'(ms)':>8} ║")
    print(f"╠{'─'*78}╣")
    for c in configs:
        print(f"║  {c.dof} {c.dof_name:<15} {c.stiffness:10.6f} "
              f"{c.damping:10.6f} {c.armature:10.6f} "
              f"{c.omega_n:7.2f} {c.zeta:6.3f} {c.delay_s*1000:7.1f} ║")
    print(f"╚{'═'*78}╝")


def export_python(configs: list[IsaacActuatorConfig], path: Path):
    with open(path, "w") as f:
        f.write('"""')
        f.write("\nIsaac Sim actuator config — generated from SysID + URDF inertias.")
        f.write("\n")
        f.write("\nPaste into your robot actuator configuration.")
        f.write("\nDelay must be handled separately (e.g. action delay in RL env).")
        f.write('\n"""\n\n')

        f.write("ACTUATOR_PARAMS = {\n")
        for c in configs:
            f.write(f"    # DOF {c.dof}: {c.dof_name}\n")
            f.write(f"    # ωn={c.omega_n:.2f} rad/s, ζ={c.zeta:.3f}, "
                    f"BW={c.bandwidth_hz:.1f} Hz, delay={c.delay_s*1000:.1f}ms\n")
            f.write(f"    # J_link={c.j_link:.2e}, J_armature={c.armature:.2e}, "
                    f"J_total={c.j_total:.2e}\n")
            f.write(f"    {c.dof}: {{\n")
            f.write(f'        "stiffness": {c.stiffness:.6f},\n')
            f.write(f'        "damping":   {c.damping:.6f},\n')
            f.write(f'        "armature":  {c.armature:.6f},\n')
            f.write(f"    }},\n")
        f.write("}\n\n")

        f.write("# Transport delay per DOF (handle via action_delay in your RL env)\n")
        f.write("ACTION_DELAY = {\n")
        for c in configs:
            f.write(f"    {c.dof}: {c.delay_s:.4f},  # {c.dof_name}\n")
        f.write("}\n\n")

        f.write("# Domain randomization ranges (±percentage)\n")
        f.write("DR_RANGES = {\n")
        for c in configs:
            pct = 30 if c.dof >= 4 else 20  # wider for thumb
            f.write(f"    {c.dof}: {{  # {c.dof_name}\n")
            f.write(f'        "stiffness_range": '
                    f'({c.stiffness*(1-pct/100):.6f}, {c.stiffness*(1+pct/100):.6f}),\n')
            f.write(f'        "damping_range":   '
                    f'({c.damping*(1-pct/100):.6f}, {c.damping*(1+pct/100):.6f}),\n')
            f.write(f'        "armature_range":  '
                    f'({c.armature*(1-pct/100):.6f}, {c.armature*(1+pct/100):.6f}),\n')
            f.write(f"    }},\n")
        f.write("}\n")

    print(f"  📄 {path}")


def export_json(configs: list[IsaacActuatorConfig], path: Path):
    data = {}
    for c in configs:
        data[str(c.dof)] = {
            "dof_name": c.dof_name,
            "stiffness": c.stiffness,
            "damping": c.damping,
            "armature": c.armature,
            "j_link": c.j_link,
            "j_total": c.j_total,
            "omega_n": c.omega_n,
            "zeta": c.zeta,
            "delay_s": c.delay_s,
            "bandwidth_hz": c.bandwidth_hz,
        }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  📄 {path}")


# ───────────────────────────────────────────────────────────────────
# Main
# ───────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Convert SysID results to Isaac Sim config using URDF inertias",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default J_LINK values (edit them in the script first!)
  python sysid_to_isaac.py

  # Pass link inertias as JSON: {"0": 1.2e-4, "1": 1.1e-4, ...}
  python sysid_to_isaac.py --urdf-inertias inertias.json

  # Custom armature value
  python sysid_to_isaac.py --armature 0.05

  # Specify output directory
  python sysid_to_isaac.py -o ./isaac_config
        """,
    )
    p.add_argument("--urdf-inertias", type=str, default=None,
                   help="JSON file with link inertias: {\"0\": 1e-4, ...}")
    p.add_argument("--armature", type=float, default=0.01,
                   help="Reflected motor inertia to add (default: 0.01 kg·m²)")
    p.add_argument("--dofs", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--output", "-o", default="./isaac_config")
    p.add_argument("--identified-json", type=str, default=None,
                   help="Override built-in values with a sysid_results_cmaes.json")
    args = p.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load link inertias
    j_link = dict(J_LINK)
    if args.urdf_inertias:
        with open(args.urdf_inertias) as f:
            loaded = json.load(f)
        for k, v in loaded.items():
            j_link[int(k)] = float(v)
        print(f"  Loaded URDF inertias from {args.urdf_inertias}")

    # Optionally load identified params from JSON
    identified = dict(IDENTIFIED)
    if args.identified_json:
        with open(args.identified_json) as f:
            data = json.load(f)
        for dof_str, d in data.get("dofs", {}).items():
            dof = int(dof_str)
            isa = d.get("isaac_sim", {})
            if "omega_n_rad_s" in isa and "zeta" in isa:
                identified[dof] = (
                    isa["omega_n_rad_s"],
                    isa["zeta"],
                    isa.get("delay_s", 0.02),
                )
        # Update the global IDENTIFIED so compute_isaac_params uses it
        for dof in identified:
            IDENTIFIED[dof] = identified[dof]
        print(f"  Loaded identified params from {args.identified_json}")

    # Compute
    print(f"\n  Armature: {args.armature} kg·m²")
    print(f"  DOFs: {args.dofs}\n")

    configs = []
    for dof in args.dofs:
        jl = j_link.get(dof, 1e-4)
        cfg = compute_isaac_params(dof, jl, j_armature=args.armature)
        configs.append(cfg)

    # Output
    print_table(configs)

    print(f"\n── Exporting to {output_dir}/ ──")
    export_python(configs, output_dir / "isaac_actuator_config.py")
    export_json(configs, output_dir / "isaac_actuator_config.json")

    # Guidance
    print(f"\n── How to use ──")
    print(f"  1. Replace J_LINK values in this script with your URDF inertias")
    print(f"  2. Tune --armature if sim response is too fast (increase) or slow (decrease)")
    print(f"  3. Copy ACTUATOR_PARAMS into your Isaac Sim robot config")
    print(f"  4. Handle delay via action_delay in your RL environment")
    print(f"  5. Use DR_RANGES for domain randomization")


if __name__ == "__main__":
    main()
