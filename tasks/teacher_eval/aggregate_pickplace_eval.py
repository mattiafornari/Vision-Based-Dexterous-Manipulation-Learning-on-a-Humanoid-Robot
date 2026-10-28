#!/usr/bin/env python3
"""
aggregate_pickplace_eval.py — aggrega i JSON prodotti da più run di
`eval_teacher_pickplace.py` (uno per seed) in un report multi-seed,
seguendo la raccomandazione AGILE di ≥5 seed indipendenti prima di
dichiarare un numero di robustezza in tesi.

USO
---
    python aggregate_pickplace_eval.py \
        --glob "logs/rsl_rl/g1_pickplace_teacher_v28/*/pickplace_metrics_seed*.json" \
        --out  logs/rsl_rl/g1_pickplace_teacher_v28/pickplace_multiseed_report.json \
        --flag_variance_threshold 0.20

Non richiede Isaac Sim / torch — puro Python standard library + statistics,
puoi girarlo anche fuori dal container di training (es. sul laptop).
"""

from __future__ import annotations

import argparse
import glob as globmod
import json
import statistics


# Metriche scalari da aggregare across-seed (path punteggiato dentro il JSON)
SCALAR_METRICS = [
    "phase_success_rate.near",
    "phase_success_rate.touch",
    "phase_success_rate.thumb_grasp",
    "phase_success_rate.lift",
    "phase_success_rate.release",
    "phase_success_rate.success",
    "lift_sustained_2s_rate",
    "dropped_after_lift_rate",
    "cycle_time_s.mean",
    "grip_at_liftoff.mean",
    "grasp_slip_m.mean",
    "min_tip_sdf_m.mean",
    "action_rate_rms",
    "action_accel_rms",
    "motion_quality.arm.joint_jerk_rms",
    "motion_quality.arm.joint_accel_rms",
    "motion_quality.arm.limit_violation_rate",
    "motion_quality.hand.joint_jerk_rms",
    "motion_quality.hand.joint_accel_rms",
    "motion_quality.hand.limit_violation_rate",
]


def _get(d: dict, dotted_path: str):
    cur = d
    for k in dotted_path.split("."):
        if cur is None or k not in cur:
            return None
        cur = cur[k]
    return cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="glob dei JSON per-seed da aggregare")
    ap.add_argument("--out", required=True, help="path del report JSON aggregato")
    ap.add_argument(
        "--flag_variance_threshold", type=float, default=0.20,
        help="soglia std/|mean| oltre la quale una metrica è segnalata come "
             "'fragile' (AGILE: alta varianza tra seed = reward/curriculum fragile).",
    )
    args = ap.parse_args()

    files = sorted(globmod.glob(args.glob))
    if not files:
        raise SystemExit(f"Nessun file trovato per il pattern: {args.glob}")
    if len(files) < 5:
        print(f"[WARN] Solo {len(files)} seed trovati (< 5 raccomandati da AGILE per "
              f"dichiarare robustezza) — procedo comunque, ma segnala questo limite in tesi.")

    per_seed = []
    for fp in files:
        with open(fp) as f:
            per_seed.append({"file": fp, "data": json.load(f)})

    n_seeds = len(per_seed)
    aggregated = {}
    flagged = []

    for metric in SCALAR_METRICS:
        vals = [_get(s["data"], metric) for s in per_seed]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        mean = statistics.fmean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        # Per metriche a media ~0 (es. limit_violation_rate quando nessun seed
        # viola i limiti) lo std/|mean| relativo esplode senza informare: in
        # quel caso il flag si basa sullo std assoluto, non sul rapporto.
        near_zero_mean = abs(mean) < 1e-9
        rel = (std / abs(mean)) if not near_zero_mean else 0.0
        aggregated[metric] = {
            "mean": mean, "std": std, "n_seeds": len(vals),
            "per_seed": vals, "relative_std": rel if not near_zero_mean else None,
        }
        is_flagged = (
            (not near_zero_mean and rel > args.flag_variance_threshold)
            or (near_zero_mean and std > 1e-6)
        )
        if is_flagged:
            flagged.append((metric, rel if not near_zero_mean else std))

    report = {
        "n_seeds": n_seeds,
        "seed_files": [s["file"] for s in per_seed],
        "metrics": aggregated,
        "high_variance_flags": [
            {"metric": m, "relative_std": r} for m, r in sorted(flagged, key=lambda x: -x[1])
        ],
    }

    print("\n" + "=" * 70)
    print(f"MULTI-SEED REPORT — {n_seeds} seed")
    print("=" * 70)
    for metric, stats in aggregated.items():
        rel = stats["relative_std"]
        is_flagged = (rel is not None and rel > args.flag_variance_threshold) or (
            rel is None and stats["std"] > 1e-6
        )
        flag = "  <-- ALTA VARIANZA" if is_flagged else ""
        print(f"{metric:<42} {stats['mean']:8.4f} ± {stats['std']:.4f}{flag}")
    if flagged:
        print("\nMetriche con varianza tra seed elevata (possibile reward/curriculum fragile):")
        for m, r in sorted(flagged, key=lambda x: -x[1]):
            print(f"  - {m}: relative_std={r:.2f}")
    else:
        print("\nNessuna metrica sopra la soglia di varianza — robustezza multi-seed ok "
              "su queste metriche.")
    print("=" * 70 + "\n")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report salvato: {args.out}")


if __name__ == "__main__":
    main()