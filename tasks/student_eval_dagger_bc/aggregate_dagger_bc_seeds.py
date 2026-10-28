#!/usr/bin/env python3
"""aggregate_dagger_bc_seeds.py — mean±std multi-seed per lo student DAgger+BC.

Aggrega gli N eval_student_seed*.json prodotti da eval_student.py, ognuno
scritto da PickPlaceMetricsCollector.conclude() (vedi pickplace_eval_metrics.py).
Quello script NON ha un build_summary come act_server_dinov3/evaluate_act_
rollout_client.py (quest'ultimo aggrega direttamente sr/*_mean, sr/*_std sui
seed dentro rollout_metrics.json) — qui replichiamo lo stesso schema di output
(*_mean/*_std) per poter confrontare i due JSON con lo stesso codice di plotting
in tesi (eval_plots.py si aspetta chiavi tipo "sr/success_mean").

MAPPING CHIAVI — verificato contro il codice REALE di entrambi i collector
(pickplace_eval_metrics.py vs metrics.py::PhaseTracker), non piu' per nome:

  DAgger+BC (PickPlaceMetricsCollector)   ACT (PhaseTracker, rollout_metrics.json)   Gate reward         OK?
  --------------------------------------  ------------------------------------------ ------------------  ---
  phase_success_rate["near"]              sr/reach                                    R.m_near            SI — stessa funzione
  phase_success_rate["touch"]             sr/touch                                     R.has_touched vs
                                                                                        R.m_touch           SI (verificato su
                                                                                                              rewards_viral_v26.py:
                                                                                                              has_touched = sum(f>thr)>=2,
                                                                                                              m_touch = contact_count>=2,
                                                                                                              stesso force_threshold=0.25
                                                                                                              -> numericamente equivalenti)
  phase_success_rate["thumb_grasp"]       sr/grasp                                     R.m_thumb_grasp     SI — stessa funzione
  phase_success_rate["lift"]              sr/lift                                      R.m_lift            SI — stessa funzione
  phase_success_rate["release"]           sr/release                                   R.m_release         SI — stessa funzione
  phase_success_rate["success"]           sr/success                                   R.success           SI — stessa funzione
  lift_sustained_2s_rate                  ***non esiste lato ACT***                                        DAgger+BC-only
  ***non esiste lato DAgger+BC***         sr/place, sr/success_from_scratch,                                ACT-only
                                           sr/bottleneck_drop
  action_rate_rms / action_accel_rms      rollout/motion/action_rate_rms /
                                           rollout/motion/action_accel_rms                                  SI (stessa definizione,
                                                                                                              vedi MotionQuality.step)
  motion_quality[g]["limit_violation_rate"] limit_viol/any_rate (aggregata su TUTTI
                                             i giunti insieme, non per-gruppo)                               attenzione: granularita' diversa

CONFRONTABILI 1:1 (stesso gate `rewards_viral_v26`, verificato sul codice
reale, non per nome): near/reach, touch, thumb_grasp/grasp, lift, release,
success. "lift_sustained_2s" resta diagnostica DAgger+BC-only, fuori dal
confronto.

ATTENZIONE A MONTE (piu' importante del mapping di chiavi): il reward module
`R` che PhaseTracker riceve come parametro non e' hardcoded in metrics.py —
va importato a chiamata nello script di eval ACT (act_server_dinov3.py /
evaluate_act_rollout_client.py, vedi `from ... import rewards_viral_v26 as R`
nel client). Il teacher v30 (quello usato per la distillazione, principale in
tesi) e' CONFERMATO su rewards_viral_v26.py (verificato su grep + YAML env cfg
+ log runtime, 26 reward terms attivi — NON rewards_viral.py semplificato,
quello e' v31). Se anche solo UNO dei due path di eval (ACT client o
eval_student.py, quest'ultimo via pickplace_g1_inspireftp_flat_env_cfg_new_v31)
importasse la v31 invece della v26, il confronto sarebbe invalido a monte
delle chiavi: verificare l'import `as R` in ENTRAMBI gli script di eval,
non solo il nome del modulo env_cfg (che puo' chiamarsi "_v31" pur
importando comunque rewards_viral_v26 al suo interno).

Uso:
    python3 aggregate_dagger_bc_seeds.py \
        --inputs eval_student_seed0.json eval_student_seed1.json eval_student_seed2.json \
        --out dagger_bc_metrics_aggregated.json
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


# Chiavi scalari che vogliamo aggregare in mean/std sui seed. Estratte a
# percorso esplicito dal summary di PickPlaceMetricsCollector.conclude()
# (vedi struttura "summary" in pickplace_eval_metrics.py, fine metodo conclude).
SCALAR_PATHS = {
    # --- confrontabili 1:1 con sr/* di PhaseTracker (ACT) — stesso gate rewards_viral_v26,
    # A CONDIZIONE che entrambi gli script di eval importino v26 e non v31 (verificare!)
    "sr/near": ("phase_success_rate", "near"),          # ~ ACT sr/reach (R.m_near)
    "sr/touch": ("phase_success_rate", "touch"),        # ~ ACT sr/touch (has_touched == contact_count>=2, equivalenti)
    "sr/thumb_grasp": ("phase_success_rate", "thumb_grasp"),  # ~ ACT sr/grasp (R.m_thumb_grasp)
    "sr/lift": ("phase_success_rate", "lift"),           # ~ ACT sr/lift
    "sr/release": ("phase_success_rate", "release"),     # ~ ACT sr/release
    "sr/success": ("phase_success_rate", "success"),     # ~ ACT sr/success
    # --- DAgger+BC-only, nessun equivalente lato ACT
    "sr/lift_sustained_2s": ("lift_sustained_2s_rate",),
    "dropped_after_lift_rate": ("dropped_after_lift_rate",),
    "cycle_time_s": ("cycle_time_s", "mean"),
    "grip_at_liftoff": ("grip_at_liftoff", "mean"),
    "grasp_slip_m": ("grasp_slip_m", "mean"),
    "min_tip_sdf_m": ("min_tip_sdf_m", "mean"),
    "action_rate_rms": ("action_rate_rms",),
    "action_accel_rms": ("action_accel_rms",),
}


def _dig(d: dict, path: tuple):
    for k in path:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def load_seed_jsons(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(f"Non trovato: {p}")
        with open(p) as f:
            data = json.load(f)
        if not data:  # conclude() ritorna {} se num_episodes==0
            raise ValueError(f"{p} vuoto (0 episodi) — controlla il run corrispondente.")
        data["_source_file"] = str(p)
        out.append(data)
    return out


def aggregate(seed_summaries: list[dict]) -> dict:
    n_seeds = len(seed_summaries)
    result: dict = {"n_seeds": n_seeds, "per_seed_source": [s["_source_file"] for s in seed_summaries]}

    for out_key, path in SCALAR_PATHS.items():
        vals = [_dig(s, path) for s in seed_summaries]
        vals = [v for v in vals if v is not None]
        if not vals:
            result[f"{out_key}_mean"] = None
            result[f"{out_key}_std"] = None
            continue
        result[f"{out_key}_mean"] = statistics.fmean(vals)
        result[f"{out_key}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    # motion_quality e torque_per_joint: strutture nested per-gruppo di giunti,
    # non scalari singoli — aggregate separatamente, mean/std per (gruppo, campo).
    groups = seed_summaries[0].get("motion_quality", {}).keys()
    mq_agg = {}
    for g in groups:
        mq_agg[g] = {}
        for field in ("joint_accel_rms", "joint_jerk_rms", "limit_violation_rate"):
            vals = [s["motion_quality"][g][field] for s in seed_summaries if g in s.get("motion_quality", {})]
            mq_agg[g][f"{field}_mean"] = statistics.fmean(vals) if vals else None
            mq_agg[g][f"{field}_std"] = statistics.pstdev(vals) if len(vals) > 1 else (0.0 if vals else None)
    result["motion_quality"] = mq_agg

    # episode count / termination breakdown grezzi, utili come contesto ma non
    # aggregati statisticamente (sono conteggi/frazioni categoriche)
    result["num_episodes_per_seed"] = [s.get("num_episodes") for s in seed_summaries]
    result["termination_breakdown_per_seed"] = [s.get("termination_breakdown") for s in seed_summaries]

    return result


def main():
    ap = argparse.ArgumentParser(description="Aggrega eval_student_seed*.json (DAgger+BC) in mean±std.")
    ap.add_argument("--inputs", nargs="+", required=True, help="Path ai JSON per-seed (eval_student_seedX.json).")
    ap.add_argument("--out", type=str, default="dagger_bc_metrics_aggregated.json")
    args = ap.parse_args()

    seed_summaries = load_seed_jsons(args.inputs)
    agg = aggregate(seed_summaries)

    with open(args.out, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"[aggregate_dagger_bc_seeds] salvato: {args.out}")

    print(f"\n=== DAgger+BC — mean ± std su {agg['n_seeds']} seed ===")
    for k in ("sr/success", "sr/near", "sr/touch", "sr/thumb_grasp", "sr/lift",
              "sr/release", "sr/lift_sustained_2s",
              "action_rate_rms", "action_accel_rms"):
        m, s = agg.get(f"{k}_mean"), agg.get(f"{k}_std")
        if m is not None:
            print(f"  {k:28s} = {m:.4f} ± {s:.4f}")


if __name__ == "__main__":
    main()