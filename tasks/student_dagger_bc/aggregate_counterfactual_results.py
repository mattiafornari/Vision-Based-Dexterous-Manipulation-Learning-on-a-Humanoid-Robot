#!/usr/bin/env python3
"""
aggregate_counterfactual_results.py
====================================

Unisce i report per-seed prodotti da eval_vision_counterfactual.py
(uno per processo, lanciati separatamente per evitare l'hang di
ricostruzione ManagerBasedRLEnv) in un unico report finale, con le
stesse statistiche pooled/Wilson CI dello script originale.

Uso:
    python aggregate_counterfactual_results.py \
        --inputs eval_vision_counterfactual_seed0.json \
                 eval_vision_counterfactual_seed1.json \
                 eval_vision_counterfactual_seed2.json \
        --output eval_vision_counterfactual_results_merged.json

Non richiede IsaacLab: e' puro post-processing di JSON, gira con
python3 di sistema.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0:
        return (float("nan"), float("nan"))
    p = successes / trials
    denom = 1.0 + (z * z) / trials
    centre = (p + (z * z) / (2.0 * trials)) / denom
    half = z * math.sqrt((p * (1.0 - p) / trials) + (z * z / (4.0 * trials * trials))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def aggregate_results(results_by_seed: dict, modes: list[str], episodes_per_seed: int) -> dict:
    seed_values = sorted(results_by_seed.keys(), key=lambda v: int(v))
    aggregate: dict = {}

    for mode in modes:
        seed_srs: list[float] = []
        for seed_key in seed_values:
            mode_result = results_by_seed[seed_key].get(mode)
            if mode_result is None:
                continue
            seed_srs.append(float(mode_result.get("sr/success", 0.0)))

        if not seed_srs:
            continue

        total_trials = len(seed_srs) * episodes_per_seed
        total_successes = sum(int(round(sr * episodes_per_seed)) for sr in seed_srs)
        pooled_sr = total_successes / total_trials

        if len(seed_srs) > 1:
            mean_sr = sum(seed_srs) / len(seed_srs)
            variance = sum((sr - mean_sr) ** 2 for sr in seed_srs) / (len(seed_srs) - 1)
            std_sr = math.sqrt(variance)
        else:
            mean_sr = seed_srs[0]
            std_sr = 0.0

        ci_low, ci_high = wilson_interval(total_successes, total_trials)

        aggregate[mode] = {
            "per_seed_sr": seed_srs,
            "mean_sr_across_seeds": mean_sr,
            "std_sr_across_seeds": std_sr,
            "pooled_successes": total_successes,
            "pooled_trials": total_trials,
            "pooled_sr": pooled_sr,
            "pooled_wilson_95ci": [ci_low, ci_high],
        }

    if "real" in aggregate:
        real_srs = aggregate["real"]["per_seed_sr"]
        for mode in modes:
            if mode == "real" or mode not in aggregate:
                continue
            mode_srs = aggregate[mode]["per_seed_sr"]
            common_n = min(len(real_srs), len(mode_srs))
            if common_n == 0:
                continue
            gaps = [real_srs[i] - mode_srs[i] for i in range(common_n)]
            gap_mean = sum(gaps) / len(gaps)
            if len(gaps) > 1:
                gap_variance = sum((g - gap_mean) ** 2 for g in gaps) / (len(gaps) - 1)
                gap_std = math.sqrt(gap_variance)
            else:
                gap_std = 0.0
            aggregate[mode]["real_minus_mode_gap_per_seed"] = gaps
            aggregate[mode]["real_minus_mode_gap_mean"] = gap_mean
            aggregate[mode]["real_minus_mode_gap_std"] = gap_std
            aggregate[mode]["pooled_real_minus_mode_gap"] = (
                aggregate["real"]["pooled_sr"] - aggregate[mode]["pooled_sr"]
            )

    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggrega report per-seed dell'eval controfattuale.")
    parser.add_argument("--inputs", type=str, nargs="+", required=True, help="JSON per-seed da unire.")
    parser.add_argument("--output", type=str, default="eval_vision_counterfactual_results_merged.json")
    args = parser.parse_args()

    merged_results_by_seed: dict = {}
    all_modes: list[str] = []
    episodes_per_seed = None
    ck_info = None
    history_len = None
    num_actions = None

    for input_path in args.inputs:
        path = Path(input_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File non trovato: {path}")

        payload = json.loads(path.read_text(encoding="utf-8"))

        proto = payload["evaluation_protocol"]
        eps = proto["episodes_per_seed_per_mode"]
        if episodes_per_seed is None:
            episodes_per_seed = eps
        elif episodes_per_seed != eps:
            raise ValueError(
                f"episodes_per_seed_per_mode incoerente tra file: {episodes_per_seed} vs {eps} ({path})"
            )

        for mode in proto["modes"]:
            if mode not in all_modes:
                all_modes.append(mode)

        if ck_info is None:
            ck_info = {
                "path": payload["checkpoint"],
                "num_state_dict_keys": payload["checkpoint_num_state_dict_keys"],
                "has_vision_aug_keys": payload["checkpoint_has_vision_aug_keys"],
            }
            history_len = payload["history_len"]
            num_actions = payload["num_actions"]
        else:
            if payload["checkpoint"] != ck_info["path"]:
                print(
                    f"[WARNING] checkpoint diverso in {path}: "
                    f"{payload['checkpoint']} != {ck_info['path']}"
                )

        results_by_seed = payload["results_by_seed"]
        for seed_key, per_mode in results_by_seed.items():
            if not per_mode:
                continue
            if seed_key in merged_results_by_seed:
                raise ValueError(
                    f"Seed '{seed_key}' presente in piu' di un file di input "
                    "(collisione: controlla i --inputs)."
                )
            merged_results_by_seed[seed_key] = per_mode

        status = payload.get("status", {})
        if not status.get("complete", False):
            print(f"[WARNING] {path.name}: run marcato incompleto (status.complete=False). Controllalo.")

    if not merged_results_by_seed:
        raise ValueError("Nessun risultato trovato nei file di input.")

    seeds = sorted((int(s) for s in merged_results_by_seed.keys()))
    print(f"[INFO] seed uniti = {seeds}", flush=True)
    print(f"[INFO] modes = {all_modes}", flush=True)
    print(f"[INFO] episodes/seed/mode = {episodes_per_seed}", flush=True)

    aggregate = aggregate_results(merged_results_by_seed, all_modes, episodes_per_seed)

    payload_out = {
        "evaluation_protocol": {
            "num_envs": 1,
            "episodes_per_seed_per_mode": episodes_per_seed,
            "num_seeds": len(seeds),
            "seeds": seeds,
            "modes": all_modes,
            "total_episodes_per_mode": len(seeds) * episodes_per_seed,
            "total_episodes_all_modes": len(seeds) * episodes_per_seed * len(all_modes),
            "note": "Merge di run separati (uno per seed, un processo/SimulationApp ciascuno).",
        },
        "checkpoint": ck_info["path"],
        "checkpoint_num_state_dict_keys": ck_info["num_state_dict_keys"],
        "checkpoint_has_vision_aug_keys": ck_info["has_vision_aug_keys"],
        "history_len": history_len,
        "num_actions": num_actions,
        "policy_class": "VisionStudentTeacher",
        "policy_eval_mode": True,
        "vision_augmentation_registered": ck_info["has_vision_aug_keys"],
        "status": {"complete": True, "merged_from": [str(Path(p).name) for p in args.inputs]},
        "results_by_seed": merged_results_by_seed,
        "aggregate": aggregate,
    }

    out_path = Path(args.output).expanduser().resolve()
    out_path.write_text(json.dumps(payload_out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[INFO] report unito scritto: {out_path}", flush=True)

    print("\n" + "=" * 78)
    print("=== COUNTERFACTUAL SUMMARY (merged) ===")
    print("=" * 78)
    for mode in all_modes:
        if mode not in aggregate:
            continue
        d = aggregate[mode]
        print(
            f"{mode:>7}: pooled SR={d['pooled_sr']:.3f} "
            f"[{d['pooled_wilson_95ci'][0]:.3f}, {d['pooled_wilson_95ci'][1]:.3f}] "
            f"mean(seed)={d['mean_sr_across_seeds']:.3f} std(seed)={d['std_sr_across_seeds']:.3f}"
        )

    if "real" in aggregate and "frozen" in aggregate:
        gap = aggregate["frozen"].get("pooled_real_minus_mode_gap")
        print(f"\nSR(real) - SR(frozen) pooled = {gap:+.3f}")
    if "real" in aggregate and "black" in aggregate:
        gap = aggregate["black"].get("pooled_real_minus_mode_gap")
        print(f"SR(real) - SR(black) pooled = {gap:+.3f}")


if __name__ == "__main__":
    main()