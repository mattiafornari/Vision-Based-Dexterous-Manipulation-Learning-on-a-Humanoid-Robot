#!/usr/bin/env python3
"""level1_action_reconstruction.py — Livello 1 ("Action Reconstruction") del
framework di validazione offline per policy di imitation learning.

Riferimenti (non metriche inventate per l'occasione):
  - Framework a 4 livelli (Action Reconstruction -> Single-Step Closed-Loop ->
    Short-Horizon Rollout -> Consistency): VTouch++ (2026), integra RoboMimic
    (Mandlekar et al. 2021) + pratiche LeRobot. Questo script copre SOLO il
    Livello 1: "la policy riproduce l'azione dell'esperto dato lo stesso
    frame?" — zero simulatore, zero Isaac Lab.
  - Metriche di regressione (RMSE, MAE, R^2 per-dim, NRMSE per-dim, bias,
    p95, correlazione di Pearson): STESSA formula di `metrics.py:
    regression_metrics`, già usata altrove nel progetto per la distillazione
    RL — riuso deliberato, non una scelta nuova, per coerenza di metrica in
    tutta la tesi. NRMSE/R^2 per-dimensione sono prassi standard nella
    diagnostica di regressione robotica (system identification / sim-to-real
    gap), necessarie qui perche' le 9 dimensioni hanno scale fisiche molto
    diverse (radianti vs sinergie di mano) — un MSE aggregato le confonderebbe.

Split: TEST set, 50 episodi MAI passati a `lerobot-train` (ne' training ne'
--dataset.eval_split), stesso split deterministico seed=42 di
`launch_stockA.py` — ricostruito identico qui, nessun file esterno necessario.
Usare il test set (non l'eval_split) evita qualunque leakage: l'eval_split ha
comunque influenzato indirettamente la scelta del checkpoint (early
monitoring), il test no.

Gira interamente in `lerobot_eval` (Python 3.12, ha lerobot). Non serve
Isaac Lab.

Uso:
    python3 level1_action_reconstruction.py \
        --repo_id local/g1_pickplace_teacher_rollouts \
        --root /workspace/lerobot_v3/g1_pickplace_teacher_rollouts_TEST \
        --checkpoint /path/to/pretrained_model_ema \
        --device cuda \
        --out level1_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

try:
    from lerobot.policies.factory import make_pre_post_processors
    _HAS_PROCESSOR_FACTORY = True
except Exception:
    _HAS_PROCESSOR_FACTORY = False

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch",
    "alpha_fingers", "alpha_thumb",
)


# --------------------------------------------------------------------------- #
# Metriche — copiate verbatim da metrics.py:regression_metrics (stessa
# formula, stessa suite, non una versione nuova). pred/target: (N, 9).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def regression_metrics(pred: torch.Tensor, target: torch.Tensor, prefix: str = "reg") -> dict[str, float]:
    err = pred - target
    abs_err = err.abs()
    mse = err.pow(2).mean(dim=0)
    rmse = mse.sqrt()
    mae = abs_err.mean(dim=0)
    bias = err.mean(dim=0)
    p95 = torch.quantile(abs_err, 0.95, dim=0)

    t_std = target.std(dim=0)
    nrmse = rmse / t_std.clamp(min=1e-6)
    ss_res = err.pow(2).sum(dim=0)
    ss_tot = (target - target.mean(dim=0)).pow(2).sum(dim=0)
    r2 = 1.0 - ss_res / ss_tot.clamp(min=1e-8)

    pc = pred - pred.mean(dim=0)
    tc = target - target.mean(dim=0)
    corr = (pc * tc).sum(dim=0) / (pc.norm(dim=0) * tc.norm(dim=0)).clamp(min=1e-8)

    out: dict[str, float] = {
        f"{prefix}/rmse": float(mse.mean().sqrt()),
        f"{prefix}/mae": float(mae.mean()),
        f"{prefix}/r2_mean": float(r2.mean()),
        f"{prefix}/nrmse_mean": float(nrmse.mean()),
        f"{prefix}/nrmse_worst": float(nrmse.max()),
    }
    for i, n in enumerate(ACTION_NAMES):
        out[f"{prefix}/rmse_per_dim/{n}"] = float(rmse[i])
        out[f"{prefix}/mae_per_dim/{n}"] = float(mae[i])
        out[f"{prefix}/nrmse_per_dim/{n}"] = float(nrmse[i])
        out[f"{prefix}/r2_per_dim/{n}"] = float(r2[i])
        out[f"{prefix}/residual_bias_per_dim/{n}"] = float(bias[i])
        out[f"{prefix}/p95_abs_error_per_dim/{n}"] = float(p95[i])
        out[f"{prefix}/pearson_corr_per_dim/{n}"] = float(corr[i])
    return out


def build_test_split(n_total: int = 500, n_test: int = 50, seed: int = 42) -> list[int]:
    """Identico a launch_stockA.py: stesso seed, stessa sequenza di shuffle."""
    r = random.Random(seed)
    ids = list(range(n_total))
    r.shuffle(ids)
    return sorted(ids[:n_test])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", type=str, default="local/g1_pickplace_teacher_rollouts")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_frames", type=int, default=None,
                     help="Limita il numero di frame valutati (default: tutto il test set, ~20000 frame).")
    ap.add_argument("--out", type=str, default="level1_report.json")
    args = ap.parse_args()

    device = torch.device(args.device)

    test_ids = build_test_split()
    print(f"[info] test set (mai passato a lerobot-train): {len(test_ids)} episodi, id: {test_ids[:10]}...")

    ds = LeRobotDataset(args.repo_id, root=args.root, episodes=test_ids)
    print(f"[info] {len(ds)} frame totali nel test set.")

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.to(device)
    policy.eval()
    policy.reset()

    image_keys = list(policy.config.image_features.keys())
    if len(image_keys) != 1:
        raise RuntimeError(f"Attesa 1 camera, trovate {len(image_keys)}: {image_keys}")
    img_key = image_keys[0]
    target_hw = tuple(int(x) for x in policy.config.image_features[img_key].shape[-2:])

    use_state = policy.config.robot_state_feature is not None
    expected_state_dim = int(policy.config.robot_state_feature.shape[-1]) if use_state else -1
    print(f"[info] chiave immagine: '{img_key}', shape target: {target_hw}, "
          f"stato: {'dim='+str(expected_state_dim) if use_state else 'nessuno'}")

    has_proc = os.path.exists(os.path.join(args.checkpoint, "policy_preprocessor.json"))
    if _HAS_PROCESSOR_FACTORY and has_proc:
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=args.checkpoint
        )
        print("[info] normalizzazione: pipeline preprocessor/postprocessor esterna.")
    else:
        preprocessor, postprocessor = None, None
        print("[info] normalizzazione: nessuna pipeline esterna trovata — normalizzazione interna assunta.")

    n_total = len(ds) if args.max_frames is None else min(args.max_frames, len(ds))
    subset = torch.utils.data.Subset(ds, range(n_total))
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    all_pred, all_target = [], []
    n_done = 0
    with torch.no_grad():
        for batch in loader:
            img = batch[img_key].to(device).float()
            if img.dtype != torch.float32 or img.max() > 1.5:
                img = img / 255.0
            if tuple(img.shape[-2:]) != target_hw:
                img = F.interpolate(img, size=target_hw, mode="bilinear", align_corners=False, antialias=True)

            model_batch = {img_key: img}
            if use_state:
                state = batch[OBS_STATE].to(device).float()
                if state.shape[-1] != expected_state_dim:
                    raise RuntimeError(
                        f"Mismatch stato: dataset produce dim={state.shape[-1]}, "
                        f"checkpoint si aspetta dim={expected_state_dim}."
                    )
                model_batch[OBS_STATE] = state

            if preprocessor is not None:
                model_batch = preprocessor(model_batch)

            chunk = policy.predict_action_chunk(model_batch)  # (B, chunk_size, action_dim)
            pred = chunk[:, 0, :]
            if postprocessor is not None:
                pred = postprocessor(pred)

            target = batch[ACTION].to(device).float()
            if target.dim() == 3:  # (B, T, D) se delta_timestamps era configurato: prendi il primo
                target = target[:, 0, :]

            all_pred.append(pred.cpu())
            all_target.append(target.cpu())
            n_done += img.shape[0]
            if n_done % (args.batch_size * 10) < args.batch_size:
                print(f"[info] {n_done}/{n_total} frame valutati...")

    pred = torch.cat(all_pred, dim=0)
    target = torch.cat(all_target, dim=0)
    assert pred.shape == target.shape, f"shape mismatch: pred {pred.shape} vs target {target.shape}"

    report = regression_metrics(pred, target, prefix="l1")
    report["l1/n_frames"] = float(pred.shape[0])
    report["l1/n_episodes_test"] = float(len(test_ids))

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[risultato] {pred.shape[0]} frame, {len(test_ids)} episodi test — salvato in {args.out}\n")
    print(f"{'dim':<15} {'MAE':>8} {'RMSE':>8} {'NRMSE':>8} {'R2':>8} {'bias':>8} {'p95':>8} {'corr':>8}")
    for n in ACTION_NAMES:
        print(f"{n:<15} "
              f"{report[f'l1/mae_per_dim/{n}']:8.4f} "
              f"{report[f'l1/rmse_per_dim/{n}']:8.4f} "
              f"{report[f'l1/nrmse_per_dim/{n}']:8.4f} "
              f"{report[f'l1/r2_per_dim/{n}']:8.4f} "
              f"{report[f'l1/residual_bias_per_dim/{n}']:8.4f} "
              f"{report[f'l1/p95_abs_error_per_dim/{n}']:8.4f} "
              f"{report[f'l1/pearson_corr_per_dim/{n}']:8.4f}")
    print(f"\n{'AGGREGATO':<15} MAE={report['l1/mae']:.4f}  RMSE={report['l1/rmse']:.4f}  "
          f"NRMSE_mean={report['l1/nrmse_mean']:.4f}  NRMSE_worst={report['l1/nrmse_worst']:.4f}  "
          f"R2_mean={report['l1/r2_mean']:.4f}")


if __name__ == "__main__":
    main()