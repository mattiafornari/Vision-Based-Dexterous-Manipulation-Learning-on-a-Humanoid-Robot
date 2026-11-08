#!/usr/bin/env python3
"""
error_analysis_act_dinov3.py — Error analysis OFFLINE on the test split del
checkpoint ACT+DINOv3-frozen-bs128-chunk10 (train_act_dinov3_frozen_bs128_
chunk10_refine.py). no hardware fisico richiesto: usa only i rollout
teacher already registrati in the dataset (dr_norsi), stesso split del training.

Cosa fa (esattamente quanto discusso, niente di more):
  1. Breakdown error per dimensione azione (i 9 ACTION_NAMES).
  2. Clustering failure mode: KMeans sui vettori di error per-frame
     (9-dim), + PCA 2D per visualizzarli, + frame rappresentativi per
     cluster (le immagini vere, salvate).
  3. error vs fase del task: here NOT esiste un'etichetta di fase esplicita
     in the dataset -> uso come proxy la posizione del frame dentro l'episode
     (local_frame/CUT, 0=inizio episode, 1=fine) — dichiaralo come proxy
     in tesi, NOT come vera segmentazione semantica (approach/grasp/lift).
     Se hai etichette di fase vere (also only per un sottoinsieme), passale
     con --phase-labels-json (dict frame_index_globale -> label) e lo
     script le usa al posto del proxy.
  4. Correlazione con saliency: only sui frame peggiori/migliori (top-K per
     error), not on the full test set — would require a forward and backward pass
     Captum per frame, troppo per l'intero test set. Riusa
     ACTAdapterBackbone/feature_saliency da xai_robot_manipulation_v4.py
     (import diretto, no duplicazione di codice).

Uso tipico:
    python error_analysis_act_dinov3.py \\
        --checkpoint /workspace/runs/act_dinov3_frozen_bs128_chunk10_refine_final/final_best_retrain_frozen_refine/checkpoint_best.pt \\
        --output-dir error_analysis_run \\
        --n-clusters 6 --saliency-topk 8

Dipendenze: stesse del training script (lerobot, torch) + scikit-learn,
plotly, matplotlib, Pillow. for the correlazione con saliency, also captum
(already richiesta da xai_robot_manipulation_v4.py).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from PIL import Image

# ============================================================================
# Import diretto dal training script e da xai_robot_manipulation_v4.py —
# stesso identico codice, no reimplementazione parallela che potrebbe
# disallinearsi silenziosamente da quanto realmente trainato/valutato.
# ============================================================================
from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from metrics import regression_metrics
from act_offline_metrics import chunk_motion_quality

# Backbone DINOv3-frozen + channel adapter e costruzione ACTPolicy — stessa
# funzione del training, NOT riscritta here.
from train_act_dinov3_frozen_bs128_chunk10_refine import (
    DinoV3BackboneAdapter,
    swap_in_dinov3_backbone,
    build_policy,
    CHUNK_SIZE,
    N_ACTION_STEPS,
    ACTION_NAMES,
    DATASET_ROOT,
    DATASET_REPO_ID,
    SEED,
)

# Feature-saliency lato ACT+adapter — riusata cosi' com'and (Captum Saliency,
# energia L2 of the feature map post-adapter), no reimplementazione.
from xai_robot_manipulation_v4 import (
    feature_saliency,
    render_rgb_png_base64,
    render_overlay_png_base64,
    tensor_to_rgb as xai_tensor_to_rgb,
    normalize_map,
    _DASHBOARD_CSS,
)


# ============================================================================
# Test split — IDENTICO a build_train_val_subsets (stesso seed, stessi
# test_ids = ids[:50], stesso CUT=250) cosi' com'era nella tua versione,
# corrected only un typo di sintassi (parentesi in eccesso in the return).
# ============================================================================
def build_test_subset(dataset: LeRobotDataset, seed: int = SEED) -> Tuple[Subset, List[int]]:
    n_episodes = dataset.meta.total_episodes
    r = random.Random(seed)
    ids = list(range(n_episodes))
    r.shuffle(ids)
    test_ids = set(ids[:50])   # IDENTICO a build_train_val_subsets
    N_CUT = 150
    EPISODE_LEN = 400
    CUT = EPISODE_LEN - N_CUT   # =250, stesso filtro di train/val
    ep_from = dataset.meta.episodes["dataset_from_index"]
    ep_col = dataset.hf_dataset["episode_index"]
    test_idx: List[int] = []
    local_frames: List[int] = []
    for i, ep in enumerate(ep_col):
        ep = int(ep)
        local_frame = i - int(ep_from[ep])
        if local_frame >= CUT:
            continue
        if ep in test_ids:
            test_idx.append(i)
            local_frames.append(local_frame)
    print(f"[test] episodi test={len(test_ids)} | frame test={len(test_idx)} (CUT={CUT})")
    # local_frames/CUT in [0,1) and il proxy of "fase del task" used al
    # punto 3 (vedi docstring di testa al file) — ritornato per allinearlo
    # 1:1 agli indici del Subset (stesso ordine di iterazione).
    return Subset(dataset, test_idx), local_frames


# ============================================================================
# Inference on the test set — batch, no backward (a differenza of the
# correlazione con saliency, fatta after only sui frame selezionati).
# ============================================================================
@torch.no_grad()
def run_inference(
    policy: ACTPolicy,
    test_ds: Subset,
    local_frames: List[int],
    cut: int,
    preprocessor,
    postprocessor,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Dict[str, Any]:
    """Un only passaggio on the test set: per ogni frame raccoglie
    l'error assoluto per dimensione azione (media on the chunk predetto),
    l'error L2 totale, la qualita' di moto del chunk (chunk_motion_quality,
    stessa funzione del training/eval), and the proxy di fase task
    (local_frame/cut)."""
    policy.eval()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    per_frame_abs_err: List[np.ndarray] = []   # [n_frame, n_action_dims]
    per_frame_l2: List[float] = []
    per_frame_phase: List[float] = []
    per_frame_global_idx: List[int] = []
    motion_logs: List[Dict[str, float]] = []
    all_pred_raw: List[torch.Tensor] = []
    all_target_raw: List[torch.Tensor] = []

    frame_cursor = 0
    for raw_batch in loader:
        bs = raw_batch["action"].shape[0] if torch.is_tensor(raw_batch["action"]) else len(raw_batch["action"])
        raw_batch_dev = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                          for k, v in raw_batch.items()}
        target_raw = raw_batch_dev.get("action")

        batch = preprocessor(raw_batch_dev)
        pred_chunk = policy.predict_action_chunk(batch)
        pred_raw = postprocessor(pred_chunk)
        pred_raw = pred_raw.to(device)          # <-- add
        target_raw = target_raw.to(device)      # <-- add (difensivo, dovrebbe already esserlo)

        # error per-frame: media assoluta on the chunk predetto (stessa unita'
        # di measures of the action originali, NOT normalizzate).
        if target_raw is not None and pred_raw is not None:
            t = target_raw.reshape(target_raw.shape[0], -1, target_raw.shape[-1])
            p = pred_raw.reshape(pred_raw.shape[0], -1, pred_raw.shape[-1])
            n = min(t.shape[1], p.shape[1])
            abs_err = (p[:, :n] - t[:, :n]).abs().mean(dim=1)  # [B, n_action_dims]
            l2_err = (p[:, :n] - t[:, :n]).norm(dim=-1).mean(dim=1)  # [B]

            per_frame_abs_err.append(abs_err.cpu().numpy())
            per_frame_l2.extend(l2_err.cpu().numpy().tolist())
            all_pred_raw.append(pred_raw.reshape(-1, pred_raw.shape[-1]).cpu())
            all_target_raw.append(target_raw.reshape(-1, target_raw.shape[-1]).cpu())
            motion_logs.append(chunk_motion_quality(pred_raw))

        for b in range(bs):
            gi = frame_cursor + b
            per_frame_phase.append(local_frames[gi] / max(cut, 1))
            per_frame_global_idx.append(gi)
        frame_cursor += bs

    abs_err_mat = np.concatenate(per_frame_abs_err, axis=0) if per_frame_abs_err else np.zeros((0, len(ACTION_NAMES)))
    l2_err_arr = np.array(per_frame_l2)
    phase_arr = np.array(per_frame_phase[: abs_err_mat.shape[0]])

    reg_metrics = {}
    if all_pred_raw:
        pred_cat, target_cat = torch.cat(all_pred_raw), torch.cat(all_target_raw)
        reg_metrics = regression_metrics(pred_cat, target_cat, prefix="test/reg")
    motion_agg = {}
    if motion_logs:
        keys = motion_logs[0].keys()
        motion_agg = {k: float(np.mean([m[k] for m in motion_logs])) for k in keys}

    return {
        "abs_err_mat": abs_err_mat,          # [N, n_action_dims]
        "l2_err": l2_err_arr,                # [N]
        "phase_proxy": phase_arr,             # [N] in [0,1)
        "global_idx": np.array(per_frame_global_idx[: abs_err_mat.shape[0]]),
        "reg_metrics": reg_metrics,
        "motion_metrics": motion_agg,
    }


# ============================================================================
# 1) Breakdown error per dimensione azione
# ============================================================================
def plot_error_breakdown(abs_err_mat: np.ndarray, out_dir: Path) -> Path:
    fig = go.Figure()
    for i, name in enumerate(ACTION_NAMES):
        fig.add_trace(go.Box(y=abs_err_mat[:, i], name=name, boxmean=True))
    fig.update_layout(
        title="Errore assoluto per dimensione azione — test set (offline)",
        template="plotly_white",
        yaxis_title="MAE (unita' action originali)",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    path = out_dir / "error_breakdown_per_action_dim.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


# ============================================================================
# 2) Clustering failure mode
# ============================================================================
def cluster_failure_modes(
    abs_err_mat: np.ndarray,
    n_clusters: int,
    out_dir: Path,
    seed: int = 7,
) -> Dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if abs_err_mat.shape[0] < n_clusters:
        n_clusters = max(2, abs_err_mat.shape[0] // 2)
        print(f"[cluster][WARN] pochi frame nel test set, riduco n_clusters a {n_clusters}.")

    X = StandardScaler().fit_transform(abs_err_mat)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X)

    fig = go.Figure()
    for c in range(n_clusters):
        m = labels == c
        fig.add_trace(go.Scatter(
            x=coords[m, 0], y=coords[m, 1], mode="markers", name=f"cluster {c} (n={m.sum()})",
            marker=dict(size=5),
        ))
    fig.update_layout(
        title="Failure mode clustering — PCA 2D dei vettori di errore per-frame",
        template="plotly_white",
        xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% var)",
        yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% var)",
    )
    fig.write_html(str(out_dir / "failure_clusters_pca.html"), include_plotlyjs="cdn")

    cluster_profiles = []
    for c in range(n_clusters):
        m = labels == c
        profile = abs_err_mat[m].mean(axis=0)
        top_dims = np.argsort(profile)[::-1][:3]
        cluster_profiles.append({
            "cluster": c,
            "n_frames": int(m.sum()),
            "mean_error_per_dim": {ACTION_NAMES[i]: float(profile[i]) for i in range(len(ACTION_NAMES))},
            "dominant_error_dims": [ACTION_NAMES[i] for i in top_dims],
        })

    bars = go.Figure()
    for cp in cluster_profiles:
        bars.add_trace(go.Bar(
            x=ACTION_NAMES, y=[cp["mean_error_per_dim"][n] for n in ACTION_NAMES],
            name=f"cluster {cp['cluster']} (n={cp['n_frames']})",
        ))
    bars.update_layout(
        title="Profilo di errore medio per cluster (dimensione dominante = failure mode)",
        template="plotly_white", barmode="group",
        yaxis_title="MAE media",
    )
    bars.write_html(str(out_dir / "failure_cluster_profiles.html"), include_plotlyjs="cdn")

    return {"labels": labels, "profiles": cluster_profiles, "n_clusters": n_clusters}


def save_cluster_representative_frames(
    test_ds: Subset,
    global_idx: np.ndarray,
    labels: np.ndarray,
    l2_err: np.ndarray,
    n_clusters: int,
    out_dir: Path,
    n_per_cluster: int = 4,
) -> Dict[int, List[str]]:
    """Per ogni cluster, save le n_per_cluster immagini con error L2 more
    alto — i frame "rappresentativi" del failure mode, da ispezionare a
    occhio (niente sostituisce guardare l'image vera)."""
    img_dir = out_dir / "cluster_frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[int, List[str]] = {}

    for c in range(n_clusters):
        idxs_in_cluster = np.where(labels == c)[0]
        if idxs_in_cluster.size == 0:
            saved[c] = []
            continue
        worst_local = idxs_in_cluster[np.argsort(l2_err[idxs_in_cluster])[::-1][:n_per_cluster]]
        paths = []
        for rank, li in enumerate(worst_local):
            gi = int(global_idx[li])
            sample = test_ds[gi]
            img_t = sample.get("observation.image")
            if img_t is None:
                continue
            img_np = img_t.detach().cpu().numpy()
            if img_np.ndim == 3:
                img_np = np.transpose(img_np, (1, 2, 0))
            img_np = np.clip(img_np, 0.0, 1.0)
            out_path = img_dir / f"cluster{c}_rank{rank}_l2err{l2_err[li]:.3f}.png"
            Image.fromarray((img_np * 255).astype(np.uint8)).save(out_path)
            paths.append(str(out_path))
        saved[c] = paths
    return saved


# ============================================================================
# 3) error vs fase del task (proxy: posizione nell'episode)
# ============================================================================
def plot_error_vs_phase(
    phase_proxy: np.ndarray,
    l2_err: np.ndarray,
    out_dir: Path,
    n_bins: int = 10,
    phase_labels: Optional[np.ndarray] = None,
) -> Path:
    fig = make_subplots(rows=1, cols=2 if phase_labels is not None else 1,
                         subplot_titles=("Errore vs proxy posizione episodio",
                                          "Errore vs fase etichettata") if phase_labels is not None else None)

    order = np.argsort(phase_proxy)
    bins = np.array_split(order, n_bins)
    bin_centers = [float(phase_proxy[b].mean()) for b in bins]
    bin_means = [float(l2_err[b].mean()) for b in bins]
    bin_stds = [float(l2_err[b].std()) for b in bins]

    fig.add_trace(go.Scatter(
        x=bin_centers, y=bin_means, mode="lines+markers",
        error_y=dict(type="data", array=bin_stds, visible=True),
        name="L2 error medio",
    ), row=1, col=1)
    fig.update_xaxes(title_text="Proxy fase (local_frame / CUT, 0=inizio 1=fine episodio)", row=1, col=1)
    fig.update_yaxes(title_text="L2 error medio (chunk predetto)", row=1, col=1)

    if phase_labels is not None:
        cats = sorted(set(phase_labels.tolist()))
        means = [float(l2_err[phase_labels == c].mean()) for c in cats]
        fig.add_trace(go.Bar(x=cats, y=means, name="L2 error per fase etichettata"), row=1, col=2)

    fig.update_layout(title="Errore vs fase del task", template="plotly_white", showlegend=False)
    path = out_dir / "error_vs_phase.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


# ============================================================================
# 4) Correlazione con saliency — only sui frame peggiori/migliori (top-K)
# ============================================================================
def saliency_vs_error(
    test_ds: Subset,
    global_idx: np.ndarray,
    l2_err: np.ndarray,
    act_backbone: nn.Module,
    device: torch.device,
    out_dir: Path,
    preprocessor,
    top_k: int = 8,
) -> Dict[str, Any]:
    order = np.argsort(l2_err)
    worst = order[::-1][:top_k]
    best = order[:top_k]

    def _process(idx_list, tag):
        rows = []
        for li in idx_list:
            gi = int(global_idx[li])
            sample = test_ds[gi]
            img_t = sample.get("observation.image")
            if img_t is None:
                continue
            raw_image = img_t.unsqueeze(0).to(device)
            # [FIX] normalizza con lo stesso preprocessor usato in training/eval
            # (DinoV3BackboneAdapter.forward() non normalizza da solo — vedi
            # xai_toolkit_v4.py, sezione B' — expects input already ImageNet-norm).
            image = preprocessor({"observation.image": raw_image})["observation.image"]
            sal = feature_saliency(act_backbone, image)
            rgb = xai_tensor_to_rgb(image)   # su image normalizzata, NOT raw_image
            #sal = feature_saliency(act_backbone, image)
            #rgb = xai_tensor_to_rgb(image)
            energy = float(np.mean(np.abs(sal)))
            rows.append({
                "l2_err": float(l2_err[li]),
                "energy": energy,
                "rgb_png": render_rgb_png_base64(rgb),
                "overlay_png": render_overlay_png_base64(rgb, sal, cmap="inferno" if tag == "worst" else "viridis"),
            })
        return rows

    worst_rows = _process(worst, "worst")
    best_rows = _process(best, "best")

    worst_energy = np.mean([r["energy"] for r in worst_rows]) if worst_rows else float("nan")
    best_energy = np.mean([r["energy"] for r in best_rows]) if best_rows else float("nan")

    return {
        "worst_rows": worst_rows, "best_rows": best_rows,
        "worst_mean_energy": worst_energy, "best_mean_energy": best_energy,
    }


def build_saliency_report_html(result: Dict[str, Any], out_path: Path) -> None:
    def _rows(rows, label, color):
        out = []
        for i, r in enumerate(rows):
            out.append(f"""
            <div class="frame-row" style="grid-template-columns:1fr 1fr 140px;">
              <div><div class="panel-label"><span>{label} #{i} — raw</span><span></span></div><img src="{r['rgb_png']}"></div>
              <div><div class="panel-label"><span class="mono" style="color:{color}">Feature saliency (adapter)</span><span></span></div><img src="{r['overlay_png']}"></div>
              <div class="energy-col"><div class="delta">{r['l2_err']:.3f}</div><div class="caption">L2 error<br>energy={r['energy']:.4f}</div></div>
            </div>""")
        return "".join(out)

    html = f"""<!DOCTYPE html><html lang="it"><head><meta charset="utf-8">
<title>Error analysis — saliency vs errore</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{_DASHBOARD_CSS}</style></head><body><div class="wrap">
<header class="hero"><div><h1>Saliency vs errore — top/bottom-K frame</h1>
<p class="sub">Energia media della feature-saliency (adapter) sui frame con errore L2 piu' alto vs piu' basso del test set. Se l'energia e' sistematicamente diversa tra i due gruppi, la saliency porta segnale sull'errore; se e' indistinguibile, l'errore non e' spiegato (solo) da "dove guarda" l'adapter.</p></div>
<div class="readout"><div class="value mono">{result['worst_mean_energy']:.4f} / {result['best_mean_energy']:.4f}</div><div class="label">energia media: worst-K / best-K</div></div>
</header>
<h2 style="color:var(--text-hi);font-family:'Space Grotesk';">Peggiori (errore L2 alto)</h2>
{_rows(result['worst_rows'], 'worst', 'var(--alert)')}
<h2 style="color:var(--text-hi);font-family:'Space Grotesk';">Migliori (errore L2 basso)</h2>
{_rows(result['best_rows'], 'best', 'var(--good)')}
</div></body></html>"""
    Path(out_path).write_text(html, encoding="utf-8")


# ============================================================================
# CLI
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Error analysis offline — ACT + DINOv3-frozen su test split.")
    p.add_argument("--checkpoint", required=True, help="Path a checkpoint_best.pt / checkpoint_final (state_dict compatibile ACTPolicy).")
    p.add_argument("--dataset-root", default=DATASET_ROOT)
    p.add_argument("--dataset-repo-id", default=DATASET_REPO_ID)
    p.add_argument("--output-dir", default="error_analysis_run")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-clusters", type=int, default=6)
    p.add_argument("--saliency-topk", type=int, default=8)
    p.add_argument("--phase-labels-json", default=None,
                    help="Opzionale: JSON {global_frame_index: 'label'} con fasi task vere, al posto del proxy.")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[main] device={device} checkpoint={args.checkpoint}")

    # --- dataset (stesso identico setup del training) ---
    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}
    #dataset_stats = dataset_metadata.stats
    dataset_stats = dataset_metadata.stats
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    dataset_stats["observation.image"]["mean"] = torch.tensor(
        IMAGENET_MEAN, dtype=torch.float32
    ).reshape(dataset_stats["observation.image"]["mean"].shape)
    dataset_stats["observation.image"]["std"] = torch.tensor(
        IMAGENET_STD, dtype=torch.float32
    ).reshape(dataset_stats["observation.image"]["std"].shape)

    probe_cfg = ACTConfig(input_features=input_features, output_features=output_features,
                           chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS)
    delta_timestamps = {"action": [i / dataset_metadata.fps for i in (probe_cfg.action_delta_indices or [0])]}
    delta_timestamps |= {k: [i / dataset_metadata.fps for i in (probe_cfg.observation_delta_indices or [0])]
                          for k in probe_cfg.image_features}

    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, delta_timestamps=delta_timestamps)
    test_ds, local_frames = build_test_subset(dataset, seed=SEED)

    # --- policy: stessa costruzione del training (build_policy + swap_in_dinov3_backbone) ---
    trial_params = {
        "dropout": 0.0293, "kl_weight": 0.0101,
        "optimizer_lr": 2.738e-4, "optimizer_weight_decay": 1.65e-5,
    }
    cfg = build_policy(trial_params, input_features, output_features)
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)
    #ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "ema" in ckpt:
        state_dict = ckpt["ema"]
        print("[main] uso i pesi EMA (ckpt['ema']) per l'evaluation.")
    else:
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        print("[main][WARN] nessun 'ema' nel checkpoint — uso i pesi raw ('model').")
    policy.load_state_dict(state_dict)
    
    #state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    #policy.load_state_dict(state_dict)
    policy.to(device)
    policy.eval()
    print(f"[main] checkpoint caricato: {args.checkpoint}")

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)

    # --- 0) inference on the test set ---
    N_CUT = 150
    EPISODE_LEN = 400
    CUT = EPISODE_LEN - N_CUT
    results = run_inference(policy, test_ds, local_frames, CUT, preprocessor, postprocessor, device,
                             batch_size=args.batch_size)
    print(f"[main] test/reg metrics: {results['reg_metrics']}")
    print(f"[main] motion metrics: {results['motion_metrics']}")

    # --- 1) breakdown per dimensione azione ---
    p1 = plot_error_breakdown(results["abs_err_mat"], out_dir)
    print(f"[1/4] breakdown per dimensione azione -> {p1}")

    # --- 2) clustering failure mode + frame rappresentativi ---
    cluster_result = cluster_failure_modes(results["abs_err_mat"], args.n_clusters, out_dir)
    frame_paths = save_cluster_representative_frames(
        test_ds, results["global_idx"], cluster_result["labels"], results["l2_err"],
        cluster_result["n_clusters"], out_dir,
    )
    print(f"[2/4] {cluster_result['n_clusters']} cluster di failure mode -> {out_dir / 'failure_clusters_pca.html'}")
    for cp in cluster_result["profiles"]:
        print(f"   cluster {cp['cluster']} (n={cp['n_frames']}): dominante={cp['dominant_error_dims']}")

    # --- 3) error vs fase (proxy, o etichette vere se fornite) ---
    phase_labels = None
    if args.phase_labels_json:
        raw = json.loads(Path(args.phase_labels_json).read_text())
        phase_labels = np.array([raw.get(str(int(gi)), "unknown") for gi in results["global_idx"]])
    p3 = plot_error_vs_phase(results["phase_proxy"], results["l2_err"], out_dir, phase_labels=phase_labels)
    print(f"[3/4] errore vs fase task -> {p3}")

    # --- 4) correlazione con saliency, only top/bottom-K ---
    from xai_robot_manipulation_v4 import ACTAdapterBackbone
    import types

    class _UnwrapDict(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, x):
            out = self.inner(x)
            return out["feature_map"] if isinstance(out, dict) else out

    def _dino_forward_with_grad(self, x: torch.Tensor) -> torch.Tensor:
        if self.dino.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        out = self.dino.model(pixel_values=x)   # niente torch.no_grad()
        return out.last_hidden_state.float()

    act_backbone_for_saliency = DinoV3BackboneAdapter(device=device)
    act_backbone_for_saliency.load_state_dict(
        {k.replace("model.backbone.", ""): v for k, v in state_dict.items() if k.startswith("model.backbone.")}
    )
    act_backbone_for_saliency.to(device).eval()
    act_backbone_for_saliency._dino_forward_no_grad = types.MethodType(
        _dino_forward_with_grad, act_backbone_for_saliency
    )
    act_backbone_for_saliency = _UnwrapDict(act_backbone_for_saliency)

    sal_result = saliency_vs_error(
        test_ds, results["global_idx"], results["l2_err"], act_backbone_for_saliency, device,
        out_dir, preprocessor, top_k=args.saliency_topk,
    )
    
    
    sal_result = saliency_vs_error(
        test_ds, results["global_idx"], results["l2_err"], act_backbone_for_saliency, device,
        out_dir, preprocessor, top_k=args.saliency_topk,
    )
    p4 = out_dir / "saliency_vs_error_report.html"
    build_saliency_report_html(sal_result, p4)
    print(f"[4/4] saliency vs errore (top/bottom-{args.saliency_topk}) -> {p4}")
    print(f"   energia media worst-K={sal_result['worst_mean_energy']:.4f} vs best-K={sal_result['best_mean_energy']:.4f}")

    # --- riepilogo ---
    summary = {
        "checkpoint": str(args.checkpoint),
        "n_test_frames": int(results["abs_err_mat"].shape[0]),
        "reg_metrics": results["reg_metrics"],
        "motion_metrics": results["motion_metrics"],
        "cluster_profiles": cluster_result["profiles"],
        "cluster_representative_frames": frame_paths,
        "saliency_worst_mean_energy": sal_result["worst_mean_energy"],
        "saliency_best_mean_energy": sal_result["best_mean_energy"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(f"[main] riepilogo salvato in {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()