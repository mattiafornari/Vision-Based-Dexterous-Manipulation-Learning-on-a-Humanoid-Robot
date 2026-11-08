
"""
evaluate_act_final.py — Fase A: valutazione OFFLINE del checkpoint finale
ACT + DINOv3-ConvNext-Tiny FROZEN (Fase 3, chunk_size=10, bs=128) on the TEST
SET mai visto (seed=42, stessi 50 episodi esclusi da train/val in
train_act_dinov3_frozen_bs128_chunk10_refine.build_train_val_subsets()).

============================================================================
COSA RIUSA (AS-IS, no reimplementazione — evita discrepanze numeriche
train<->eval, come discusso)
============================================================================
Da metrics.py:
  - regression_metrics       (RMSE/MAE/NRMSE/R2/bias/p95/corr per-dim)
  - vae_posterior_diagnostics (active_units_frac, KLD per-dim — collasso)
Da act_offline_metrics.py:
  - chunk_motion_quality     (jerk/action-rate sui chunk indipendenti)
  - plot_backbone_feature_map, plot_embedding_pca, plot_embedding_pca_plotly
Da backbone.py:
  - backbone_health          (statistiche scalari sull'embedding pooled)
Da eval_plots.py (new — utility condivise, vedi quel file per C/D/E):
  - plot_embedding_umap      (A — accanto a PCA, non al posto)
  - plot_nrmse_per_dim_bar, bootstrap_ci_per_dim   (B — CI bootstrap 95%)
  - log_wandb_metrics_table  (E — optional, non chiamato di default qui)
Da train_act_dinov3_frozen_bs128_chunk10_refine.py:
  - build_policy, swap_in_dinov3_backbone   (stessa architettura esatta)
  - BackboneFeatureHook, LatentStatsHook    (stessi hook, stesso punto)
  - make_delta_timestamps, CHUNK_SIZE, N_ACTION_STEPS, SEED, FIXED_HPARAMS,
    DATASET_ROOT, DATASET_REPO_ID

============================================================================
COSA NON FA this SCRIPT (deciso explicitly, vedi chat)
============================================================================
  - joint_limit_diagnostic (D di act_offline_metrics): remains no-op,
    ARM_JOINT_DEFAULT_OFFSET non compilato — unchanged rispetto al training.
  - distribution_shift_ratio: richiede la loss del teacher sugli STESSI
    stati — non available qui (no accesso al teacher). Se recuperi
    quel numero altrove, chiama metrics.distribution_shift_ratio() a parte.
  - XAI "vera" (immagini reali, capitolo dedicato a fine tesi): qui c'and
    only la versione leggera — sanity check del backbone su immagini
    sintetiche del test set (Fase A, qualitativo, non decisionale).
  - Closed-loop rollout (SR per fase, PhaseTracker/PickPlaceMetricsCollector):
    richiede IsaacLab live — script separato (evaluate_act_rollout.py).

============================================================================
Note on the COLLASSO already NOTO
============================================================================
Il checkpoint_best.pt di this run ha active_units_frac in calo netto already
da ~1.5k step (vedi grafico discusso in chat), verosimilmente ~0 al punto
di best_val. active_units_frac/KLD per-dim qui below sono therefore attesi
bassi/nulli — non and un bug dello script, and la diagnosi already fatta.
Riportali comunque in the report: sono il dato che sostiene la narrativa in the
capitolo di tesi, non un problema da "aggiustare" a valle.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

# --- riuso diretto, stesso file del refine finale (Fase 3) -----------------
from train_act_dinov3_frozen_bs128_chunk10_refine import (
    build_policy,
    swap_in_dinov3_backbone,
    BackboneFeatureHook,
    LatentStatsHook,
    make_delta_timestamps,
    CHUNK_SIZE,
    N_ACTION_STEPS,
    SEED,
    FIXED_HPARAMS,
    DATASET_ROOT,
    DATASET_REPO_ID,
)
from metrics import regression_metrics, vae_posterior_diagnostics, ACTION_NAMES
from act_offline_metrics import (
    chunk_motion_quality,
    plot_backbone_feature_map,
    plot_embedding_pca,
    plot_embedding_pca_plotly,
)
from backbone import backbone_health
from eval_plots import (
    plot_embedding_umap,
    plot_nrmse_per_dim_bar,
    bootstrap_ci_per_dim,
    log_wandb_metrics_table,
)

# ============================================================================
# CONFIG
# ============================================================================
# Path del checkpoint_best.pt del final_best_retrain_frozen_refine — Update
# se il run_name real differisce.
CHECKPOINT_PATH = Path(
    "/workspace/runs/act_dinov3_frozen_bs128_chunk10_refine_final/"
    "final_best_retrain_frozen_refine/checkpoint_best.pt"
)
OUT_DIR = Path("/workspace/eval/act_final_offline_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVAL_BATCH_SIZE = 128
NUM_WORKERS = 4
MAX_PCA_POINTS = 500          # subsample per leggibilita' del plot, non for the metrica
N_FEATURE_MAP_IMAGES = 4      # immagini per plot_backbone_feature_map


# ============================================================================
# Test split — IDENTICO a build_train_val_subsets() in the training script
# (stesso seed, stessa procedura di shuffle: garantisce che questi 50
# episodi siano ESATTAMENTE quelli mai visti in train/val).
# ============================================================================
def build_test_subset(dataset: LeRobotDataset, seed: int = SEED):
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

    test_idx = []
    for i, ep in enumerate(ep_col):
        ep = int(ep)
        local_frame = i - int(ep_from[ep])
        if local_frame >= CUT:
            continue
        if ep in test_ids:
            test_idx.append(i)

    print(f"[test] episodi test={len(test_ids)} | frame test={len(test_idx)} (CUT={CUT})")
    return Subset(dataset, test_idx)


# ============================================================================
# Eval loop — stessa struttura di evaluate() in the training script, esteso con
# vae diagnostics (aggregate sull'intero test set, non per-batch: la varianza
# di mu su cui si basa active_units_frac va calcolata su all i sample
# insieme, non mediata da un piccolo batch per volta) + backbone health/plots.
# ============================================================================
@torch.no_grad()
def evaluate_offline(policy: ACTPolicy, test_loader: DataLoader, preprocessor,
                      postprocessor, backbone_hook: BackboneFeatureHook,
                      vae_latent_hook: LatentStatsHook | None, device: torch.device) -> dict:
    policy.eval()

    all_pred, all_target, motion_logs = [], [], []
    mu_chunks, logvar_chunks = [], []
    pooled_chunks = []
    first_batch_images = None
    first_batch_raw_feat = None

    n_skipped = 0
    for batch_idx, raw_batch in enumerate(test_loader):
        try:
            raw_batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                         for k, v in raw_batch.items()}
        except RuntimeError as e:
            n_skipped += 1
            print(f"[eval][WARN] batch {batch_idx} scartato per errore di decodifica ({e}).")
            continue

        target_raw = raw_batch.get("action")
        batch = preprocessor(raw_batch)

        # loss forward: passa le action ground-truth, therefore attraversa also
        # il ramo vae_encoder — MA only in modalita' training (comportamento
        # standard CVAE: a inference il decoder campiona dal prior, l'encoder
        # and per costruzione inutile and the pipeline lo salta). and lo stesso
        # motivo per cui evaluate() in the training script non ha MAI prodotto
        # vae diagnostics: il forward li' and sempre in eval mode. Per
        # misurare active_units_frac/KLD nello STESSO modo con cui sono
        # sempre stati misurati durante training, tocca rientrare in training
        # mode per this singola call — poi si torna SUBITO in eval per
        # predict_action_chunk, cosi' la regressione remains deterministica
        # (niente dropout nella predizione che finisce in NRMSE/motion_quality).
        if vae_latent_hook is not None:
            policy.train()
            _ = policy(batch)
            policy.eval()
            mu, logvar = vae_latent_hook.mu_logvar()
            if mu is not None:
                mu_chunks.append(mu.detach().cpu())
                logvar_chunks.append(logvar.detach().cpu())
        else:
            _ = policy(batch)

        pred_chunk = policy.predict_action_chunk(batch) if hasattr(policy, "predict_action_chunk") else None
        if pred_chunk is not None and target_raw is not None:
            pred_raw = postprocessor(pred_chunk)
            all_pred.append(pred_raw.reshape(-1, pred_raw.shape[-1]).cpu())
            all_target.append(target_raw.reshape(-1, target_raw.shape[-1]).cpu())
            motion_logs.append(chunk_motion_quality(pred_raw))

        pooled = backbone_hook.pooled()
        if pooled is not None:
            pooled_chunks.append(pooled.detach().cpu())

        if batch_idx == 0:
            raw_feat = backbone_hook.raw()
            if raw_feat is not None and raw_feat.dim() == 4 and "observation.image" in raw_batch:
                first_batch_images = raw_batch["observation.image"].detach().cpu()
                first_batch_raw_feat = raw_feat.detach().cpu()

    if n_skipped:
        print(f"[eval][WARN] totale batch scartati per decode error: {n_skipped}")

    metrics: dict = {}

    # --- A. Regressione IL standard -----------------------------------------
    if all_pred:
        pred_cat, target_cat = torch.cat(all_pred), torch.cat(all_target)
        metrics.update(regression_metrics(pred_cat, target_cat, prefix="test/reg"))
        if motion_logs:
            keys = motion_logs[0].keys()
            metrics.update({k: sum(m[k] for m in motion_logs) / len(motion_logs) for k in keys})

        # Bar chart NRMSE per-dim + CI bootstrap (B) — riusa pred_cat/target_cat
        # already in memoria, no secondo forward del model.
        nrmse_per_dim = {name: metrics[f"test/reg/nrmse_per_dim/{name}"] for name in ACTION_NAMES}
        ci_per_dim = bootstrap_ci_per_dim(pred_cat, target_cat, ACTION_NAMES, n_boot=200)
        plot_nrmse_per_dim_bar(nrmse_per_dim, OUT_DIR / "nrmse_per_dim_test.png",
                                ci_per_dim=ci_per_dim,
                                title="NRMSE per-dimensione, test set (CI bootstrap 95%, n_boot=200)")
    else:
        print("[eval][WARN] nessuna predizione raccolta — controlla predict_action_chunk / dataset.")

    # --- D. Diagnostica posterior collapse CVAE, sull'INTERO test set ------
    if mu_chunks:
        mu_cat = torch.cat(mu_chunks, dim=0)
        logvar_cat = torch.cat(logvar_chunks, dim=0)
        metrics.update(vae_posterior_diagnostics(mu_cat, logvar_cat, prefix="test/vae"))
        print(f"[eval] vae diagnostics su {mu_cat.shape[0]} sample "
              f"(latent_dim={mu_cat.shape[-1]}): "
              f"active_units_frac={metrics.get('test/vae/active_units_frac')}")
    else:
        print("[eval][WARN] LatentStatsHook non ha catturato mu/logvar — "
              "verifica che vae_encoder_latent_output_proj esista nel modello.")

    # --- E. Backbone health, sull'intero test set ---------------------------
    if pooled_chunks:
        pooled_cat = torch.cat(pooled_chunks, dim=0)
        try:
            metrics.update(backbone_health(pooled_cat))
        except Exception as e:  # noqa: BLE001 — diagnostico, non deve bloccare il resto
            print(f"[eval][WARN] backbone_health fallita ({e}), salto.")

        # Plot PCA — subsample per leggibilita' (la metrica above usa all i
        # sample, il plot no: 500 punti bastano per vedere la struttura,
        # migliaia sovrapporrebbero i marker without aggiungere segnale).
        n = min(MAX_PCA_POINTS, pooled_cat.shape[0])
        idx = torch.randperm(pooled_cat.shape[0])[:n]
        plot_embedding_pca(pooled_cat[idx], OUT_DIR / "backbone_pca_test.png")
        plot_embedding_pca_plotly(pooled_cat[idx], OUT_DIR / "backbone_pca_test.html")
        # UMAP (A) — accanto a PCA, non al posto: no label available
        # qui (no fase/episode propagato fino a this punto), therefore
        # il plot mostra only la forma of the nuvola — vedi caveat in
        # eval_plots.plot_embedding_umap sull'interpretazione without colore.
        plot_embedding_umap(pooled_cat[idx], OUT_DIR / "backbone_umap_test.png")

    # --- Fase A: attention map leggera (sanity check, NON XAI di tesi) -----
    if first_batch_images is not None and first_batch_raw_feat is not None:
        plot_backbone_feature_map(
            first_batch_images, first_batch_raw_feat,
            OUT_DIR / "backbone_attention_test_sample.png",
            max_images=N_FEATURE_MAP_IMAGES,
        )
        print(f"[eval] attention map (sanity check, sintetico) salvata in "
              f"{OUT_DIR / 'backbone_attention_test_sample.png'} — per la XAI "
              f"vera su immagini reali, script separato a fine tesi.")

    return metrics


# ============================================================================
# Main
# ============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] device={device}")

    dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}

    #dataset_stats = dataset_metadata.stats
    dataset_stats = dataset_metadata.stats

    # Fix normalizzazione ImageNet (coerente con training/act_server/error_analysis/xai)
    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    dataset_stats["observation.image"]["mean"] = IMAGENET_MEAN
    dataset_stats["observation.image"]["std"] = IMAGENET_STD

    # cfg "probe" only per calcolare i delta_timestamps correct (identico
    # al pattern in main() del training script).
    from lerobot.policies.act.configuration_act import ACTConfig
    probe_cfg = ACTConfig(input_features=input_features, output_features=output_features,
                           chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS)
    delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices, dataset_metadata.fps)}
    delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices, dataset_metadata.fps)
                          for k in probe_cfg.image_features}

    dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
    test_ds = build_test_subset(dataset, seed=SEED)

    test_loader = DataLoader(
        test_ds, batch_size=EVAL_BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    # --- Policy: stessa architettura esatta del training. I values qui
    # below (kl_weight/kl_anneal_frac/dropout) NON influenzano le shape dei
    # parametri (only la loss and the dropout a train-time, disattivo in eval)
    # — servono only a costruire un ACTConfig valido per instanziare il
    # model previously di loading the real state_dict dal checkpoint.
    shape_only_params = {**FIXED_HPARAMS, "kl_weight": 0.01, "kl_anneal_frac": 0.5}
    cfg = build_policy(shape_only_params, input_features, output_features)
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint non trovato: {CHECKPOINT_PATH} — aggiorna CHECKPOINT_PATH "
            f"in testa allo script col percorso reale di checkpoint_best.pt."
        )
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    policy.load_state_dict(ckpt["model"])
    policy.to(device)
    print(f"[main] checkpoint caricato: step={ckpt.get('step')}, best_val={ckpt.get('best_val')}")

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)

    backbone_hook = BackboneFeatureHook(policy.model.backbone)
    vae_latent_hook = (LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
                        if hasattr(policy.model, "vae_encoder_latent_output_proj") else None)

    metrics = evaluate_offline(policy, test_loader, preprocessor, postprocessor,
                                backbone_hook, vae_latent_hook, device)

    metrics["checkpoint_step"] = ckpt.get("step")
    metrics["checkpoint_best_val"] = ckpt.get("best_val")
    out_json = OUT_DIR / "offline_test_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\n[main] metriche salvate in {out_json}")

    # --- E. W&B Table (optional) --------------------------------------------
    # this script NON apre un run W&B proprio (and eval offline standalone,
    # non un training loop) — se vuoi la tabella in un Report, decommenta e
    # passa un run already inizializzato altrove, es.:
    #   import wandb
    #   wandb_run = wandb.init(project=WANDB_PROJECT, name="offline_eval_test", job_type="eval")
    #   log_wandb_metrics_table(wandb_run, metrics)
    #   wandb_run.finish()
    # Lasciato commentato per non forzare un run W&B su ogni esecuzione dello
    # script (es. debug locale rapido without connessione).

    print("\n=== RIEPILOGO (subset chiave per la tabella di tesi) ===")
    for k in ("test/reg/nrmse_mean", "test/reg/nrmse_worst", "test/reg/r2_mean",
              "test/vae/active_units_frac", "test/vae/kld_per_dim_mean",
              "val/motion/action_rate_rms", "val/motion/action_accel_rms"):
        if k in metrics:
            print(f"  {k:35s} = {metrics[k]:.4f}")


if __name__ == "__main__":
    main()