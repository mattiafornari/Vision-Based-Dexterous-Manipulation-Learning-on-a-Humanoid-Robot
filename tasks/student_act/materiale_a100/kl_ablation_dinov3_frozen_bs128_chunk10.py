"""
kl_ablation_dinov3_frozen_bs128_chunk10.py — mini-ablation DEDICATA E SEPARATA
su kl_weight / kl_anneal_frac, per risolvere il collasso posteriore del VAE
(vae/active_units_frac=0 confermato persistente in Fase 1 e Fase 2, con
annealing already verified funzionante — NOT un bug di lettura live/cache,
vedi Note in fondo al file).

============================================================================
POSIZIONE in the PIPELINE
============================================================================
Backbone/regime: DINOv3-frozen-bs128 (vincitore Fase 1).
chunk_size: 10, FISSO (vincitore Fase 2: nrmse_mean=0.1874, contro 0.2403
di chunk_size=20 e 0.4226 di chunk_size=100 — vince nettamente, coerente
con SERNF, l'unico paper citato su manipolazione dexterous).
dropout / optimizer_lr / optimizer_weight_decay: FISSI ai best_params REALI
del retrain finale di chunk_size=10 (Fase 2, confermati da wandb config del
run vincitore) — vedi FIXED_HPARAMS below.

this file and un esperimento A PARTE, previously di impostare lo spazio Optuna
di Fase 3 (train_act_dinov3_lora_pipeline_refine.py, ancora da riadattare
a frozen/bs128/chunk_size=10) — NOT va dentro Fase 3, per lo stesso motivo
di one-variable-at-a-time already applicato in the resto del progetto.

============================================================================
WORKFLOW MATEMATICO — vedi risposta in chat for the versione discorsiva
============================================================================
Schedule di annealing (IDENTICO a kl_weight_at() already in the resto of the
pipeline; here the free variable and pair (beta, a) are instead
fissata):
    beta(t; beta, a) = beta * min(1, t / (a * T))

Loss per trial (beta, a) — backbone frozen, un only gruppo optimizer:
    L(theta; beta, a) = L_recon(theta) + beta(t; beta, a) * KL(q_theta(z|x) || p(z))

Active units (Burda et al. 2015), su un batch di validazione D_val:
    AU_i(beta, a) = Var_{x in D_val}[ mu_theta,i(x) ],  i = 1..d_z
    active_units_frac(beta, a) = (1/d_z) * sum_i 1[AU_i(beta, a) > eps],  eps=0.01

Studio Optuna MULTI-goal (NOT singolo scalare, NOT grid — vedi
motivazione "grid vs Bayesian" in chat, verificata in letteratura):
    directions = ["maximize", "minimize"]
    objective(beta, a) -> (active_units_frac(beta, a), nrmse_mean(beta, a))

Selezione finale, only fra i trial che risolvono il collasso:
    S = { (beta, a) in trial pool : active_units_frac(beta, a) > 0 }
    (beta*, a*) = argmin_{(beta,a) in S} nrmse_mean(beta, a)
Se S and vuoto: collasso NOT risolvibile in this range con only
annealing — si documenta come limite noto (vedi fondo file), NOT si
insiste oltre il budget previsto.
============================================================================
"""

from __future__ import annotations

import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from optuna.samplers import TPESampler
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    print("[import][WARN] lerobot.datasets.feature_utils.dataset_to_policy_features non trovata — "
          "uso il fallback locale act_offline_metrics.dataset_to_policy_features_fallback.")
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from misc import set_seed, make_logger
# Note: vae_posterior_diagnostics NOT risulta in the copia di metrics.py che
# ho in project knowledge (probabilmente disallineata da quella real on the
# tuo workspace, where pero' and already used con success nei due script di
# Fase 1/2) — riuso l'import cosi' com'era li', NOT reimplemento la
# funzione: se this import fallisce on the tuo sistema, and un segnale che
# la tua copia locale di metrics.py and diversa da quella attesa, dimmelo.
from metrics import regression_metrics, capture_preclip_norm, vae_posterior_diagnostics
from backbone import DinoV3ConvNextBackbone, backbone_health
from act_offline_metrics import (
    build_image_augmentation,
    chunk_motion_quality,
    save_optuna_plots,
)

# ============================================================================
# CONFIG GENERALE
# ============================================================================
DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts_dr_norsi"
TASK_DESCRIPTION = "pick the object from the desk and place it in the container"

OUTPUT_DIR = Path("/workspace/runs/act_dinov3_frozen_bs128_chunk10_kl_ablation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WANDB_PROJECT = "g1-act-dinov3-frozen-bs128-chunk10-kl-ablation"

CHUNK_SIZE = 10   # FISSO — vincitore Fase 2, NOT un iperparametro here.
N_ACTION_STEPS = min(100, CHUNK_SIZE)  # stesso fix del bug di Fase 2.

# FIXED_HPARAMS — best_params REALI del retrain finale chunk_size=10
# (Fase 2, wandb config del run vincitore).
FIXED_HPARAMS = {
    "dropout": 0.02930163420191516,
    "optimizer_lr": 0.0002738121752025257,
    "optimizer_weight_decay": 0.00001653693718282442,
}

N_CUT = 150
EPISODE_LEN = 400
CUT = EPISODE_LEN - N_CUT

FREEZE_BACKBONE = True

DIVERGENCE_THRESHOLD = 0.5
MAX_GRAD_NORM = 1.0

VAL_EPISODE_FRACTION = 0.11
SEED = 42

# Budget CORTO — deliberato, and uno screening di fattibilita' (collassa /
# NOT collassa), NOT un training completo. Un only eval, a fine trial.
N_STEPS = 3_000
EVAL_EVERY = N_STEPS  # un only eval, a fine trial — coerente col budget corto.
METRICS_INTERVAL = 250   # granularita' fine per catturare active_units_frac
                          # also se collassa presto (visto already entro 1k
                          # step negli screening precedenti).
PRINT_INTERVAL = 250
WARMUP_STEPS = 50   # proporzionalmente more corto di Fase 2 (125/9000):
                     # stesso rapporto ~1.7% del budget totale.
MIN_LR_RATIO = 0.05

BATCH_SIZE = 128   # unchanged — stesso regime del vincitore Fase 1/2.
NUM_WORKERS = 4
PREFETCH_FACTOR = 4

USE_AMP = True
AMP_DTYPE = torch.bfloat16
USE_AUGMENTATION = True

N_TRIALS = 18   # 2 dimensioni, budget corto per trial — copertura adeguata
                 # per uno studio multi-goal TPE su uno spazio 2D.

# Spazio di ricerca — range ABBASSATO deliberatamente rispetto a Fase 2
# (1-20): il target confermato li' (~7.7, dentro quel range) collassa
# comunque. here si esplora la regione below quella soglia.
KL_WEIGHT_RANGE = (1e-3, 2.0)     # log-scale
KL_ANNEAL_FRAC_RANGE = (0.1, 0.9)

ACTIVE_UNITS_EPS = 0.01   # soglia standard, Burda et al. 2015


class KillCriteriaTriggered(Exception):
    pass


# ============================================================================
# KL annealing — IDENTICO a kl_weight_at() del resto of the pipeline. here
# beta e anneal_frac sono le variabili libere of the studio, NOT costanti.
# ============================================================================
def kl_weight_at(step: int, total_steps: int, target: float, anneal_frac: float) -> float:
    anneal_steps = max(1, int(total_steps * anneal_frac))
    if step >= anneal_steps:
        return target
    return target * (step / anneal_steps)


# ============================================================================
# Backbone DINOv3 — COPIA FEDELE di DinoV3BackboneAdapter (Fase 1/2, vedi
# train_act_dinov3_frozen_pipeline_bs128.py). no change here: the
# backbone NOT and la variable for this experiment.
# ============================================================================
DINOV3_INPUT_SIZE = 224
RESNET18_OUT_CHANNELS = 512


class DinoV3BackboneAdapter(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.dino = DinoV3ConvNextBackbone(device=device, dtype=torch.float16, channels_last=True)
        self.channel_adapter = nn.Conv2d(
            self.dino.embed_dim, RESNET18_OUT_CHANNELS, kernel_size=1, bias=True,
        ).to(device=device, dtype=torch.float32)
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        self.channel_adapter.train(mode)
        return self

    @staticmethod
    def _tokens_to_feature_map(tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 4:
            if tokens.shape[1] == 768:
                if tokens.shape[-2:] != (7, 7):
                    raise RuntimeError(f"DINOv3 feature map spatial inattesa: {tuple(tokens.shape)}")
                return tokens
            if tokens.shape[-1] == 768:
                if tokens.shape[1:3] != (7, 7):
                    raise RuntimeError(f"DINOv3 NHWC spatial inattesa: {tuple(tokens.shape)}")
                return tokens.permute(0, 3, 1, 2).contiguous()
            raise RuntimeError(f"DINOv3 4D output inatteso: {tuple(tokens.shape)}")
        if tokens.ndim == 3:
            n, t, c = tokens.shape
            if c != 768:
                raise RuntimeError(f"DINOv3 embedding inatteso: {tuple(tokens.shape)}, atteso C=768")
            if t == 49:
                spatial_tokens = tokens
            elif t == 50:
                spatial_tokens = tokens[:, 1:, :]
            else:
                raise RuntimeError(f"DINOv3 token count inatteso: {t}; attesi 49 o 50.")
            return spatial_tokens.transpose(1, 2).reshape(n, 768, 7, 7).contiguous()
        raise RuntimeError(f"DINOv3 output rank inatteso: ndim={tokens.ndim}, shape={tuple(tokens.shape)}")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_resized = F.interpolate(x.float(), size=(DINOV3_INPUT_SIZE, DINOV3_INPUT_SIZE),
                                   mode="bilinear", align_corners=False)
        _, tokens = self.dino(x_resized, return_tokens=True)
        spatial = self._tokens_to_feature_map(tokens).float()
        feature_map = self.channel_adapter(spatial)
        if feature_map.ndim != 4 or feature_map.shape[1] != RESNET18_OUT_CHANNELS:
            raise RuntimeError(
                f"ACT backbone contract violato: output={tuple(feature_map.shape)}, "
                f"atteso (N,{RESNET18_OUT_CHANNELS},H,W)"
            )
        return {"feature_map": feature_map}


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# ============================================================================
# Dataset — split IDENTICO a Fase 1/2 (stesso seed).
# ============================================================================
def build_train_val_subsets(dataset: LeRobotDataset, seed: int = SEED):
    n_episodes = dataset.meta.total_episodes
    r = random.Random(seed)
    ids = list(range(n_episodes))
    r.shuffle(ids)
    test_ids = set(ids[:50])
    train_val_ids = ids[50:]
    r.shuffle(train_val_ids)

    n_val = math.ceil(len(train_val_ids) * VAL_EPISODE_FRACTION)
    val_episodes = set(train_val_ids[-n_val:])
    train_episodes = set(train_val_ids[:-n_val])

    ep_from = dataset.meta.episodes["dataset_from_index"]
    ep_col = dataset.hf_dataset["episode_index"]

    train_idx, val_idx = [], []
    for i, ep in enumerate(ep_col):
        ep = int(ep)
        start = int(ep_from[ep])
        local_frame = i - start
        if local_frame >= CUT:
            continue
        if ep in train_episodes:
            train_idx.append(i)
        elif ep in val_episodes:
            val_idx.append(i)

    print(f"[dataset] episodi train={len(train_episodes)} val={len(val_episodes)} "
          f"test(esclusi)={len(test_ids)} | frame train={len(train_idx)} val={len(val_idx)} (CUT={CUT})")
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_delta_timestamps(delta_indices, fps: int):
    return [0] if delta_indices is None else [i / fps for i in delta_indices]


def _lr_mult_at(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    t = min(max((step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1), 0.0), 1.0)
    cos = 0.5 * (1 + math.cos(math.pi * t))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cos


def build_policy(kl_weight_target: float) -> ACTConfig:
    return ACTConfig(
        input_features=INPUT_FEATURES, output_features=OUTPUT_FEATURES,
        chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS,
        dropout=FIXED_HPARAMS["dropout"],
        kl_weight=kl_weight_target,
        optimizer_lr=FIXED_HPARAMS["optimizer_lr"],
        optimizer_weight_decay=FIXED_HPARAMS["optimizer_weight_decay"],
        optimizer_lr_backbone=0.0,   # inutilizzato — un only gruppo, backbone frozen.
    )


def swap_in_dinov3_backbone(policy: ACTPolicy, device: torch.device) -> None:
    del policy.model.backbone
    policy.model.backbone = DinoV3BackboneAdapter(device=device)


def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    params = [p for p in policy.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)


class LatentStatsHook:
    def __init__(self, module: torch.nn.Module):
        self._out = None
        module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._out = out.detach()

    def mu_logvar(self):
        if self._out is None:
            return None, None
        d = self._out.shape[-1] // 2
        return self._out[..., :d], self._out[..., d:]


@torch.no_grad()
def evaluate(policy: ACTPolicy, val_loader: DataLoader, preprocessor, postprocessor, device: torch.device):
    policy.eval()
    losses = []
    all_pred, all_target, motion_logs = [], [], []
    val_iter = iter(val_loader)
    while True:
        try:
            raw_batch = next(val_iter)
        except StopIteration:
            break
        except RuntimeError as e:
            print(f"[eval][WARN] batch scartato per errore di decodifica ({e}).")
            continue
        raw_batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in raw_batch.items()}
        target_raw = raw_batch.get("action")
        batch = preprocessor(raw_batch)
        loss, _ = policy(batch)
        losses.append(float(loss.item()))
        pred_chunk = policy.predict_action_chunk(batch) if hasattr(policy, "predict_action_chunk") else None
        if pred_chunk is not None and target_raw is not None:
            pred_raw = postprocessor(pred_chunk)
            all_pred.append(pred_raw.reshape(-1, pred_raw.shape[-1]).cpu())
            all_target.append(target_raw.reshape(-1, target_raw.shape[-1]).cpu())
            motion_logs.append(chunk_motion_quality(pred_raw))
    policy.train()
    metrics = {}
    if all_pred:
        pred_cat, target_cat = torch.cat(all_pred), torch.cat(all_target)
        metrics.update(regression_metrics(pred_cat, target_cat, prefix="val/reg"))
        if motion_logs:
            keys = motion_logs[0].keys()
            metrics.update({k: sum(m[k] for m in motion_logs) / len(motion_logs) for k in keys})
    return sum(losses) / max(len(losses), 1), metrics


# ============================================================================
# Training di UN trial — beta (kl_weight target) e anneal_frac liberi,
# everything il resto FISSO. Ritorna (active_units_frac_finale, nrmse_mean_finale).
# ============================================================================
def run_trial(kl_weight_target: float, kl_anneal_frac: float, train_ds, val_ds,
              device: torch.device, run_name: str) -> tuple[float, float]:
    set_seed(SEED, deterministic=False)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = build_policy(kl_weight_target)
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)
    policy.train()
    policy.to(device)

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=DATASET_STATS)
    optimizer = build_optimizer(policy, cfg)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]

    vae_latent_hook = (LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
                        if hasattr(policy.model, "vae_encoder_latent_output_proj") else None)
    if vae_latent_hook is None:
        raise RuntimeError("[kl_ablation] vae_encoder_latent_output_proj non trovato sul modello — "
                            "impossibile misurare active_units_frac, controlla la versione di lerobot.")

    augment = build_image_augmentation(USE_AUGMENTATION)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
        persistent_workers=(NUM_WORKERS > 0), prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        worker_init_fn=_seed_worker, generator=_make_generator(SEED),
        multiprocessing_context="spawn" if NUM_WORKERS > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=max(2, NUM_WORKERS // 2), pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0), prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        worker_init_fn=_seed_worker,
        multiprocessing_context="spawn" if NUM_WORKERS > 0 else None,
    )

    run_dir = OUTPUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger("wandb", log_dir=str(run_dir), project=WANDB_PROJECT,
                          run_name=run_name,
                          config={"kl_weight_target": kl_weight_target, "kl_anneal_frac": kl_anneal_frac,
                                  **FIXED_HPARAMS, "chunk_size": CHUNK_SIZE, "batch_size": BATCH_SIZE,
                                  "n_steps": N_STEPS, "freeze_backbone": FREEZE_BACKBONE})
    wandb_run = getattr(logger, "wandb", None)

    amp_ctx = torch.autocast(device_type=device.type, dtype=AMP_DTYPE) if (USE_AMP and device.type == "cuda") else nullcontext()
    train_iter = iter(train_loader)
    last_active_units_frac = 0.0

    def _next_batch():
        nonlocal train_iter
        try:
            b = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            b = next(train_iter)
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        if augment is not None and "observation.image" in b:
            b["observation.image"] = augment(b["observation.image"])
        return preprocessor(b)

    step = 0
    val_metrics_final: dict = {}
    try:
        while step < N_STEPS:
            batch = _next_batch()
            mult = _lr_mult_at(step, N_STEPS)
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * mult

            current_kl_weight = kl_weight_at(step, N_STEPS, kl_weight_target, kl_anneal_frac)
            cfg.kl_weight = current_kl_weight

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                loss, loss_dict = policy(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            step += 1

            if not math.isfinite(float(loss)):
                raise KillCriteriaTriggered(f"loss non finita a step {step}: {loss}")
            if not math.isfinite(float(grad_norm)):
                raise KillCriteriaTriggered(f"gradiente non finito a step {step}: {grad_norm}")

            logs = {"train/loss": float(loss), "opt/lr": optimizer.param_groups[0]["lr"],
                     "train/kl_weight_current": current_kl_weight,
                     "train/kl_weight_target": kl_weight_target}

            if step % METRICS_INTERVAL == 0:
                mu, logvar = vae_latent_hook.mu_logvar()
                if mu is not None:
                    vae_diag = vae_posterior_diagnostics(mu, logvar)
                    logs.update(vae_diag)
                    au_key = next((k for k in vae_diag if k.endswith("active_units_frac")), None)
                    if au_key is not None:
                        last_active_units_frac = float(vae_diag[au_key])

            if step % 50 == 0 or step % METRICS_INTERVAL == 0:
                logger.log(logs, step)
            if step % PRINT_INTERVAL == 0 or step == N_STEPS:
                print(f"[{run_name}] it {step:5d} | loss={float(loss):.4f} "
                      f"kl_cur={current_kl_weight:.4f} active_units_frac~{last_active_units_frac:.3f}")

            if step % EVAL_EVERY == 0 or step == N_STEPS:
                val_loss, val_metrics = evaluate(policy, val_loader, preprocessor, postprocessor, device)
                logger.log({"val/loss": val_loss, **val_metrics}, step)
                val_metrics_final = val_metrics
                print(f"[{run_name}] it {step:5d} | VAL loss={val_loss:.4f} "
                      f"nrmse_mean={val_metrics.get('val/reg/nrmse_mean', float('nan')):.4f}")

    except KillCriteriaTriggered as e:
        print(f"[{run_name}][KILL] {e}")
    finally:
        logger.close()

    nrmse_final = val_metrics_final.get("val/reg/nrmse_mean", float("inf"))
    return last_active_units_frac, nrmse_final


# ============================================================================
# Optuna objective — MULTI-goal: (maximize active_units_frac,
# minimize nrmse_mean). Vedi motivazione "grid vs Bayesian" in chat.
# ============================================================================
def objective(trial: optuna.Trial, train_ds, val_ds, device):
    kl_weight_target = trial.suggest_float("kl_weight", *KL_WEIGHT_RANGE, log=True)
    kl_anneal_frac = trial.suggest_float("kl_anneal_frac", *KL_ANNEAL_FRAC_RANGE)

    try:
        au_frac, nrmse = run_trial(
            kl_weight_target, kl_anneal_frac, train_ds, val_ds, device,
            run_name=f"kl_trial{trial.number:03d}",
        )
    except Exception as e:  # noqa: BLE001
        print(f"[objective][WARN] trial {trial.number} fallito ({type(e).__name__}: {e}) — "
              f"pruned, lo studio prosegue.")
        raise optuna.TrialPruned()

    return au_frac, nrmse


def main():
    import logging
    logging.getLogger("lerobot.configs.policies").setLevel(logging.ERROR)

    global INPUT_FEATURES, OUTPUT_FEATURES, DATASET_STATS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] KL ABLATION — chunk_size={CHUNK_SIZE} (FISSO) device={device} "
          f"n_steps_per_trial={N_STEPS} n_trials={N_TRIALS}")
    print(f"[main] search space: kl_weight={KL_WEIGHT_RANGE} (log) "
          f"kl_anneal_frac={KL_ANNEAL_FRAC_RANGE}")
    print(f"[main] FIXED_HPARAMS (best_params reali chunk_size=10)={FIXED_HPARAMS}")

    dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
    features = dataset_to_policy_features(dataset_metadata.features)
    OUTPUT_FEATURES = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    INPUT_FEATURES = {k: ft for k, ft in features.items() if k not in OUTPUT_FEATURES}
    DATASET_STATS = dataset_metadata.stats

    probe_cfg = ACTConfig(input_features=INPUT_FEATURES, output_features=OUTPUT_FEATURES,
                           chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS)
    delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices, dataset_metadata.fps)}
    delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices, dataset_metadata.fps)
                          for k in probe_cfg.image_features}
    dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
    train_ds, val_ds = build_train_val_subsets(dataset)

    study = optuna.create_study(
        study_name="kl_ablation_dinov3_frozen_bs128_chunk10",
        directions=["maximize", "minimize"],   # (active_units_frac, nrmse_mean)
        sampler=TPESampler(seed=SEED),
        storage=f"sqlite:///{OUTPUT_DIR / 'optuna_study.db'}",
        load_if_exists=True,
    )
    n_complete = len([t for t in study.trials if t.state.name == "COMPLETE"])
    if n_complete >= N_TRIALS:
        print(f"[main] study gia' ha {n_complete} trial completati — salto lo studio.")
    else:
        study.optimize(lambda t: objective(t, train_ds, val_ds, device), n_trials=N_TRIALS - n_complete)

    # --- Selezione: only fra i trial che risolvono il collasso ---
    solved = [t for t in study.trials if t.state.name == "COMPLETE" and t.values is not None
              and t.values[0] > 0.0]
    all_results = [
        {"trial": t.number, "kl_weight": t.params.get("kl_weight"),
         "kl_anneal_frac": t.params.get("kl_anneal_frac"),
         "active_units_frac": t.values[0] if t.values else None,
         "nrmse_mean": t.values[1] if t.values else None}
        for t in study.trials if t.state.name == "COMPLETE"
    ]

    print(f"\n{'=' * 70}\n[main] RIEPILOGO KL ABLATION — {len(all_results)} trial completati, "
          f"{len(solved)} con active_units_frac > 0\n{'=' * 70}")
    for r in sorted(all_results, key=lambda r: (r["active_units_frac"] is None, -(r["active_units_frac"] or 0))):
        print(f"  trial={r['trial']:3d}  kl_weight={r['kl_weight']:.4g}  "
              f"kl_anneal_frac={r['kl_anneal_frac']:.3f}  "
              f"active_units_frac={r['active_units_frac']:.3f}  nrmse_mean={r['nrmse_mean']:.4f}")

    winner = None
    if solved:
        winner = min(solved, key=lambda t: t.values[1])
        print(f"\n[main] VINCITORE: kl_weight={winner.params['kl_weight']:.4g} "
              f"kl_anneal_frac={winner.params['kl_anneal_frac']:.3f} "
              f"(active_units_frac={winner.values[0]:.3f}, nrmse_mean={winner.values[1]:.4f})")
    else:
        print("\n[main] NESSUN trial ha risolto il collasso (active_units_frac sempre 0) in questo "
              "range — vedi nota di metodo in fondo al file: da documentare come limite noto, non "
              "da inseguire oltre questo budget.")

    summary_path = OUTPUT_DIR / "kl_ablation_summary.json"
    summary_path.write_text(json.dumps({
        "chunk_size": CHUNK_SIZE, "fixed_hparams": FIXED_HPARAMS, "n_steps_per_trial": N_STEPS,
        "kl_weight_range": KL_WEIGHT_RANGE, "kl_anneal_frac_range": KL_ANNEAL_FRAC_RANGE,
        "all_results": all_results,
        "winner": ({"kl_weight": winner.params["kl_weight"], "kl_anneal_frac": winner.params["kl_anneal_frac"],
                     "active_units_frac": winner.values[0], "nrmse_mean": winner.values[1]}
                    if winner is not None else None),
    }, indent=2))
    print(f"[main] Riepilogo salvato in {summary_path}")

    try:
        save_optuna_plots(study, OUTPUT_DIR / "optuna_plots")
    except Exception as e:  # noqa: BLE001
        print(f"[main][WARN] plot Optuna falliti ({e}) — non bloccante, i dati sono comunque nel JSON.")


INPUT_FEATURES = None
OUTPUT_FEATURES = None
DATASET_STATS = None

if __name__ == "__main__":
    main()

# ============================================================================
# Note DI METODO — collasso posteriore VAE, cronologia of the diagnosi
# ============================================================================
# Confermato NOT essere un bug di lettura live/cache di cfg.kl_weight:
# train/kl_weight_current rampa correctly da 0 al target nei run di
# Fase 2 (verified via screenshot wandb), therefore l'annealing and applicato
# davvero — il collasso persiste comunque because' il TARGET raggiunto
# (~7.7, dentro il range Optuna 1-20 di Fase 2) e' troppo alto per questo
# task/architettura. this file testa se un target more basso risolve il
# problema. Se also here S (vedi docstring in testa) risulta vuoto, il
# collasso NOT and risolvibile con only annealing su kl_weight — servirebbe
# free-bits o un vincolo diverso on the loss, fuori from the scope di this
# ablation.