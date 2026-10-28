"""
chunk_size_screening_dinov3_frozen_bs128.py — FASE 2: mini-screening di chunk_size
sul vincitore EFFETTIVO (ACT + DINOv3-ConvNext-Tiny, BACKBONE FROZEN, batch_size=128).

============================================================================
NOTA DI REVISIONE — perché questo file non è più "..._lora.py"
============================================================================
Lo screening originale a 4 backbone (chunk_size=100 fisso, bs=64 per DINOv3)
aveva indicato DINOv3+LoRA come vincitore. Un rerun mirato a bs=128 (per
eliminare il confound batch-size fra ResNet18, già a bs=128, e DINOv3, che
girava a bs=64) ha ribaltato il verdetto, confrontando checkpoint_best
(early-stop su nrmse_mean, step 3k per tutti e tre):

  - DINOv3-frozen-bs128:  rmse=0.260, mae=0.095, action_rate_rms=0.176
  - ResNet18-FT:          rmse=0.259, mae=0.097, action_rate_rms=0.189
  - DINOv3-LoRA-bs128:    rmse=0.2745 (PEGGIORATO rispetto a LoRA a bs=64
                          originale, 0.265 — il rerun ha danneggiato
                          proprio il candidato che doveva confermare, non
                          solo corretto il confound)

Vincitore reale: DINOv3-frozen-bs128 (miglior compromesso accuratezza/
smoothness: rmse ~pari al FT, ma action_rate_rms nettamente migliore).
Questo file adatta lo screening di chunk_size al backbone e al regime
CORRETTI (frozen, bs=128) — non più a LoRA/bs=64.

============================================================================
POSIZIONE NELLA PIPELINE A 3 FASI
============================================================================
FASE 1 (fatta, incl. rerun bs128):  backbone/regime -> vince DINOv3-frozen-bs128
FASE 2 (questo file):               backbone/regime FISSI (frozen, bs128),
                                     chunk_size variato -> sceglie chunk_size
FASE 3 (da adattare a sua volta,
        vedi train_act_dinov3_lora_pipeline_refine.py come base):
                                     backbone/regime + chunk_size scelto qui,
                                     budget esteso (40k step) -> modello finale

============================================================================
CANDIDATI CHUNK_SIZE — motivazione INVARIATA (indipendente dal backbone)
============================================================================
Fonte primaria: Zhao et al. 2023 (ACT/ALOHA, RSS), ablation ufficiale su k
(Sez. VI-A, Fig. 8a): success rate 1% a k=1 -> 44% a k=100 -> lieve calo a
k=200/400. Il loro k=100 e' pero' tarato su task molto piu' lunghi dei
tuoi (decine di secondi); resta qui SOLO come ANCORA di confronto con i
run di screening originali (tutti a chunk_size=100 implicito), non perche'
sia l'ottimo atteso per il tuo task.

Requisiti di progetto: 50Hz control loop (decimation=2, DEPLOY_NOTES.md),
episodio utile dopo CUT = 250 step = 5s.

Letteratura piu' specifica su manipolazione di precisione/dexterous (non
solo ACT originale su gripper paralleli) converge su chunk MOLTO piu'
piccoli di 100:
  - RoboAgent/MT-ACT (Bharadhwaj et al. 2023): chunk {10,20,40} testati —
    20 vince, 10 ha un calo 0-5%, 40 perde >20% ("incapacita' di
    correggere errori al crescere del chunk").
  - SERNF (Yang et al., ETH Zurich) — manipolazione dexterous IN-HAND
    (rotazione cubo, il caso piu' vicino al tuo task fra quelli trovati):
    H in {6,8,10,12,14} — H=10 il piu' robusto, H=6 degrada nettamente sul
    task piu' difficile, H piu' grandi "non migliorano consistentemente e
    riducono la stabilita' per l'aumento di esecuzione open-loop".
  - ShowUI-pi: chunk 10->20 migliora, con execution_step=1 (re-osservazione
    ad ogni step) il miglior compromesso precisione/errore.

  CHUNK_SIZE_CANDIDATES = [100, 20, 10]
    100 -> ANCORA di confronto con gli screening precedenti e con k
            ottimale di ACT originale (task piu' lunghi del tuo).
     20 -> valore vincente in DUE paper indipendenti: RoboAgent/MT-ACT E
            ShowUI-pi.
     10 -> valore vincente in SERNF, l'unico dei tre paper su manipolazione
            DEXTEROUS — il piu' rilevante per il tuo setup con mano
            Inspire RH56DFTP.

NOTA sulla comparabilita' di `val/motion/action_rate_rms`/`action_accel_rms`:
sono calcolate SUL CHUNK — la loro scala assoluta NON e' direttamente
comparabile fra candidati con chunk_size diverso. Il criterio di ranking
primario resta `val/reg/nrmse_mean` (EARLY_STOP_METRIC, indipendente dalla
lunghezza del chunk); i motion metrics vanno letti come diagnostica
secondaria, non come ranking.

NOTA su n_action_steps: settato a min(100, chunk_size) in build_policy()
(fix post-bug — vedi commento li' per il dettaglio) SOLO per soddisfare il
vincolo di costruzione di ACTConfig (n_action_steps <= chunk_size). Resta
comunque un parametro di INFERENZA, non di training (non entra nella
loss): quanto del chunk eseguire prima di ri-osservare va esplorato DOPO,
in eval, sul checkpoint vincitore — nessun retraining necessario per quello.

============================================================================
COSA CAMBIA RISPETTO ALLA VERSIONE "..._lora.py" — CORRETTO su copia fedele
di train_act_dinov3_frozen_pipeline_bs128.py (il file REALMENTE lanciato in
Fase 1, non una ricostruzione per analogia con LoRA — vedi nota di revisione
di questo blocco: la prima stesura di questo file introduceva un backbone
adapter e un optimizer a DUE gruppi copiati dalla struttura LoRA, che NON
corrispondono a come il backbone frozen e' realmente implementato/allenato
nel progetto. Corretto qui contro il sorgente vero.
============================================================================
1. Backbone: DinoV3BackboneAdapter — stesso nome/struttura del file
   realmente lanciato. Usa `DinoV3ConvNextBackbone` (backbone.py) col suo
   dtype di default (float16, NON float32 come nella prima stesura errata
   di questo file) e il suo metodo `forward(x, return_tokens=True)` (che e'
   gia' decorato `@torch.no_grad()` in backbone.py stesso — NON serve un
   wrapper no_grad locale, la prima stesura ne aggiungeva uno inutile
   perche' chiamava `self.dino.model(pixel_values=...)` bypassando il
   forward corretto del wrapper). Il freeze (`requires_grad_(False)` +
   `.eval()`) e' gia' applicato due volte, dentro `DinoV3ConvNextBackbone.
   __init__` E ridondantemente qui (`self.dino.parameters()`, non
   `self.dino.model.parameters()`) — stessa ridondanza voluta del file
   originale, non un mio aggiunta.
2. Optimizer: UN SOLO gruppo AdamW su tutti i `policy.parameters()` con
   `requires_grad=True` — il channel_adapter vi rientra automaticamente,
   NESSUN gruppo `optimizer_lr_backbone` separato. La prima stesura di
   questo file introduceva due gruppi (copiati da LoRA, dove servono
   perche' i pesi LoRA sono dentro il backbone) — errore corretto: per un
   backbone davvero frozen il file originale usa un solo gruppo, sempre.
   `optimizer_lr_backbone=0.0` resta nell'ACTConfig solo come placeholder
   richiesto dalla firma, inutilizzato (stesso pattern del file originale).
3. `optimizer_lr` (unico gruppo, governa anche il channel_adapter): ceiling
   RESTA 6e-4, INVARIATO — stessa deviazione deliberata gia' documentata
   nel file originale (soglia di sicurezza sotto 1e-3 per l'esplosione di
   gradiente nota su ResNet18, si applica a questo gruppo perche' e' lo
   stesso ruolo del gruppo "main"). Nessun ceiling separato da alzare qui:
   il punto 5 della stesura precedente di questo file (ceiling 4e-4 per
   un gruppo `optimizer_lr_backbone` inesistente) e' rimosso insieme al
   secondo gruppo.
4. Spazio di ricerca Optuna: 6 iperparametri (optimizer_lr, weight_decay,
   dropout, kl_weight, kl_anneal_frac — Fase-3-level, coerente col
   principio della Fase 2 di ereditare la ricchezza della Fase 3 — meno
   `lora_dropout` e `optimizer_lr_backbone`/`_weight_decay_backbone`, non
   applicabili a un solo gruppo frozen).
5. BATCH_SIZE: 64 -> 128, WARMUP_STEPS: 250 -> 125, SWEEP_STEPS: 4000 ->
   2000 — linear scaling rule, INVARIATI rispetto alla stesura precedente
   (questa parte era gia' corretta). FINAL_STEPS lasciato a 15_000.
6. OUTPUT_DIR_BASE / WANDB_PROJECT_BASE rinominati (frozen, non lora).
7. `dino_raw_hook` agganciato a `policy.model.backbone.dino` (il wrapper
   `DinoV3ConvNextBackbone`, che ritorna la tupla (pooled, tokens) quando
   chiamato con return_tokens=True) — NON a `.dino.model` come nella
   stesura precedente, che avrebbe agganciato l'output grezzo di HF invece
   che l'output del wrapper effettivamente usato in forward().
8. Tutto il resto (dataset, split seed=42, scheduler cosine, kill criteria,
   candidati chunk_size, augmentation con cutout, KL annealing, logging,
   GPU preflight per candidato) e' IDENTICO alla versione precedente.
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
from optuna.pruners import MedianPruner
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
from metrics import regression_metrics, capture_preclip_norm, vae_posterior_diagnostics
from backbone import DinoV3ConvNextBackbone, backbone_health
from ema import EMA
from act_offline_metrics import (
    chunk_motion_quality,
    log_sample_images,
    log_embedding_histogram,
    save_optuna_plots,
    save_optuna_plots_plotly,
    plot_backbone_feature_map,
    plot_embedding_pca,
    plot_embedding_pca_plotly,
)

# ============================================================================
# CONFIG GENERALE
# ============================================================================
DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts_dr_norsi"
TASK_DESCRIPTION = "pick the object from the desk and place it in the container"

# Base dedicata — non tocca ne' i run di screening originali ne' la Fase 3.
OUTPUT_DIR_BASE = Path("/workspace/runs/act_dinov3_frozen_bs128_chunk_size_screening")
OUTPUT_DIR_BASE.mkdir(parents=True, exist_ok=True)
WANDB_PROJECT_BASE = "g1-act-dinov3-frozen-bs128-chunk-size-screening"

CHUNK_SIZE_CANDIDATES = [20, 10]   # RILANCIO POST-FIX: chunk_size=100 e'
                                    # gia' completo (nrmse_mean=0.4226,
                                    # salvato in chunk100/) — NON va rimesso
                                    # nel loop, altrimenti main() lo riprende
                                    # da checkpoint_last.pt e lo ri-allena
                                    # inutilmente. Vedi in fondo al file come
                                    # ricomporre il riepilogo a 3 righe dopo.

N_CUT = 150
EPISODE_LEN = 400
CUT = EPISODE_LEN - N_CUT  # 250 — invariato: sufficiente per il chunk piu'
                            # lungo testato (100) senza sforare la lunghezza
                            # dell'episodio.

FREEZE_BACKBONE = True   # DINO interno genuinamente frozen; channel_adapter
                          # resta allenabile — coerente con la convenzione
                          # gia' usata per gli altri run "frozen" del progetto.

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch", "alpha_fingers", "alpha_thumb",
)

DIVERGENCE_THRESHOLD = 0.5
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE_EVALS = 5

VAL_EPISODE_FRACTION = 0.11
SEED = 42

SWEEP_STEPS = 2_000          # 4000 -> 2000: linear scaling rule, bs raddoppiato.
SWEEP_EVAL_EVERY = 500
FINAL_STEPS = 15_000         # INVARIATO — vedi nota 4 in testa al file.
FINAL_EVAL_EVERY = 1_000
METRICS_INTERVAL = 500
HIST_INTERVAL_MULT = 5
PRINT_INTERVAL = 100
CHECKPOINT_INTERVAL = 2000
IMAGE_LOG_INTERVAL = 5_000

BATCH_SIZE = 128   # 64 -> 128: allineato al regime del vincitore reale.
                    # Ripassa comunque dal preflight per OGNI candidato:
                    # chunk_size piu' grande = sequenza decoder piu' lunga
                    # = memoria di picco leggermente diversa.
GRAD_ACCUM_STEPS = 1
N_TRIALS = 10

WARMUP_STEPS = 125   # 250 -> 125: linear scaling rule, bs raddoppiato.
MIN_LR_RATIO = 0.05

NUM_WORKERS = 4

USE_AMP = True
AMP_DTYPE = torch.bfloat16
USE_EMA_FINAL_ONLY = True
EMA_DECAY = 0.999
EARLY_STOP_METRIC = "val/reg/nrmse_mean"
COMPILE_FINAL_MODEL = False
PREFETCH_FACTOR = 4

SKIP_SWEEP = False


class KillCriteriaTriggered(Exception):
    pass


# ============================================================================
# KL annealing — identico alla versione precedente
# ============================================================================
def kl_weight_at(step: int, total_steps: int, target: float, anneal_frac: float) -> float:
    anneal_steps = max(1, int(total_steps * anneal_frac))
    if step >= anneal_steps:
        return target
    return target * (step / anneal_steps)


# ============================================================================
# Augmentation LOCALE — identica alla versione precedente (cutout incluso)
# ============================================================================
def build_refine_image_augmentation():
    from torchvision.transforms import v2

    tf = v2.Compose([
        v2.RandomResizedCrop(size=(240, 424), scale=(0.85, 1.0), ratio=(1.7, 1.85)),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
        v2.GaussianNoise(sigma=0.03),
        v2.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0.0),
    ])

    @torch.no_grad()
    def _apply(img_batch: torch.Tensor) -> torch.Tensor:
        return tf(img_batch).clamp(0.0, 1.0)

    return _apply


# ============================================================================
# Backbone DINOv3 — COPIA FEDELE di DinoV3BackboneAdapter da
# train_act_dinov3_frozen_pipeline_bs128.py (il file realmente lanciato in
# Fase 1). Solo il channel_adapter e' allenato; il DINO interno e' sempre
# eval()/requires_grad=False (gia' garantito da DinoV3ConvNextBackbone
# stesso in backbone.py, il cui forward e' gia' @torch.no_grad()).
# ============================================================================
DINOV3_INPUT_SIZE = 224
RESNET18_OUT_CHANNELS = 512


class DinoV3BackboneAdapter(nn.Module):
    """Drop-in replacement per policy.model.backbone (ResNet18 stock).

    Contratto per ACT:
        input  (N, 3, H, W)
        output {"feature_map": (N, 512, Hf, Wf)}

    DINOv3 e' frozen; l'unica parte allenabile introdotta dall'adapter e'
    `channel_adapter` (Conv2d 1x1, 768 -> 512).
    """

    def __init__(self, device: torch.device):
        super().__init__()
        self.dino = DinoV3ConvNextBackbone(
            device=device,
            dtype=torch.float16,
            channels_last=True,
        )
        self.channel_adapter = nn.Conv2d(
            self.dino.embed_dim,
            RESNET18_OUT_CHANNELS,
            kernel_size=1,
            bias=True,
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
        x_resized = F.interpolate(
            x.float(),
            size=(DINOV3_INPUT_SIZE, DINOV3_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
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


def wandb_alert(wandb_run, title: str, text: str, level: str = "WARN") -> None:
    if wandb_run is None:
        return
    import wandb
    level_map = {"INFO": wandb.AlertLevel.INFO, "WARN": wandb.AlertLevel.WARN, "ERROR": wandb.AlertLevel.ERROR}
    wandb_run.alert(title=title, text=text, level=level_map.get(level, wandb.AlertLevel.WARN))


def send_pipeline_alert(wandb_project: str, title: str, text: str, level: str = "WARN") -> None:
    try:
        import wandb
        run = wandb.init(project=wandb_project, name="pipeline_alert",
                          job_type="orchestrator", reinit="create_new")
        wandb_alert(run, title, text, level)
        run.finish()
    except Exception as e:  # noqa: BLE001
        print(f"[pipeline_alert][WARN] invio alert W&B fallito ({e}) — proseguo comunque.")


# ============================================================================
# Dataset — split episodi IDENTICO a tutti i run precedenti (stesso seed).
# Le delta_timestamps dipendono da chunk_size — ricostruite per candidato
# nel main() loop.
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
          f"test(esclusi, non usati qui)={len(test_ids)} "
          f"| frame train={len(train_idx)} val={len(val_idx)} (CUT={CUT})")
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_delta_timestamps(delta_indices, fps: int):
    return [0] if delta_indices is None else [i / fps for i in delta_indices]


def _lr_mult_at(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    t = min(max((step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1), 0.0), 1.0)
    cos = 0.5 * (1 + math.cos(math.pi * t))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cos


# ============================================================================
# Policy + optimizer — build_policy prende chunk_size esplicito
# ============================================================================
def build_policy(trial_params: dict, input_features, output_features, chunk_size: int) -> ACTConfig:
    return ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=chunk_size,   # <-- UNICA vera variabile di questa fase
        # FIX: n_action_steps di default e' 100 in ACTConfig — con
        # chunk_size<100 (20, 10) ACTConfig lo rifiuta a costruzione
        # (n_action_steps deve essere <= chunk_size). Nessun impatto sul
        # comportamento per chunk_size=100 (min(100,100)==100, identico
        # al default precedente — il run gia' completato resta valido).
        n_action_steps=min(100, chunk_size),
        dropout=trial_params["dropout"],
        kl_weight=trial_params["kl_weight"],
        optimizer_lr=trial_params["optimizer_lr"],
        optimizer_weight_decay=trial_params["optimizer_weight_decay"],
        optimizer_lr_backbone=0.0,   # placeholder inutilizzato — un solo
                                      # gruppo optimizer, stesso pattern del
                                      # file originale (backbone frozen).
    )


def swap_in_dinov3_backbone(policy: ACTPolicy, device: torch.device) -> None:
    del policy.model.backbone
    policy.model.backbone = DinoV3BackboneAdapter(device=device)


def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    # UN SOLO gruppo — copia fedele del file originale. Il channel_adapter
    # rientra automaticamente (requires_grad=True), il DINOv3 interno resta
    # escluso automaticamente (requires_grad=False, impostato in
    # DinoV3ConvNextBackbone.__init__ e ribadito in DinoV3BackboneAdapter).
    params = [p for p in policy.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)


def gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats, chunk_size: int,
                          device: torch.device, out_path) -> None:
    if device.type != "cuda":
        print("[gpu_preflight] device non CUDA, salto.")
        return

    torch.cuda.reset_peak_memory_stats(device)
    free_before, total = torch.cuda.mem_get_info(device)

    ok, err = True, None
    peak = peak_reserved = weights_mem = None
    policy = optimizer = None
    try:
        probe_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        raw_batch = next(iter(probe_loader))
        raw_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_batch.items()}

        trial_params_probe = {
            "dropout": 0.1, "kl_weight": 10.0, "optimizer_lr": 1e-4,
            "optimizer_weight_decay": 1e-4,
        }
        cfg = build_policy(trial_params_probe, input_features, output_features, chunk_size)
        policy = ACTPolicy(cfg)
        swap_in_dinov3_backbone(policy, device)
        policy = policy.to(device)
        optimizer = build_optimizer(policy, cfg)
        weights_mem = torch.cuda.memory_allocated(device)

        preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=dataset_stats)
        batch = preprocessor(raw_batch)

        amp_ctx = torch.autocast(device_type="cuda", dtype=AMP_DTYPE) if USE_AMP else nullcontext()
        with amp_ctx:
            loss, _ = policy(batch)
        loss.backward()
        optimizer.step()
        peak = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    except Exception as e:  # noqa: BLE001
        ok, err = False, f"{type(e).__name__}: {e}"
    finally:
        del policy, optimizer
        torch.cuda.empty_cache()

    lines = [
        f"chunk_size testato: {chunk_size}",
        f"GPU: {torch.cuda.get_device_name(device)}",
        f"Memoria totale GPU: {total / 1e9:.1f} GB",
        f"Memoria libera PRIMA del probe: {free_before / 1e9:.1f} GB",
        f"BATCH_SIZE testato: {BATCH_SIZE}, AMP={USE_AMP}",
    ]
    if ok:
        lines += [
            f"Memoria pesi+optimizer (statica): {weights_mem / 1e9:.2f} GB",
            f"Memoria di PICCO: {peak / 1e9:.2f} GB allocata / {peak_reserved / 1e9:.2f} GB riservata",
            f"Margine stimato: {(free_before - peak) / 1e9:.2f} GB",
        ]
        if peak > free_before:
            lines.append("[ATTENZIONE] picco SUPERA il libero attuale — riduci BATCH_SIZE per questo candidato.")
    else:
        lines.append(f"[WARN] probe fallito ({err}).")

    report = "\n".join(lines)
    print(f"\n[gpu_preflight][chunk_size={chunk_size}]\n" + report + "\n")
    try:
        Path(out_path).write_text(report)
    except Exception as e:  # noqa: BLE001
        print(f"[gpu_preflight][WARN] scrittura report fallita ({e}).")


def save_checkpoint(path: Path, policy: ACTPolicy, optimizer, step: int, best_val: float,
                     ema: EMA | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": policy.state_dict(), "optimizer": optimizer.state_dict(),
               "step": step, "best_val": best_val}
    if ema is not None:
        payload["ema"] = ema.state_dict()
    torch.save(payload, path)


def try_resume(path: Path, policy: ACTPolicy, optimizer, ema: EMA | None = None) -> tuple[int, float]:
    if not path.exists():
        return 0, math.inf
    device = next(policy.parameters()).device
    ckpt = torch.load(path, map_location=device)
    policy.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    print(f"[resume] {path.name}: ripreso da step {ckpt['step']} (best_val={ckpt['best_val']:.4f})")
    return ckpt["step"], ckpt["best_val"]


@torch.no_grad()
def act_grad_norms(policy: ACTPolicy, lr: float, prefix: str = "grad") -> dict[str, float]:
    components = [("backbone", policy.model.backbone),
                  ("encoder", policy.model.encoder),
                  ("decoder", policy.model.decoder),
                  ("action_head", policy.model.action_head)]
    if hasattr(policy.model, "vae_encoder"):
        components.append(("vae_encoder", policy.model.vae_encoder))

    out, total_sq, all_finite = {}, 0.0, True
    for name, module in components:
        sq = wsq = 0.0
        finite = True
        for p in module.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            finite &= bool(torch.isfinite(g).all())
            sq += g.pow(2).sum().item()
            wsq += p.detach().pow(2).sum().item()
        norm = sq ** 0.5
        out[f"{prefix}/norm/{name}"] = norm
        out[f"{prefix}/update_ratio/{name}"] = (lr * norm) / max(wsq ** 0.5, 1e-8)
        out[f"{prefix}/finite/{name}"] = float(finite)
        total_sq += sq
        all_finite &= finite
    out[f"{prefix}/norm/total"] = total_sq ** 0.5
    out[f"{prefix}/finite/all"] = float(all_finite)
    return out


class BackboneFeatureHook:
    def __init__(self, backbone_module: nn.Module):
        self._feat = None
        backbone_module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        t = out[list(out.keys())[0]] if isinstance(out, dict) else out
        if isinstance(t, (list, tuple)):
            t = t[-1]
        self._feat = t.detach()

    def pooled(self) -> torch.Tensor | None:
        if self._feat is None:
            return None
        f = self._feat
        return f.mean(dim=(-2, -1)) if f.dim() == 4 else f.flatten(1)

    def raw(self) -> torch.Tensor | None:
        return self._feat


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


def log_computational_graph(policy: ACTPolicy, sample_batch: dict, logger, out_dir: Path):
    try:
        from torchviz import make_dot
        loss, _ = policy(sample_batch)
        dot = make_dot(loss, params=dict(policy.named_parameters()))
        png_path = out_dir / "computational_graph"
        dot.render(str(png_path), format="png", cleanup=True)
        print(f"[graph] salvato in {png_path}.png")
        wandb_run = getattr(logger, "wandb", None)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"graph/computational_graph": wandb.Image(str(png_path) + ".png")}, step=0)
    except Exception as e:  # noqa: BLE001
        print(f"[graph][WARN] logging grafo fallito ({e}), proseguo senza.")


# ============================================================================
# Training loop — identico alla versione precedente, con chunk_size/output_dir
# /wandb_project passati come parametri del candidato corrente
# ============================================================================
def train_one_config(
    trial_params: dict,
    input_features, output_features, dataset_stats,
    train_ds, val_ds,
    n_steps: int, eval_every: int,
    run_name: str,
    optuna_trial: optuna.Trial | None,
    device: torch.device,
    chunk_size: int,
    output_dir: Path,
    wandb_project: str,
    resume: bool = False,
    is_final_run: bool = False,
) -> float:
    set_seed(SEED, deterministic=is_final_run)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = build_policy(trial_params, input_features, output_features, chunk_size)
    kl_weight_target = cfg.kl_weight
    kl_anneal_frac = trial_params["kl_anneal_frac"]

    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)
    policy.train()
    policy.to(device)

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)

    optimizer = build_optimizer(policy, cfg)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
    backbone_hook = BackboneFeatureHook(policy.model.backbone)
    dino_raw_hook = BackboneFeatureHook(policy.model.backbone.dino)
    vae_latent_hook = (LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
                        if hasattr(policy.model, "vae_encoder_latent_output_proj") else None)

    ema = EMA(policy, decay=EMA_DECAY) if (is_final_run and USE_EMA_FINAL_ONLY) else None
    augment = build_refine_image_augmentation()

    if COMPILE_FINAL_MODEL and is_final_run:
        policy = torch.compile(policy)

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

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_sentinel = run_dir / "STOP_EARLY"
    last_ckpt_path = run_dir / "checkpoint_last.pt"
    best_ckpt_path = run_dir / "checkpoint_best.pt"

    logger = make_logger("wandb", log_dir=str(run_dir), project=wandb_project,
                          run_name=run_name,
                          config={**trial_params, "freeze_backbone": FREEZE_BACKBONE,
                                  "backbone": "dinov3_convnext_tiny_frozen_bs128_chunksize_screen",
                                  "chunk_size": chunk_size,
                                  "batch_size": BATCH_SIZE,
                                  "kl_weight_target": kl_weight_target,
                                  "n_cut": N_CUT, "steps": n_steps, "grad_accum": GRAD_ACCUM_STEPS,
                                  "use_amp": USE_AMP, "use_augmentation": True,
                                  "use_ema": ema is not None, "early_stop_metric": EARLY_STOP_METRIC})
    wandb_run = getattr(logger, "wandb", None)

    def alert(title: str, text: str, level: str = "WARN"):
        wandb_alert(wandb_run, title, text, level)

    step, best_val = try_resume(last_ckpt_path, policy, optimizer, ema) if resume else (0, math.inf)
    evals_without_improvement = 0
    train_iter = iter(train_loader)
    graph_logged = step > 0

    amp_ctx = torch.autocast(device_type=device.type, dtype=AMP_DTYPE) if (USE_AMP and device.type == "cuda") else nullcontext()

    def _raw_train_step(micro_batches: list[dict]) -> tuple[float, dict]:
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        last_loss_dict: dict = {}
        for mb in micro_batches:
            with amp_ctx:
                loss, loss_dict = policy(mb)
            (loss / len(micro_batches)).backward()
            total_loss += float(loss.item()) / len(micro_batches)
            last_loss_dict = loss_dict
        torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        if ema is not None:
            ema.update(policy)
        return total_loss, last_loss_dict

    def _next_preprocessed_batch(max_retries: int = 5) -> dict:
        nonlocal train_iter
        b = None
        for attempt in range(max_retries):
            try:
                b = next(train_iter)
                break
            except StopIteration:
                train_iter = iter(train_loader)
                continue
            except RuntimeError as e:
                print(f"[dataloader][WARN] decode fallito (tentativo {attempt + 1}/{max_retries}): "
                      f"{e} — salto il batch, provo il successivo.")
                continue
        if b is None:
            raise RuntimeError(f"[dataloader] {max_retries} decode falliti di fila.")
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        if augment is not None and "observation.image" in b:
            b["observation.image"] = augment(b["observation.image"])
        return preprocessor(b)

    try:
        while step < n_steps:
            micro_batches = [_next_preprocessed_batch() for _ in range(GRAD_ACCUM_STEPS)]

            mult = _lr_mult_at(step, n_steps)
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * mult
            lr = optimizer.param_groups[0]["lr"]

            current_kl_weight = kl_weight_at(step, n_steps, kl_weight_target, kl_anneal_frac)
            cfg.kl_weight = current_kl_weight

            (loss, loss_dict), captured = capture_preclip_norm(
                lambda: _raw_train_step(micro_batches), MAX_GRAD_NORM
            )()
            step += 1

            if not math.isfinite(loss):
                alert(f"Loss non finita — chunk_size={chunk_size}",
                      f"[{run_name}] step {step}: loss={loss} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"loss non finita a step {step}: {loss}")

            pre_clip_norm = captured.get("pre_clip", 0.0)
            if not math.isfinite(pre_clip_norm):
                alert(f"Gradiente non finito — chunk_size={chunk_size}",
                      f"[{run_name}] step {step}: pre_clip_norm={pre_clip_norm} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"gradiente non finito a step {step}: pre_clip_norm={pre_clip_norm}")

            if not graph_logged:
                log_computational_graph(policy, micro_batches[0], logger, run_dir)
                graph_logged = True

            logs = {"train/loss": loss, "opt/lr": lr,
                    "train/kl_weight_current": current_kl_weight,
                    "train/kl_weight_target": kl_weight_target,
                    "grad/pre_clip_norm_total": captured.get("pre_clip", float("nan")),
                    "grad/clip_active": float(captured.get("pre_clip", 0.0) > MAX_GRAD_NORM)}
            for k, v in loss_dict.items():
                logs[f"train/loss_components/{k}"] = float(v.item()) if torch.is_tensor(v) else float(v)

            if step % METRICS_INTERVAL == 0:
                logs.update(act_grad_norms(policy, lr))
                pooled = backbone_hook.pooled()
                if pooled is not None:
                    logs.update(backbone_health(pooled))
                    if is_final_run:
                        log_embedding_histogram(logger, pooled, step)
                if step % (METRICS_INTERVAL * HIST_INTERVAL_MULT) == 0:
                    last_linear = [m for m in policy.model.action_head.modules()
                                    if isinstance(m, torch.nn.Linear)]
                    if last_linear and last_linear[-1].weight.grad is not None:
                        tb = getattr(logger, "tb", logger if hasattr(logger, "w") else None)
                        if tb is not None and hasattr(tb, "w"):
                            tb.w.add_histogram("grad/hist/action_head_last_layer",
                                                last_linear[-1].weight.grad.detach().cpu(), step)
                dino_pooled = dino_raw_hook.pooled()
                if dino_pooled is not None:
                    dino_health = backbone_health(dino_pooled)
                    logs.update({f"backbone/dino_raw_{k.split('/', 1)[1]}": v for k, v in dino_health.items()})
                    logs["backbone/dino_raw_finite"] = float(torch.isfinite(dino_pooled).all())
                if vae_latent_hook is not None:
                    mu, logvar = vae_latent_hook.mu_logvar()
                    if mu is not None:
                        logs.update(vae_posterior_diagnostics(mu, logvar))

            if is_final_run and step % IMAGE_LOG_INTERVAL == 0 and "observation.image" in micro_batches[0]:
                log_sample_images(logger, micro_batches[0]["observation.image"], step)
                plots_dir = run_dir / "plots"
                plots_dir.mkdir(parents=True, exist_ok=True)
                raw_feat = backbone_hook.raw()
                if raw_feat is not None and raw_feat.dim() == 4:
                    fmap_path = plots_dir / f"backbone_attention_step{step}.png"
                    plot_backbone_feature_map(micro_batches[0]["observation.image"], raw_feat, fmap_path)
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"backbone/attention_map": wandb.Image(str(fmap_path))}, step=step)
                pooled_now = backbone_hook.pooled()
                if pooled_now is not None and pooled_now.shape[0] >= 4:
                    pca_path = plots_dir / f"backbone_pca_step{step}.png"
                    plot_embedding_pca(pooled_now, pca_path)
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"backbone/embedding_pca": wandb.Image(str(pca_path))}, step=step)

            if step % 50 == 0 or step % METRICS_INTERVAL == 0:
                logger.log(logs, step)

            if step % PRINT_INTERVAL == 0 or step == n_steps:
                main = {k: v for k, v in logs.items() if "/hist" not in k}
                print(f"[{run_name}] it {step:6d} | " + " ".join(
                    f"{k}={v:.4g}" for k, v in list(main.items())[:24]))

            if step % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(last_ckpt_path, policy, optimizer, step, best_val, ema)

            if step % eval_every == 0 or step == n_steps:
                val_loss, val_metrics = evaluate(policy, val_loader, preprocessor, postprocessor, device)
                ema_val_loss, ema_val_metrics = (None, None)
                if ema is not None:
                    ema_val_loss, ema_val_metrics = evaluate(ema.shadow, val_loader, preprocessor, postprocessor, device)

                train_loss_now = loss
                log_payload = {"val/loss": val_loss, **val_metrics}
                if ema is not None:
                    log_payload.update({"val_ema/loss": ema_val_loss,
                                         **{f"ema_{k}": v for k, v in ema_val_metrics.items()}})
                logger.log(log_payload, step)
                print(f"[{run_name}] it {step:6d} | VAL loss={val_loss:.4f} "
                      f"(train={train_loss_now:.4f}, delta={val_loss - train_loss_now:+.4f})")

                if (val_loss - train_loss_now) > DIVERGENCE_THRESHOLD:
                    alert(f"Divergenza train/val — chunk_size={chunk_size}",
                          f"[{run_name}] step {step}: val={val_loss:.4f} train={train_loss_now:.4f} "
                          f"delta={val_loss - train_loss_now:.4f} > soglia {DIVERGENCE_THRESHOLD}")

                monitor_metrics = ema_val_metrics if ema is not None else val_metrics
                current_monitor = monitor_metrics.get(EARLY_STOP_METRIC, val_loss)
                if current_monitor < best_val:
                    best_val, evals_without_improvement = current_monitor, 0
                    save_checkpoint(best_ckpt_path, policy, optimizer, step, best_val, ema)
                else:
                    evals_without_improvement += 1

                if optuna_trial is not None:
                    optuna_trial.report(current_monitor, step)
                    if optuna_trial.should_prune():
                        logger.close()
                        raise optuna.TrialPruned()

                if optuna_trial is None and evals_without_improvement >= EARLY_STOP_PATIENCE_EVALS:
                    alert(f"Early stop — chunk_size={chunk_size}",
                          f"[{run_name}] fermato a step {step}: {EARLY_STOP_PATIENCE_EVALS} eval "
                          f"senza miglioramento su {EARLY_STOP_METRIC}, best={best_val:.4f}", level="INFO")
                    raise KillCriteriaTriggered(
                        f"{EARLY_STOP_METRIC} fermo a {best_val:.4f} per {EARLY_STOP_PATIENCE_EVALS} eval "
                        f"consecutive @ step {step}."
                    )

                if stop_sentinel.exists():
                    reason = stop_sentinel.read_text().strip()
                    raise KillCriteriaTriggered(f"sentinel manuale @ step {step}: {reason}")

        if optuna_trial is None:
            ckpt_dir = run_dir / "checkpoint_final"
            policy.save_pretrained(ckpt_dir)
            try:
                preprocessor.save_pretrained(ckpt_dir)
                postprocessor.save_pretrained(ckpt_dir)
            except Exception as e:  # noqa: BLE001
                print(f"[checkpoint][WARN] salvataggio preprocessor/postprocessor fallito ({e}).")
            print(f"[{run_name}] checkpoint finale (raw) salvato in {ckpt_dir}")

    except KillCriteriaTriggered as e:
        print(f"[{run_name}][KILL] {e}")
        save_checkpoint(run_dir / f"checkpoint_killed_step{step}.pt", policy, optimizer, step, best_val, ema)
        if optuna_trial is not None:
            raise
    finally:
        logger.close()

    return best_val


@torch.no_grad()
def evaluate(policy: ACTPolicy, val_loader: DataLoader, preprocessor, postprocessor, device: torch.device):
    policy.eval()
    losses = []
    all_pred, all_target, motion_logs = [], [], []

    val_iter = iter(val_loader)
    n_skipped = 0
    while True:
        try:
            raw_batch = next(val_iter)
        except StopIteration:
            break
        except RuntimeError as e:
            n_skipped += 1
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
    if n_skipped:
        print(f"[eval][WARN] totale batch scartati per decode error in questa eval: {n_skipped}")
    metrics = {}
    if all_pred:
        pred_cat, target_cat = torch.cat(all_pred), torch.cat(all_target)
        metrics.update(regression_metrics(pred_cat, target_cat, prefix="val/reg"))
        if motion_logs:
            keys = motion_logs[0].keys()
            metrics.update({k: sum(m[k] for m in motion_logs) / len(motion_logs) for k in keys})
    return sum(losses) / max(len(losses), 1), metrics


# ============================================================================
# Optuna objective — 5 iperparametri, UN SOLO gruppo optimizer (backbone
# realmente frozen: niente optimizer_lr_backbone/weight_decay_backbone,
# niente lora_dropout). chunk_size fissato dal loop esterno in main().
# ============================================================================
def objective(trial: optuna.Trial, input_features, output_features, dataset_stats, train_ds, val_ds,
              device, chunk_size: int):
    trial_params = {
        # INVARIATO a 6e-4 — stessa deviazione deliberata dalla linear
        # scaling rule gia' documentata nel file originale (soglia sotto
        # 1e-3 per l'esplosione di gradiente nota su ResNet18).
        "optimizer_lr": trial.suggest_float("optimizer_lr", 1e-5, 6e-4, log=True),
        "optimizer_weight_decay": trial.suggest_float("optimizer_weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "kl_weight": trial.suggest_float("kl_weight", 1.0, 20.0, log=True),
        "kl_anneal_frac": trial.suggest_float("kl_anneal_frac", 0.05, 0.5),
    }

    try:
        return train_one_config(
            trial_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=SWEEP_STEPS, eval_every=SWEEP_EVAL_EVERY,
            run_name=f"sweep_trial{trial.number:03d}",
            optuna_trial=trial, device=device, chunk_size=chunk_size,
            output_dir=OUTPUT_DIR_BASE / f"chunk{chunk_size}",
            wandb_project=f"{WANDB_PROJECT_BASE}-chunk{chunk_size}",
            resume=False, is_final_run=False,
        )
    except KillCriteriaTriggered as e:
        print(f"[objective][chunk_size={chunk_size}] trial {trial.number} interrotto da kill criteria: {e}")
        raise optuna.TrialPruned()
    except Exception as e:  # noqa: BLE001
        print(f"[objective][WARN][chunk_size={chunk_size}] trial {trial.number} fallito con errore inatteso "
              f"({type(e).__name__}: {e}) — pruned, lo sweep prosegue con gli altri trial.")
        raise optuna.TrialPruned()


def main():
    import logging
    logging.getLogger("lerobot.configs.policies").setLevel(logging.ERROR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] FASE 2 — chunk_size screening (DINOv3-frozen-bs128), candidati: {CHUNK_SIZE_CANDIDATES}")
    print(f"[main] device={device} amp={USE_AMP} batch_size={BATCH_SIZE} early_stop_metric={EARLY_STOP_METRIC}")

    dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
    print(f"[main] dataset: {dataset_metadata.total_episodes} episodi, fps={dataset_metadata.fps}")

    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}
    dataset_stats = dataset_metadata.stats

    # Precarica risultati gia' completi in run precedenti (es. chunk_size=100,
    # non rilanciato qui — vedi CHUNK_SIZE_CANDIDATES sopra) cosi' il
    # riepilogo finale resta a 3 righe senza doverlo ricomporre a mano.
    summary_path_preload = OUTPUT_DIR_BASE / "chunk_size_screening_summary.json"
    if summary_path_preload.exists():
        summary = json.loads(summary_path_preload.read_text()).get("results", {})
        summary = {int(k): v for k, v in summary.items()}
        print(f"[main] precaricati risultati esistenti: {summary}")
    else:
        summary = {}   # chunk_size -> best_val (nrmse_mean) del retrain finale

    for chunk_size in CHUNK_SIZE_CANDIDATES:
        print(f"\n{'=' * 70}\n[main] === CANDIDATO chunk_size={chunk_size} ===\n{'=' * 70}")
        try:
            output_dir = OUTPUT_DIR_BASE / f"chunk{chunk_size}"
            output_dir.mkdir(parents=True, exist_ok=True)
            wandb_project = f"{WANDB_PROJECT_BASE}-chunk{chunk_size}"

            probe_cfg = ACTConfig(input_features=input_features, output_features=output_features,
                                   chunk_size=chunk_size, n_action_steps=min(100, chunk_size))
            delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices,
                                                                  dataset_metadata.fps)}
            delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices,
                                                            dataset_metadata.fps)
                                  for k in probe_cfg.image_features}

            dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
            train_ds, val_ds = build_train_val_subsets(dataset)

            gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats, chunk_size,
                                  device, output_dir / "gpu_memory_report.txt")

            study = optuna.create_study(
                study_name=f"act_dinov3_frozen_bs128_chunk_size_screen_chunk{chunk_size}",
                direction="minimize",
                sampler=TPESampler(seed=SEED),
                pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
                storage=f"sqlite:///{output_dir / 'optuna_study.db'}",
                load_if_exists=True,
            )
            if SKIP_SWEEP:
                print(f"[main][chunk_size={chunk_size}] SKIP_SWEEP=True — uso il best trial gia' in study.db.")
            else:
                n_complete = len([t for t in study.trials if t.state.name == "COMPLETE"])
                if n_complete >= N_TRIALS:
                    print(f"[main][chunk_size={chunk_size}] study gia' ha {n_complete} trial — salto lo sweep.")
                else:
                    study.optimize(
                        lambda t: objective(t, input_features, output_features, dataset_stats,
                                             train_ds, val_ds, device, chunk_size),
                        n_trials=N_TRIALS - n_complete,
                    )

            print(f"[main][chunk_size={chunk_size}] best trial: {study.best_trial.number} "
                  f"{EARLY_STOP_METRIC}={study.best_value:.4f}")

            save_optuna_plots(study, output_dir / "optuna_plots")
            save_optuna_plots_plotly(study, output_dir / "optuna_plots")

            best_params = dict(study.best_params)
            final_best_val = train_one_config(
                best_params, input_features, output_features, dataset_stats, train_ds, val_ds,
                n_steps=FINAL_STEPS, eval_every=FINAL_EVAL_EVERY,
                run_name=f"final_retrain_chunk{chunk_size}",
                optuna_trial=None, device=device, chunk_size=chunk_size,
                output_dir=output_dir, wandb_project=wandb_project,
                resume=True, is_final_run=True,
            )
            summary[chunk_size] = final_best_val

            send_pipeline_alert(wandb_project, f"chunk_size={chunk_size} completato",
                                 f"best trial {study.best_trial.number} ({EARLY_STOP_METRIC}={study.best_value:.4f}); "
                                 f"retrain finale: {EARLY_STOP_METRIC}={final_best_val:.4f}", level="INFO")

        except Exception as e:  # noqa: BLE001 — un candidato rotto non deve fermare gli altri
            print(f"[main][ERROR][chunk_size={chunk_size}] {type(e).__name__}: {e} — "
                  f"salto questo candidato, proseguo con gli altri.")
            summary[chunk_size] = None
            send_pipeline_alert(f"{WANDB_PROJECT_BASE}-chunk{chunk_size}",
                                 f"chunk_size={chunk_size} CRASHATO",
                                 f"{type(e).__name__}: {e}", level="ERROR")

    # --- Riepilogo finale — comodo per la tabella di tesi, non serve W&B ---
    summary_path = OUTPUT_DIR_BASE / "chunk_size_screening_summary.json"
    summary_path.write_text(json.dumps(
        {"early_stop_metric": EARLY_STOP_METRIC, "final_steps": FINAL_STEPS,
         "batch_size": BATCH_SIZE, "backbone": "dinov3_frozen_bs128", "results": summary},
        indent=2))
    print(f"\n{'=' * 70}\n[main] RIEPILOGO FASE 2 (chunk_size, DINOv3-frozen-bs128) — {EARLY_STOP_METRIC}\n{'=' * 70}")
    for cs, val in summary.items():
        print(f"  chunk_size={cs:>4d}  ->  {val if val is not None else 'FALLITO'}")
    print(f"[main] Riepilogo salvato in {summary_path}")
    print("[main] Imposta manualmente il chunk_size vincitore nello script di Fase 3 "
          "(backbone frozen, bs128 — ACTConfig(..., chunk_size=...)) prima di lanciarla.")


if __name__ == "__main__":
    main()