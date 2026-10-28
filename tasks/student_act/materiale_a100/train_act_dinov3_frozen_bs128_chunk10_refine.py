"""
train_act_dinov3_frozen_bs128_chunk10_refine.py — FASE 3 (refinement
finale, 40k step) sul vincitore REALE della pipeline: ACT + DINOv3-ConvNext-
Tiny FROZEN, batch_size=128, chunk_size=10.

============================================================================
PERCHE' QUESTO FILE SOSTITUISCE train_act_dinov3_lora_pipeline_refine.py
============================================================================
Quel file (scritto in un'altra chat) riadattava per errore la Fase 3 al
backbone DINOv3+LoRA — ma la Fase 1 (rerun bs128) e la Fase 2 (chunk_size
screening) avevano gia' stabilito che il vincitore reale e' DINOv3-FROZEN-
bs128, non LoRA (DINOv3-LoRA-bs128 e' arrivato TERZO: nrmse=0.2745, dietro
a frozen 0.260 e ResNet18-FT 0.259 ma con action_rate_rms nettamente
peggiore). Questo file riparte da zero sulla base corretta, recuperando
quanto pianificato nella chat "Concurrent batch size 128 and chunk size
screening feasibility":

  Fase 1 (vincitore backbone):     DINOv3-frozen-bs128
  Fase 2 (vincitore chunk_size):   chunk_size=10 (nrmse_mean=0.1874,
                                    contro 0.2403 @20 e 0.4226 @100 — SERNF)
  KL ablation (rerun corretto):    kl_weight=0.0101, kl_anneal_frac=0.520,
                                    active_units_frac=0.094, nrmse=0.1981
                                    (18 trial, soglia di collasso pulita:
                                    attivo fino a kl_weight~0.0172,
                                    collassato da kl_weight~0.0267 in su)
  Fase 3 (questo file):            refinement finale 40k step, spazio
                                    Optuna ristretto su kl_weight secondo
                                    la soglia appena trovata.

============================================================================
DIFFERENZE RISPETTO AL FILE ERRATO (train_act_dinov3_lora_pipeline_refine.py)
============================================================================
1. BACKBONE: `DinoV3BackboneAdapter`, davvero frozen (nessun `peft`/LoRA,
   nessun parametro interno allenabile — verificato con un assert a runtime).
   Solo il `channel_adapter` (Conv2d 1x1, 768->512) e' allenato.
2. OTTIMIZZATORE: UN SOLO gruppo (`policy.parameters()` con requires_grad,
   include automaticamente il channel_adapter) — non due gruppi con
   `optimizer_lr_backbone`/`optimizer_weight_decay_backbone` separati come
   nel file LoRA. Copia fedele del pattern gia' usato in Fase 1/2/KL-ablation
   per questo stesso backbone.
3. CHUNK_SIZE=10 FISSO (vincitore Fase 2, non un iperparametro qui) +
   N_ACTION_STEPS=min(100, CHUNK_SIZE)=10 — stesso fix del bug trovato in
   Fase 2 (ACTConfig valida n_action_steps<=chunk_size, il default e' 100),
   applicato qui SUBITO in build_policy() E nel probe_cfg di main().
4. SPAZIO OPTUNA ORA 2D, non 5D: dropout/optimizer_lr/optimizer_weight_decay
   sono FISSI a FIXED_HPARAMS (i best_params reali di Fase 2, gli stessi
   gia' usati per fissare la KL ablation) — stessa disciplina one-variable-
   at-a-time della KL ablation, di cui questo sweep e' la prosecuzione
   (ricerca FINE nella regione gia' isolata a budget-proxy 3k step), non
   una ricerca indipendente su tutto lo spazio che la renderebbe non
   comparabile. Solo kl_weight/kl_anneal_frac restano liberi. kl_weight
   RISTRETTO a [1e-3, 2e-2] (log) — non piu' [1,20] (quello di Fase 1/2,
   che collassava sempre) ne' [1e-3,2.0] (quello della KL ablation,
   esplorativo). Il ceiling 2e-2 sta appena sotto la soglia di collasso
   empirica trovata nella KL ablation corretta (kl_weight=0.02666 ->
   active_units_frac=0.000), sopra il piu' alto kl_weight ancora attivo
   osservato (0.01723 -> active_units_frac=0.094). kl_anneal_frac resta
   [0.1,0.9] (range della KL ablation): nei dati non c'e' una soglia netta
   su questa dimensione (trial attivi e collassati si sovrappongono su
   tutto il range), quindi restringerla non sarebbe giustificato
   empiricamente.
5. AUGMENTATION: `build_image_augmentation()` (ColorJitter+GaussianNoise,
   da act_offline_metrics.py) — NON la versione aggressiva con
   RandomResizedCrop/RandomErasing del file LoRA. Quella era motivata da
   "il backbone LoRA puo' assorbire piu' augmentation aggressiva, essendo
   parzialmente adattato"; per un backbone DAVVERO frozen vale l'avviso
   opposto gia' scritto in act_offline_metrics.py: augmentation troppo forte
   rischia di "spegnere" le feature di un backbone che non puo' adattarsi
   per compensare.
6. GUARDIA ANTI-COLLASSO NELLO SWEEP (aggiunta mia, non discussa nella chat
   originale — segnalata esplicitamente, non decisa a tua insaputa): se un
   trial Optuna arriva all'eval finale con active_units_frac==0, viene
   pruned esplicitamente (optuna.TrialPruned), anche se il suo nrmse_mean
   sarebbe stato competitivo. Motivazione: il ceiling di kl_weight (2e-2) e'
   scelto in base a UNA sola osservazione empirica (18 trial, budget 3k
   step) — un trial di Fase 3 che campiona vicino al bordo alto del range
   potrebbe collassare per rumore statistico (seed/dinamica leggermente
   diversa), e senza questa guardia `study.best_params` potrebbe comunque
   selezionare quel punto se il suo nrmse fosse basso, vanificando lo scopo
   dichiarato del refinement (risolvere/mitigare il collasso, non solo
   inseguire nrmse). Rimuovila se preferisci lasciare Optuna libero di
   fidarsi del solo ceiling numerico.
7. Nessun gradient checkpointing (irrilevante: il forward di DINOv3 gira
   gia' sotto torch.no_grad() dentro DinoV3ConvNextBackbone/adapter, quindi
   non ci sono attivazioni del backbone da tenere in memoria per il backward
   — a differenza del caso LoRA dove il gradiente doveva fluire nei delta).
8. Nessun secondo hook "dino_raw" separato dal backbone_hook principale:
   per un backbone frozen le feature RAW di DINOv3 sono per costruzione
   identiche ad ogni step (stessi pesi, mai aggiornati) — un health-check
   su di esse e' un valore costante, non un segnale diagnostico utile nel
   tempo. backbone_hook (sulle feature POST-channel_adapter, l'unica parte
   che impara) resta l'unico hook rilevante.

OUTPUT_DIR / WANDB_PROJECT / study_name dedicati — non tocca ne' lo
screening Fase 2 ne' la KL ablation, entrambi ancora disponibili come
riferimento/fallback.

Tutto il resto (split dataset seed=42, dataset dr_norsi, scheduler
cosine+warmup, kill criteria, EARLY_STOP_PATIENCE_EVALS=5, N_CUT/CUT,
DIVERGENCE_THRESHOLD, MAX_GRAD_NORM) e' INVARIATO rispetto al resto della
pipeline.
============================================================================
"""

from __future__ import annotations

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
# NOTA: vae_posterior_diagnostics non risulta nella copia di metrics.py in
# project knowledge (disallineata dalla tua copia locale, dove pero' e' gia'
# usata con successo in Fase 1/2/KL-ablation) — import as-is, non
# reimplementata. Firma/chiavi confermate identiche (vae/active_units_frac,
# prefix default "vae").
from metrics import regression_metrics, capture_preclip_norm, vae_posterior_diagnostics
from backbone import DinoV3ConvNextBackbone, backbone_health
from ema import EMA
from act_offline_metrics import (
    build_image_augmentation,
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

# DEDICATI — non tocca ne' lo screening Fase 2 (act_dinov3_frozen_bs128_
# chunk_size_screen/chunk10) ne' la KL ablation (act_dinov3_frozen_bs128_
# chunk10_kl_ablation), entrambi ancora disponibili come fallback.
OUTPUT_DIR = Path("/workspace/runs/act_dinov3_frozen_bs128_chunk10_refine_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WANDB_PROJECT = "g1-act-dinov3-frozen-bs128-chunk10-refine"

CHUNK_SIZE = 10                         # FISSO — vincitore Fase 2.
N_ACTION_STEPS = min(100, CHUNK_SIZE)   # stesso fix del bug di Fase 2 (=10 qui).

FREEZE_BACKBONE = True   # solo per logging/wandb config — il freeze reale e'
                          # imposto e verificato dentro DinoV3BackboneAdapter.

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch", "alpha_fingers", "alpha_thumb",
)

DIVERGENCE_THRESHOLD = 0.5
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE_EVALS = 5

VAL_EPISODE_FRACTION = 0.11
SEED = 42

# Budget sweep — allineato a quello della KL ablation (3000 step), che ha
# gia' dimostrato di dare segnale affidabile su active_units_frac in questo
# regime (chunk_size=10, bs=128). 4000 come nel file LoRA originale non e'
# specificamente giustificato qui — scelta editoriale, alzalo se vuoi piu'
# segnale per trial a costo di meno trial totali a parita' di budget.
SWEEP_STEPS = 3_000
SWEEP_EVAL_EVERY = 500
FINAL_STEPS = 40_000        # Fase 3 vera.
FINAL_EVAL_EVERY = 1_000
METRICS_INTERVAL = 500
HIST_INTERVAL_MULT = 5
PRINT_INTERVAL = 100
CHECKPOINT_INTERVAL = 2000
IMAGE_LOG_INTERVAL = 5_000

BATCH_SIZE = 128   # vincitore reale Fase 1, non 64.
GRAD_ACCUM_STEPS = 1
# 2 iperparametri (kl_weight/kl_anneal_frac, vedi FIXED_HPARAMS sotto —
# dropout/optimizer_lr/optimizer_weight_decay NON sono piu' liberi, stessa
# dimensionalita' della KL ablation, non i 5 di Fase 2) — scelta editoriale,
# alzalo se hai budget.
N_TRIALS = 15

# FIXED_HPARAMS — best_params REALI del retrain finale chunk_size=10 (Fase 2,
# gia' usati per fissare la KL ablation). Disciplina one-variable-at-a-time:
# Fase 3 isola l'effetto di kl_weight/kl_anneal_frac, non li confonde con una
# nuova ricerca su lr/wd/dropout che renderebbe l'ablation precedente non
# comparabile con questo sweep.
FIXED_HPARAMS = {
    "dropout": 0.02930163420191516,
    "optimizer_lr": 0.0002738121752025257,
    "optimizer_weight_decay": 0.00001653693718282442,
}

WARMUP_STEPS = 125   # linear scaling rule, bs 64->128 (stesso rapporto di Fase 1/2).
MIN_LR_RATIO = 0.05

NUM_WORKERS = 4

USE_AMP = True
AMP_DTYPE = torch.bfloat16
USE_EMA_FINAL_ONLY = True
EMA_DECAY = 0.999
EARLY_STOP_METRIC = "val/reg/nrmse_mean"
COMPILE_FINAL_MODEL = False
PREFETCH_FACTOR = 4

SKIP_SWEEP = True #False

# --- Spazio Optuna per kl_weight/kl_anneal_frac -----------------------------
# kl_weight: RISTRETTO secondo la KL ablation corretta (18 trial, chunk_size=10
# fisso, 3000 step/trial). Soglia empirica pulita: attivo fino a kl_weight~
# 0.0172 (active_units_frac=0.094), collassato da kl_weight~0.0267 in su
# (active_units_frac=0.000, MAI un valore intermedio osservato in quella
# fascia). Ceiling qui = 0.02, con margine sotto 0.0267 e sopra 0.0172.
# kl_anneal_frac: INVARIATO [0.1,0.9] rispetto alla KL ablation — nei dati
# non emerge una soglia netta su questa dimensione (trial attivi/collassati
# si sovrappongono su tutto il range), restringerla non sarebbe giustificato.
KL_WEIGHT_RANGE = (1e-3, 2e-2)
KL_ANNEAL_FRAC_RANGE = (0.1, 0.9)

# Guardia anti-collasso nello sweep — vedi punto 6 in testa al file.
PRUNE_ON_ZERO_ACTIVE_UNITS = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class KillCriteriaTriggered(Exception):
    pass


# ============================================================================
# KL annealing — identico al resto della pipeline
# ============================================================================
def kl_weight_at(step: int, total_steps: int, target: float, anneal_frac: float) -> float:
    """Linear KL annealing: 0 -> target sui primi anneal_frac*total_steps
    step, poi target fisso. Vedi kl_ablation_dinov3_frozen_bs128_chunk10.py
    per la derivazione matematica completa e la verifica che l'annealing sia
    davvero live (non un no-op cacheato) — gia' confermata in Fase 2."""
    anneal_steps = max(1, int(total_steps * anneal_frac))
    if step >= anneal_steps:
        return target
    return target * (step / anneal_steps)


# ============================================================================
# Backbone DINOv3 FROZEN — copia fedele di DinoV3BackboneAdapter (Fase 1/2/
# KL-ablation, train_act_dinov3_frozen_pipeline_bs128.py). NON e' la
# variabile di questo esperimento, nessuna modifica qui.
# ============================================================================
DINOV3_INPUT_SIZE = 224
RESNET18_OUT_CHANNELS = 512


class DinoV3BackboneAdapter(nn.Module):
    """DINOv3 backbone REALMENTE frozen: nessun parametro interno allenabile,
    nessun PEFT/LoRA. Solo il channel_adapter (Conv2d 1x1, ResNet18-
    compatibile) e' allenato con gradiente vero — un solo gruppo optimizer,
    nessuna separazione lr/weight_decay per il "backbone" (che non ha nulla
    da allenare oltre all'adapter)."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.dino = DinoV3ConvNextBackbone(device=device, dtype=torch.float32, channels_last=True)
        for p in self.dino.model.parameters():
            p.requires_grad_(False)
        self.dino.model.eval()

        n_total_dino = sum(p.numel() for p in self.dino.model.parameters())
        n_trainable_dino = sum(p.numel() for p in self.dino.model.parameters() if p.requires_grad)
        if n_trainable_dino != 0:
            raise RuntimeError(
                f"[frozen] atteso 0 parametri allenabili nel DINOv3 interno, trovati "
                f"{n_trainable_dino}/{n_total_dino} — freeze non applicato correttamente."
            )
        print(f"[frozen] backbone DINOv3 interno: 0/{n_total_dino} parametri allenabili (freeze verificato).")

        self.channel_adapter = nn.Conv2d(
            self.dino.embed_dim, RESNET18_OUT_CHANNELS, kernel_size=1, bias=True,
        ).to(device=device, dtype=torch.float32)
        n_adapter = sum(p.numel() for p in self.channel_adapter.parameters())
        print(f"[frozen] channel_adapter: {n_adapter} parametri allenabili (unica parte del backbone che impara).")

    def train(self, mode: bool = True):
        # Il DINO interno resta SEMPRE in eval(), a prescindere da `mode`:
        # niente dropout/BN-update su pesi che non verranno mai aggiornati.
        super().train(mode)
        self.dino.model.eval()
        self.channel_adapter.train(mode)
        return self

    def _dino_forward_no_grad(self, x: torch.Tensor) -> torch.Tensor:
        if self.dino.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            out = self.dino.model(pixel_values=x)
            tokens = out.last_hidden_state
        return tokens.float()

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
        tokens = self._dino_forward_no_grad(x_resized)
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


def send_pipeline_alert(title: str, text: str, level: str = "WARN") -> None:
    try:
        import wandb
        run = wandb.init(project=WANDB_PROJECT, name="pipeline_alert",
                          job_type="orchestrator", reinit="create_new")
        wandb_alert(run, title, text, level)
        run.finish()
    except Exception as e:  # noqa: BLE001
        print(f"[pipeline_alert][WARN] invio alert W&B fallito ({e}) — proseguo comunque.")


# ============================================================================
# Dataset — split IDENTICO al resto della pipeline (stesso seed, stessa
# procedura) — comparabilita' con Fase 1/2/KL-ablation preservata.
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

    N_CUT = 150
    EPISODE_LEN = 400
    CUT = EPISODE_LEN - N_CUT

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
# Policy + optimizer — UN SOLO gruppo (backbone davvero frozen)
# ============================================================================
def build_policy(trial_params: dict, input_features, output_features) -> ACTConfig:
    return ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=CHUNK_SIZE,            # FISSO — vincitore Fase 2.
        n_action_steps=N_ACTION_STEPS,    # fix del bug n_action_steps<=chunk_size.
        dropout=trial_params["dropout"],
        kl_weight=trial_params["kl_weight"],   # TARGET post-annealing, vedi kl_weight_at()
        optimizer_lr=trial_params["optimizer_lr"],
        optimizer_weight_decay=trial_params["optimizer_weight_decay"],
        optimizer_lr_backbone=0.0,   # placeholder inutilizzato — un solo gruppo optimizer.
    )


def swap_in_dinov3_backbone(policy: ACTPolicy, device: torch.device) -> None:
    del policy.model.backbone
    policy.model.backbone = DinoV3BackboneAdapter(device=device)


def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    # UN SOLO gruppo — il channel_adapter rientra automaticamente
    # (requires_grad=True), il DINOv3 interno resta escluso automaticamente
    # (requires_grad=False, impostato in DinoV3BackboneAdapter.__init__).
    params = [p for p in policy.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)


def gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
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
            "dropout": 0.1, "kl_weight": 0.01, "optimizer_lr": 1e-4,
            "optimizer_weight_decay": 1e-4,
        }
        cfg = build_policy(trial_params_probe, input_features, output_features)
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
        f"GPU: {torch.cuda.get_device_name(device)}",
        f"Memoria totale GPU: {total / 1e9:.1f} GB",
        f"Memoria libera PRIMA del probe: {free_before / 1e9:.1f} GB",
        f"BATCH_SIZE testato: {BATCH_SIZE}, chunk_size={CHUNK_SIZE}, AMP={USE_AMP} "
        f"({AMP_DTYPE if USE_AMP else 'n/a'}) — backbone frozen, nessun backward su DINOv3.",
    ]
    if ok:
        lines += [
            f"Memoria pesi+optimizer (statica): {weights_mem / 1e9:.2f} GB",
            f"Memoria di PICCO: {peak / 1e9:.2f} GB allocata / {peak_reserved / 1e9:.2f} GB riservata",
            f"Margine stimato: {(free_before - peak) / 1e9:.2f} GB",
        ]
        if peak > free_before:
            lines.append("[ATTENZIONE] picco SUPERA il libero attuale — riduci BATCH_SIZE prima di lanciare lo sweep.")
    else:
        lines.append(f"[WARN] probe fallito ({err}).")

    report = "\n".join(lines)
    print("\n[gpu_preflight]\n" + report + "\n")
    try:
        Path(out_path).write_text(report)
    except Exception as e:  # noqa: BLE001
        print(f"[gpu_preflight][WARN] scrittura report fallita ({e}).")


# ============================================================================
# Checkpoint / resume — invariato
# ============================================================================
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


# ============================================================================
# Diagnostica per-componente — stessa firma del resto della pipeline
# ============================================================================
@torch.no_grad()
def act_grad_norms(policy: ACTPolicy, lr: float, prefix: str = "grad") -> dict[str, float]:
    components = [("backbone", policy.model.backbone),   # ora = solo channel_adapter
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
    """Hook sul backbone (post-channel_adapter — l'unica parte che impara
    davvero in questo file). Nessun hook separato sulle feature RAW di
    DINOv3: per un backbone frozen sono costanti nel tempo, un health-check
    su di esse non porta segnale diagnostico aggiuntivo (a differenza del
    caso LoRA, dove isolava adattamento-che-degrada da adapter-che-impara-male)."""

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
    """Cattura mu/logvar da vae_encoder_latent_output_proj — CONFERMATO su
    modeling_act.py reale, split [mu, logvar]. Attivo solo durante training
    (use_vae and self.training)."""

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
# Training loop
# ============================================================================
def train_one_config(
    trial_params: dict,
    input_features, output_features, dataset_stats,
    train_ds, val_ds,
    n_steps: int, eval_every: int,
    run_name: str,
    optuna_trial: optuna.Trial | None,
    device: torch.device,
    resume: bool = False,
    is_final_run: bool = False,
) -> float:
    set_seed(SEED, deterministic=is_final_run)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = build_policy(trial_params, input_features, output_features)
    kl_weight_target = cfg.kl_weight  # salvato PRIMA di iniziare a mutare cfg.kl_weight sotto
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
    vae_latent_hook = (LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
                        if hasattr(policy.model, "vae_encoder_latent_output_proj") else None)

    ema = EMA(policy, decay=EMA_DECAY) if (is_final_run and USE_EMA_FINAL_ONLY) else None
    augment = build_image_augmentation(enabled=True)   # versione conservativa — vedi punto 5 in testa al file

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

    run_dir = OUTPUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_sentinel = run_dir / "STOP_EARLY"
    last_ckpt_path = run_dir / "checkpoint_last.pt"
    best_ckpt_path = run_dir / "checkpoint_best.pt"

    logger = make_logger("wandb", log_dir=str(run_dir), project=WANDB_PROJECT,
                          run_name=run_name,
                          config={**trial_params, "freeze_backbone": FREEZE_BACKBONE,
                                  "backbone": "dinov3_convnext_tiny_frozen",
                                  "chunk_size": CHUNK_SIZE, "n_action_steps": N_ACTION_STEPS,
                                  "kl_weight_target": kl_weight_target,
                                  "steps": n_steps, "grad_accum": GRAD_ACCUM_STEPS,
                                  "use_amp": USE_AMP, "use_augmentation": True,
                                  "use_ema": ema is not None, "early_stop_metric": EARLY_STOP_METRIC})
    wandb_run = getattr(logger, "wandb", None)

    def alert(title: str, text: str, level: str = "WARN"):
        wandb_alert(wandb_run, title, text, level)

    step, best_val = try_resume(last_ckpt_path, policy, optimizer, ema) if resume else (0, math.inf)
    evals_without_improvement = 0
    last_active_units_frac: float | None = None   # per la guardia anti-collasso, vedi punto 6 in testa al file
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
                alert("Loss non finita — ACT+DINOv3-frozen-refine",
                      f"[{run_name}] step {step}: loss={loss} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"loss non finita a step {step}: {loss}")

            pre_clip_norm = captured.get("pre_clip", 0.0)
            if not math.isfinite(pre_clip_norm):
                alert("Gradiente non finito — ACT+DINOv3-frozen-refine",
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
                if vae_latent_hook is not None:
                    mu, logvar = vae_latent_hook.mu_logvar()
                    if mu is not None:
                        vae_diag = vae_posterior_diagnostics(mu, logvar)
                        logs.update(vae_diag)
                        au_key = next((k for k in vae_diag if k.endswith("active_units_frac")), None)
                        if au_key is not None:
                            last_active_units_frac = float(vae_diag[au_key])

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
                    try:
                        pca_html_path = plots_dir / f"backbone_pca_step{step}.html"
                        fig_plotly = plot_embedding_pca_plotly(pooled_now, pca_html_path)
                        if fig_plotly is not None and wandb_run is not None:
                            import wandb
                            wandb_run.log({"backbone/embedding_pca_interactive": wandb.Plotly(fig_plotly)}, step=step)
                    except Exception as e:  # noqa: BLE001
                        print(f"[plotly][WARN] logging PCA interattiva fallito ({e}), proseguo senza.")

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
                      f"(train={train_loss_now:.4f}, delta={val_loss - train_loss_now:+.4f}) "
                      f"active_units_frac~{last_active_units_frac}")

                if (val_loss - train_loss_now) > DIVERGENCE_THRESHOLD:
                    alert("Divergenza train/val ACT+DINOv3-frozen-refine",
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

                    # --- GUARDIA ANTI-COLLASSO — vedi punto 6 in testa al file ---
                    if (PRUNE_ON_ZERO_ACTIVE_UNITS and step == n_steps
                            and last_active_units_frac is not None and last_active_units_frac <= 0.0):
                        print(f"[{run_name}][prune] active_units_frac=0 all'eval finale — "
                              f"pruned nonostante nrmse={current_monitor:.4f} "
                              f"(kl_weight={trial_params['kl_weight']:.4g}, "
                              f"kl_anneal_frac={trial_params['kl_anneal_frac']:.3f}).")
                        logger.close()
                        raise optuna.TrialPruned()

                if optuna_trial is None and evals_without_improvement >= EARLY_STOP_PATIENCE_EVALS:
                    alert("Early stop ACT+DINOv3-frozen-refine",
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
            print(f"[{run_name}] checkpoint finale (raw, deploy) salvato in {ckpt_dir}")

            if ema is not None:
                ema_dir = run_dir / "checkpoint_final_ema"
                policy_ema = ACTPolicy(cfg)
                swap_in_dinov3_backbone(policy_ema, device)
                policy_ema.load_state_dict(ema.state_dict())
                policy_ema.save_pretrained(ema_dir)
                try:
                    preprocessor.save_pretrained(ema_dir)
                    postprocessor.save_pretrained(ema_dir)
                except Exception as e:  # noqa: BLE001
                    print(f"[checkpoint][WARN] preprocessor/postprocessor EMA falliti ({e}).")
                print(f"[{run_name}] checkpoint EMA salvato in {ema_dir}")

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
# Optuna objective + main — 2 iperparametri LIBERI (kl_weight [ristretto],
# kl_anneal_frac). dropout/optimizer_lr/optimizer_weight_decay FISSI a
# FIXED_HPARAMS: stessa disciplina one-variable-at-a-time della KL ablation,
# questo sweep ne e' la naturale prosecuzione (ricerca fine nella regione
# gia' isolata), non una nuova ricerca indipendente su tutto lo spazio.
# ============================================================================
def objective(trial: optuna.Trial, input_features, output_features, dataset_stats, train_ds, val_ds, device):
    trial_params = {
        **FIXED_HPARAMS,
        "kl_weight": trial.suggest_float("kl_weight", *KL_WEIGHT_RANGE, log=True),
        "kl_anneal_frac": trial.suggest_float("kl_anneal_frac", *KL_ANNEAL_FRAC_RANGE),
    }

    try:
        return train_one_config(
            trial_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=SWEEP_STEPS, eval_every=SWEEP_EVAL_EVERY,
            run_name=f"sweep_trial{trial.number:03d}",
            optuna_trial=trial, device=device, resume=False,
            is_final_run=False,
        )
    except KillCriteriaTriggered as e:
        print(f"[objective] trial {trial.number} interrotto da kill criteria: {e}")
        raise optuna.TrialPruned()
    except Exception as e:  # noqa: BLE001
        print(f"[objective][WARN] trial {trial.number} fallito con errore inatteso "
              f"({type(e).__name__}: {e}) — pruned, lo sweep prosegue con gli altri trial.")
        raise optuna.TrialPruned()


def main():
    import logging
    logging.getLogger("lerobot.configs.policies").setLevel(logging.ERROR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] FASE 3 VERA — refinement finale (DINOv3-frozen-bs128, chunk_size={CHUNK_SIZE}) — "
          f"device={device} amp={USE_AMP} early_stop_metric={EARLY_STOP_METRIC}")
    print(f"[main] kl_weight range={KL_WEIGHT_RANGE} (log) kl_anneal_frac range={KL_ANNEAL_FRAC_RANGE} "
          f"— ristretto secondo la KL ablation corretta (vincitore: kl_weight=0.0101, "
          f"kl_anneal_frac=0.520, active_units_frac=0.094, nrmse=0.1981).")
    print(f"[main] FIXED_HPARAMS (best_params reali chunk_size=10, Fase 2)={FIXED_HPARAMS}")
    print(f"[main] OUTPUT_DIR={OUTPUT_DIR} WANDB_PROJECT={WANDB_PROJECT}")

    try:
        dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
        print(f"[main] dataset: {dataset_metadata.total_episodes} episodi, fps={dataset_metadata.fps}")

        features = dataset_to_policy_features(dataset_metadata.features)
        output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
        input_features = {k: ft for k, ft in features.items() if k not in output_features}
        print(f"[main] input_features={list(input_features)} output_features={list(output_features)}")

        #dataset_stats = dataset_metadata.stats
        dataset_stats = dataset_metadata.stats
        # --- FIX: backbone DINOv3 è frozen e pretrained su ImageNet — deve
        # vedere la normalizzazione della sua pretraining, non le stats del
        # dataset di rollout (vedi discussione + letteratura). ---
        dataset_stats["observation.image"]["mean"] = torch.tensor(
            IMAGENET_MEAN, dtype=torch.float32
        ).reshape(dataset_stats["observation.image"]["mean"].shape)
        dataset_stats["observation.image"]["std"] = torch.tensor(
            IMAGENET_STD, dtype=torch.float32
        ).reshape(dataset_stats["observation.image"]["std"].shape)
        
        probe_cfg = ACTConfig(input_features=input_features, output_features=output_features,
                               chunk_size=CHUNK_SIZE, n_action_steps=N_ACTION_STEPS)
        delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices, dataset_metadata.fps)}
        delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices, dataset_metadata.fps)
                              for k in probe_cfg.image_features}

        dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
        train_ds, val_ds = build_train_val_subsets(dataset)

        gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
                              device, OUTPUT_DIR / "gpu_memory_report.txt")

        study = optuna.create_study(
            study_name="act_dinov3_frozen_bs128_chunk10_refine_final",
            direction="minimize",
            sampler=TPESampler(seed=SEED),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
            storage=f"sqlite:///{OUTPUT_DIR / 'optuna_study.db'}",
            load_if_exists=True,
        )
        if SKIP_SWEEP:
            print("[main] SKIP_SWEEP=True — uso il best trial gia' in study.db, nessun nuovo trial.")
        else:
            n_complete = len([t for t in study.trials if t.state.name == "COMPLETE"])
            if n_complete >= N_TRIALS:
                print(f"[main] study gia' ha {n_complete} trial completati — salto lo sweep.")
            else:
                study.optimize(
                    lambda t: objective(t, input_features, output_features, dataset_stats, train_ds, val_ds, device),
                    n_trials=N_TRIALS - n_complete,
                )

        print(f"[main] best trial: {study.best_trial.number} {EARLY_STOP_METRIC}={study.best_value:.4f}")
        print(f"[main] best params: {study.best_params}")

        save_optuna_plots(study, OUTPUT_DIR / "optuna_plots")
        save_optuna_plots_plotly(study, OUTPUT_DIR / "optuna_plots")

        #best_params = dict(study.best_params)
        best_params = {**FIXED_HPARAMS, **study.best_params}

        train_one_config(
            best_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=FINAL_STEPS, eval_every=FINAL_EVAL_EVERY,
            #run_name="final_best_retrain_frozen_refine",
            run_name="final_best_retrain_frozen_refine_imagenetnorm",
            optuna_trial=None, device=device,
            resume=True,
            is_final_run=True,
        )

        send_pipeline_alert("Pipeline ACT+DINOv3-frozen-refine completata",
                             f"Best trial {study.best_trial.number} ({EARLY_STOP_METRIC}={study.best_value:.4f}); "
                             f"retrain finale terminato regolarmente. Confronta contro il best checkpoint "
                             f"della KL ablation (chunk10) PRIMA di considerarlo il modello finale di tesi.",
                             level="INFO")

    except Exception as e:  # noqa: BLE001
        send_pipeline_alert("Pipeline ACT+DINOv3-frozen-refine CRASHATA",
                             f"{type(e).__name__}: {e}", level="ERROR")
        raise


if __name__ == "__main__":
    main()