"""
train_act_dinov3_pipeline.py — ACT + DINOv3 ConvNeXt-Tiny (FROZEN) su dataset
G1 pick&place. Derivato da train_act_resnet18_pipeline.py (fix LR incluso) —
STESSA pipeline (dataset split, Optuna, training loop, checkpoint, eval),
UNICA differenza: il backbone visivo.

============================================================================
PERCHE' QUESTO FILE E' SEPARATO (non un flag nel file ResNet18)
============================================================================
ACTConfig stock valida `vision_backbone` e accetta SOLO varianti ResNet
(torchvision, via IntermediateLayerGetter + `replace_final_stride_with_dilation`,
parametro ResNet-specifico). Non esiste un path "vision_backbone=dinov3" in
ACTConfig — confermato sia dalla versione corrente che da versioni storiche
del sorgente LeRobot (`__post_init__` solleva ValueError se il nome non
inizia per "resnet").

STRATEGIA (stessa usata in letteratura, vedi sotto): NON si tocca
`cfg.vision_backbone` (resta "resnet18" — serve a dimensionare correttamente
`img_feat_input_proj` e le altre parti interne di ACT che assumono 512
canali in ingresso). Si costruisce `ACTPolicy(cfg)` normale, poi si
SOSTITUISCE `policy.model.backbone` con `DinoV3BackboneAdapter` (vedi sotto)
che espone lo STESSO contratto (N,3,H,W) -> (N,512,h,w) del ResNet18
originale. Tutto il resto dell'architettura ACT (encoder/decoder/action_head/
vae_encoder/img_feat_input_proj) resta IDENTICO al file ResNet18 — coerente
con "ablation sul solo backbone visivo" (con la riserva discussa in chat:
DINOv3 e' frozen, ResNet18 e' fine-tuned end-to-end — non e' un'ablation a
variabile singola in senso stretto, e' un confronto fra configurazioni
best-practice per ciascun backbone, dichiaralo esplicitamente in tesi).

LETTERATURA A SUPPORTO (verificato in chat, non un'invenzione):
  - "Robots that Collaborate" (arXiv 2606.16490): ACT-style con DINOv3
    ViT-Base FROZEN, feature map proiettate con conv 1x1 + flatten in token
    — stesso pattern usato qui (adapter 1x1, vedi DinoV3BackboneAdapter).
  - "DINOv3-Diffusion Policy" (arXiv 2509.17684): confronto sistematico
    ResNet18 vs DINOv3 sotto frozen/fine-tuned/scratch, stesso spirito di
    questa ablation.

============================================================================
VERIFICATO SUL SORGENTE REALE (github.com/huggingface/lerobot,
src/lerobot/policies/act/modeling_act.py — letto direttamente, non piu'
dedotto) — i 3 punti seguenti erano "DA VERIFICARE" e ora sono CONFERMATI:

  1. `self.backbone(img)["feature_map"]` — il backbone DEVE restituire un
     dict con ESATTAMENTE questa chiave, non un tensore nudo.
     `IntermediateLayerGetter` lo fa automaticamente per ResNet18 stock
     (`return_layers={"layer4": "feature_map"}`). BUG REALE trovato e
     corretto: `DinoV3BackboneAdapter.forward()` restituiva un tensore nudo —
     avrebbe sollevato `TypeError: 'Tensor' object is not subscriptable` al
     primo forward reale attraverso `ACT.forward()` (il mio
     `quick_check_dinov3.py` non l'aveva beccato: testava
     `policy.model.backbone(x)` isolato, non l'intero `ACT.forward()` —
     gap nel check, non solo nel training file). Ora `forward()` restituisce
     `{"feature_map": ...}`, vedi sotto.

  2. Le posizioni embedding immagine sono calcolate DINAMICAMENTE:
     `ACTSinusoidalPositionEmbedding2d.forward(x)` deriva tutto da `x.shape`
     a runtime (`not_mask = torch.ones_like(x[0, :1])` per H,W) — nessun
     hardcode sulla risoluzione ResNet18. La spatial resolution 7x7 di
     DINOv3 (diversa da quella nativa di ResNet18 sullo stesso input
     240x424) NON rompe nulla — pattern DETR-style confermato, non solo
     assunto.

  3. `RESNET18_OUT_CHANNELS=512` confermato esatto: `ACT.__init__` costruisce
     `encoder_img_feat_input_proj = nn.Conv2d(backbone_model.fc.in_features,
     config.dim_model, kernel_size=1)` — `backbone_model.fc.in_features` per
     ResNet18 e' 512, e questa costruzione avviene PRIMA dello swap (cfg
     tenuto a "resnet18" apposta, vedi sopra) — dimensionamento corretto per
     costruzione, non per fortuna.

  4. Split mu/logvar in `LatentStatsHook` (vedi sotto): confermato
     `mu = latent_pdf_params[:, :latent_dim]`,
     `log_sigma_x2 = latent_pdf_params[:, latent_dim:]` — esattamente
     l'ordine assunto, nessuna inversione.

Residuo, invariato: punto 3 originale (memoria ResNet18 non liberata prima
dello swap) resta solo un'ottimizzazione di bootstrap, non un bug — gia'
gestito con `del policy.model.backbone` in `swap_in_dinov3_backbone`.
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
from metrics import regression_metrics, capture_preclip_norm, vae_posterior_diagnostics
from backbone import DinoV3ConvNextBackbone, backbone_health
from ema import EMA
from act_offline_metrics import (
    build_image_augmentation,
    chunk_motion_quality,
    log_sample_images,
    log_embedding_histogram,
    joint_limit_diagnostic,
    save_optuna_plots,
    save_optuna_plots_plotly,
    plot_backbone_feature_map,
    plot_embedding_pca,
    plot_embedding_pca_plotly,
)

# ============================================================================
# CONFIG GENERALE — identica al file ResNet18 dove non specificato
# ============================================================================
DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts_dr_norsi"
TASK_DESCRIPTION = "pick the object from the desk and place it in the container"

# Cartella e progetto W&B SEPARATI — esperimento distinto, confrontabile ma
# non sovrascrive nulla del run ResNet18.
OUTPUT_DIR = Path("/workspace/runs/act_dinov3_pipeline_dr_norsi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WANDB_PROJECT = "g1-act-dinov3-dr-norsi"

N_CUT = 150
EPISODE_LEN = 400
CUT = EPISODE_LEN - N_CUT  # 250

# SEMPRE True qui — non un toggle: l'intero senso dell'esperimento e' DINOv3
# frozen (motivazione sim-to-real gia' discussa: fine-tunare un backbone
# self-supervised enorme su 500 episodi sintetici rischia overfitting su
# artefatti di rendering). Se un giorno serve la variante fine-tuned, e' un
# file a parte, non un branch qui dentro.
FREEZE_BACKBONE = True

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch", "alpha_fingers", "alpha_thumb",
)

DIVERGENCE_THRESHOLD = 0.5
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE_EVALS = 5

VAL_EPISODE_FRACTION = 0.11
SEED = 42

SWEEP_STEPS = 4_000
SWEEP_EVAL_EVERY = 500
# 15_000, non 40_000: stesso budget di final_best_retrain_15k (ResNet18) —
# comparabilita' diretta richiesta esplicitamente per la tesi.
FINAL_STEPS = 15_000
FINAL_EVAL_EVERY = 1_000
METRICS_INTERVAL = 500
HIST_INTERVAL_MULT = 5
PRINT_INTERVAL = 100
CHECKPOINT_INTERVAL = 2000
IMAGE_LOG_INTERVAL = 5_000

# BATCH_SIZE piu' basso di ResNet18 (128): il backbone DINOv3 ConvNeXt-T,
# anche frozen, e' comunque un forward pass fp16 su un modello enormemente
# piu' grande di ResNet18 (28M vs 12M param, activation memory maggiore per
# via di depth/width diversi) — DA VERIFICARE col preflight memoria sotto
# PRIMA di alzarlo; 64 e' un punto di partenza prudente, non misurato.
BATCH_SIZE = 64
GRAD_ACCUM_STEPS = 1
N_TRIALS = 15

# Warmup NON riscalato rispetto a BATCH_SIZE=128 di ResNet18 (era 250 li'):
# a batch 64 lo stesso WARMUP_STEPS=250 copre la META' dei campioni di
# warmup — se vuoi campioni-di-warmup equivalenti, WARMUP_STEPS=500 qui.
# Lasciato a 250 per ora (DA VERIFICARE/decidere, non un default neutro).
WARMUP_STEPS = 250
MIN_LR_RATIO = 0.05

NUM_WORKERS = 4

USE_AMP = True
AMP_DTYPE = torch.bfloat16
USE_AUGMENTATION = True
USE_EMA_FINAL_ONLY = True
EMA_DECAY = 0.999
EARLY_STOP_METRIC = "val/reg/nrmse_mean"
COMPILE_FINAL_MODEL = False
PREFETCH_FACTOR = 4

# True per riusare uno study.db gia' completo senza rilanciare i trial.
SKIP_SWEEP = False


class KillCriteriaTriggered(Exception):
    pass


# ============================================================================
# Backbone DINOv3 — adapter drop-in per policy.model.backbone
# ============================================================================
DINOV3_INPUT_SIZE = 224   # TOKEN_GRID=7 = 224/32, vedi backbone.py
RESNET18_OUT_CHANNELS = 512   # canali attesi da img_feat_input_proj di ACT stock (dimensionato per ResNet18)


class DinoV3BackboneAdapter(nn.Module):
    """Drop-in replacement per policy.model.backbone (ResNet18 stock).

    Contratto per ACT:
        input  (N, 3, H, W)
        output {"feature_map": (N, 512, Hf, Wf)}

    DINOv3 e' frozen; l'unica parte allenabile introdotta dall'adapter e'
    `channel_adapter` (Conv2d 1x1, 768 -> 512).

    ATTENZIONE: a seconda della versione/wrapper Transformers, la feature
    spaziale DINO puo' arrivare come:
        (N, 768, 7, 7)
    oppure come sequenza:
        (N, 49, 768)  oppure (N, 50, 768)
    dove 50 puo' rappresentare 1 token globale + 49 token spaziali.

    L'adapter normalizza tutti questi casi a (N, 768, 7, 7) prima della
    Conv2d, che e' il formato richiesto dal backbone ACT.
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

        # DINO deve restare frozen/eval; channel_adapter resta trainabile.
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        # ACTPolicy.train() chiama train ricorsivamente sui child modules.
        # Manteniamo DINO sempre in eval, ma lasciamo trainabile il conv 1x1.
        super().train(mode)
        self.dino.eval()
        self.channel_adapter.train(mode)
        return self

    @staticmethod
    def _tokens_to_feature_map(tokens: torch.Tensor) -> torch.Tensor:
        """Converte l'output spaziale DINO in (N, 768, 7, 7)."""
        if tokens.ndim == 4:
            # Caso native ConvNeXt: N,C,H,W
            if tokens.shape[1] == 768:
                if tokens.shape[-2:] != (7, 7):
                    raise RuntimeError(
                        f"DINOv3 feature map spatial inattesa: {tuple(tokens.shape)}"
                    )
                return tokens
            # Caso NHWC
            if tokens.shape[-1] == 768:
                if tokens.shape[1:3] != (7, 7):
                    raise RuntimeError(
                        f"DINOv3 NHWC spatial inattesa: {tuple(tokens.shape)}"
                    )
                return tokens.permute(0, 3, 1, 2).contiguous()
            raise RuntimeError(f"DINOv3 4D output inatteso: {tuple(tokens.shape)}")

        if tokens.ndim == 3:
            # Caso sequence: N,T,C
            n, t, c = tokens.shape
            if c != 768:
                raise RuntimeError(
                    f"DINOv3 embedding inatteso: {tuple(tokens.shape)}, atteso C=768"
                )

            if t == 49:
                spatial_tokens = tokens
            elif t == 50:
                # 1 token globale + 49 spaziali.
                spatial_tokens = tokens[:, 1:, :]
            else:
                raise RuntimeError(
                    f"DINOv3 token count inatteso: {t}; attesi 49 o 50."
                )

            return spatial_tokens.transpose(1, 2).reshape(n, 768, 7, 7).contiguous()

        raise RuntimeError(
            f"DINOv3 output rank inatteso: ndim={tokens.ndim}, shape={tuple(tokens.shape)}"
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Dataset: 3x240x424. DINOv3: 224x224.
        x_resized = F.interpolate(
            x.float(),
            size=(DINOV3_INPUT_SIZE, DINOV3_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        # IMPORTANT:
        # DinoV3ConvNextBackbone.forward() e' @torch.no_grad(), quindi
        # l'input qui non costruisce graph per il DINO. Questo NON impedisce
        # al Conv2d successivo di ricevere gradienti sui PROPRI parametri.
        _, tokens = self.dino(x_resized, return_tokens=True)

        spatial = self._tokens_to_feature_map(tokens).float()

        # ACT richiede una feature map CNN 4D.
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
# Dataset — split IDENTICO al file ResNet18 (stesso seed, stessa procedura)
# ============================================================================
def build_train_val_subsets(dataset: LeRobotDataset, seed: int = SEED):
    """STESSA procedura di train_act_resnet18_pipeline.py — IMPORTANTE:
    train/val/test split deve essere IDENTICO fra i due esperimenti per
    essere comparabili (stesso seed=42, stessa sequenza di shuffle)."""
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
# Policy + optimizer
# ============================================================================
def build_policy(trial_params: dict, input_features, output_features) -> ACTConfig:
    # optimizer_lr_backbone NON esiste nello search space qui (vedi objective):
    # il backbone e' sempre frozen, ACTConfig lo richiede comunque per
    # costruzione interna -> 0.0 esplicito, coerente col branch FREEZE_BACKBONE
    # del file ResNet18.
    return ACTConfig(
        input_features=input_features,
        output_features=output_features,
        dropout=trial_params["dropout"],
        kl_weight=trial_params["kl_weight"],
        optimizer_lr=trial_params["optimizer_lr"],
        optimizer_weight_decay=trial_params["optimizer_weight_decay"],
        optimizer_lr_backbone=0.0,
    )


def swap_in_dinov3_backbone(policy: ACTPolicy, device: torch.device) -> None:
    """Sostituisce policy.model.backbone (ResNet18 stock, gia' costruito da
    ACTConfig/ACTPolicy per dimensionare correttamente il resto della rete)
    con DinoV3BackboneAdapter. Va chiamata SUBITO dopo ACTPolicy(cfg),
    PRIMA di .to(device) e PRIMA di build_optimizer (l'optimizer deve vedere
    i parametri del nuovo backbone, non del vecchio)."""
    del policy.model.backbone  # libera i pesi ImageNet ResNet18 inutilizzati
    policy.model.backbone = DinoV3BackboneAdapter(device=device)


def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    """Un solo gruppo AdamW su TUTTI i parametri con requires_grad=True.
    Il DINOv3 interno ha gia' requires_grad_(False) impostato nel suo
    __init__ (backbone.py) — NON serve un loop esplicito di freeze qui come
    nel file ResNet18: policy.parameters() filtrato per requires_grad
    esclude gia' correttamente i pesi DINOv3 frozen e include
    automaticamente channel_adapter (allenabile) + resto della rete ACT."""
    params = [p for p in policy.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)


def gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
                          device: torch.device, out_path) -> None:
    """Analogo al file ResNet18 — IMPORTANTE qui perche' BATCH_SIZE=64 e'
    una stima prudente non misurata (vedi commento sopra)."""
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

        cfg = build_policy(
            {"dropout": 0.1, "kl_weight": 10.0, "optimizer_lr": 1e-4, "optimizer_weight_decay": 1e-4},
            input_features, output_features,
        )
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
        f"BATCH_SIZE testato: {BATCH_SIZE}, AMP={USE_AMP} ({AMP_DTYPE if USE_AMP else 'n/a'})",
    ]
    if ok:
        lines += [
            f"Memoria pesi+optimizer (statica): {weights_mem / 1e9:.2f} GB",
            f"Memoria di PICCO: {peak / 1e9:.2f} GB allocata / {peak_reserved / 1e9:.2f} GB riservata",
            f"Margine stimato: {(free_before - peak) / 1e9:.2f} GB",
        ]
        if peak > free_before:
            lines.append(f"[ATTENZIONE] picco SUPERA il libero attuale — riduci BATCH_SIZE.")
    else:
        lines.append(f"[WARN] probe fallito ({err}) — se e' un errore di shape/forward sul backbone "
                      f"DINOv3, e' probabile un problema nei punti 'DA VERIFICARE' in testa al file.")

    report = "\n".join(lines)
    print("\n[gpu_preflight]\n" + report + "\n")
    try:
        Path(out_path).write_text(report)
    except Exception as e:  # noqa: BLE001
        print(f"[gpu_preflight][WARN] scrittura report fallita ({e}).")


# ============================================================================
# Checkpoint / resume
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
# Diagnostica per-componente — stessa firma del file ResNet18
# ============================================================================
@torch.no_grad()
def act_grad_norms(policy: ACTPolicy, lr: float, prefix: str = "grad") -> dict[str, float]:
    components = [("backbone", policy.model.backbone),  # qui: dino (frozen, 0) + channel_adapter (allenabile)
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
    """Cattura mu/logvar dal layer di proiezione del CVAE encoder
    (`vae_encoder_latent_output_proj`), per la diagnostica posterior collapse
    (metrics.vae_posterior_diagnostics).

    CONFERMATO sul sorgente reale di modeling_act.py (github.com/huggingface/
    lerobot): `latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)`,
    poi `mu = latent_pdf_params[:, :latent_dim]` e
    `log_sigma_x2 = latent_pdf_params[:, latent_dim:]` — output (N, 2*latent_dim),
    split [mu, logvar] in quest'ordine, esattamente come assunto sotto. Nessuna
    inversione, nessun'altra verifica necessaria su questo punto.

    Nota su QUANDO viene chiamato: solo durante il forward di training
    (`self.config.use_vae and self.training`, controllato dentro `ACT.forward`)
    — mai durante `evaluate()`/`predict_action_chunk()` (che chiamano
    `policy.eval()` prima), dove il branch VAE e' bypassato (latente
    fissato a zero). Coerente con dove questo hook viene letto nel training
    loop sotto (dentro il blocco METRICS_INTERVAL del train step, non in eval).
    """

    def __init__(self, module: torch.nn.Module):
        self._out = None
        module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._out = out.detach()

    def mu_logvar(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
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
# Training loop — IDENTICO al file ResNet18 salvo swap_in_dinov3_backbone()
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
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)   # <-- UNICA differenza strutturale col file ResNet18
    policy.train()
    policy.to(device)
    # NIENTE channels_last sul backbone qui: DinoV3ConvNextBackbone gestisce
    # gia' channels_last internamente (vedi backbone.py, flag dedicato) — non
    # va richiamato di nuovo dall'esterno, romperebbe il layout gia' impostato.

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)

    optimizer = build_optimizer(policy, cfg)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
    backbone_hook = BackboneFeatureHook(policy.model.backbone)
    # Hook SEPARATO sul DINOv3 interno (pre-adapter) — vedi commento nel blocco
    # di logging sotto per la motivazione. Riusa BackboneFeatureHook: dino.forward
    # ritorna (pooled, tokens) quando return_tokens=True, la hook prende l'ultimo
    # elemento della tupla (tokens, 4D) e .pooled() lo fa collassare a (N,768) —
    # stesso meccanismo gia' usato per backbone_hook sopra, nessuna classe nuova.
    dino_raw_hook = BackboneFeatureHook(policy.model.backbone.dino)
    # Guardia hasattr: se un giorno si testa una variante senza VAE
    # (use_vae=False), questo layer non esiste — nessun crash, solo nessuna
    # diagnostica posterior collapse per quella run.
    vae_latent_hook = (LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
                        if hasattr(policy.model, "vae_encoder_latent_output_proj") else None)

    ema = EMA(policy, decay=EMA_DECAY) if (is_final_run and USE_EMA_FINAL_ONLY) else None
    augment = build_image_augmentation(USE_AUGMENTATION)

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
                                  "n_cut": N_CUT, "steps": n_steps, "grad_accum": GRAD_ACCUM_STEPS,
                                  "use_amp": USE_AMP, "use_augmentation": USE_AUGMENTATION,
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

            (loss, loss_dict), captured = capture_preclip_norm(
                lambda: _raw_train_step(micro_batches), MAX_GRAD_NORM
            )()
            step += 1

            if not math.isfinite(loss):
                alert("Loss non finita — ACT+DINOv3",
                      f"[{run_name}] step {step}: loss={loss} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"loss non finita a step {step}: {loss}")

            pre_clip_norm = captured.get("pre_clip", 0.0)
            if not math.isfinite(pre_clip_norm):
                alert("Gradiente non finito — ACT+DINOv3",
                      f"[{run_name}] step {step}: pre_clip_norm={pre_clip_norm} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"gradiente non finito a step {step}: pre_clip_norm={pre_clip_norm}")

            if not graph_logged:
                log_computational_graph(policy, micro_batches[0], logger, run_dir)
                graph_logged = True

            logs = {"train/loss": loss, "opt/lr": lr,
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
                # FIX PARITA' col file ResNet18: era assente in questa versione —
                # stesso istogramma gradiente ultimo layer di action_head, utile
                # per lo stesso motivo (diagnosi vanishing/exploding nel head).
                if step % (METRICS_INTERVAL * HIST_INTERVAL_MULT) == 0:
                    last_linear = [m for m in policy.model.action_head.modules()
                                    if isinstance(m, torch.nn.Linear)]
                    if last_linear and last_linear[-1].weight.grad is not None:
                        tb = getattr(logger, "tb", logger if hasattr(logger, "w") else None)
                        if tb is not None and hasattr(tb, "w"):
                            tb.w.add_histogram("grad/hist/action_head_last_layer",
                                                last_linear[-1].weight.grad.detach().cpu(), step)
                # --- METRICHE SPECIFICHE DINOv3 (non presenti nel file ResNet18,
                # non hanno equivalente li' — vedi motivazione sotto) ---
                dino_pooled = dino_raw_hook.pooled()
                if dino_pooled is not None:
                    dino_health = backbone_health(dino_pooled)
                    # Prefisso dedicato per non confondersi con backbone/* (che
                    # sopra riflette l'output POST channel_adapter, 512-dim) —
                    # questo e' il DINOv3 grezzo, 768-dim, PRIMA dell'adapter.
                    # Motivazione: se le feature DINOv3 grezze collassano (dati
                    # sintetici fuori distribuzione rispetto a LVD-1689M, il
                    # dataset di pretraining), e' un fallimento del backbone
                    # frozen stesso, non dell'adapter — serve isolarlo per capire
                    # DOVE intervenire se nrmse resta alto.
                    logs.update({f"backbone/dino_raw_{k.split('/',1)[1]}": v for k, v in dino_health.items()})
                    # fp16 (dtype nativo DINOv3, vedi backbone.py) ha range
                    # dinamico piu' stretto di bf16 (resto della rete) — check
                    # esplicito di non-finite qui, prima che un eventuale
                    # overflow silenzioso si propaghi nel channel_adapter e
                    # riappaia come "gradiente non finito" generico, piu' a
                    # valle e piu' difficile da diagnosticare.
                    logs["backbone/dino_raw_finite"] = float(torch.isfinite(dino_pooled).all())

                # Diagnostica posterior collapse CVAE — stessa cadenza
                # (METRICS_INTERVAL) delle altre metriche di health, comune
                # a ResNet18 e DINOv3 (nessuna relazione col backbone visivo,
                # e' interna al ramo CVAE dell'architettura ACT).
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
                      f"(train={train_loss_now:.4f}, delta={val_loss - train_loss_now:+.4f})")

                if (val_loss - train_loss_now) > DIVERGENCE_THRESHOLD:
                    alert("Divergenza train/val ACT+DINOv3",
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
                    alert("Early stop ACT+DINOv3",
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
                swap_in_dinov3_backbone(policy_ema, device)  # stessa struttura, altrimenti load_state_dict fallisce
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
# Optuna objective + main
# ============================================================================
def objective(trial: optuna.Trial, input_features, output_features, dataset_stats, train_ds, val_ds, device):
    trial_params = {
        # STESSO range di optimizer_lr del file ResNet18 (per il gruppo
        # "main", che qui e' l'UNICO gruppo — niente optimizer_lr_backbone,
        # il backbone e' sempre frozen, non c'e' nulla da tarare li'.
        "optimizer_lr": trial.suggest_float("optimizer_lr", 1e-5, 6e-4, log=True),
        "optimizer_weight_decay": trial.suggest_float("optimizer_weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "kl_weight": trial.suggest_float("kl_weight", 1.0, 20.0, log=True),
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
    print(f"[main] device={device} freeze_backbone={FREEZE_BACKBONE} (DINOv3, sempre) amp={USE_AMP} "
          f"augmentation={USE_AUGMENTATION} early_stop_metric={EARLY_STOP_METRIC}")

    try:
        dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
        print(f"[main] dataset: {dataset_metadata.total_episodes} episodi, fps={dataset_metadata.fps}")

        features = dataset_to_policy_features(dataset_metadata.features)
        output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
        input_features = {k: ft for k, ft in features.items() if k not in output_features}
        print(f"[main] input_features={list(input_features)} output_features={list(output_features)}")

        dataset_stats = dataset_metadata.stats
        print(f"[main] dataset_stats keys={list(dataset_stats.keys())}")

        probe_cfg = ACTConfig(input_features=input_features, output_features=output_features)
        delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices, dataset_metadata.fps)}
        delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices, dataset_metadata.fps)
                              for k in probe_cfg.image_features}

        dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
        train_ds, val_ds = build_train_val_subsets(dataset)

        gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
                              device, OUTPUT_DIR / "gpu_memory_report.txt")

        study = optuna.create_study(
            study_name="act_dinov3_g1_pickplace_pipeline",
            direction="minimize",
            sampler=TPESampler(seed=SEED),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
            storage=f"sqlite:///{OUTPUT_DIR / 'optuna_study.db'}",
            load_if_exists=True,
        )
        if SKIP_SWEEP:
            print(f"[main] SKIP_SWEEP=True — uso il best trial gia' in study.db, nessun nuovo trial.")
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

        best_params = dict(study.best_params)

        train_one_config(
            best_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=FINAL_STEPS, eval_every=FINAL_EVAL_EVERY,
            run_name="final_best_retrain",
            optuna_trial=None, device=device,
            resume=True,
            is_final_run=True,
        )

        send_pipeline_alert("Pipeline ACT+DINOv3 completata",
                             f"Best trial {study.best_trial.number} ({EARLY_STOP_METRIC}={study.best_value:.4f}); "
                             f"retrain finale terminato regolarmente.", level="INFO")

    except Exception as e:  # noqa: BLE001
        send_pipeline_alert("Pipeline ACT+DINOv3 CRASHATA",
                             f"{type(e).__name__}: {e}", level="ERROR")
        raise


if __name__ == "__main__":
    main()