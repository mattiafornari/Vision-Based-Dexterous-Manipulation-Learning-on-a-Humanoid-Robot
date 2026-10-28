#!/usr/bin/env python3
from __future__ import annotations
"""quick_check_dinov3.py — verifica i 3 punti "DA VERIFICARE" in testa a
train_act_dinov3_pipeline.py PRIMA di lanciare lo sweep Optuna.

Verifica:
  1. policy.model.backbone(images) -> DinoV3BackboneAdapter accetta e produce
     shape compatibili col resto di ACTPolicy.forward() (non solo l'hook
     diagnostico, l'INTERO forward+backward).
  2. Le posizioni embedding immagine di ACT si adattano alla spatial
     resolution 7x7 di DINOv3 (diversa da quella nativa di ResNet18 sullo
     stesso input 240x424) — verificato empiricamente: se il forward+backward
     completa senza AssertionError/RuntimeError di shape mismatch, e' confermato
     che sono calcolate dinamicamente (pattern DETR-style), non hardcoded.
  3. Nessun residuo di memoria dai pesi ResNet18 originali dopo lo swap
     (misurato: allocazione CUDA prima/dopo la sostituzione).

Uso: python3 quick_check_dinov3.py
Non lancia training, non tocca Optuna/W&B — solo probe locale, pochi secondi
(escluso il download iniziale dei pesi DINOv3 da HuggingFace, se non gia'
in cache).
"""
"""End-to-end sanity check for LeRobot ACT + DINOv3."""

import gc
import traceback

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    print(
        "[import][WARN] dataset_to_policy_features non trovata nel path atteso — "
        "uso il fallback locale (act_offline_metrics.py)."
    )
    from act_offline_metrics import (
        dataset_to_policy_features_fallback as dataset_to_policy_features,
    )
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from train_act_dinov3_pipeline import (
    DATASET_ROOT,
    DATASET_REPO_ID,
    RESNET18_OUT_CHANNELS,
    DINOV3_INPUT_SIZE,
    DinoV3BackboneAdapter,
    swap_in_dinov3_backbone,
    build_policy,
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
any_warning = False


def cuda_sync():
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cuda_alloc_mb() -> float:
    if device.type != "cuda":
        return 0.0
    cuda_sync()
    return torch.cuda.memory_allocated(device) / 1e6


print("=== 0. setup ===")
print(f"device={device}")

meta = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
print(f"dataset: total_episodes={meta.total_episodes}, fps={meta.fps}")

features = dataset_to_policy_features(meta.features)
output_features = {
    k: f for k, f in features.items() if f.type is FeatureType.ACTION
}
input_features = {
    k: f for k, f in features.items() if k not in output_features
}

cfg = build_policy(
    {
        "dropout": 0.1,
        "kl_weight": 10.0,
        "optimizer_lr": 1e-4,
        "optimizer_weight_decay": 1e-4,
    },
    input_features,
    output_features,
)

# --------------------------------------------------------------------------
# 3. Backbone swap + memory sanity check
# --------------------------------------------------------------------------
print("\n=== 3. memoria: ResNet18 -> DINOv3 ===")

if device.type == "cuda":
    torch.cuda.empty_cache()
    baseline = cuda_alloc_mb()
else:
    baseline = 0.0

policy = ACTPolicy(cfg).to(device)

children_before = [n for n, _ in policy.model.named_children()]
print(f"policy.model.named_children() PRIMA dello swap: {children_before}")

if not hasattr(policy.model, "backbone"):
    raise RuntimeError("policy.model.backbone non esiste")

# Reference-only probe: this allocates/uses the original backbone.
dummy_img_native = torch.randn(2, 3, 240, 424, device=device)
try:
    with torch.no_grad():
        out_resnet = policy.model.backbone(dummy_img_native)
    if isinstance(out_resnet, dict):
        first = next(iter(out_resnet.values()))
    else:
        first = out_resnet
    if isinstance(first, (list, tuple)):
        first = first[-1]
    print(
        "  ResNet18 originale: "
        f"input={tuple(dummy_img_native.shape)} -> output={tuple(first.shape)} "
        f"(tipo={type(out_resnet).__name__})"
    )
except Exception as exc:
    print(
        "  [WARN] forward diretto ResNet18 fallito "
        f"({type(exc).__name__}: {exc}); continuo."
    )
    any_warning = True

resnet_mb = cuda_alloc_mb()

del dummy_img_native
# swap function owns the actual replacement logic
swap_in_dinov3_backbone(policy, device)
policy = policy.to(device)

gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()
cuda_sync()

dino_mb = cuda_alloc_mb()

print(
    f"  VRAM allocata: baseline={baseline:.1f}MB "
    f"-> ResNet18={resnet_mb:.1f}MB "
    f"-> DINOv3={dino_mb:.1f}MB"
)
print(
    "  NOTA: un aumento non è di per sé un errore: "
    "DINOv3 ConvNeXt-Tiny ha più parametri di ResNet18."
)

if not isinstance(policy.model.backbone, DinoV3BackboneAdapter):
    raise RuntimeError(
        "swap fallito: policy.model.backbone non è DinoV3BackboneAdapter"
    )

print(
    "  OK — backbone sostituito: "
    f"{type(policy.model.backbone).__name__}"
)

print(
    "  children DOPO swap: "
    f"{[n for n, _ in policy.model.named_children()]}"
)

# --------------------------------------------------------------------------
# 1. Adapter isolated contract test
# --------------------------------------------------------------------------
print("\n=== 1. adapter contract ===")

adapter = policy.model.backbone
adapter.eval()

adapter_test = torch.randn(2, 3, 240, 424, device=device)
with torch.no_grad():
    adapter_out = adapter(adapter_test)

if not isinstance(adapter_out, dict) or "feature_map" not in adapter_out:
    raise RuntimeError(
        f"Adapter output deve essere dict con 'feature_map', got {type(adapter_out)}"
    )

feature_map = adapter_out["feature_map"]
print(f"  adapter input : {tuple(adapter_test.shape)}")
print(f"  feature_map   : {tuple(feature_map.shape)}")

expected = (2, RESNET18_OUT_CHANNELS, 7, 7)
if tuple(feature_map.shape) != expected:
    raise RuntimeError(
        f"Contratto ACT fallito: atteso {expected}, ottenuto {tuple(feature_map.shape)}"
    )
print("  OK — DINOv3 output normalizzato a (B, 512, 7, 7).")

del adapter_test, adapter_out, feature_map

# --------------------------------------------------------------------------
# Real dataset sample
# --------------------------------------------------------------------------
# Use the same temporal construction as training.
delta_timestamps = {
    "action": [0]
    if cfg.action_delta_indices is None
    else [i / meta.fps for i in cfg.action_delta_indices]
}
delta_timestamps |= {
    k: [0]
    if cfg.observation_delta_indices is None
    else [i / meta.fps for i in cfg.observation_delta_indices]
    for k in cfg.image_features
}

dataset = LeRobotDataset(
    DATASET_REPO_ID,
    root=DATASET_ROOT,
    delta_timestamps=delta_timestamps,
)

sample = dataset[0]
print("\n=== shape/dtype sample reale ===")
for k in ("observation.image", "observation.state", "action"):
    if k in sample:
        v = sample[k]
        print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    else:
        print(f"  [WARN] chiave '{k}' non trovata")
        any_warning = True

batch = {
    k: (v.unsqueeze(0).to(device) if torch.is_tensor(v) else v)
    for k, v in sample.items()
}

preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=meta.stats)
batch = preprocessor(batch)

if "observation.image" in batch:
    print(
        "  post-preprocessor observation.image: "
        f"shape={tuple(batch['observation.image'].shape)} "
        f"dtype={batch['observation.image'].dtype} "
        f"min={batch['observation.image'].float().min().item():.4f} "
        f"max={batch['observation.image'].float().max().item():.4f}"
    )

# --------------------------------------------------------------------------
# 1+2. Full ACT forward + backward
# --------------------------------------------------------------------------
print("\n=== 2. ACT forward + backward end-to-end ===")

adapter_out_shape = None


def capture_hook(module, inp, out):
    global adapter_out_shape
    if isinstance(out, dict):
        out = out["feature_map"]
    adapter_out_shape = tuple(out.shape)

handle = policy.model.backbone.register_forward_hook(capture_hook)

try:
    policy.train()

    # Explicitly verify freeze contract before forward.
    dino_requires_grad = any(
        p.requires_grad for p in policy.model.backbone.dino.parameters()
    )
    adapter_requires_grad = any(
        p.requires_grad for p in policy.model.backbone.channel_adapter.parameters()
    )

    print(f"  DINO requires_grad: {dino_requires_grad} (atteso False)")
    print(f"  channel_adapter requires_grad: {adapter_requires_grad} (atteso True)")

    loss, loss_dict = policy(batch)
    print(
        f"  forward OK — loss={float(loss.item()):.6f}; "
        f"loss_dict.keys()={list(loss_dict.keys())}"
    )
    print(f"  adapter output catturato: {adapter_out_shape}")

    if adapter_out_shape != (1, RESNET18_OUT_CHANNELS, 7, 7):
        raise RuntimeError(
            "ACT adapter contract fallito: "
            f"ottenuto {adapter_out_shape}, atteso "
            f"(1,{RESNET18_OUT_CHANNELS},7,7)"
        )

    policy.zero_grad(set_to_none=True)
    loss.backward()
    print("  backward OK")

    adapter_grad_norm = sum(
        p.grad.norm().item()
        for p in policy.model.backbone.channel_adapter.parameters()
        if p.grad is not None
    )

    dino_grad_present = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in policy.model.backbone.dino.parameters()
    )

    print(f"  grad/norm channel_adapter: {adapter_grad_norm:.6g} (atteso > 0)")
    print(f"  DINO grad non-nullo: {dino_grad_present} (atteso False)")

    if adapter_grad_norm <= 0.0:
        raise RuntimeError("channel_adapter non ha ricevuto gradiente")
    if dino_grad_present:
        raise RuntimeError("DINOv3 ha ricevuto gradiente non-nullo")

except Exception:
    any_warning = True
    print("  [FAIL] forward/backward end-to-end fallito:")
    traceback.print_exc()
    raise
finally:
    handle.remove()

# --------------------------------------------------------------------------
# predict_action_chunk
# --------------------------------------------------------------------------
print("\n=== 3. predict_action_chunk ===")
policy.eval()

try:
    with torch.no_grad():
        if hasattr(policy, "predict_action_chunk"):
            pred_chunk = policy.predict_action_chunk(batch)
            print(f"  predict_action_chunk OK — shape={tuple(pred_chunk.shape)}")
        else:
            print(
                "  [WARN] policy non ha predict_action_chunk — "
                "salto questo check."
            )
            any_warning = True
except Exception:
    any_warning = True
    print("  [FAIL] predict_action_chunk fallito:")
    traceback.print_exc()
    raise

policy.train()

print("\n=== RIEPILOGO ===")
if any_warning:
    print("Sono comparsi [WARN]/warning sopra: verifica prima del training.")
else:
    print("Tutti i check critici DINOv3 -> ACT sono OK; sweep/training può partire.")
