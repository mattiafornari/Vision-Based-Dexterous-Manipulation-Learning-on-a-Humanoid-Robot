"""
act_dinov3_model_def.py — SOLO la definizione dell'architettura ACT+DINOv3-
frozen, estratta da train_act_dinov3_frozen_bs128_chunk10_refine.py.

Perche' questo file esiste: quel training script, importato per intero,
esegue codice a livello di modulo pensato per la macchina di TRAINING
(OUTPUT_DIR.mkdir su /workspace, ecc.) — inutile e rompe l'import su una
macchina diversa (come la tua macchina di eval). Qui c'e' SOLO cio' che
serve per ricostruire l'architettura e caricare checkpoint_best.pt (il
raw state_dict salvato da save_checkpoint() durante il training, non un
formato HF `pretrained_model` completo — altrimenti bastava
ACTPolicy.from_pretrained() come per il baseline ResNet18, senza bisogno
di nessuno di questi file).

Zero side-effect all'import: nessun mkdir, nessun caricamento dataset,
nessuna creazione di file.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.policies.act.configuration_act import ACTConfig

from backbone import DinoV3ConvNextBackbone

# ============================================================================
# Costanti — IDENTICHE al training script (vincitrici Fase 1/2/KL-ablation)
# ============================================================================
CHUNK_SIZE = 10
N_ACTION_STEPS = min(100, CHUNK_SIZE)

DINOV3_INPUT_SIZE = 224
RESNET18_OUT_CHANNELS = 512

FIXED_HPARAMS = {
    "dropout": 0.02930163420191516,
    "optimizer_lr": 0.0002738121752025257,
    "optimizer_weight_decay": 0.00001653693718282442,
}


# ============================================================================
# Backbone DINOv3 FROZEN — copia identica di DinoV3BackboneAdapter
# ============================================================================
class DinoV3BackboneAdapter(nn.Module):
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

        self.channel_adapter = nn.Conv2d(
            self.dino.embed_dim, RESNET18_OUT_CHANNELS, kernel_size=1, bias=True,
        ).to(device=device, dtype=torch.float32)

    def train(self, mode: bool = True):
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


def build_policy(trial_params: dict, input_features, output_features) -> ACTConfig:
    return ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=CHUNK_SIZE,
        n_action_steps=N_ACTION_STEPS,
        dropout=trial_params["dropout"],
        kl_weight=trial_params["kl_weight"],
        optimizer_lr=trial_params["optimizer_lr"],
        optimizer_weight_decay=trial_params["optimizer_weight_decay"],
        optimizer_lr_backbone=0.0,
    )


def swap_in_dinov3_backbone(policy, device: torch.device) -> None:
    del policy.model.backbone
    policy.model.backbone = DinoV3BackboneAdapter(device=device)