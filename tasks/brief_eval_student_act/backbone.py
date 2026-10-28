"""
backbone.py — DINOv3 ConvNeXt-Tiny, frozen, fp16.

Contratto:
    input   (N, 3, 224, 224) float, gia' normalizzato ImageNet
    output  pooled (N, 768)  +  opzionale token map (N, 768, 7, 7)

La token map serve a due cose, entrambe gia' pianificate:
  * probing di token coverage pre-training (§1.4, gate go/no-go)
  * feature attribution stile Grad-CAM per la tesi (§4.2)
Non costa nulla tenerla: e' l'output dello stage finale prima del pooling.

`torch.compile` NON e' abilitato di default: con AMP + backbone frozen il
guadagno e' marginale e il tempo di compilazione si paga ad ogni riavvio.
"""

from __future__ import annotations

import torch
import torch.nn as nn

DINOV3_CONVNEXT_T = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
EMBED_DIM = 768          # ConvNeXt-T stage 4
TOKEN_GRID = 7           # 224 / 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV3ConvNextBackbone(nn.Module):
    def __init__(
        self,
        model_id: str = DINOV3_CONVNEXT_T,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cuda",
        channels_last: bool = True,
    ):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)

        self.dtype = dtype
        self.channels_last = channels_last
        self.embed_dim = EMBED_DIM
        self._revision = getattr(self.model.config, "_name_or_path", model_id)

    def train(self, mode: bool = True):
        """Il backbone resta SEMPRE in eval: nessun BN/dropout deve muoversi."""
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor, return_tokens: bool = False):
        """x: (N, 3, 224, 224) float32/float16 normalizzato ImageNet."""
        x = x.to(self.dtype)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        out = self.model(pixel_values=x)

        # HF espone `pooler_output` (global-avg-pool + layernorm) e
        # `last_hidden_state` (N, C, H, W) per le varianti ConvNeXt.
        tokens = out.last_hidden_state
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = tokens.mean(dim=(-2, -1))
        pooled = pooled.flatten(1).float()

        if return_tokens:
            return pooled, tokens.float()
        return pooled

    def descriptor(self) -> dict:
        """Va nel checkpoint: il backbone non si salva, si referenzia."""
        return {
            "model_id": self._revision,
            "embed_dim": self.embed_dim,
            "dtype": str(self.dtype),
            "input_size": 224,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        }


@torch.no_grad()
def backbone_health(pooled: torch.Tensor) -> dict[str, float]:
    """Metriche §4.2 — canary del collasso da augmentation troppo aggressiva."""
    p = pooled.float()
    norms = p.norm(dim=-1)
    pn = torch.nn.functional.normalize(p, dim=-1)
    # media delle cosine similarity fuori diagonale, senza materializzare N x N
    n = pn.shape[0]
    s = pn.sum(dim=0)
    total = (s @ s - n) / max(n * (n - 1), 1)
    return {
        "backbone/mean_embedding_norm": float(norms.mean()),
        "backbone/embedding_norm_std": float(norms.std()),
        "backbone/embedding_std": float(p.mean(dim=0).std()),
        "backbone/cosine_sim_within_batch": float(total),
    }