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
EMBED_DIM = 768
TOKEN_GRID = 7
DINOV3_INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoV3ConvNextBackbone(nn.Module):
    """
    Frozen DINOv3 ConvNeXt-Tiny backbone.

    Input:
        (B, 3, 224, 224), float32/float16.
        By default the input is expected to already be ImageNet-normalized.

    Output:
        return_tokens=False -> pooled (B, 768)
        return_tokens=True  -> (pooled, tokens)

    `tokens` may be either:
        (B, 768, 7, 7)  [spatial feature map]
    or:
        (B, 49, 768) / (B, 50, 768) [sequence form exposed by some
        Transformers/model wrappers].

    IMPORTANT:
        @torch.no_grad() intentionally covers the complete DINO forward.
        The downstream trainable ACT channel adapter is applied OUTSIDE this
        module, so its parameters still receive gradients.
    """

    def __init__(
        self,
        model_id: str = DINOV3_CONVNEXT_T,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cuda",
        channels_last: bool = True,
    ):
        super().__init__()

        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            model_id,
            dtype=dtype,
        ).to(device)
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
        """DINOv3 remains permanently in eval mode and frozen."""
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        return_tokens: bool = False,
    ):
        """x: (B, 3, 224, 224), already ImageNet-normalized."""
        if x.ndim != 4:
            raise RuntimeError(
                f"DINOv3 input must be 4D (B,C,H,W), got {tuple(x.shape)}"
            )
        if x.shape[1] != 3:
            raise RuntimeError(
                f"DINOv3 input must have 3 channels, got {tuple(x.shape)}"
            )
        if x.shape[-2:] != (DINOV3_INPUT_SIZE, DINOV3_INPUT_SIZE):
            raise RuntimeError(
                "DINOv3ConvNextBackbone expects 224x224 input, got "
                f"{tuple(x.shape[-2:])}"
            )

        x = x.to(self.dtype)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        out = self.model(pixel_values=x)

        tokens = out.last_hidden_state

        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            if tokens.ndim == 4:
                pooled = tokens.mean(dim=(-2, -1))
            elif tokens.ndim == 3:
                pooled = tokens.mean(dim=1)
            else:
                raise RuntimeError(
                    f"Unexpected DINOv3 last_hidden_state shape: {tuple(tokens.shape)}"
                )

        pooled = pooled.flatten(1).float()

        if return_tokens:
            return pooled, tokens.float()
        return pooled

    def descriptor(self) -> dict:
        return {
            "model_id": self._revision,
            "embed_dim": self.embed_dim,
            "dtype": str(self.dtype),
            "input_size": DINOV3_INPUT_SIZE,
            "normalization": {
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
            },
        }


@torch.no_grad()
def backbone_health(pooled: torch.Tensor) -> dict[str, float]:
    """Basic embedding-collapse canaries."""
    p = pooled.float()
    norms = p.norm(dim=-1)
    pn = torch.nn.functional.normalize(p, dim=-1)

    n = pn.shape[0]
    if n < 2:
        cosine_sim = 1.0
    else:
        s = pn.sum(dim=0)
        cosine_sim = (s @ s - n) / (n * (n - 1))

    return {
        "backbone/mean_embedding_norm": float(norms.mean()),
        "backbone/embedding_norm_std": float(norms.std(unbiased=False)),
        "backbone/embedding_std": float(p.mean(dim=0).std(unbiased=False)),
        "backbone/cosine_sim_within_batch": float(cosine_sim),
    }
