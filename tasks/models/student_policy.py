"""
student_policy.py — visione + propriocezione -> azione 9-D.

    RGB (N,H,W,3) u8            proprio (N, 36)
          |                            |
    VisualPipeline               RunningNormalizer
          |                            |
    DINOv3 CNX-T frozen          MLP encoder [128] ELU
      -> 768                         -> 128
          +-------------+--------------+
                  concat (896)
                  LayerNorm            <- obbligatoria: scale eterogenee
                        |
              history stack (k)        <- feed-forward, non ricorrente
                        |
              MLP head [512,256] ELU + dropout 0.1
                        |
                  azione mean (9)

Scelte:
  * Late concatenation, non FiLM/attention: allineata a VIRAL, e soprattutto
    esportabile in TensorRT senza layer custom.
  * LayerNorm e non BatchNorm: in DAgger il batch e' un mix non stazionario di
    rollout teacher e student; le running stats di BN driftano.
  * History stack lato feature (post-fusione), non lato pixel: k frame di RGB
    costerebbero k forward del backbone. Cosi' il costo e' O(1) nel backbone.
  * Output lineare, gain 0.01: senza questo, all'iter 0 le azioni saturano il
    clamp e i primi rollout student sono rumore puro.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.augment import VisualPipeline
from ..envs.student_obs_cfg import STUDENT_NORM_EXCLUDE, STUDENT_OBS_DIM, STUDENT_OBS_SLICES
from .backbone import DinoV3ConvNextBackbone
from .normalizer import RunningNormalizer, build_exclude_mask


def _mlp(dims: list[int], act=nn.ELU, dropout: float = 0.0, final_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_act:
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def _orthogonal_init(module: nn.Module, output_gain: float = 0.01):
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    for i, m in enumerate(linears):
        gain = output_gain if i == len(linears) - 1 else nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)


class StudentPolicy(nn.Module):
    def __init__(
        self,
        action_dim: int = 9,
        proprio_dim: int = STUDENT_OBS_DIM,
        proprio_hidden: int = 128,
        head_dims: tuple[int, ...] = (512, 256),
        history_len: int = 2,
        dropout: float = 0.1,
        enable_augment: bool = True,
        device: str | torch.device = "cuda",
        backbone: DinoV3ConvNextBackbone | None = None,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.history_len = history_len
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim

        self.vision = VisualPipeline(enable_augment=enable_augment).to(self.device)
        self.backbone = backbone or DinoV3ConvNextBackbone(device=self.device)
        vis_dim = self.backbone.embed_dim

        self.obs_norm = RunningNormalizer(
            proprio_dim,
            exclude_mask=build_exclude_mask(proprio_dim, STUDENT_OBS_SLICES, STUDENT_NORM_EXCLUDE),
        ).to(self.device)

        self.proprio_enc = _mlp([proprio_dim, proprio_hidden, proprio_hidden], dropout=0.0,
                                final_act=True).to(self.device)

        fused = vis_dim + proprio_hidden
        self.fuse_norm = nn.LayerNorm(fused).to(self.device)
        self.head = _mlp([fused * history_len, *head_dims, action_dim], dropout=dropout).to(self.device)

        _orthogonal_init(self.proprio_enc, output_gain=nn.init.calculate_gain("relu"))
        _orthogonal_init(self.head, output_gain=0.01)

        self._fused_dim = fused
        self._hist: torch.Tensor | None = None   # (N, k, fused)
        self._last_vis_embedding: torch.Tensor | None = None   # <-- aggiunta da model 3700.pt

    # ------------------------------------------------------------------ history
    def reset_history(self, num_envs: int, env_ids: torch.Tensor | None = None):
        if self._hist is None or self._hist.shape[0] != num_envs:
            self._hist = torch.zeros(
                num_envs, self.history_len, self._fused_dim, device=self.device
            )
        elif env_ids is not None and len(env_ids) > 0:
            self._hist[env_ids] = 0.0
        else:
            self._hist.zero_()

    def history_scope(self):
        """Isola il buffer history (eval periodica dentro lo stesso processo).

        Senza questo, una eval con un numero di env diverso ri-alloca `_hist` e
        cancella la history del training: il primo step dopo l'eval vedrebbe
        k-1 frame azzerati, con uno scalino artificiale nella loss.
        """
        policy = self

        class _Scope:
            def __enter__(self):
                self._saved = None if policy._hist is None else policy._hist.clone()

            def __exit__(self, *exc):
                policy._hist = self._saved
                return False

        return _Scope()

    def _push_history(self, z: torch.Tensor) -> torch.Tensor:
        if self._hist is None or self._hist.shape[0] != z.shape[0]:
            self.reset_history(z.shape[0])
        # roll senza allocazione: il piu' vecchio esce, il nuovo entra in coda
        self._hist = torch.cat([self._hist[:, 1:], z.detach().unsqueeze(1)], dim=1)
        # il frame corrente entra nel grafo, i precedenti no (BPTT non serve:
        # la head e' feed-forward e l'obiettivo e' regressione one-step)
        stacked = torch.cat([self._hist[:, :-1].flatten(1), z], dim=-1)
        return stacked

    # ------------------------------------------------------------------ forward
    def encode(self, rgb_uint8: torch.Tensor, proprio: torch.Tensor,
               update_norm: bool = True, return_backbone: bool = False):
        img = self.vision(rgb_uint8)
        with torch.no_grad():
            vis = self.backbone(img)
        self._last_vis_embedding = vis.detach()   # <-- aggiungi, subito dopo il backbone

        if update_norm:
            self.obs_norm.update(proprio)
        p = self.obs_norm(proprio)
        pe = self.proprio_enc(p)

        z = self.fuse_norm(torch.cat([vis, pe], dim=-1))
        if return_backbone:
            return z, vis
        return z

    def forward(self, rgb_uint8: torch.Tensor, proprio: torch.Tensor,
                update_norm: bool = True, return_backbone: bool = False):
        out = self.encode(rgb_uint8, proprio, update_norm, return_backbone)
        z, vis = out if return_backbone else (out, None)
        stacked = self._push_history(z) if self.history_len > 1 else z
        action = self.head(stacked)
        if return_backbone:
            return action, vis
        return action

    @torch.no_grad()
    def act_inference(self, rgb_uint8: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.forward(rgb_uint8, proprio, update_norm=False)

    # --------------------------------------------------------------- checkpoint
    def trainable_state_dict(self) -> dict:
        """Il backbone NON si salva: e' frozen e referenziato per revision."""
        return {
            "proprio_enc": self.proprio_enc.state_dict(),
            "fuse_norm": self.fuse_norm.state_dict(),
            "head": self.head.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
        }

    def load_trainable_state_dict(self, sd: dict):
        self.proprio_enc.load_state_dict(sd["proprio_enc"])
        self.fuse_norm.load_state_dict(sd["fuse_norm"])
        self.head.load_state_dict(sd["head"])
        self.obs_norm.load_state_dict(sd["obs_norm"])

    def trainable_parameters(self):
        return list(self.proprio_enc.parameters()) + list(self.fuse_norm.parameters()) + \
            list(self.head.parameters())

    def io_descriptor(self) -> dict:
        return {
            "backbone": self.backbone.descriptor(),
            "proprio_dim": self.proprio_dim,
            "proprio_slices": {k: [v.start, v.stop] for k, v in STUDENT_OBS_SLICES.items()},
            "history_len": self.history_len,
            "action_dim": self.action_dim,
            "action_layout": ["arm_x7", "alpha_fingers_delta", "alpha_thumb_delta"],
        }