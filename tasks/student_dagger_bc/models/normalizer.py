"""
normalizer.py — running mean/std (Welford parallelo) per la propriocezione.

Coerente con `empirical_normalization=True` di RSL-RL, ma con statistiche
PROPRIE dello student: l'obs space e' diverso (36 vs 49, mano 6 vs 12, clamp
forze 39.2 vs 50), quindi riusare quelle del teacher sarebbe sbagliato.

Regola operativa (§2.1): le statistiche si aggiornano SOLO sulle osservazioni
che lo student vedra' al deploy — cioe' su tutte, indipendentemente da chi ha
generato l'azione (teacher o student). Il gruppo `student` e' identico nei due
casi: cambia chi agisce, non chi osserva.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningNormalizer(nn.Module):
    def __init__(self, shape: int, clip: float = 5.0, eps: float = 1e-6,
                 exclude_mask: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.zeros(1, dtype=torch.float64))
        # dimensioni escluse: passano invariate (gia' in scala fisica [0,1]/[-1,1])
        if exclude_mask is None:
            exclude_mask = torch.zeros(shape, dtype=torch.bool)
        self.register_buffer("exclude", exclude_mask)
        self.clip = clip
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if not self.training:
            return
        x = x.detach().float()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if float(self.count) < 1.0:
            return x
        z = ((x - self.mean) / (self.var.sqrt() + self.eps)).clamp(-self.clip, self.clip)
        return torch.where(self.exclude, x, z)


def build_exclude_mask(dim: int, slices: dict[str, slice], exclude: tuple[str, ...]) -> torch.Tensor:
    mask = torch.zeros(dim, dtype=torch.bool)
    for name in exclude:
        mask[slices[name]] = True
    return mask