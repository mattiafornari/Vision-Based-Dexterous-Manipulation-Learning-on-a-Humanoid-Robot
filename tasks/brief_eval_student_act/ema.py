"""
ema.py — Exponential Moving Average dei pesi della policy.

Motivazione: ACT e' una CVAE con branch VAE stocastico a train-time; una copia
EMA dei pesi da' un modello "smussato" piu' stabile in eval/deploy, pattern
standard in imitation learning (Diffusion Policy, varianti community di ACT) —
non nello script ufficiale LeRobot, aggiunto qui deliberatamente.

Il modello raw resta quello ottimizzato (backward/step sempre su di lui).
Le copie EMA si usano SOLO per: eval periodica, scelta del checkpoint "best",
salvataggio finale candidato deploy. MAI per il training loop stesso.

Uso SOLO nel retrain finale (n_steps=FINAL_STEPS), non nei trial Optuna:
su 8k step proxy l'EMA non ha tempo di convergere (decay=0.999 => finestra
efficace ~1000 step) e aggiunge solo overhead memoria/tempo senza segnale.

DA VERIFICARE: nessuna dipendenza da LeRobot qui, e' generico PyTorch — nessun
rischio di incompatibilita' di versione. Unico punto da controllare: che
`model.parameters()`/`model.buffers()` iterino nello stesso ordine fra
`model` e `self.shadow` (garantito se `self.shadow` e' un deepcopy dello
stesso oggetto, come qui — non costruire lo shadow con un altro costruttore).
"""

from __future__ import annotations

import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for s_p, p in zip(self.shadow.parameters(), model.parameters()):
            s_p.mul_(d).add_(p.detach(), alpha=1 - d)
        # buffer (es. eventuali running stats, non presenti in ACT stock ma
        # difensivo se un giorno si aggiunge BN/altro) copiati as-is, non EMA-ati
        for s_b, b in zip(self.shadow.buffers(), model.buffers()):
            s_b.copy_(b)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, sd):
        self.shadow.load_state_dict(sd)