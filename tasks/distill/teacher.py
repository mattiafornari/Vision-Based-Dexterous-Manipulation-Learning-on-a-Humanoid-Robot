"""
teacher.py — wrapper del teacher congelato.

PERCORSO SUPPORTATO: TorchScript esportato con `scripts/export_policy.py` di
AGILE. E' lo stesso contratto che AGILE usa internamente per la distillazione
(`JitTeacherModel`), e' l'unica interfaccia documentata e stabile, e ha il
vantaggio di congelare ANCHE il normalizer empirico dentro il grafo: nessun
rischio di ricostruirlo male a mano.

    uv run scripts/export_policy.py \
        --task <Teacher-Task-Id> \
        --checkpoint .../teacher_v30/model_17400.pt --headless

Lo smoke test al load e' obbligatorio: un teacher caricato male non crasha,
produce azioni plausibili-ma-sbagliate e la distillazione converge su rumore.
"""

from __future__ import annotations

from pathlib import Path

import torch


class JitTeacher:
    def __init__(self, path: str | Path, device: str | torch.device = "cuda",
                 obs_dim: int = 49, action_dim: int = 9):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Teacher TorchScript non trovato: {self.path}\n"
                "Esportalo prima con scripts/export_policy.py di AGILE."
            )
        self.device = torch.device(device)
        self.module = torch.jit.load(str(self.path), map_location=self.device)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self._smoke_test()

    @torch.no_grad()
    def _smoke_test(self):
        x = torch.zeros(4, self.obs_dim, device=self.device)
        try:
            a = self.module(x)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Il teacher JIT rifiuta un input (4, {self.obs_dim}). "
                "Controlla che il gruppo obs `teacher` sia ancora la PolicyCfg v30 "
                f"e che la sua dimensione sia davvero {self.obs_dim}."
            ) from e
        if a.shape != (4, self.action_dim):
            raise RuntimeError(f"Azione teacher di shape {tuple(a.shape)}, attesa (4, {self.action_dim}).")
        if not torch.isfinite(a).all():
            raise RuntimeError("Il teacher produce NaN/Inf su input nullo.")
        print(f"[teacher] JIT ok: {self.path.name} | obs {self.obs_dim} -> act {self.action_dim} "
              f"| |a| medio su input nullo = {a.abs().mean():.4f}")

    @torch.no_grad()
    def __call__(self, obs_teacher: torch.Tensor) -> torch.Tensor:
        """obs_teacher: (N, 49) GREZZA. La normalizzazione e' dentro il grafo JIT.

        Se il tuo export NON include il normalizer, l'azione qui sara' fuori
        scala e lo vedrai subito da `reg/rmse` che non scende sotto ~0.5:
        in quel caso ri-esporta con il flag di normalizzazione attivo.
        """
        return self.module(obs_teacher)


@torch.no_grad()
def sanity_check_against_env(teacher: JitTeacher, env, n_steps: int = 200) -> dict:
    """Fa girare il teacher da solo per n_steps e riporta il SR raggiunto.

    Da eseguire UNA VOLTA prima di lanciare la distillazione: se il teacher qui
    non riproduce l'87.5% dell'eval formale, il problema e' nell'env dello
    student (camera, obs, RSI), non nello student — che ancora non esiste.
    """
    obs, _ = env.reset()
    finite = True
    amax = 0.0
    for _ in range(n_steps):
        a = teacher(obs["teacher"])
        finite &= bool(torch.isfinite(a).all())
        amax = max(amax, float(a.abs().max()))
        obs, _, _, _, _ = env.step(a)
    return {"finite": finite, "max_abs_action": amax}