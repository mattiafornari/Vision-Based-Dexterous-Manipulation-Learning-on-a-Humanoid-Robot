"""
metrics.py — §4 dei preparativi.

Quattro famiglie (aggiunta D: diagnostica posterior collapse CVAE):
  A. regressione per-dimensione (l'MSE aggregata nasconde bias e scale diverse)
  B. success rate DECOMPOSTO per fase, con i gate di `rewards_viral_v26`
  C. motion quality (jerk, action rate, violazioni limiti)
  D. diagnostica posterior collapse CVAE (active units, KLD per-dimensione) —
     il solo `kld_loss` scalare aggregato non distingue "poche dimensioni
     molto attive" da "tutte leggermente attive": casi molto diversi, e il
     secondo e' compatibile col collasso-a-media osservato (nrmse~1, vedi
     resoconto ResNet18) senza che kld_loss lo segnali chiaramente da solo.

Nota di metodo su B: un gate come `m_lift` e' vero PER-STEP. Il SR di fase e'
la frazione di EPISODI che hanno raggiunto quella fase almeno una volta, quindi
va accumulato con un OR lungo l'episodio e letto al termine. Mediare il gate
per-step darebbe "quanto tempo passi sollevato", che e' un'altra cosa e rende
la barra per fase non monotona.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch",
    "alpha_fingers", "alpha_thumb",
)

# in metrics.py
def capture_preclip_norm(orig_update_fn, max_grad_norm: float):
    """Wrappa orig_update: monkeypatcha clip_grad_norm_ SOLO durante la call,
    cattura il valore che clip_grad_norm_ ritorna sempre (norma PRIMA del clip),
    senza toccare la logica reale di Distillation.update()."""
    captured = {}
    def _run():
        orig_clip = torch.nn.utils.clip_grad_norm_
        def _spy(parameters, max_norm, *a, **kw):
            n = orig_clip(parameters, max_norm, *a, **kw)
            captured["pre_clip"] = float(n)
            captured["max_norm"] = float(max_norm)
            return n
        torch.nn.utils.clip_grad_norm_ = _spy
        try:
            result = orig_update_fn()
        finally:
            torch.nn.utils.clip_grad_norm_ = orig_clip
        return result, captured
    return _run


# --------------------------------------------------------------------------- #
# A. Regressione
# --------------------------------------------------------------------------- #
@torch.no_grad()
def regression_metrics(pred: torch.Tensor, target: torch.Tensor, prefix: str = "reg") -> dict[str, float]:
    """pred/target: (N, 9). Tutte le metriche di §4.1 D-bis."""
    err = pred - target
    abs_err = err.abs()
    mse = err.pow(2).mean(dim=0)
    rmse = mse.sqrt()
    mae = abs_err.mean(dim=0)
    bias = err.mean(dim=0)
    p95 = torch.quantile(abs_err, 0.95, dim=0)

    t_std = target.std(dim=0)
    nrmse = rmse / t_std.clamp(min=1e-6)
    ss_res = err.pow(2).sum(dim=0)
    ss_tot = (target - target.mean(dim=0)).pow(2).sum(dim=0)
    r2 = 1.0 - ss_res / ss_tot.clamp(min=1e-8)

    pc = pred - pred.mean(dim=0)
    tc = target - target.mean(dim=0)
    corr = (pc * tc).sum(dim=0) / (pc.norm(dim=0) * tc.norm(dim=0)).clamp(min=1e-8)

    out: dict[str, float] = {
        f"{prefix}/rmse": float(mse.mean().sqrt()),
        f"{prefix}/mae": float(mae.mean()),
        f"{prefix}/r2_mean": float(r2.mean()),
        f"{prefix}/nrmse_mean": float(nrmse.mean()),
        f"{prefix}/nrmse_worst": float(nrmse.max()),
    }
    for i, n in enumerate(ACTION_NAMES):
        out[f"{prefix}/rmse_per_dim/{n}"] = float(rmse[i])
        out[f"{prefix}/mae_per_dim/{n}"] = float(mae[i])
        out[f"{prefix}/nrmse_per_dim/{n}"] = float(nrmse[i])
        out[f"{prefix}/r2_per_dim/{n}"] = float(r2[i])
        out[f"{prefix}/residual_bias_per_dim/{n}"] = float(bias[i])
        out[f"{prefix}/p95_abs_error_per_dim/{n}"] = float(p95[i])
        out[f"{prefix}/pearson_corr_per_dim/{n}"] = float(corr[i])
    return out


# --------------------------------------------------------------------------- #
# B. Success rate decomposto per fase
# --------------------------------------------------------------------------- #
class PhaseTracker:
    """Accumula i gate di fase con un OR lungo l'episodio.

    I gate arrivano da `rewards_viral_v26` — le STESSE funzioni usate come
    reward per il teacher, non re-implementazioni: se divergessero, il SR dello
    student non sarebbe confrontabile con quello del teacher.
    """

    PHASES = ("reach", "touch", "grasp", "lift", "release", "place", "success")

    def __init__(self, num_envs: int, device, R, table_z: float, container_pos, z_in, inner_r):
        self.n = num_envs
        self.R = R
        self.device = device
        self.table_z = table_z
        self.container_pos = container_pos
        self.z_in = z_in
        self.inner_r = inner_r
        self.flags = {p: torch.zeros(num_envs, dtype=torch.bool, device=device) for p in self.PHASES}
        self.from_scratch = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._done_counts = {p: 0 for p in self.PHASES}
        self._done_counts_scratch = {p: 0 for p in self.PHASES}
        self._episodes = 0
        self._episodes_scratch = 0

    @torch.no_grad()
    def step(self, env):
        R = self.R
        gates = {
            "reach": R.m_near(env),
            "touch": R.m_touch(env),
            "grasp": R.m_thumb_grasp(env),
            "lift": R.m_lift(env, self.table_z),
            "release": R.m_release(env, self.container_pos),
            "place": R.m_place(env, self.container_pos, self.z_in, self.inner_r),
            "success": R.success(env, self.container_pos, self.z_in, self.inner_r),
        }
        for k, v in gates.items():
            self.flags[k] |= v.bool()
        self.from_scratch = R.rsi_mode(env) == 0

    @torch.no_grad()
    def on_done(self, dones: torch.Tensor):
        ids = dones.nonzero(as_tuple=False).flatten()
        if len(ids) == 0:
            return
        scratch = self.from_scratch[ids]
        self._episodes += len(ids)
        self._episodes_scratch += int(scratch.sum())
        for p in self.PHASES:
            f = self.flags[p][ids]
            self._done_counts[p] += int(f.sum())
            self._done_counts_scratch[p] += int((f & scratch).sum())
            self.flags[p][ids] = False

    def summary(self, prefix: str = "sr") -> dict[str, float]:
        if self._episodes == 0:
            return {}
        out = {f"{prefix}/{p}": self._done_counts[p] / self._episodes for p in self.PHASES}
        if self._episodes_scratch > 0:
            out[f"{prefix}/success_from_scratch"] = (
                self._done_counts_scratch["success"] / self._episodes_scratch
            )
        out[f"{prefix}/n_episodes"] = float(self._episodes)
        # bottleneck: il crollo piu' grande fra due fasi consecutive
        vals = [out[f"{prefix}/{p}"] for p in self.PHASES]
        drops = [vals[i] - vals[i + 1] for i in range(len(vals) - 1)]
        k = int(max(range(len(drops)), key=lambda i: drops[i]))
        out[f"{prefix}/bottleneck_drop"] = drops[k]
        out[f"{prefix}/bottleneck_stage_idx"] = float(k)
        return out

    def reset_counters(self):
        self._done_counts = {p: 0 for p in self.PHASES}
        self._done_counts_scratch = {p: 0 for p in self.PHASES}
        self._episodes = 0
        self._episodes_scratch = 0


# --------------------------------------------------------------------------- #
# C. Motion quality
# --------------------------------------------------------------------------- #
class MotionQuality:
    """Jerk / action-rate / accelerazione sull'azione emessa (§4.3)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._a1 = None
        self._a2 = None
        self._rate = 0.0
        self._acc = 0.0
        self._n = 0

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        if self._a1 is not None:
            self._rate += float((action - self._a1).norm(dim=-1).pow(2).mean())
            if self._a2 is not None:
                jerk = action - 2 * self._a1 + self._a2
                self._acc += float(jerk.norm(dim=-1).pow(2).mean())
            self._n += 1
        self._a2 = self._a1
        self._a1 = action.detach().clone()

    def summary(self, prefix: str = "motion") -> dict[str, float]:
        if self._n == 0:
            return {}
        return {
            f"{prefix}/action_rate_rms": (self._rate / self._n) ** 0.5,
            f"{prefix}/action_accel_rms": (self._acc / max(self._n, 1)) ** 0.5,
        }


# --------------------------------------------------------------------------- #
# D. Diagnostica posterior collapse CVAE (NUOVO)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def vae_posterior_diagnostics(mu: torch.Tensor, logvar: torch.Tensor,
                               active_threshold: float = 0.01, prefix: str = "vae") -> dict[str, float]:
    """Diagnostica posterior collapse del ramo CVAE di ACT. mu/logvar: (N, latent_dim).

    Il solo `kld_loss` scalare (gia' loggato in train/loss_components) e'
    un AGGREGATO su tutte le dimensioni latenti: non distingue "poche
    dimensioni molto attive, resto collassato" da "tutte leggermente attive"
    — casi con implicazioni opposte per il modello (il secondo e' compatibile
    col collasso-a-media osservato nel run ResNet18 col bug LR: nrmse~1 pur
    con kld_loss numericamente basso e stabile, MAI segnalato come anomalo
    dal solo scalare aggregato).

    Active Units (Burda et al. 2015, "Importance Weighted Autoencoders"):
    una dimensione latente z_i e' "attiva" se Var_x[mu_i(x)] supera
    `active_threshold` sul batch — se mu_i non varia con l'input x, quella
    dimensione non trasporta informazione condizionata, indipendentemente
    da quanto la sua logvar sia "ragionevole".

    KLD per-dimensione: KL_i = -0.5*mean(1 + logvar_i - mu_i^2 - exp(logvar_i))
    sulle STESSE osservazioni del batch. Una dimensione con KL_i ~ 0 ha il
    posterior praticamente coincidente col prior N(0,1) per QUELLA
    dimensione — il decoder la ignora. Segnale complementare (non
    ridondante) alle active units: calcolato diversamente, utile come
    cross-check quando i due non concordano (es. active_units alto ma
    active_dims_by_kld basso puo' indicare mu informativo ma logvar troppo
    ampia, "rumorosa" — il decoder riceve segnale ma annegato nel rumore).
    """
    mu_var = mu.var(dim=0, unbiased=False)
    active_units = int((mu_var > active_threshold).sum())
    kld_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)
    active_by_kld = int((kld_per_dim > active_threshold).sum())
    latent_dim = mu.shape[-1]
    return {
        f"{prefix}/active_units": float(active_units),
        f"{prefix}/active_units_frac": float(active_units) / max(latent_dim, 1),
        f"{prefix}/active_dims_by_kld": float(active_by_kld),
        f"{prefix}/kld_per_dim_mean": float(kld_per_dim.mean()),
        f"{prefix}/kld_per_dim_max": float(kld_per_dim.max()),
        f"{prefix}/mu_norm_mean": float(mu.norm(dim=-1).mean()),
        f"{prefix}/logvar_mean": float(logvar.mean()),
        f"{prefix}/logvar_std": float(logvar.std()),
    }


# --------------------------------------------------------------------------- #
# Distribution shift ratio (§4.1 E)
# --------------------------------------------------------------------------- #
def distribution_shift_ratio(loss_student: float, loss_teacher: float) -> float:
    """>> 1: DAgger non ha ancora coperto gli stati visitati dallo student."""
    return loss_student / max(loss_teacher, 1e-8)

@torch.no_grad()
def grad_norms(policy, lr: float, prefix: str = "grad") -> dict[str, float]:
    """Norma L2 + update ratio (Karpathy: sano ~1e-3) per componente trainabile.
    Va chiamata SUBITO dopo orig_update() (backward+clip+step gia' eseguiti),
    PRIMA del prossimo zero_grad() — altrimenti .grad e' None o stale."""
    out, total_sq, all_finite = {}, 0.0, True
    for name, module in (("proprio_enc", policy.proprio_enc),
                          ("fuse_norm", policy.fuse_norm),
                          ("head", policy.head)):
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