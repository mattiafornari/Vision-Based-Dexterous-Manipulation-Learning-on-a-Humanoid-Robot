"""
sensor_delay.py — §1.1 (camera frame-hold) e §7.4 (proprioception delay).

Chiude il riferimento lasciato in `camera_cfg.py`: il sensore in sim aggiorna
a periodo FISSO (25 Hz, `update_period=0.04`), il jitter e la staleness residua
si modellano qui, lato wrapper, perche' sono proprieta' della catena di
acquisizione reale e non del rasterizer.

PERCHE' NON BASTA `update_period`
---------------------------------
D435i a 30 fps + policy a 50 Hz non danno un pattern periodico: il rapporto
30/50 = 0.6 produce una sequenza di hold IRREGOLARE (hold, fresh, hold, fresh,
fresh, ...), e in piu' il jitter USB/driver sposta il confine. Un sensore che
aggiorna esattamente ogni 2 step insegna allo student una periodicita' che al
deploy non esiste — e le policy imparano le periodicita'.

Modello implementato:
  * refresh con probabilita' p = 0.6 per env, indipendente per env
  * hold forzato a rilasciare dopo `max_hold` step (evita code lunghe)
  * il buffer si azzera al reset dell'episodio

PROPRIOCEZIONE
--------------
Sul reale l'SDK Unitree ha ~2-4 ms di latenza e il Modbus della mano molto di
piu' (ciclo di polling). A 20 ms di step, e' 1 step di ritardo occasionale.
Modellato come: con probabilita' 0.5 per env, lo student vede l'osservazione
dello step precedente.

ATTENZIONE: si applica SOLO al gruppo `student` e all'RGB. Il gruppo `teacher`
deve restare fresco e pulito — e' l'oracolo, non un sensore.
"""

from __future__ import annotations

import torch


class FrameHold:
    """Staleness stocastica dell'RGB, per-env."""

    def __init__(self, num_envs: int, device, p_refresh: float = 0.6, max_hold: int = 3):
        self.n = num_envs
        self.device = device
        self.p = p_refresh
        self.max_hold = max_hold
        self._buf: torch.Tensor | None = None
        self._age = torch.zeros(num_envs, dtype=torch.long, device=device)

    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        if self._buf is None or self._buf.shape != rgb.shape:
            self._buf = rgb.clone()
            self._age.zero_()
            return self._buf

        refresh = (torch.rand(self.n, device=self.device) < self.p) | (self._age >= self.max_hold)
        idx = refresh.nonzero(as_tuple=False).flatten()
        if len(idx):
            self._buf[idx] = rgb[idx]
        self._age = torch.where(refresh, torch.zeros_like(self._age), self._age + 1)
        return self._buf

    def reset(self, env_ids: torch.Tensor | None = None):
        if self._buf is None:
            return
        self._age = self._age.clone()   # "smaterializza" da inference tensor prima dell'in-place
        if env_ids is None:
            self._buf = None
            self._age.zero_()
        else:
            self._age[env_ids] = 0

    def stats(self) -> dict[str, float]:
        return {"sensor/rgb_mean_age_steps": float(self._age.float().mean())}


class ProprioDelay:
    """Ritardo di 1 step con probabilita' p, per-env."""

    def __init__(self, num_envs: int, device, p_delay: float = 0.5):
        self.n = num_envs
        self.device = device
        self.p = p_delay
        self._prev: torch.Tensor | None = None

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        if self._prev is None or self._prev.shape != obs.shape:
            self._prev = obs.clone()
            return obs
        delayed = torch.rand(self.n, device=self.device) < self.p
        out = torch.where(delayed.unsqueeze(-1), self._prev, obs)
        self._prev = obs.clone()
        return out

    def reset(self, env_ids: torch.Tensor | None = None):
        if self._prev is None or env_ids is None:
            self._prev = None
        # su reset parziale il valore precedente e' comunque sovrascritto al
        # primo step dell'episodio nuovo: non serve azzerare per-env.


class SensorChain:
    """Aggrega i due; disattivabile in blocco per l'eval deterministica."""

    def __init__(self, num_envs: int, device, enabled: bool = True,
                 p_refresh: float = 0.6, p_proprio_delay: float = 0.5):
        self.enabled = enabled
        self.frame_hold = FrameHold(num_envs, device, p_refresh)
        self.proprio = ProprioDelay(num_envs, device, p_proprio_delay)

    def apply(self, rgb: torch.Tensor, proprio: torch.Tensor):
        if not self.enabled:
            return rgb, proprio
        return self.frame_hold(rgb), self.proprio(proprio)

    def reset(self, env_ids: torch.Tensor | None = None):
        self.frame_hold.reset(env_ids)
        self.proprio.reset(env_ids)

    def stats(self) -> dict[str, float]:
        return self.frame_hold.stats() if self.enabled else {}