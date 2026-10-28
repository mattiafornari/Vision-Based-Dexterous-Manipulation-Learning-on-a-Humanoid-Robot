"""
safety.py — guardrail sui limiti di giunto (§3 dei preparativi).

PUNTO CHE IL DOCUMENTO NON ESPLICITA E CHE CAMBIA IL CODICE
-----------------------------------------------------------
L'azione della policy NON e' un delta in radianti: e' un valore adimensionale
che `RelativeJointPositionActionCfg` moltiplica per una scala PER GIUNTO
    shoulder_* : 0.05     elbow : 0.05     wrist_* : 0.03   [rad/step]
Lo snippet del documento clampa `delta_actions` come se fossero radianti; a
questa scala il clamp non sarebbe mai attivo (|a|<=1 => |delta|<=0.05 rad) e
sarebbe un no-op silenzioso.

Qui il clamp lavora nello spazio corretto:
    delta_rad = a_raw * scale
    q_target  = q + delta_rad          -> clamp ai limiti hard
    a_clamped = (q_target_clamped - q) / scale

Ordine dei giunti = `_LEFT_ARM_JOINTS` del cfg v30:
    [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow,
     wrist_yaw, wrist_roll, wrist_pitch]
ATTENZIONE: l'ordine e' yaw-roll-pitch sul polso, NON roll-pitch-yaw. La tabella
§3.1 del documento elenca L_WRIST_ROLL/PITCH/YAW in ordine di indice hardware
(19,20,21); i limiti sono stati riordinati qui per allinearsi ai nomi.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class JointLimits(NamedTuple):
    lower: torch.Tensor
    upper: torch.Tensor


# Limiti HARD da datasheet G1 (indici hardware 15-21), riordinati secondo
# _LEFT_ARM_JOINTS.
_LIM = {
    "left_shoulder_pitch_joint": (-3.0892, 2.6704),
    "left_shoulder_roll_joint": (-1.5882, 2.2515),
    "left_shoulder_yaw_joint": (-2.6180, 2.6180),
    "left_elbow_joint": (-1.0472, 2.0944),
    "left_wrist_yaw_joint": (-1.6144, 1.6144),
    "left_wrist_roll_joint": (-1.9722, 1.9722),
    "left_wrist_pitch_joint": (-1.6144, 1.6144),
}
ARM_JOINT_ORDER = tuple(_LIM.keys())

ARM_JOINT_LIMITS = JointLimits(
    lower=torch.tensor([_LIM[n][0] for n in ARM_JOINT_ORDER]),
    upper=torch.tensor([_LIM[n][1] for n in ARM_JOINT_ORDER]),
)

# rad/step, deve coincidere con ActionsCfg.arm_action.scale
ARM_ACTION_SCALE = torch.tensor([0.05, 0.05, 0.05, 0.05, 0.03, 0.03, 0.03])

SAFETY_MARGIN = 0.01   # 1% del range per lato


class ArmSafetyClamp:
    """Clamp differenziabile + contatore di violazioni.

    Il gradiente e' 0 sulle dimensioni sature: e' il comportamento voluto
    ("non andare oltre"), non un bug di detach.
    """

    def __init__(self, device: torch.device | str = "cuda", margin: float = SAFETY_MARGIN):
        rng = ARM_JOINT_LIMITS.upper - ARM_JOINT_LIMITS.lower
        self.lo = (ARM_JOINT_LIMITS.lower + margin * rng).to(device)
        self.hi = (ARM_JOINT_LIMITS.upper - margin * rng).to(device)
        self.scale = ARM_ACTION_SCALE.to(device)
        self.reset_stats()

    def reset_stats(self):
        self._n = 0
        self._below = torch.zeros(7)
        self._above = torch.zeros(7)

    @torch.no_grad()
    def _accumulate(self, target: torch.Tensor):
        self._below += (target < self.lo).float().mean(dim=0).cpu()
        self._above += (target > self.hi).float().mean(dim=0).cpu()
        self._n += 1

    def __call__(self, arm_action: torch.Tensor, q_arm: torch.Tensor) -> torch.Tensor:
        """arm_action: (N, 7) raw policy output. q_arm: (N, 7) posizioni attuali [rad]."""
        target = q_arm + arm_action * self.scale
        self._accumulate(target)
        target_c = torch.clamp(target, self.lo, self.hi)
        return (target_c - q_arm) / self.scale

    def stats(self) -> dict[str, float]:
        if self._n == 0:
            return {}
        b, a = self._below / self._n, self._above / self._n
        out = {f"limit_viol/below_j{i}": float(b[i]) for i in range(7)}
        out |= {f"limit_viol/above_j{i}": float(a[i]) for i in range(7)}
        out["limit_viol/any_rate"] = float((b + a).sum())
        return out


def clamp_hand_alpha(a_hand: torch.Tensor) -> torch.Tensor:
    """Le due dim mano sono un DELTA in [-1, 1], non un alpha assoluto in [0, 1].

    `HandSynergyActionTerm.process_actions` fa
        alpha <- clamp(alpha + rate * clamp(a, -1, 1), 0, 1)
    quindi lo stato alpha e' gia' vincolato a [0,1] dal termine stesso; qui va
    clampato SOLO il comando. Clamparlo a [0,1] (come nello snippet §3.2 del
    documento) impedirebbe allo student di APRIRE la mano — cioe' di rilasciare
    l'oggetto — e il success rate resterebbe a zero dopo il lift.
    """
    return torch.clamp(a_hand, -1.0, 1.0)


def clamp_action(
    action: torch.Tensor, q_arm: torch.Tensor, clamp: ArmSafetyClamp
) -> torch.Tensor:
    """Azione completa 9-D: [0:7] braccio, [7] alpha_fingers, [8] alpha_thumb."""
    return torch.cat([clamp(action[:, :7], q_arm), clamp_hand_alpha(action[:, 7:9])], dim=-1)