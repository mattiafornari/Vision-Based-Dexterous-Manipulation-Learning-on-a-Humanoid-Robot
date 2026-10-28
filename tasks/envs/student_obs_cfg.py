"""
student_obs_cfg.py — gruppi osservazione per la distillazione.

Tre gruppi:
  * `teacher`  = replica ESATTA della `PolicyCfg` v30 (49-dim). Non e' una nuova
                 definizione: importa la classe originale, cosi' e' impossibile
                 che divergano. Se diverge, il checkpoint teacher e' inservibile.
  * `student`  = 36-dim, solo cio' che il robot reale puo' misurare (§3 del
                 training plan). NIENTE `object_pos`/`object_quat`: e' la
                 visione a doverli sostituire — se restassero, la distillazione
                 imparerebbe a ignorare l'RGB (causal confusion garantita).
  * `vision`   = RGB grezzo (N, H, W, 3) uint8, non concatenato.

DIM CHECK
---------
    arm_joint_pos        7
    hand_dof_student     6   (non 12: i mimic intermediate/distal non esistono
                              sul reale, ANGLE_ACT ne restituisce 6)
    fingertip_forces     5   (clamp 39.2 N = FORCE_ACT +/-4000 g * 9.80665/1000)
    hand_alpha           2
    actions              9
    eef_pos              3
    eef_quat             4
    ------------------------
    TOTALE              36
"""

from __future__ import annotations

import importlib
import os

import torch

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab_tasks.manager_based.manipulation.pick_place import mdp as pickplace_mdp

# --------------------------------------------------------------------------- #
# Seam verso il package del teacher. Impostare G1_BASE_ENV_MODULE se il modulo
# v30 non e' importabile con questo path (es. nel package `tasks.pickplace`).
# --------------------------------------------------------------------------- #
_BASE_ENV_MODULE = os.environ.get(
    "G1_BASE_ENV_MODULE",
    "Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace."
    "pickplace_g1_inspireftp_flat_env_cfg_new",
)
base_cfg = importlib.import_module(_BASE_ENV_MODULE)

_LEFT_ARM_JOINTS = base_cfg._LEFT_ARM_JOINTS
_FINGER_JOINTS = base_cfg._FINGER_JOINTS
_THUMB_JOINTS = base_cfg._THUMB_JOINTS
R = base_cfg.R

# 6 DOF mano, ordine SIM: [index, middle, pinky, ring, thumb_yaw, thumb_pitch]
#
# >>> GOTCHA SIM-TO-REAL <<<
# L'ordine dei registri ANGLE_ACT della RH56DFTP e'
#     [pinky, ring, middle, index, thumb_bend(pitch), thumb_rotation(yaw)]
# cioe' NON questo. La permutazione va applicata in `deploy/real_state_provider`,
# non qui: qui l'ordine deve restare quello sim, altrimenti si rompe la
# coerenza con le reward e con il buffer RSI.
_STUDENT_HAND_JOINTS = _FINGER_JOINTS + _THUMB_JOINTS

FINGERTIP_FORCE_CLAMP_N: float = 39.2      # 4000 g * 9.80665 / 1000
# §7.3: il sensore reale ha bias statico (gravita' del dito) + rumore. Il teacher
# usava +/-0.15 N (noise floor puro). Lo student vede +/-1.0 N per assorbire
# anche il bias non modellato. Alzarlo oltre ~2 N rende `has_touched` inaffidabile.
FINGERTIP_FORCE_NOISE_N: float = 1.0

_OPEN = base_cfg.FINGERS_OPEN + list(base_cfg.THUMB_OPEN)
_CLOSE = base_cfg.FINGERS_CLOSE + list(base_cfg.THUMB_CLOSE)

_HAND_IDS_CACHE: dict[int, torch.Tensor] = {}


def _hand_joint_ids(env) -> torch.Tensor:
    key = id(env)
    if key not in _HAND_IDS_CACHE:
        names = env.scene["robot"].data.joint_names
        _HAND_IDS_CACHE[key] = torch.tensor(
            [names.index(n) for n in _STUDENT_HAND_JOINTS], device=env.device
        )
    return _HAND_IDS_CACHE[key]


# --------------------------------------------------------------------------- #
# Termini osservazione student
# --------------------------------------------------------------------------- #
def hand_dof_obs_student(env) -> torch.Tensor:
    """6 DOF mano normalizzati in [0, 1] — omologo di ANGLE_ACT/1000.

    Usa la posizione ASSOLUTA, non `joint_pos_rel`. `joint_pos_rel` coincide
    con questa solo finche' `default_joint_pos` == posa OPEN: dipendenza
    implicita e fragile, la rendiamo esplicita.
    """
    ids = _hand_joint_ids(env)
    q = env.scene["robot"].data.joint_pos[:, ids]
    lo = torch.tensor(_OPEN, device=env.device)
    hi = torch.tensor(_CLOSE, device=env.device)
    return ((q - lo) / (hi - lo)).clamp(0.0, 1.0)


def fingertip_forces_obs_student(env) -> torch.Tensor:
    """5 forze fingertip clampate al range del sensore reale (39.2 N)."""
    return torch.stack(R.per_tip_force(env), dim=-1).clamp(min=0.0, max=FINGERTIP_FORCE_CLAMP_N)


def rgb_obs(env, sensor_name: str = "head_cam") -> torch.Tensor:
    """RGB grezzo (N, H, W, 3) uint8. Crop/resize/augment sono lato modello."""
    return env.scene[sensor_name].data.output["rgb"]

def eval_joint_pos(env) -> torch.Tensor:
    return env.scene["robot"].data.joint_pos

def eval_joint_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.joint_vel

def eval_joint_acc(env) -> torch.Tensor:
    return env.scene["robot"].data.joint_acc

def eval_root_lin_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.root_lin_vel_w

def eval_root_rot(env) -> torch.Tensor:
    return env.scene["robot"].data.root_quat_w

def eval_root_pos(env) -> torch.Tensor:
    return env.scene["robot"].data.root_pos_w

def eval_root_ang_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.root_ang_vel_w

def eval_dummy_commands(env) -> torch.Tensor:
    # Task fixed-base senza CommandManager: nessun comando reale da riportare.
    # PolicyEvaluator richiede solo che il campo esista.
    return torch.zeros(env.num_envs, 3, device=env.device)

# --------------------------------------------------------------------------- #
# Gruppi
# --------------------------------------------------------------------------- #
@configclass
class StudentPolicyCfg(ObsGroup):
    """36-dim. Ogni termine ha una controparte misurabile sul robot reale."""

    arm_joint_pos = ObsTerm(
        func=base_mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_ARM_JOINTS)},
    )
    hand_dof = ObsTerm(func=hand_dof_obs_student)
    fingertip_forces = ObsTerm(
        func=fingertip_forces_obs_student,
        noise=Unoise(n_min=-FINGERTIP_FORCE_NOISE_N, n_max=FINGERTIP_FORCE_NOISE_N),
    )
    hand_alpha = ObsTerm(func=base_cfg.hand_alpha_obs)
    actions = ObsTerm(func=pickplace_mdp.last_action)
    eef_pos = ObsTerm(func=base_cfg.eef_pos_local, params={"link_name": "left_wrist_yaw_link"})
    eef_quat = ObsTerm(
        func=pickplace_mdp.get_eef_quat, params={"link_name": "left_wrist_yaw_link"}
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class VisionCfg(ObsGroup):
    rgb = ObsTerm(func=rgb_obs, params={"sensor_name": "head_cam"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False
        
@configclass
class EvalCfg(ObsGroup):
    joint_pos = ObsTerm(func=eval_joint_pos)
    joint_vel = ObsTerm(func=eval_joint_vel)
    joint_acc = ObsTerm(func=eval_joint_acc)
    root_lin_vel = ObsTerm(func=eval_root_lin_vel)
    root_ang_vel = ObsTerm(func=eval_root_ang_vel)
    root_rot = ObsTerm(func=eval_root_rot)
    root_pos = ObsTerm(func=eval_root_pos)
    commands = ObsTerm(func=eval_dummy_commands)
    actions = ObsTerm(func=pickplace_mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class StudentObservationsCfg:
    """`teacher` e' la PolicyCfg v30 non modificata — vincolo hard."""

    teacher: base_cfg.ObservationsCfg.PolicyCfg = base_cfg.ObservationsCfg.PolicyCfg()
    student: StudentPolicyCfg = StudentPolicyCfg()
    policy: StudentPolicyCfg = StudentPolicyCfg()  # alias per RslRlVecEnvWrapper, che si aspetta sempre group_obs_dim["policy"]
    vision: VisionCfg = VisionCfg()
    # Il critic non serve in distillazione: rimosso per non pagare il costo
    # dei termini privilegiati (object_vel, mass, friction) ad ogni step.
    eval: EvalCfg = EvalCfg()


# --------------------------------------------------------------------------- #
# Slice utili al codice a valle (normalizer per-blocco, metriche per-dim)
# --------------------------------------------------------------------------- #
STUDENT_OBS_SLICES: dict[str, slice] = {
    "arm_joint_pos": slice(0, 7),
    "hand_dof": slice(7, 13),
    "fingertip_forces": slice(13, 18),
    "hand_alpha": slice(18, 20),
    "actions": slice(20, 29),
    "eef_pos": slice(29, 32),
    "eef_quat": slice(32, 36),
}
STUDENT_OBS_DIM: int = 36

# Blocchi gia' in scala [0, 1]: escluderli dal running normalizer (§2.1 tabella).
# Normalizzarli due volte amplifica il rumore quando la varianza e' quasi nulla
# (es. `hand_alpha` costante a 0 nella fase di reach -> var ~ 0 -> divisione
# instabile). La LayerNorm pre-head li ribilancia comunque.
STUDENT_NORM_EXCLUDE: tuple[str, ...] = ("hand_dof", "hand_alpha")

# Slice di `object_pos` DENTRO il gruppo teacher (49-dim) — serve a
# scripts/diag_teacher_object_variance.py.
#   arm 7 | hand 12 | forces 5 | alpha 2 | actions 9 | eef_pos 3 | eef_quat 4
#   | object_pos 3 | object_quat 4
TEACHER_OBS_DIM: int = 49
TEACHER_OBJECT_POS_SLICE: slice = slice(42, 45)
TEACHER_OBJECT_QUAT_SLICE: slice = slice(45, 49)