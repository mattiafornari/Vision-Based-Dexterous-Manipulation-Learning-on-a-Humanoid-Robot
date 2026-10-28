"""
pickplace_env_cfg_flat — v30 — G1 + Inspire RH56DFTP, pick&place unimanuale SX.

ACTION SPACE: 9 DoF
    [0:7] giunti braccio SX (offset = posa di pregrasp calibrata)
    [7]   alpha_fingers -> index / middle / pinky / ring
    [8]   alpha_thumb   -> thumb yaw + thumb pitch

DECISIONI CHIAVE
----------------
1. `default_joint_pos` del braccio SX = PREGRASP. Azione zero = mano gia' sopra
   l'oggetto. Senza questo il centro dello spazio d'azione e' a ~50 cm
   dall'oggetto e PPO deve trovare l'oggetto per caso in R^7.
2. Le pose CLOSE sono i LIMITI DI GIUNTO, non pose di contatto misurate.
   Un PD genera forza solo per errore di posizione: se il target coincide con
   il contatto la forza di presa e' identicamente zero. Portando CLOSE al
   limite, `alpha` continuo in [0,1] lascia alla policy la scelta del punto
   di arresto, e il margine di sovra-chiusura e' quello che genera forza.
   Non serve conoscere il punto di contatto a priori.
3. `alpha_thumb` sweepa lo yaw da THUMB_YAW_OPEN a THUMB_YAW_OPPOSED. In v20
   lo yaw era congelato a 0.675 -> il pollice non entrava mai in opposizione
   -> `m_thumb` = 0 dall'iter 0 -> tutta la catena di reward morta.
4. Terminazione su caduta = "neutral". Con gamma=0.995 una terminazione "bad"
   con sigma=5 si amplifica a ~-1000 nello spazio dei valori: diventa
   matematicamente ottimale NON toccare l'oggetto.
5. Rumore sulla posa oggetto nelle osservazioni della policy fin da subito
   (lo student la stimera' da RGB-D con ~1 cm di errore). Il critic usa un
   gruppo separato con stato pulito.
6. Nessuna terminazione sul successo: bonus sparso a peso alto.

RSI SINTETICA
-------------
Tre modalita' di reset campionate per-env con annealing dalla fine verso
l'inizio. E' il fix a leva piu' alta di tutto il file: VIRAL (Fig. 9) misura
teacher sotto il 10% senza RSI e ~95% con RSI, sullo stesso robot.
La modalita' 2 (braccio sopra il contenitore) richiede la calibrazione di
`_OVERBOX_ARM` / `_OVERBOX_OBJ`. Finche' `_OVERBOX_ARM is None` la modalita' 2
e' disattivata e restano le modalita' 0 e 1.
"""

import os

import torch

import isaaclab.envs.mdp as base_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.schemas.schemas_cfg import MassPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from agile.rl_env.termination_cfg import DoneTermCfg as DoneTerm

from isaaclab_assets.robots.unitree import G1_INSPIRE_FTP_CFG  # isort: skip
from isaaclab_tasks.manager_based.manipulation.pick_place import mdp as pickplace_mdp

from isaaclab.envs.mdp.actions import RelativeJointPositionActionCfg   # NUOVO
from .rsi_buffer import get_buffer                                     # NUOVO

from . import rewards_viral_v26 as R

# =============================================================================
# SCENA — quote e geometria
# =============================================================================
DESK_TOP_Z = 0.70
DESK_THICKNESS = 0.04
TABLE_REF_Z = DESK_TOP_Z + 0.02          # centro dell'oggetto appoggiato
OBJECT_MASS = 0.20                        # kg, allineato all'oggetto reale

CONTAINER_SPAWN = (-0.04, 0.31, DESK_TOP_Z)   # -0.09 offset tentativo, -0.94 allineato con le demo diff ikspigolo USD, SOLO init_state (-5cm su x)
Z_IN = 0.756 #0.728                                   # quota di riposo dentro
CLEAR_Z = 0.93                                 # quota di scavalco del bordo
# GOAL_XY = punto verificato raggiungibile dal braccio (letto da slider, stesso
# XY di _OVERBOX_OBJ), NON il centro geometrico della cavita': il centro
# (0.11, 0.61) e' risultato cinematicamente irraggiungibile per questo braccio.
GOAL_XY = (0.071, 0.526) #(0.035, 0.420)
# bbox container misurata via BBoxCache: x[-0.09,0.31] y[0.31,0.91] z[0.70,0.90]
# margine minimo da GOAL_XY a una parete = 11cm (lato y_min). INNER_R=0.08
# lascia 3cm di sicurezza dalla parete piu' vicina (copre jitter RSI + rumore).
INNER_R = 0.09 #0.08
CONTAINER_POS = (*GOAL_XY, Z_IN)               # SOLO reward

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_PKG_DIR, "data")

RSI_BUFFER_PATH = "/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/dataset_rsi/rsi_buffer.npz"#os.path.join(DATA_DIR, "rsi_buffer.npz")

# =============================================================================
# POSE
# =============================================================================
"""_PREGRASP_ARM = [
    -0.308,   # left_shoulder_pitch
    0.705,    # left_shoulder_roll
    -0.089,   # left_shoulder_yaw
    0.932,    # left_elbow
    0.176,    # left_wrist_yaw
    0.933,    # left_wrist_roll
    -0.494,   # left_wrist_pitch
]"""
#_WRIST_DEFAULT = tuple(_PREGRASP_ARM[4:7])

_LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
]

LEFT_ARM_JOINTS = _LEFT_ARM_JOINTS

# --- gruppo A: 4 dita (intermediate accoppiati per mimic tendineo) -----------
_FINGER_JOINTS = [
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_pinky_proximal_joint",
    "L_ring_proximal_joint",
]

FINGER_JOINTS = _FINGER_JOINTS

FINGERS_OPEN = [0.0, 0.0, 0.0, 0.0]
#FINGERS_CLOSE = [1.615, 0.0, 0.0, 0.0]   # solo index chiude
FINGERS_CLOSE = [1.615, 1.615, 1.615, 1.615]   # ~limite giunto, verificato nell'USD

# --- gruppo B: pollice, 2 giunti attuati ------------------------------------
_THUMB_JOINTS = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
]

THUMB_JOINTS = _THUMB_JOINTS

THUMB_YAW_OPEN = -0.09   # era -0.10: IsaacLab controlla > lower_bound, non >= -0.10   # verificato in viewer: nessuna compenetrazione (era 0.675)
THUMB_YAW_OPPOSED = 1.290                  # ~limite giunto 1.30
THUMB_PITCH_OPEN = 0.025
THUMB_PITCH_CLOSE = 0.490                  # ~limite giunto 0.50
THUMB_OPEN = [THUMB_YAW_OPEN, THUMB_PITCH_OPEN]
THUMB_CLOSE = [THUMB_YAW_OPPOSED, THUMB_PITCH_CLOSE]

# Lato dx + vita: congelati
RIGHT_ARM_HOLD_POSE = {
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.1,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.0,
    "right_wrist_yaw_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
}
RIGHT_HAND_OPEN_POSE = {
    n: 0.0
    for n in [
        "R_thumb_proximal_yaw_joint",
        "R_thumb_proximal_pitch_joint",
        "R_thumb_intermediate_joint",
        "R_thumb_distal_joint",
        "R_index_proximal_joint",
        "R_index_intermediate_joint",
        "R_middle_proximal_joint",
        "R_middle_intermediate_joint",
        "R_ring_proximal_joint",
        "R_ring_intermediate_joint",
        "R_pinky_proximal_joint",
        "R_pinky_intermediate_joint",
    ]
}

# 5 sensori, allineati all'hardware reale (i 17 tattili sono esclusi)
FINGERTIP_SENSOR_NAMES = (
    "fingertip_contact_index",
    "fingertip_contact_middle",
    "fingertip_contact_ring",
    "fingertip_contact_pinky",
    "fingertip_contact_thumb",
)

# =============================================================================
# GAIN
# =============================================================================
ARM_STIFFNESS = {
    "left_shoulder_pitch_joint": 80.0,
    "left_shoulder_roll_joint": 80.0,
    "left_shoulder_yaw_joint": 80.0,
    "left_elbow_joint": 80.0,
    "left_wrist_yaw_joint": 40.0,
    "left_wrist_roll_joint": 40.0,
    "left_wrist_pitch_joint": 40.0,
    "right_shoulder_pitch_joint": 150.0,
    "right_shoulder_roll_joint": 150.0,
    "right_shoulder_yaw_joint": 150.0,
    "right_elbow_joint": 150.0,
    "right_wrist_yaw_joint": 60.0,
    "right_wrist_roll_joint": 60.0,
    "right_wrist_pitch_joint": 60.0,
}
ARM_DAMPING = {k: v / 10.0 for k, v in ARM_STIFFNESS.items()}

# Valori da SysID (CMA-ES) sulla mano reale. NON amplificarli: il moltiplicatore
# x5 allarga il gap sim2real. La leva per la forza di presa e' effort_limit_sim.
HAND_STIFFNESS = {
    "L_pinky_proximal_joint": 0.6698,
    "L_pinky_intermediate_joint": 0.6698,
    "L_ring_proximal_joint": 0.6808,
    "L_ring_intermediate_joint": 0.6808,
    "L_middle_proximal_joint": 0.6950,
    "L_middle_intermediate_joint": 0.6950,
    "L_index_proximal_joint": 0.6724,
    "L_index_intermediate_joint": 0.6724,
    "L_thumb_proximal_pitch_joint": 2.6481,
    "L_thumb_proximal_yaw_joint": 0.7826,
    "L_thumb_intermediate_joint": 2.6481,
    "L_thumb_distal_joint": 2.6481,
    "R_.*": 5.0,
}
HAND_DAMPING = {
    "L_pinky_proximal_joint": 0.0946,
    "L_pinky_intermediate_joint": 0.0946,
    "L_ring_proximal_joint": 0.0978,
    "L_ring_intermediate_joint": 0.0978,
    "L_middle_proximal_joint": 0.1002,
    "L_middle_intermediate_joint": 0.1002,
    "L_index_proximal_joint": 0.0993,
    "L_index_intermediate_joint": 0.0993,
    "L_thumb_proximal_pitch_joint": 0.1571,
    "L_thumb_proximal_yaw_joint": 0.1004,
    "L_thumb_intermediate_joint": 0.1571,
    "L_thumb_distal_joint": 0.1571,
    "R_.*": 0.5,
}


_CONTROLLED_JOINTS = _LEFT_ARM_JOINTS + _FINGER_JOINTS + _THUMB_JOINTS

# =============================================================================
# AZIONE MANO — 2 scalari
# =============================================================================
class HandSynergyActionTerm(ActionTerm):
    """2 scalari in [-1,1]: [alpha_fingers, alpha_thumb].

    Perche' 2 e non 1: il pollice deve raggiungere l'opposizione con un timing
    DIVERSO dalla flessione delle dita. Con un solo alpha i due gruppi sono
    vincolati alla stessa timeline monotona e la presa "pollice sulla parete
    esterna / dita nella cavita'" non e' esprimibile.
    Perche' 2 e non 13: dimensionalita' 9 invece di 20, e il sequencing fine
    non serve per una power grasp statica.

    Mapping deploy (RH56DFTP, manuale 2.6.8, 6 motori):
        ANGLE_SET[0:4] = int(alpha_fingers_01 * 1000)   # pinky, ring, middle, index
        ANGLE_SET[4]   = int(alpha_thumb_01   * 1000)   # thumb bending
        ANGLE_SET[5]   = int(alpha_thumb_01   * 1000)   # thumb rotation
    Il reale ha bending e rotation su motori separati: 2 scalari mappano
    meglio del singolo alpha.
    """

    cfg: "HandSynergyActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._robot = env.scene["robot"]
        names = self._robot.data.joint_names
        self._fid = torch.tensor(
            [names.index(n) for n in _FINGER_JOINTS],
            device=env.device,
            dtype=torch.long,
        )
        self._tid = torch.tensor(
            [names.index(n) for n in _THUMB_JOINTS],
            device=env.device,
            dtype=torch.long,
        )
        self._f_open = torch.tensor(FINGERS_OPEN, device=env.device)
        self._f_close = torch.tensor(FINGERS_CLOSE, device=env.device)
        self._t_open = torch.tensor(THUMB_OPEN, device=env.device)
        self._t_close = torch.tensor(THUMB_CLOSE, device=env.device)

        self._raw = torch.zeros(env.num_envs, 2, device=env.device)
        self._alpha = torch.zeros(env.num_envs, 2, device=env.device)
        # scritta da rsi_seed: l'action_manager.reset() gira DOPO gli event
        self.seed_alpha = torch.zeros(env.num_envs, 2, device=env.device)
        self._f_proc = self._f_open.unsqueeze(0).repeat(env.num_envs, 1)
        self._t_proc = self._t_open.unsqueeze(0).repeat(env.num_envs, 1)
        self._rate = torch.tensor(
            [cfg.rate_fingers, cfg.rate_thumb], device=env.device
        )

    @property
    def action_dim(self):
        return 2

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return torch.cat([self._f_proc, self._t_proc], dim=-1)

    def _recompute(self, ids=slice(None)):
        a_f = self._alpha[ids, 0:1]
        a_t = self._alpha[ids, 1:2]
        self._f_proc[ids] = self._f_open + a_f * (self._f_close - self._f_open)
        self._t_proc[ids] = self._t_open + a_t * (self._t_close - self._t_open)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._alpha[ids] = self.seed_alpha[ids]
        self._recompute(ids)
        self.seed_alpha[ids] = 0.0

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        """target = 0.5 * (torch.clamp(actions, -1.0, 1.0) + 1.0)
        delta = target - self._alpha
        delta = torch.minimum(torch.maximum(delta, -self._rate), self._rate)
        self._alpha += delta
        self._recompute()"""
        # DELTA: azione 0 = mantieni la chiusura corrente. Con la forma assoluta
        # (target = 0.5*(a+1)) l'azione 0 comandava alpha=0.5, quindi uno
        # snapshot seminato a 0.7 si riapriva da solo dopo il reset.
        self._alpha = torch.clamp(
            self._alpha + self._rate * torch.clamp(actions, -1.0, 1.0), 0.0, 1.0
        )
        self._recompute()

    def apply_actions(self):
        self._robot.set_joint_position_target(self._f_proc, joint_ids=self._fid)
        self._robot.set_joint_position_target(self._t_proc, joint_ids=self._tid)


@configclass
class HandSynergyActionCfg(ActionTermCfg):
    class_type: type = HandSynergyActionTerm
    asset_name: str = "robot"
    # 0.033 * 30 step @50Hz = 600 ms per la corsa completa: spec RH56DFTP 2.6.8
    rate_fingers: float = 0.033
    rate_thumb: float = 0.033


# =============================================================================
# EVENTI
# =============================================================================
def _teleport(env, env_ids, joint_names, values):
    robot = env.scene["robot"]
    idx = torch.tensor(
        [robot.data.joint_names.index(n) for n in joint_names], device=env.device
    )
    pos = (
        torch.tensor(values, device=env.device)
        .unsqueeze(0)
        .repeat(len(env_ids), 1)
    )
    robot.write_joint_state_to_sim(
        pos, torch.zeros_like(pos), joint_ids=idx, env_ids=env_ids
    )
    robot.set_joint_position_target(pos, joint_ids=idx, env_ids=env_ids)


def hold_right_side(env, env_ids):
    _teleport(
        env, env_ids, list(RIGHT_ARM_HOLD_POSE), list(RIGHT_ARM_HOLD_POSE.values())
    )
    _teleport(
        env, env_ids, list(RIGHT_HAND_OPEN_POSE), list(RIGHT_HAND_OPEN_POSE.values())
    )
    _teleport(
        env,
        env_ids,
        ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
        [0.0, 0.0, 0.0],
    )


"""def randomize_pregrasp(env, env_ids, jitter_std: float = 0.06):
    Il braccio parte SEMPRE dal pregrasp (e' il default), con jitter
    robot = env.scene["robot"]
    idx = torch.tensor(
        [robot.data.joint_names.index(n) for n in _LEFT_ARM_JOINTS],
        device=env.device,
    )
    base = torch.tensor(_PREGRASP_ARM, device=env.device)
    pos = base.unsqueeze(0).repeat(len(env_ids), 1)
    pos = pos + torch.randn_like(pos) * jitter_std
    robot.write_joint_state_to_sim(
        pos, torch.zeros_like(pos), joint_ids=idx, env_ids=env_ids
    )
    robot.set_joint_position_target(pos, joint_ids=idx, env_ids=env_ids)
"""

# ---------------------------------------------------------------- RSI sintetica
# CALIBRARE: braccio con l'oggetto in mano sopra il contenitore, z_obj ~0.95.
# Procedura: viewer DEBUG, parti dal pregrasp con la mano chiusa sull'oggetto,
# portala sopra il contenitore con gli slider (o con Pink IK), poi leggi
#   robot.data.joint_pos[0, idx]                        -> _OVERBOX_ARM
#   obj.data.root_pos_w[0] - env.scene.env_origins[0]   -> _OVERBOX_OBJ
# Finche' resta None la modalita' 2 e' disattivata.
#_OVERBOX_ARM =  None #[-1.268, 0.109, -0.666, 0.932, -0.685, 0.933, -0.399]
# ordine: pitch, roll, yaw, elbow, wrist_yaw, wrist_roll, wrist_pitch
# letto da slider GUI DEBUG con mano chiusa sull'oggetto sopra il container
#_OVERBOX_OBJ = (0.035, 0.420, 0.938)   # letto da slider, stesso XY di GOAL_XY

RSI_ANNEAL_STEPS = 6000 * 48   # iterazioni * num_steps_per_env
RSI_OFFSET = 0                 # fresh run (seed ablation): anneal reale 0.15->0.85
                                # da common_step_counter=0. Il valore -RSI_ANNEAL_STEPS
                                # era tarato per il resume v29 da v28 (v30 lineage),
                                # non pertinente per questo run da zero.
P_SCRATCH_0 = 0.15
P_SCRATCH_1 = 0.85

"""def _rsi_probs(env):
    (p_scratch, p_grasp, p_over), annealing dalla fine verso l'inizio
    t = (env.common_step_counter - RSI_OFFSET) / RSI_ANNEAL_STEPS
    t = min(1.0, max(0.0, t))
    if _OVERBOX_ARM is None:
        p_s = 0.40 + 0.55 * t
        return p_s, 1.0 - p_s, 0.0
    #p_s = 0.15 + 0.70 * t
    #p_o = 0.55 - 0.45 * t
    #return p_s, 1.0 - p_s - p_o, p_o
    p_s = 0.30 + 0.55 * t      # parte da 0.30 invece di 0.15
    p_o = 0.15 - 0.05 * t      # parte da 0.15, scende a 0.10
    return p_s, 1.0 - p_s - p_o, p_o
"""


def _p_scratch(env) -> float:
    t = (env.common_step_counter - RSI_OFFSET) / RSI_ANNEAL_STEPS
    t = min(1.0, max(0.0, t))
    return P_SCRATCH_0 + (P_SCRATCH_1 - P_SCRATCH_0) * t


"""def rsi_seed(env, env_ids, jitter_arm: float = 0.03, jitter_obj: float = 0.005):
    ULTIMO EventTerm mode='reset'. Sovrascrive braccio / mano / oggetto.

    Deve stare DOPO pregrasp_jitter: l'EventManager itera in ordine di
    dichiarazione, e se l'ordine e' invertito il jitter cancella il seeding.

    if env_ids is None or len(env_ids) == 0:
        return
    robot = env.scene["robot"]
    obj = env.scene["object"]
    hand = env.action_manager.get_term("hand_action")

    p_s, p_g, p_o = _rsi_probs(env)
    u = torch.rand(len(env_ids), device=env.device)
    mode = torch.zeros(len(env_ids), dtype=torch.long, device=env.device)
    mode[u >= p_s] = 1
    mode[u >= p_s + p_g] = 2
    R.rsi_mode(env)[env_ids] = mode

    # mode 1 e 2: mano seminata a meta' corsa, non a CLOSE. Scrivere la
    # sovra-chiusura come stato causa compenetrazione -> impulso PhysX ->
    # espulsione dell'oggetto ed esplosione dell'entropia dall'iter 0.
    closed = env_ids[mode >= 1]
    if len(closed):
        f_seed = [
            o + RSI_ALPHA_SEED * (c - o)
            for o, c in zip(FINGERS_OPEN, FINGERS_CLOSE)
        ]
        t_seed = [
            o + RSI_ALPHA_SEED * (c - o) for o, c in zip(THUMB_OPEN, THUMB_CLOSE)
        ]
        _teleport(env, closed, _FINGER_JOINTS, f_seed)
        _teleport(env, closed, _THUMB_JOINTS, t_seed)
        hand.seed_alpha[closed] = RSI_ALPHA_SEED

    # mode 2: braccio sopra il contenitore, oggetto in mano
    over = env_ids[mode == 2]
    if len(over) and _OVERBOX_ARM is not None:
        idx = torch.tensor(
            [robot.data.joint_names.index(n) for n in _LEFT_ARM_JOINTS],
            device=env.device,
        )
        arm = (
            torch.tensor(_OVERBOX_ARM, device=env.device)
            .unsqueeze(0)
            .repeat(len(over), 1)
        )
        arm = arm + torch.randn_like(arm) * jitter_arm
        robot.write_joint_state_to_sim(
            arm, torch.zeros_like(arm), joint_ids=idx, env_ids=over
        )
        robot.set_joint_position_target(arm, joint_ids=idx, env_ids=over)

        root = obj.data.default_root_state[over].clone()
        root[:, :3] = (
            torch.tensor(_OVERBOX_OBJ, device=env.device)
            + env.scene.env_origins[over]
        )
        root[:, :3] += torch.randn_like(root[:, :3]) * jitter_obj
        root[:, 7:] = 0.0
        obj.write_root_state_to_sim(root, env_ids=over)"""

def rsi_seed(env, env_ids, jitter_arm: float = 0.02, jitter_obj: float = 0.005):
    """ULTIMO EventTerm mode='reset'. Semina braccio, mano e oggetto da demo."""
    if env_ids is None or len(env_ids) == 0:
        return
    buf = get_buffer(RSI_BUFFER_PATH, env.device)
    robot = env.scene["robot"]
    obj = env.scene["object"]
    hand = env.action_manager.get_term("hand_action")

    seeded = env_ids[torch.rand(len(env_ids), device=env.device) >= _p_scratch(env)]
    R.rsi_mode(env)[env_ids] = 0
    if len(seeded) == 0:
        return
    R.rsi_mode(env)[seeded] = 1

    k = buf.sample(len(seeded))

    # --- braccio
    idx = torch.tensor(
        [robot.data.joint_names.index(n) for n in _LEFT_ARM_JOINTS],
        device=env.device,
    )
    arm = buf.arm_q[k] + torch.randn(len(seeded), 7, device=env.device) * jitter_arm
    robot.write_joint_state_to_sim(
        arm, torch.zeros_like(arm), joint_ids=idx, env_ids=seeded
    )
    robot.set_joint_position_target(arm, joint_ids=idx, env_ids=seeded)

    # --- mano: stato giunti E alpha interno devono combaciare, altrimenti al
    # primo step il PD strappa verso l'altro valore.
    a = buf.alpha[k]                                     # (k, 2)
    f_open = torch.tensor(FINGERS_OPEN, device=env.device)
    f_close = torch.tensor(FINGERS_CLOSE, device=env.device)
    t_open = torch.tensor(THUMB_OPEN, device=env.device)
    t_close = torch.tensor(THUMB_CLOSE, device=env.device)
    f_q = f_open + a[:, 0:1] * (f_close - f_open)
    t_q = t_open + a[:, 1:2] * (t_close - t_open)

    fid = torch.tensor(
        [robot.data.joint_names.index(n) for n in _FINGER_JOINTS], device=env.device
    )
    tid = torch.tensor(
        [robot.data.joint_names.index(n) for n in _THUMB_JOINTS], device=env.device
    )
    robot.write_joint_state_to_sim(
        f_q, torch.zeros_like(f_q), joint_ids=fid, env_ids=seeded
    )
    robot.write_joint_state_to_sim(
        t_q, torch.zeros_like(t_q), joint_ids=tid, env_ids=seeded
    )
    robot.set_joint_position_target(f_q, joint_ids=fid, env_ids=seeded)
    robot.set_joint_position_target(t_q, joint_ids=tid, env_ids=seeded)
    hand.seed_alpha[seeded] = a

    # --- oggetto
    root = obj.data.default_root_state[seeded].clone()
    root[:, :3] = buf.obj_pos[k] + env.scene.env_origins[seeded]
    root[:, :3] += torch.randn_like(root[:, :3]) * jitter_obj
    root[:, 3:7] = buf.obj_quat[k]
    root[:, 7:] = 0.0
    obj.write_root_state_to_sim(root, env_ids=seeded)


# =============================================================================
# SCENA
# =============================================================================
def _contact_sensor(body: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + body,
        update_period=0.0,
        history_length=3,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        debug_vis=False,
    )

@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):

    robot: ArticulationCfg = G1_INSPIRE_FTP_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.793),
            rot=(0.7071068, 0.0, 0.0, 0.7071068),
            joint_pos={
                # default del braccio SX = pregrasp, non zero
                #**dict(zip(_LEFT_ARM_JOINTS, _PREGRASP_ARM)),
                **{n: 0.0 for n in _LEFT_ARM_JOINTS},
                **RIGHT_ARM_HOLD_POSE,
                "waist_.*": 0.0,
                ".*_hip_.*": 0.0,
                ".*_knee_.*": 0.0,
                ".*_ankle_.*": 0.0,
                "L_thumb_proximal_yaw_joint": THUMB_YAW_OPEN,
                "L_thumb_proximal_pitch_joint": THUMB_PITCH_OPEN,
                "L_thumb_intermediate_joint": 0.0,
                "L_thumb_distal_joint": 0.0,
                "L_index_.*": 0.0,
                "L_middle_.*": 0.0,
                "L_ring_.*": 0.0,
                "L_pinky_.*": 0.0,
                **RIGHT_HAND_OPEN_POSE,
            },
            joint_vel={".*": 0.0},
        ),
    )

    packing_table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PackingTable",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{DATA_DIR}/Props/Scrivania/scrivania_70_MeshSimplification.usd",
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.72, 0.28, 0.0), rot=(0.7071068, 0.0, 0.0, 0.7071068)
        ),
    )

    desk_top = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DeskTop",
        spawn=sim_utils.CuboidCfg(
            size=(0.90, 0.60, DESK_THICKNESS),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visible=False,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(-0.05, 0.45, DESK_TOP_Z - DESK_THICKNESS / 2)
        ),
    )

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{DATA_DIR}/Props/Oggetto/oggetto_.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.005,   # 0.002 causa compenetrazioni
                rest_offset=0.0005,
            ),
            mass_props=MassPropertiesCfg(mass=OBJECT_MASS),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.26, 0.29, 0.30)),
        ),
        #init_state=RigidObjectCfg.InitialStateCfg(
        #    pos=(-0.30, 0.36, TABLE_REF_Z), rot=(1.0, 0.0, 0.0, 0.0)
        #),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-0.15, 0.38, TABLE_REF_Z), rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )

    container = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Container",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{DATA_DIR}/Props/ScatolaCartone/scatolacartone.usd",
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True, contact_offset=0.006, rest_offset=0.0005
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.71, 0.57, 0.42)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=CONTAINER_SPAWN),
    )

    # 5 sensori separati: con un sensore unico a regex force_matrix_w resta
    # None (IsaacLab #2856)
    fingertip_contact_index = _contact_sensor("L_index_intermediate")
    fingertip_contact_middle = _contact_sensor("L_middle_intermediate")
    fingertip_contact_ring = _contact_sensor("L_ring_intermediate")
    fingertip_contact_pinky = _contact_sensor("L_pinky_intermediate")
    fingertip_contact_thumb = _contact_sensor("L_thumb_distal")

    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


# =============================================================================
# AZIONI — 9 DoF
# =============================================================================
@configclass
class ActionsCfg:
    """arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=_LEFT_ARM_JOINTS,
        # scale differenziata: spalla/gomito ampio, polso fine
        scale={
            "left_shoulder_.*": 0.25,
            "left_elbow_joint": 0.25,
            "left_wrist_.*": 0.15,
        },
        use_default_offset=True,   # offset = _PREGRASP_ARM
    )"""
    arm_action = RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=_LEFT_ARM_JOINTS,
        # rad/step @50Hz. 0.05 -> 2.5 rad/s a saturazione, sotto il limite G1.
        scale={
            "left_shoulder_.*": 0.05,
            "left_elbow_joint": 0.05,
            "left_wrist_.*": 0.03,
        },
        use_zero_offset=True,
    )
    hand_action = HandSynergyActionCfg()


# =============================================================================
# OSSERVAZIONI
# =============================================================================
def fingertip_forces_obs(env):
    return torch.stack(R.per_tip_force(env), dim=-1).clamp(max=50.0)


def hand_alpha_obs(env):
    term = env.action_manager._terms.get("hand_action", None)
    if term is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    return term.raw_actions


def object_pos_local(env, asset_cfg=SceneEntityCfg("object")):
    return env.scene[asset_cfg.name].data.root_pos_w - env.scene.env_origins


def object_lin_vel(env, asset_cfg=SceneEntityCfg("object")):
    return env.scene[asset_cfg.name].data.root_lin_vel_w

def object_ang_vel(env, asset_cfg=SceneEntityCfg("object")):
    return env.scene[asset_cfg.name].data.root_ang_vel_w


def goal_vec(env, asset_cfg=SceneEntityCfg("object")):
    p = env.scene[asset_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(CONTAINER_POS, device=env.device)
    return goal.unsqueeze(0) - p


def object_height(env, asset_cfg=SceneEntityCfg("object")):
    return env.scene[asset_cfg.name].data.root_pos_w[:, 2:3] - TABLE_REF_Z


"""def eef_pos_local(env, link_name="left_wrist_yaw_link"):
    return pickplace_mdp.get_eef_pos(env, link_name) - env.scene.env_origins"""

def eef_pos_local(env, link_name="left_wrist_yaw_link"):
    # get_eef_pos() di IsaacLab sottrae GIA' env_origins internamente (verificato
    # sul sorgente pick_place/mdp.py) — sottrarlo di nuovo qui produceva un
    # offset spurio dipendente dalla griglia (num_envs/env_spacing). Bug
    # presente dal v22 in poi, mai notato perche' train (4096 env) ed eval
    # (64 env) erano comunque entrambi "sbagliati ma diversi", e la rete non
    # ci si e' mai dovuta confrontare in modo consistente.
    return pickplace_mdp.get_eef_pos(env, link_name)

"""--- PER EVAL COMPLETA ---"""
def robot_joint_pos_abs(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.joint_pos

def robot_joint_vel_abs(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.joint_vel

def robot_joint_acc_abs(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.joint_acc

def robot_root_lin_vel(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.root_lin_vel_w

def robot_root_quat(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.root_quat_w

def robot_root_pos(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.root_pos_w - env.scene.env_origins

def robot_root_ang_vel(env, asset_cfg=SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name].data.root_ang_vel_w

def eval_commands_placeholder(env):
    """Placeholder a zero: task fixed-base senza CommandManager (commands=None
    in PickPlaceG1InspireEnvCfg). Campo richiesto solo dallo schema generico
    di PolicyEvaluator (locomotion-oriented) — nessun comando reale esiste
    per questo task, non usare questi valori in nessuna metrica."""
    return torch.zeros(env.num_envs, 1, device=env.device)

"""--- FINE EVAL ---"""
@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        """Cio' che lo student potra' ricostruire: propriocezione + posa stimata.

        Il rumore sulla posa oggetto NON e' opzionale. Sigma ~1 cm e' l'errore
        tipico di una stima di posa da D435i a 40-60 cm. Un teacher addestrato
        su ground truth pulita non e' clonabile.
        """

        arm_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_ARM_JOINTS)},
        )
        hand_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["L_.*"])},
        )
        # noise floor reale sigma ~0.12 N
        fingertip_forces = ObsTerm(
            func=fingertip_forces_obs, noise=Unoise(n_min=-0.15, n_max=0.15)
        )
        hand_alpha = ObsTerm(func=hand_alpha_obs)
        actions = ObsTerm(func=pickplace_mdp.last_action)
        eef_pos = ObsTerm(func=eef_pos_local, params={"link_name": "left_wrist_yaw_link"})
        eef_quat = ObsTerm(
            func=pickplace_mdp.get_eef_quat, params={"link_name": "left_wrist_yaw_link"}
        )
        object_pos = ObsTerm(
            func=object_pos_local,
            params={"asset_cfg": SceneEntityCfg("object")},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        object_quat = ObsTerm(
            func=base_mdp.root_quat_w,
            params={"asset_cfg": SceneEntityCfg("object")},
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic asimmetrico: stato PULITO, non clonabile e non serve che lo sia.

        Riduce la varianza del value senza toccare la clonabilita' della policy.
        """

        arm_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_ARM_JOINTS)},
        )
        hand_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["L_.*"])},
        )
        fingertip_forces = ObsTerm(func=fingertip_forces_obs)
        hand_alpha = ObsTerm(func=hand_alpha_obs)
        actions = ObsTerm(func=pickplace_mdp.last_action)
        eef_pos = ObsTerm(func=eef_pos_local, params={"link_name": "left_wrist_yaw_link"})
        eef_quat = ObsTerm(
            func=pickplace_mdp.get_eef_quat, params={"link_name": "left_wrist_yaw_link"}
        )
        object_pos = ObsTerm(
            func=object_pos_local, params={"asset_cfg": SceneEntityCfg("object")}
        )
        object_quat = ObsTerm(
            func=base_mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object")}
        )
        object_vel = ObsTerm(
            func=object_lin_vel, params={"asset_cfg": SceneEntityCfg("object")}
        )

        object_ang_vel = ObsTerm(
            func=object_ang_vel, params={"asset_cfg": SceneEntityCfg("object")}
        )

        goal_vec = ObsTerm(func=goal_vec, params={"asset_cfg": SceneEntityCfg("object")})
        object_height = ObsTerm(
            func=object_height, params={"asset_cfg": SceneEntityCfg("object")}
        )

        object_mass = ObsTerm(
            func=R.object_mass_obs,
            params={"object_cfg": SceneEntityCfg("object")},
        )
        object_friction = ObsTerm(
            func=R.object_friction_obs,
            params={"object_cfg": SceneEntityCfg("object")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
    
    @configclass
    class EvalCfg(ObsGroup):
        """Richiesto da agile.algorithms.evaluation.evaluator.PolicyEvaluator
        (motion-quality generico: jerk, limit violations). Robot fixed-base
        (fix_root_link=True): root_pos/root_lin_vel restano ~costanti, i campi
        servono solo per compatibilita' di schema con task di locomozione."""

        joint_pos = ObsTerm(func=robot_joint_pos_abs)
        joint_vel = ObsTerm(func=robot_joint_vel_abs)
        joint_acc = ObsTerm(func=robot_joint_acc_abs)
        root_lin_vel = ObsTerm(func=robot_root_lin_vel)
        root_ang_vel = ObsTerm(func=robot_root_ang_vel)         # NUOVO
        root_rot = ObsTerm(func=robot_root_quat)
        root_pos = ObsTerm(func=robot_root_pos)
        commands = ObsTerm(func=eval_commands_placeholder)      # NUOVO
        actions = ObsTerm(func=pickplace_mdp.last_action)       # NUOVO — stessa func già usata in policy/critic

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True   # era False — errore , l'evaluator vuole un tensore piatto

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    eval: EvalCfg = EvalCfg()

# =============================================================================
# REWARD — pesi fissi, nessun curriculum
# =============================================================================
# Tre istanze separate: SceneEntityCfg.resolve() scrive joint_ids sull'oggetto,
# condividerne una sola fra piu' RewTerm e' fragile.
_C_VEL = SceneEntityCfg("robot", joint_names=_CONTROLLED_JOINTS)
_C_TAU = SceneEntityCfg("robot", joint_names=_CONTROLLED_JOINTS)
_C_ACC = SceneEntityCfg("robot", joint_names=_CONTROLLED_JOINTS)

"""@configclass
class RewardsCfg:

    # ----- TASK -----
    reach = RewTerm(
        func=R.reach,
        weight=0.5,
        params={"beta": 8.0, "object_cfg": SceneEntityCfg("object")},
    )

    grasp = RewTerm(
        func=R.grasp,
        weight=2.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "beta": 30.0,
            "w_prox": 0.4,
            #"force_threshold": 0.25,
        },
    )

    lift = RewTerm(
        func=R.lift,
        weight=4.0, #400.0,
        params={"table_z": TABLE_REF_Z, "object_cfg": SceneEntityCfg("object")},
    )

    # Somma telescopica: nessun attrattore stazionario e' esprimibile.
    transport = RewTerm(
        func=R.transport_progress,
        weight=8.0, #400.0,
        params={
            "container_pos": CONTAINER_POS,
            "table_z": TABLE_REF_Z,
            # 0.02 e NON 0.05: il cap di `lift` (clamp(10*h, max=0.2)) si
            # raggiunge gia' a h=0.02. Con la soglia a 0.05 esiste una finestra
            # 0.02-0.05 in cui lift paga il massimo (8/step) e il latch non
            # scatta mai -> hovering basso. 0.02 e' anche la soglia di
            # drag_penalty: stessa quota, nessuna zona morta.
            "min_height": 0.02,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    place = RewTerm(
        func=R.place,
        weight=24.0,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    # La funzione restituisce un valore negativo: il peso e' positivo.
    # Tenere l'oggetto in presa sopra il contenitore paga fino a -30/step,
    # contro i ~+19/step di reach+grasp+lift. L'hovering e' aritmeticamente
    # perdente, non solo scoraggiato.
    release = RewTerm(
        func=R.release,
        weight=5.0,
        params={
            "container_pos": CONTAINER_POS,
            "radius": 0.15,
            "force_cap": 6.0,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    # Sparso, peso alto. Sostituisce la terminazione sul successo.
    success = RewTerm(
        func=R.success,
        weight=60.0,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    # ----- PENALITA' DI PROCESSO (VIRAL Tab. 3) -----
    drag = RewTerm(
        func=R.drag_penalty,
        weight=-20.0,
        params={"table_z": TABLE_REF_Z, "object_cfg": SceneEntityCfg("object")},
    )
    slip = RewTerm(
        func=R.slip_penalty,
        weight=-5.0,
        params={"min_grip": 0.3, "object_cfg": SceneEntityCfg("object")},
    )

    lean = RewTerm(func=R.lean_penalty, weight=-5.0,
               params={"container_pos": CONTAINER_POS, "radius": INNER_R,
                       "object_cfg": SceneEntityCfg("object")})

    lateral_vel = RewTerm(
        func=R.lateral_vel_penalty, weight=-2.0,
        params={"table_z": TABLE_REF_Z, "min_grip": 0.3,
                "object_cfg": SceneEntityCfg("object")},
    )

    # ----- REGOLARIZZAZIONE (AGILE A.1), clampate -----
    #action_rate = RewTerm(func=R.action_rate_l2_safe, weight=-0.01) #-0.002)
    #joint_vel = RewTerm(func=R.joint_vel_l2_safe, weight=-5.0e-4)
    #torque_limit = RewTerm(func=R.torque_limits_safe, weight=-1.0e-3)

    joint_vel = RewTerm(
        func=R.joint_vel_l2_safe, weight=-5.0e-4, params={"asset_cfg": _C_VEL}
    )

    torque_limit = RewTerm(func=R.torque_limits_safe, weight=-1.0e-3, params={"robot_cfg": _C_TAU})
    action_rate = RewTerm(func=R.action_rate_l2_safe, weight=-0.01)  # nessun param
    joint_acc = RewTerm(
        func=R.joint_acc_l2_safe, weight=-2.5e-7, params={"asset_cfg": _C_ACC}
    )

    wrist_prior = RewTerm(
        func=R.wrist_prior, weight=-0.05, params={"default_pose": _WRIST_DEFAULT}
    )

    # ----- METRICHE (weight 1e-3, solo trend) -----
    m_near = RewTerm(
        func=R.m_near,
        weight=1e-3,
        params={"object_cfg": SceneEntityCfg("object"), "thr": 0.02},
    )
    m_touch = RewTerm(func=R.m_touch, weight=1e-3, params={"min_contacts": 2.0})
    m_ht = RewTerm(func=R.has_touched, weight=1e-3)
    m_thumb = RewTerm(func=R.m_thumb, weight=1e-3, params={"force_threshold": 0.25})

    # --- diagnostiche continue per fase (trend, weight 1e-3) ---
    d_reach = RewTerm(func=R.d_reach, weight=1e-3,
                      params={"object_cfg": SceneEntityCfg("object")})
    d_force = RewTerm(func=R.d_force, weight=1e-3, params={"force_threshold": 0.25})
    d_lift_h = RewTerm(func=R.d_lift_h, weight=1e-3,
                       params={"table_z": TABLE_REF_Z,
                               "object_cfg": SceneEntityCfg("object")})
    d_place_xy = RewTerm(func=R.d_place_xy, weight=1e-3,
                         params={"container_pos": CONTAINER_POS,
                                 "object_cfg": SceneEntityCfg("object")})
    # metrica chiave anti-hover: sopra il contenitore E rilasciato
    m_release = RewTerm(func=R.m_release, weight=1e-3,
                        params={"container_pos": CONTAINER_POS, "radius": INNER_R,
                                "force_threshold": 0.25,
                                "object_cfg": SceneEntityCfg("object")})
    m_thumb_grasp = RewTerm(
        func=R.m_thumb_grasp, weight=1e-3, params={"force_threshold": 0.25}
    )
    m_lift = RewTerm(
        func=R.m_lift,
        weight=1e-3,
        params={"table_z": TABLE_REF_Z, "object_cfg": SceneEntityCfg("object")},
    )
    m_place = RewTerm(
        func=R.m_place,
        weight=1e-3,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )
    m_place_scratch = RewTerm(
        func=R.m_place_scratch,
        weight=1e-3,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )
    m_success_terminal = RewTerm(
        func=R.m_success_terminal,
        weight=1e-2,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )
"""
@configclass
class RewardsCfg:

    # ----- TASK: 6 termini, nessun gate, nessun prodotto -----
    reach = RewTerm(
        func=R.reach,
        weight=1.0,
        params={"beta": 4.0, "object_cfg": SceneEntityCfg("object")},
    )

    grasp = RewTerm(
        func=R.grasp,
        weight=2.0,#3.0,
        params={"object_cfg": SceneEntityCfg("object")},
    )

    lift = RewTerm(
        func=R.lift,
        weight=30.0,#5.0,
        params={"table_z": TABLE_REF_Z, "h_cap": 0.25, "object_cfg": SceneEntityCfg("object")},
    )

    place = RewTerm(
        func=R.place,
        weight=25.0, #10.0 v28
        params={
            "container_pos": CONTAINER_POS,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    release = RewTerm(
        func=R.release,
        weight=5.0,
        params={
            "container_pos": CONTAINER_POS,
            "radius": 0.15,
            "force_cap": 6.0,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    success = RewTerm(
        func=R.success,
        weight=60.0,
        params={
            "container_pos": CONTAINER_POS,
            "z_in": Z_IN,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    # ----- PENALITA' DI PROCESSO -----
    drag = RewTerm(
        func=R.drag_penalty,
        weight=-20.0,
        params={"table_z": TABLE_REF_Z, "object_cfg": SceneEntityCfg("object")},
    )

    lean = RewTerm(
        func=R.lean_penalty,
        weight=-5.0,
        params={
            "container_pos": CONTAINER_POS,
            "radius": INNER_R,
            "object_cfg": SceneEntityCfg("object"),
        },
    )

    # ----- REGOLARIZZAZIONE (invariata) -----
    joint_vel = RewTerm(
        func=R.joint_vel_l2_safe, weight=-5.0e-4, params={"asset_cfg": _C_VEL}
    )
    torque_limit = RewTerm(
        func=R.torque_limits_safe, weight=-1.0e-3, params={"robot_cfg": _C_TAU}
    )
    action_rate = RewTerm(func=R.action_rate_l2_safe, weight=-0.01)
    joint_acc = RewTerm(
        func=R.joint_acc_l2_safe, weight=-2.5e-7, params={"asset_cfg": _C_ACC}
    )

    # ----- METRICHE (invariate, weight 1e-3) -----
    m_near = RewTerm(
        func=R.m_near, weight=1e-3,
        params={"object_cfg": SceneEntityCfg("object"), "thr": 0.02},
    )
    m_touch = RewTerm(func=R.m_touch, weight=1e-3, params={"min_contacts": 2.0})
    m_ht = RewTerm(func=R.has_touched, weight=1e-3)
    m_thumb = RewTerm(func=R.m_thumb, weight=1e-3, params={"force_threshold": 0.25})
    m_thumb_grasp = RewTerm(
        func=R.m_thumb_grasp, weight=1e-3, params={"force_threshold": 0.25}
    )
    d_reach = RewTerm(func=R.d_reach, weight=1e-3,
                      params={"object_cfg": SceneEntityCfg("object")})
    d_force = RewTerm(func=R.d_force, weight=1e-3, params={"force_threshold": 0.25})
    d_lift_h = RewTerm(func=R.d_lift_h, weight=1e-3,
                       params={"table_z": TABLE_REF_Z,
                               "object_cfg": SceneEntityCfg("object")})
    d_place_xy = RewTerm(func=R.d_place_xy, weight=1e-3,
                         params={"container_pos": CONTAINER_POS,
                                 "object_cfg": SceneEntityCfg("object")})
    m_release = RewTerm(func=R.m_release, weight=1e-3,
                        params={"container_pos": CONTAINER_POS, "radius": INNER_R,
                                "force_threshold": 0.25,
                                "object_cfg": SceneEntityCfg("object")})
    m_lift = RewTerm(
        func=R.m_lift, weight=1e-3,
        params={"table_z": TABLE_REF_Z, "object_cfg": SceneEntityCfg("object")},
    )
    m_place = RewTerm(
        func=R.m_place, weight=1e-3,
        params={"container_pos": CONTAINER_POS, "z_in": Z_IN,
                "radius": INNER_R, "object_cfg": SceneEntityCfg("object")},
    )
    m_place_scratch = RewTerm(
        func=R.m_place_scratch, weight=1e-3,
        params={"container_pos": CONTAINER_POS, "z_in": Z_IN,
                "radius": INNER_R, "object_cfg": SceneEntityCfg("object")},
    )
    m_success_terminal = RewTerm(
        func=R.m_success_terminal, weight=1e-2,
        params={"container_pos": CONTAINER_POS, "z_in": Z_IN,
                "radius": INNER_R, "object_cfg": SceneEntityCfg("object")},
    )


# ===========================================================================
# CriticCfg — AGGIUNGI queste 2 righe dopo object_height
# ===========================================================================



# ===========================================================================
# RIMOSSI da RewardsCfg (NON servono piu')
# ===========================================================================
# transport  — sostituito da place
# slip       — rimossa, la fisica e' il gate del lift
# lateral_vel — rimossa, lean copre la stabilita'


# =============================================================================
# TERMINAZIONI — nessuna terminazione sul successo
# =============================================================================
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=pickplace_mdp.time_out, time_out=True)
    # "neutral", NON "bad": con gamma=0.995 una sigma=5 si amplifica a ~-1000
    # nello spazio dei valori e rende ottimale non toccare l'oggetto.
    object_dropping = DoneTerm(
        func=pickplace_mdp.root_height_below_minimum,
        params={
            "minimum_height": DESK_TOP_Z - 0.40,
            "asset_cfg": SceneEntityCfg("object"),
        },
        termination_type="neutral",
    )


# =============================================================================
# EVENTI — l'ordine di dichiarazione e' l'ordine di esecuzione
# =============================================================================
@configclass
class EventCfg:
    reset_all = EventTerm(func=pickplace_mdp.reset_scene_to_default, mode="reset")

    reset_object = EventTerm(
        func=pickplace_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": [-0.03, 0.03], "y": [-0.03, 0.03]},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )

    reset_progress = EventTerm(func=R.reset_progress, mode="reset")

    hold_right = EventTerm(func=hold_right_side, mode="reset")

    """pregrasp_jitter = EventTerm(
        func=randomize_pregrasp, mode="reset", params={"jitter_std": 0.06}
    )"""

    randomize_object_mass = EventTerm(
        func=pickplace_mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    randomize_object_friction = EventTerm(
        func=pickplace_mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.5, 1.1),
            "dynamic_friction_range": (0.4, 0.9),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    randomize_actuator_gains = EventTerm(
        func=pickplace_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_shoulder_.*",
                    "left_elbow_.*",
                    "left_wrist_.*",
                    "L_.*",
                ],
            ),
            "stiffness_distribution_params": (0.80, 1.20),
            "damping_distribution_params": (0.70, 1.30),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )

    # ULTIMO: sovrascrive braccio/mano/oggetto. Era dentro triple-quote (docstring
    # inerte, mai eseguita) -> p_scratch=0 sempre, nessuna RSI. VIRAL Fig.9: senza
    # RSI il teacher resta sotto il 10%. Riattivato per questo run.
    rsi_seed = EventTerm(
        func=rsi_seed, mode="reset", params={"jitter_arm": 0.02, "jitter_obj": 0.005}
    )


# =============================================================================
# ENV
# =============================================================================
@configclass
class PickPlaceG1InspireEnvCfg(ManagerBasedRLEnvCfg):

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=True
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        # 50 Hz di controllo, 400 step/episodio. Con gamma=0.995 l'orizzonte
        # efficace (200 step = 4 s) copre reach->grasp->lift->transport->release.
        self.decimation = 2
        self.episode_length_s = 8.0
        self.sim.dt = 1 / 100
        self.sim.render_interval = 2

        self.scene.robot.spawn.activate_contact_sensors = True
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = False
        self.scene.robot.spawn.articulation_props.solver_position_iteration_count = 16
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 4
        # La gravita' DEVE essere attiva: il teacher deve imparare a sostenere
        # il peso di braccio + carico, altrimenti la policy non e' trasferibile.
        self.scene.robot.spawn.rigid_props.disable_gravity = False
        self.scene.robot.spawn.rigid_props.retain_accelerations = True

        self.sim.physx.gpu_max_rigid_patch_count = 4_000_000
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**24
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**23
        self.sim.physx.gpu_collision_stack_size = 2**28
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.0005

        self.scene.robot.actuators["arms"].stiffness = ARM_STIFFNESS
        self.scene.robot.actuators["arms"].damping = ARM_DAMPING
        self.scene.robot.actuators["hands"].stiffness = HAND_STIFFNESS
        self.scene.robot.actuators["hands"].damping = HAND_DAMPING
        self.scene.robot.actuators["hands"].armature = 0.01
        # effort_limit_sim, NON effort_limit: per attuatori impliciti il secondo
        # solleva ValueError. Questa e' la leva per la forza di presa, non Kp.
        self.scene.robot.actuators["hands"].effort_limit_sim = {
            "L_index_proximal_joint": 0.4,
            "L_index_intermediate_joint": 0.4,
            "L_middle_proximal_joint": 0.4,
            "L_middle_intermediate_joint": 0.4,
            "L_ring_proximal_joint": 0.4,
            "L_ring_intermediate_joint": 0.4,
            "L_pinky_proximal_joint": 0.4,
            "L_pinky_intermediate_joint": 0.4,
            "L_thumb_proximal_pitch_joint": 0.5,
            # ora attuato sotto carico: prende reazione dalla parete e senza
            # margine verrebbe back-drivato
            "L_thumb_proximal_yaw_joint": 0.6,
            "L_thumb_intermediate_joint": 0.5,
            "L_thumb_distal_joint": 0.5,
        }
        self.scene.robot.actuators["waist"].damping = {
            "waist_yaw_joint": 500.0,
            "waist_roll_joint": 500.0,
            "waist_pitch_joint": 500.0,
        }


@configclass
class PickPlaceG1InspireEnvCfg_DEBUG(PickPlaceG1InspireEnvCfg):
    """16 env, scena deterministica, metriche leggibili in GUI."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        #self.events.pregrasp_jitter = None
        self.events.reset_object = None
        self.events.randomize_object_mass = None
        self.events.randomize_object_friction = None
        self.events.randomize_actuator_gains = None
        #self.events.rsi_seed = None

        for name in (
            "m_near",
            "m_touch",
            "m_ht",
            "m_thumb",
            "m_thumb_grasp",
            "m_lift",
            "m_release",
            "m_place",
            "m_place_scratch",
            "m_success_terminal",
        ):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.weight = 1.0#(base)