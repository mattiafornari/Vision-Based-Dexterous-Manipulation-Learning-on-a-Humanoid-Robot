"""
pickplace_env_cfg.py — G1 + Inspire RH56DFTP, pick&place unimanuale SX.
VIRAL adattato. Nessun curriculum, pesi fissi dall'iter 0.

ACTION SPACE: 8 DoF
    [0:7] giunti braccio SX (offset = posa di pregrasp calibrata)
    [7]   sinergia mano, scalare -> 6 attuatori Inspire

DECISIONI CHIAVE (leggere prima di modificare):
  1. default_joint_pos del braccio SX = PREGRASP. Azione zero = mano gia' sopra
     l'oggetto. init_noise_std=1.0 esplora +-scale rad ATTORNO al pregrasp.
     Senza questo, il centro dello spazio d'azione e' a ~50cm dall'oggetto e
     PPO deve trovare il cubo per caso in R^7.
  2. HAND_CLOSE_POSE e' la posa di SOVRA-chiusura, non quella di contatto.
     Un PD genera forza solo per errore di posizione: se il target coincide con
     il contatto, la forza di presa e' identicamente zero.
  3. Nessuna terminazione sul successo. Bonus sparso a peso alto.
  4. Rumore sulla posa oggetto nelle osservazioni FIN DA SUBITO: lo student la
     stimera' da RGB-D con ~1cm di errore. Un teacher addestrato su ground
     truth pulita produce una policy non clonabile.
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

from agile.rl_env import mdp as agile_mdp
from agile.rl_env.termination_cfg import DoneTermCfg as DoneTerm

from isaaclab_assets.robots.unitree import G1_INSPIRE_FTP_CFG  # isort: skip
from isaaclab_tasks.manager_based.manipulation.pick_place import mdp as pickplace_mdp

from . import rewards_viral_v20 as R

# =============================================================================
# SCENA
# =============================================================================
DESK_TOP_Z = 0.70
DESK_THICKNESS = 0.04
TABLE_REF_Z = DESK_TOP_Z + 0.02          # centro del cubo appoggiato
LIFT_THRESHOLD_Z = DESK_TOP_Z + 0.15
#CONTAINER_POS = (-0.04, 0.31, DESK_TOP_Z)
CONTAINER_SPAWN = (-0.04, 0.31, DESK_TOP_Z)   # spigolo USD — SOLO init_state
Z_IN    = 0.728 # 0.728, 0.723 punto medio
CLEAR_Z = 0.93
GOAL_XY = (0.16, 0.61) # 0.50
INNER_R = 0.13
CONTAINER_POS = (*GOAL_XY, Z_IN)              # SOLO reward
OBJECT_MASS = 0.20                        # kg — allineare al cubo reale

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_PKG_DIR, "data")

# =============================================================================
# POSE CALIBRATE
# =============================================================================
# Braccio: posa di pregrasp, mano aperta sopra l'oggetto.
# CALIBRARE in viewer con DearPyGui e verificare con phase0_check.py.
_PREGRASP_ARM_OLD = [
    -0.20,    # left_shoulder_pitch
     1.293,   # left_shoulder_roll
    -0.680,   # left_shoulder_yaw
     0.415,   # left_elbow
     0.117,   # left_wrist_yaw
     0.031,   # left_wrist_roll
    -0.258,   # left_wrist_pitch
]
"""_PREGRASP_ARM = [ --> MOLTO BUONA da riusare se serve
    -0.308,    # left_shoulder_pitch
     0.843,   # left_shoulder_roll
    -0.149,   # left_shoulder_yaw
    0.868,   # left_elbow
    0.145,   # left_wrist_yaw
    0.908,   # left_wrist_roll
    -0.494,   # left_wrist_pitch
]"""
_PREGRASP_ARM = [
    -0.308,    # left_shoulder_pitch
     0.705,   # left_shoulder_roll   (era 0.843)
    -0.089,   # left_shoulder_yaw
     0.932,   # left_elbow
     0.176,   # left_wrist_yaw       (era 0.145)
     0.933,   # left_wrist_roll      (era 0.908)
    -0.494,   # left_wrist_pitch     (invariato)
]
_WRIST_DEFAULT = tuple(_PREGRASP_ARM[4:7])

_LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_yaw_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
]

#THUMB_YAW_OPPOSED = 1.230        # opposizione, costante — NON nella sinergia
THUMB_YAW_OPPOSED = 1.230   
# Mano: ordine [index, middle, pinky, ring, thumb_yaw, thumb_pitch]
"""_HAND_JOINTS = [
    "L_index_proximal_joint", "L_middle_proximal_joint",
    "L_pinky_proximal_joint", "L_ring_proximal_joint",
    "L_thumb_proximal_yaw_joint", "L_thumb_proximal_pitch_joint",
]"""

"""_HAND_JOINTS = [
    "L_index_proximal_joint", "L_middle_proximal_joint",
    "L_pinky_proximal_joint", "L_ring_proximal_joint",
    "L_thumb_proximal_yaw_joint",        # <-- rientra
    "L_thumb_proximal_pitch_joint",
]"""

_HAND_JOINTS = [
    "L_index_proximal_joint", "L_middle_proximal_joint",
    "L_pinky_proximal_joint", "L_ring_proximal_joint",
    "L_thumb_proximal_pitch_joint",
]



#HAND_OPEN_POSE = [0.0, 0.0, 0.0, 0.0, -0.038, 0.025]
#HAND_OPEN_POSE = [0.0, 0.0, 0.0, 0.0, 0.025]
#HAND_OPEN_POSE    = [0.0, 0.0, 0.0, 0.0, 0.0,   0.025]
HAND_OPEN_POSE    = [0.0, 0.0, 0.0, 0.0, 0.025]

# CONTATTO (misurato in viewer sul cubo 95mm):
#   [0.274, 0.306, 0.349, 0.306, 1.238, 0.318]
# SOVRA-CHIUSURA = contatto + ~0.35 rad. Questo e' cio' che va nel target PD.
# Con Kp=0.67 Nm/rad e 0.35 rad di errore -> ~0.23 Nm -> ~6.5N alla falange.
#HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 1.238, 0.318]
#HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 0.318]
#HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 1.200, 0.318]
HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 0.318]

#_SQUEEZE_MARGIN = [0.35, 0.35, 0.35, 0.35, 0.00, 0.15]
#                    index  middle pinky  ring   yaw    pitch
#_SQUEEZE_MARGIN   = [0.55,  0.55,  0.55,  0.55,  0.00,  0.15]  # era 0.35
#_SQUEEZE_MARGIN   = [0.55,  0.55,  0.55,  0.55,  0.15]
#_SQUEEZE_MARGIN   = [0.35,  0.35,  0.35,  0.35,  0.15]
#_SQUEEZE_MARGIN   = [0.35, 0.35, 0.35, 0.35,     0.00,  0.15]
_SQUEEZE_MARGIN   = [0.35, 0.35, 0.35, 0.35, 0.15]


#                                              yaw   pitch
# thumb_yaw:   contatto 1.238, limite 1.300 -> margine max 0.062
# thumb_pitch: contatto 0.318, limite 0.500 -> margine max 0.182
#HAND_CLOSE_POSE = [c + m for c, m in zip(HAND_CONTACT_POSE, _SQUEEZE_MARGIN)]
HAND_CLOSE_POSE   = [c + m for c, m in zip(HAND_CONTACT_POSE, _SQUEEZE_MARGIN)]

# Lato dx + vita: congelati
RIGHT_ARM_HOLD_POSE = {
    "right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.1,
    "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 1.0,
    "right_wrist_yaw_joint": 0.0, "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
}
RIGHT_HAND_OPEN_POSE = {n: 0.0 for n in [
    "R_thumb_proximal_yaw_joint", "R_thumb_proximal_pitch_joint",
    "R_thumb_intermediate_joint", "R_thumb_distal_joint",
    "R_index_proximal_joint", "R_index_intermediate_joint",
    "R_middle_proximal_joint", "R_middle_intermediate_joint",
    "R_ring_proximal_joint", "R_ring_intermediate_joint",
    "R_pinky_proximal_joint", "R_pinky_intermediate_joint",
]}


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
    "left_shoulder_pitch_joint": 80.0, "left_shoulder_roll_joint": 80.0,
    "left_shoulder_yaw_joint": 80.0, "left_elbow_joint": 80.0,
    "left_wrist_yaw_joint": 40.0, "left_wrist_roll_joint": 40.0,
    "left_wrist_pitch_joint": 40.0,
    "right_shoulder_pitch_joint": 150.0, "right_shoulder_roll_joint": 150.0,
    "right_shoulder_yaw_joint": 150.0, "right_elbow_joint": 150.0,
    "right_wrist_yaw_joint": 60.0, "right_wrist_roll_joint": 60.0,
    "right_wrist_pitch_joint": 60.0,
}
ARM_DAMPING = {k: v / 10.0 for k, v in ARM_STIFFNESS.items()}

# SysID (CMA-ES). Se phase0_check mostra forza insufficiente ANCHE con la
# sovra-chiusura corretta, il parametro da alzare e' effort_limit_sim, non Kp:
# la mano reale a contatto usa il registro FORCE_SET (controllo di forza
# interno), non un PD di posizione.
HAND_STIFFNESS = {
    "L_pinky_proximal_joint": 0.6698, "L_pinky_intermediate_joint": 0.6698,
    "L_ring_proximal_joint": 0.6808, "L_ring_intermediate_joint": 0.6808,
    "L_middle_proximal_joint": 0.6950, "L_middle_intermediate_joint": 0.6950,
    "L_index_proximal_joint": 0.6724, "L_index_intermediate_joint": 0.6724,
    "L_thumb_proximal_pitch_joint": 2.6481, "L_thumb_proximal_yaw_joint": 0.7826,
    "L_thumb_intermediate_joint": 2.6481, "L_thumb_distal_joint": 2.6481,
    "R_.*": 5.0,
}
HAND_DAMPING = {
    "L_pinky_proximal_joint": 0.0946, "L_pinky_intermediate_joint": 0.0946,
    "L_ring_proximal_joint": 0.0978, "L_ring_intermediate_joint": 0.0978,
    "L_middle_proximal_joint": 0.1002, "L_middle_intermediate_joint": 0.1002,
    "L_index_proximal_joint": 0.0993, "L_index_intermediate_joint": 0.0993,
    "L_thumb_proximal_pitch_joint": 0.1571, "L_thumb_proximal_yaw_joint": 0.1004,
    "L_thumb_intermediate_joint": 0.1571, "L_thumb_distal_joint": 0.1571,
    "R_.*": 0.5,
}


# =============================================================================
# ACTION TERM — sinergia mano (1 scalare -> 6 attuatori)
# =============================================================================
class HandSynergyActionTerm(ActionTerm):
    """alpha in [-1,1] -> interpola HAND_OPEN_POSE <-> HAND_CLOSE_POSE.

    Comanda SOLO i 6 giunti proximal. I 6 intermediate/distal sono mimic e li
    guida l'USD via tendine.
    ATTENZIONE: verificare con phase0_check.py che gli intermediate SEGUANO.
    Se restano dritti significa che sono attuati indipendentemente e tenuti a
    zero dal PD -> vanno aggiunti alla mappatura con i rapporti mimic.

    Slew-rate limit: la mano reale impiega 600ms per la chiusura completa a
    velocita' massima (manuale RH56DFTP). A 25Hz -> 0.067 alpha/step. Senza il
    limite la policy impara chiusure a gradino non riproducibili sul reale.
    """

    cfg: "HandSynergyActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._robot = env.scene["robot"]
        names = self._robot.data.joint_names
        self._joint_ids = torch.tensor(
            [names.index(n) for n in _HAND_JOINTS], device=env.device, dtype=torch.long
        )
        self._open = torch.tensor(HAND_OPEN_POSE, device=env.device)
        self._close = torch.tensor(HAND_CLOSE_POSE, device=env.device)
        self._raw = torch.zeros(env.num_envs, 1, device=env.device)
        self._alpha = torch.zeros(env.num_envs, device=env.device)
        self._processed = self._open.unsqueeze(0).repeat(env.num_envs, 1)
        self._rate = cfg.alpha_rate_max

    @property
    def action_dim(self):
        return 1

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._processed

    """def reset(self, env_ids=None):
        if env_ids is None:
            self._alpha[:] = 0.0
        else:
            self._alpha[env_ids] = 0.0"""
    def reset(self, env_ids=None):
        if env_ids is None:
            self._alpha[:] = 0.0
            self._processed[:] = self._open
        else:
            self._alpha[env_ids] = 0.0
            self._processed[env_ids] = self._open

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        target = 0.5 * (torch.clamp(actions[:, 0], -1.0, 1.0) + 1.0)
        delta = torch.clamp(target - self._alpha, -self._rate, self._rate)
        self._alpha = self._alpha + delta
        self._processed = self._open + self._alpha.unsqueeze(-1) * (self._close - self._open)

    def apply_actions(self):
        self._robot.set_joint_position_target(self._processed, joint_ids=self._joint_ids)


@configclass
class HandSynergyActionCfg(ActionTermCfg):
    class_type: type = HandSynergyActionTerm
    asset_name: str = "robot"
    #alpha_rate_max: float = 0.067   # 600ms full close @ 25Hz
    """A 0.067 con 50 Hz la mano si chiude in 300 ms, il doppio della velocità reale. Non è bloccante ma è gap sim-to-real gratuito."""
    alpha_rate_max: float = 0.033   # era 0.067 — 600ms full close @ 50Hz

# =============================================================================
# EVENTI
# =============================================================================
def _teleport(env, env_ids, joint_names, values):
    robot = env.scene["robot"]
    idx = torch.tensor([robot.data.joint_names.index(n) for n in joint_names],
                       device=env.device)
    pos = torch.tensor(values, device=env.device).unsqueeze(0).repeat(len(env_ids), 1)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos),
                                   joint_ids=idx, env_ids=env_ids)
    robot.set_joint_position_target(pos, joint_ids=idx, env_ids=env_ids)


def hold_right_side(env, env_ids):
    _teleport(env, env_ids, list(RIGHT_ARM_HOLD_POSE), list(RIGHT_ARM_HOLD_POSE.values()))
    _teleport(env, env_ids, list(RIGHT_HAND_OPEN_POSE), list(RIGHT_HAND_OPEN_POSE.values()))
    _teleport(env, env_ids, ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
              [0.0, 0.0, 0.0])


def randomize_pregrasp(env, env_ids, jitter_std: float = 0.06):
    """Il braccio parte SEMPRE dal pregrasp (e' il default), con jitter.

    Non e' RSI probabilistica: e' randomizzazione dello stato iniziale attorno
    a una posa gia' buona. Jitter ampio (0.06 rad ~ 3.4 gradi) perche' lo
    student dovra' gestire pose iniziali variabili.
    """
    robot = env.scene["robot"]
    idx = torch.tensor([robot.data.joint_names.index(n) for n in _LEFT_ARM_JOINTS],
                       device=env.device)
    base = torch.tensor(_PREGRASP_ARM, device=env.device)
    pos = base.unsqueeze(0).repeat(len(env_ids), 1)
    pos = pos + torch.randn_like(pos) * jitter_std
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos),
                                   joint_ids=idx, env_ids=env_ids)
    robot.set_joint_position_target(pos, joint_ids=idx, env_ids=env_ids)


# =============================================================================
# SCENA
# =============================================================================
def _contact_sensor(body: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + body,
        update_period=0.0, history_length=3, track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"], debug_vis=False,
    )


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):

    robot: ArticulationCfg = G1_INSPIRE_FTP_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.793),
            rot=(0.7071068, 0.0, 0.0, 0.7071068),
            joint_pos={
                # >>> QUESTA E' LA MODIFICA A LEVA PIU' ALTA DI TUTTO IL FILE <<<
                # default del braccio SX = pregrasp, non zero.
                **dict(zip(_LEFT_ARM_JOINTS, _PREGRASP_ARM)),
                **RIGHT_ARM_HOLD_POSE,
                "waist_.*": 0.0,
                ".*_hip_.*": 0.0, ".*_knee_.*": 0.0, ".*_ankle_.*": 0.0,
                #"L_thumb_.*": 0.0, "L_thumb_proximal_yaw_joint": THUMB_YAW_OPPOSED, 
                "L_thumb_proximal_yaw_joint":   0.675,  # THUMB_YAW_OPPOSED,
                "L_thumb_proximal_pitch_joint": 0.0,
                "L_thumb_intermediate_joint":   0.0,
                "L_thumb_distal_joint":         0.0,
                "L_index_.*": 0.0, "L_middle_.*": 0.0,
                "L_ring_.*": 0.0, "L_pinky_.*": 0.0,
                #"L_index_.*": 0.0, "L_middle_.*": 0.0,
                #"L_ring_.*": 0.0, "L_pinky_.*": 0.0,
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
            pos=(0.72, 0.28, 0.0), rot=(0.7071068, 0.0, 0.0, 0.7071068),
        ),
    )

    desk_top = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/DeskTop",
        spawn=sim_utils.CuboidCfg(
            size=(0.80, 0.60, DESK_THICKNESS),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visible=False,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.0, 0.45, DESK_TOP_Z - DESK_THICKNESS / 2),
        ),
    )

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{DATA_DIR}/Props/Oggetto/oggetto_.usd",
            #rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=32,#16,
                solver_velocity_iteration_count=4, #4,
                max_depenetration_velocity=1.0,#1.0,
                disable_gravity=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.005, # 0.005 o 0.002 (quest'ultimo casua compenetrazioni)
                rest_offset=0.0005,
            ),
            mass_props=MassPropertiesCfg(mass=OBJECT_MASS),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.26, 0.29, 0.30)),
        ),
        #init_state=RigidObjectCfg.InitialStateCfg(
            #pos=(-0.35, 0.38, TABLE_REF_Z), rot=(1.0, 0.0, 0.0, 0.0),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(-0.30, 0.36, TABLE_REF_Z), rot=(1.0, 0.0, 0.0, 0.0),
            ),
        #),
    )

    container = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Container",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{DATA_DIR}/Props/ScatolaCartone/scatolacartone.usd",
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.006,
                rest_offset=0.0005,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.71, 0.57, 0.42)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=CONTAINER_SPAWN),
    )

    # 5 sensori separati — IsaacLab #2856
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
# AZIONI — 8 DoF
# =============================================================================
@configclass
class ActionsCfg:
    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=_LEFT_ARM_JOINTS,
        # scale differenziata: spalla/gomito ampio, polso fine.
        scale={
            "left_shoulder_.*": 0.5, "left_elbow_joint": 0.5,
            "left_wrist_.*": 0.25,
        },
        use_default_offset=True,   # offset = _PREGRASP_ARM
    )
    hand_action = HandSynergyActionCfg()


# =============================================================================
# OSSERVAZIONI
# =============================================================================
def fingertip_forces_obs(env):
    out = []
    for name in FINGERTIP_SENSOR_NAMES:
        try:
            fm = env.scene[name].data.force_matrix_w
        except (KeyError, AttributeError):
            fm = None
        if fm is not None and fm.shape[1] > 0:
            #f = fm[:, 0, 0, :].norm(dim=-1, keepdim=True)
            f = fm[:, 0, 0, :].norm(dim=-1, keepdim=True).clamp(max=50.0)
        else:
            f = torch.zeros(env.num_envs, 1, device=env.device)
        out.append(f)
    return torch.cat(out, dim=-1)


def hand_alpha_obs_(env):
    return env.action_manager.get_term("hand_action").raw_actions
def hand_alpha_obs(env):
    term = env.action_manager._terms.get("hand_action", None)
    if term is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return term.raw_actions

def object_pos_local(env, asset_cfg=SceneEntityCfg("object")):
    return env.scene[asset_cfg.name].data.root_pos_w - env.scene.env_origins

def eef_pos_local(env, link_name="left_wrist_yaw_link"):
    return pickplace_mdp.get_eef_pos(env, link_name) - env.scene.env_origins

@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):
        # --- propriocezione (disponibile anche allo student) ---
        arm_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=_LEFT_ARM_JOINTS)},
        )
        hand_joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["L_.*"])},
        )
        # noise floor reale sigma ~ 0.12 N
        fingertip_forces = ObsTerm(func=fingertip_forces_obs,
                                   noise=Unoise(n_min=-0.15, n_max=0.15))
        hand_alpha = ObsTerm(func=hand_alpha_obs)
        actions = ObsTerm(func=pickplace_mdp.last_action)
        eef_pos = ObsTerm(func=eef_pos_local, params={"link_name": "left_wrist_yaw_link"})
        eef_quat = ObsTerm(func=pickplace_mdp.get_eef_quat,
                           params={"link_name": "left_wrist_yaw_link"})

        # --- stato privilegiato: lo student lo stimera' da RGB-D ---
        # Il rumore qui NON e' opzionale. Sigma ~ 1cm sulla posizione e' l'errore
        # tipico di una stima di posa da D435i a 40-60cm. Un teacher su ground
        # truth pulita non e' clonabile.
        object_pos = ObsTerm(func=object_pos_local,
                     params={"asset_cfg": SceneEntityCfg("object")},
                     noise=Unoise(n_min=-0.01, n_max=0.01))
        object_quat = ObsTerm(func=base_mdp.root_quat_w,
                              params={"asset_cfg": SceneEntityCfg("object")},
                              noise=Unoise(n_min=-0.03, n_max=0.03))

        def __post_init__(self):
            self.enable_corruption = True    # era False: il rumore era inerte
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# =============================================================================
# REWARD — pesi fissi, nessun curriculum
# =============================================================================
@configclass
class RewardsCfg:

    """m_transport = RewTerm(func=R.update_transport_flag, weight=1e-3,
                      params={"table_z": TABLE_REF_Z, "clearance": 0.21, # > 0.93
                              "object_cfg": SceneEntityCfg("object")})"""
                    
    m_transport = RewTerm(func=R.update_transport_flag, weight=1e-3,
                  params={"table_z": TABLE_REF_Z, "clearance": 0.21,
                          "force_threshold": 0.25,
                          "object_cfg": SceneEntityCfg("object")})
    
    # ----- TASK -----
    reach = RewTerm(func=R.reach, weight=1.0, #3.0,
                    params={"beta": 8.0, "object_cfg": SceneEntityCfg("object")})

    grasp = RewTerm(func=R.grasp, weight=10.0, params={ # 40.0
        "object_cfg": SceneEntityCfg("object"),
        "beta": 30.0, "w_prox": 0.4,
        "force_threshold": 0.25, #"target_contacts": 3.0,
    })

    lift = RewTerm(func=R.lift, weight=40.0, params={  # peso a 150 v18,  # max effettivo = 30
        "table_z": TABLE_REF_Z, "max_lift": 0.25,# 0.15
        #"min_contacts": 2.0, 
        "force_threshold": 0.25,
        "object_cfg": SceneEntityCfg("object"),
    })

    place = RewTerm(func=R.place, weight=40.0, params={ # 60.0, 150.0
        "container_pos": CONTAINER_POS, #"table_z": TABLE_REF_Z,
        #"lift_threshold": LIFT_THRESHOLD_Z, 
        "beta": 10.0,
        "object_cfg": SceneEntityCfg("object"),
    })

    # Sparso. Sostituisce la terminazione sul successo.
    success = RewTerm(func=R.success, weight=80.0, params={ # 300.0
        "container_pos": CONTAINER_POS, "z_in": Z_IN, "radius": INNER_R,
        "object_cfg": SceneEntityCfg("object"),
    })

    # ----- REGOLARIZZAZIONE (AGILE A.1) -----
    """action_rate = RewTerm(func=agile_mdp.action_rate_l2, weight=-0.002)#0.01)
    joint_vel = RewTerm(func=agile_mdp.joint_vel_l2, weight=-5.0e-4)
    torque_limit = RewTerm(func=agile_mdp.torque_limits, weight=-1.0e-3)"""
    action_rate  = RewTerm(func=R.action_rate_l2_safe, weight=-0.002)
    joint_vel    = RewTerm(func=R.joint_vel_l2_safe,   weight=-5.0e-4)
    torque_limit = RewTerm(func=R.torque_limits_safe,  weight=-1.0e-3)
    wrist_prior = RewTerm(func=R.wrist_prior, weight=-0.05,
                          params={"default_pose": _WRIST_DEFAULT})

    # ----- METRICHE (weight 1e-3, solo trend) -----
    m_near = RewTerm(func=R.m_near, weight=1e-3,
                     params={"object_cfg": SceneEntityCfg("object"), "thr": 0.02})
    m_touch = RewTerm(func=R.m_touch, weight=1e-3, params={"min_contacts": 2.0})
    #m_oppose = RewTerm(func=R.m_oppose, weight=1e-3,
                       #params={"object_cfg": SceneEntityCfg("object")})
    m_lift = RewTerm(func=R.m_lift, weight=1e-3,
                     params={"table_z": TABLE_REF_Z,
                             "object_cfg": SceneEntityCfg("object")})
    m_place = RewTerm(func=R.m_place, weight=1e-3, 
                      params={"container_pos": CONTAINER_POS, "z_in": Z_IN,"radius": INNER_R, #0.12,
                              "object_cfg": SceneEntityCfg("object")})
    m_ht = RewTerm(func=R.has_touched, weight=1e-3)
    
    m_success_terminal = RewTerm(func=R.m_success_terminal, weight=1e-2,
                                 params={"container_pos": CONTAINER_POS,
                                         "z_in": Z_IN, "radius": INNER_R,
                                         "object_cfg": SceneEntityCfg("object")})
    
    m_thumb = RewTerm(func=R.m_thumb, weight=1e-3, params={"force_threshold": 0.25})


# =============================================================================
# TERMINAZIONI — nessuna terminazione sul successo
# =============================================================================
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=pickplace_mdp.time_out, time_out=True)
    """object_dropping = DoneTerm(
        func=pickplace_mdp.root_height_below_minimum,
        params={"minimum_height": DESK_TOP_Z - 0.40,
                "asset_cfg": SceneEntityCfg("object")},
        termination_type="bad", sigma=5.0,
    )"""
    """joint_vel_exploded = DoneTerm(func=R.joint_vel_exploded,
                                params={"max_vel": 50.0}, termination_type="bad")"""
    object_dropping = DoneTerm(
        func=pickplace_mdp.root_height_below_minimum,
        params={"minimum_height": DESK_TOP_Z - 0.40,
                "asset_cfg": SceneEntityCfg("object")},
        termination_type="neutral")#, sigma=5.0)


# =============================================================================
# EVENTI
# =============================================================================
@configclass
class EventCfg:
    reset_all = EventTerm(func=pickplace_mdp.reset_scene_to_default, mode="reset")

    reset_object = EventTerm(
        func=pickplace_mdp.reset_root_state_uniform, mode="reset",
        params={"pose_range": {"x": [-0.03, 0.03], "y": [-0.03, 0.03]},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object")},
    )
    
    reset_transport = EventTerm(func=R.reset_transport_flag, mode="reset")

    hold_right = EventTerm(func=hold_right_side, mode="reset")
    pregrasp_jitter = EventTerm(func=randomize_pregrasp, mode="reset",
                                params={"jitter_std": 0.06})

    randomize_object_mass = EventTerm(
        func=pickplace_mdp.randomize_rigid_body_mass, mode="reset",
        params={"asset_cfg": SceneEntityCfg("object", body_names=".*"),
                "mass_distribution_params": (0.7, 1.3), "operation": "scale"},
    )
    randomize_object_friction = EventTerm(
        func=pickplace_mdp.randomize_rigid_body_material, mode="reset",
        params={"asset_cfg": SceneEntityCfg("object", body_names=".*"),
                "static_friction_range": (0.5, 1.1),
                "dynamic_friction_range": (0.4, 0.9),
                "restitution_range": (0.0, 0.1), "num_buckets": 64},
    )
    randomize_actuator_gains = EventTerm(
        func=pickplace_mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[
                    "left_shoulder_.*", "left_elbow_.*", "left_wrist_.*", "L_.*"]),
                "stiffness_distribution_params": (0.80, 1.20),
                "damping_distribution_params": (0.70, 1.30),
                "operation": "scale", "distribution": "log_uniform"},
    )


# =============================================================================
# ENV
# =============================================================================
@configclass
class PickPlaceG1InspireEnvCfg(ManagerBasedRLEnvCfg):

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        # 50 Hz di controllo: 200 step/episodio. Con gamma=0.99 l'orizzonte
        # efficace (100 step = 4s) copre reach->grasp->lift->place.
        # A 50Hz/20s erano 1000 step e il place non era MAI visibile dal reach.
        self.decimation = 2
        self.episode_length_s = 8.0   # 400 step, orizzonte efficace 4s copre reach→place
        self.sim.dt = 1 / 100
        self.sim.render_interval = 2

        self.scene.robot.spawn.activate_contact_sensors = True
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = False
        self.scene.robot.spawn.articulation_props.solver_position_iteration_count = 16 #8
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 1 #4
        # La gravita' DEVE essere attiva: il teacher deve imparare a sostenere
        # il peso di braccio + carico, altrimenti la policy non e' trasferibile.
        self.scene.robot.spawn.rigid_props.disable_gravity = False
        self.sim.physx.gpu_max_rigid_patch_count = 4_000_000        # era 800_000
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**24        # era 2**23
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**23
        self.sim.physx.gpu_collision_stack_size = 2**28             # era 2**26
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.0005   #0.00625

        self.scene.robot.actuators["arms"].stiffness = ARM_STIFFNESS
        self.scene.robot.actuators["arms"].damping = ARM_DAMPING
        self.scene.robot.actuators["hands"].stiffness = HAND_STIFFNESS
        self.scene.robot.actuators["hands"].damping = HAND_DAMPING
        self.scene.robot.actuators["hands"].armature = 0.01 # 0.001 
        self.scene.robot.actuators["hands"].effort_limit_sim = {
            "L_index_proximal_joint":        0.4,
            "L_index_intermediate_joint":    0.4,
            "L_middle_proximal_joint":       0.4,
            "L_middle_intermediate_joint":   0.4,
            "L_ring_proximal_joint":         0.4,
            "L_ring_intermediate_joint":     0.4,
            "L_pinky_proximal_joint":        0.4,
            "L_pinky_intermediate_joint":    0.4,
            "L_thumb_proximal_pitch_joint":  0.5, # leva più corta, margine minimo
            "L_thumb_proximal_yaw_joint":    0.4, #  solo posa, non genera presa
            "L_thumb_intermediate_joint":    0.5,
            "L_thumb_distal_joint":          0.5,
        }
        self.scene.robot.actuators["waist"].damping = {
            "waist_yaw_joint": 500.0, "waist_roll_joint": 500.0,
            "waist_pitch_joint": 500.0,
        }


@configclass
class PickPlaceG1InspireEnvCfg_DEBUG(PickPlaceG1InspireEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16#64
        # calibrazione: scena deterministica
        self.events.pregrasp_jitter = None
        self.events.reset_object = None
        self.events.randomize_object_mass = None
        self.events.randomize_object_friction = None
        self.events.randomize_actuator_gains = None
        
        # metriche leggibili in GUI: 0.000 o 1.000, non 0.0010
        for name in ("m_near", "m_touch", "m_ht", "m_oppose", "m_lift", "m_place", "m_success_terminal", "m_thumb"):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.weight = 1.0