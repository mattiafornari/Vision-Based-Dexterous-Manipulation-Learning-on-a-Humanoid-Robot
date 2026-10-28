import os

from agile.rl_env import mdp as agile_mdp
#from agile.rl_env.mdp.actuators import DelayedImplicitActuator, DelayedImplicitActuatorCfg

from pink.tasks import FrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask

from isaaclab.envs.mdp.actions import JointPositionActionCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

# Import della classe del task core (nome reale upstream confermato dal file:
# pickplace_unitree_g1_inspire_hand_env_cfg.py — classe PickPlaceG1InspireFTPEnvCfg)
from isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_unitree_g1_inspire_hand_env_cfg import (
    PickPlaceG1InspireFTPEnvCfg,
)

from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.common_config.camera_configs_iniziale_ok import (
    CameraPresets,
)

#from rewards import compute_reward
from .rewards import compute_reward

import torch

FINGER_TIP_LINKS = ["L_index_intermediate", "L_middle_intermediate", "L_pinky_intermediate", "L_ring_intermediate", "L_thumb_distal"]


# ── Costanti di scena ─────────────────────────────────────────────────────────
# DESK_TOP_Z allineato all'altezza che si aspetta l'upstream G1 (packing_table ~0.74 m).
# Modificarla richiede di riposizionare anche il robot (vedi commenti in __post_init__).
DESK_TOP_Z: float = 0.7        # quota del TOP del piano scrivania dal pavimento [m]
DESK_THICKNESS: float = 0.04    # spessore del cuboide collider invisibile

# OBJECT_HALF_H: dai bounds trimesh dell'oggetto originale, l'origine del mesh
# sembrava vicina alla BASE (z da ~0 a ~54mm), non al centro. Quindi 0.0 è il
# default più probabile DOPO la riconversione corretta — ma VERIFICA in GUI
# dove sta il gizmo dell'origine rispetto alla mesh prima di lanciare. Se
# l'origine risulta centrata, metti qui metà altezza reale dell'oggetto.
OBJECT_HALF_H: float = 0.0      # metà altezza oggetto, SE l'origine è al centro — altrimenti 0.0
SAFETY_GAP: float = 0.003       # gap anti-compenetrazione tra oggetto e piano [m]

# Path ai data risolto relativo al package (robusto, niente path assoluti hardcoded):
_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(_PKG_DIR, "data")


def contact_forces_l2_multi(env, sensor_names: list[str]) -> torch.Tensor:
    """Somma agile_mdp.contact_forces_l2 su più sensori single-body."""
    total = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        total += agile_mdp.contact_forces_l2(env, sensor_cfg=SceneEntityCfg(name))
    return total





@configclass
class RewardsCfg:
    """Reward per RL pick-place.

    Le soglie x/y/z sono nel frame world di Isaac Lab.
    Derivale dalla geometria reale della scena dopo averla vista in GUI (Step 7).
    I valori sotto sono placeholder coerenti con DESK_TOP_Z=0.74.
    

    pick_place = RewTerm(
        func=compute_reward,
        weight=1.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            # area valida (scrivania) — adatta alle dimensioni reali
            "min_x": -0.40,
            "max_x":  0.40,
            "min_y":  0.15,
            "max_y":  0.75,
            "min_height": DESK_TOP_Z - 0.05,   # sotto questa quota = caduto
            # volume target (contenitore) — adatta dopo aver posizionato il contenitore
            "post_min_x":    0.10,
            "post_max_x":    0.35,
            "post_min_y":    0.30,
            "post_max_y":    0.55,
            "post_min_height": DESK_TOP_Z + 0.00,   # fondo contenitore
            "post_max_height": DESK_TOP_Z + 0.09,   # bordo superiore contenitore
        },
    )"""
    pick_place = RewTerm(
        func=compute_reward,
        weight=1.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            # area valida (scrivania) — adatta alle dimensioni reali
            # area valida (scrivania) — adatta alle dimensioni reali
            "min_x": -0.40,
            "max_x":  0.40,
            "min_y":  0.15,
            "max_y":  0.75,
            "min_height": DESK_TOP_Z - 0.05,   # sotto questa quota = caduto
            # volume target (contenitore) — adatta dopo aver posizionato il contenitore
            "post_min_x":    0.10,
            "post_max_x":    0.35,
            "post_min_y":    0.30,
            "post_max_y":    0.55,
            "post_min_height": DESK_TOP_Z + 0.00,   # fondo contenitore
            "post_max_height": DESK_TOP_Z + 0.09,   # bordo superiore contenitore
        },
        #max_grad_norm=1.0,  # se vuoi limitare il gradiente del reward
    )
    
    # Regularization term per evitare che l'agente faccia movimenti estremi (es. oscillazioni) durante il training.
    # (agile/rl_env/mdp/rewards/regularization_rewards.py)
    action_rate = RewTerm(func=agile_mdp.action_rate_l2, weight=-0.01)
    torque_limit = RewTerm(func=agile_mdp.torque_limits, weight=-0.1,) # params={"asset_cfg": SceneEntityCfg("robot")})
    contact_forces = RewTerm(func=contact_forces_l2_multi, weight=-0.05, params={"sensor_names": [f"contact_{f}" for f in FINGER_TIP_LINKS]})

def hold_right_arm_extended(env, env_ids):
    robot = env.scene["robot"]
    target = torch.tensor([0.0, -0.1, 0.0, 1.0, 0.0, 0.0, 0.0], device=env.device)
    idx = [robot.data.joint_names.index(n) for n in [
        "right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint",
        "right_elbow_joint","right_wrist_yaw_joint","right_wrist_roll_joint","right_wrist_pitch_joint"]]
    idx_t = torch.tensor(idx, device=env.device)

    pos = target.unsqueeze(0).repeat(len(env_ids), 1)
    vel = torch.zeros_like(pos)

    # Teleport diretto: nessun movimento fisico, nessuna collisione in transizione
    robot.write_joint_state_to_sim(pos, vel, joint_ids=idx_t, env_ids=env_ids)
    # Mantieni comunque il target per il PD, altrimenti il PD tirerebbe indietro
    robot.set_joint_position_target(pos, joint_ids=idx_t, env_ids=env_ids)

def _enable_object_ccd(env, env_ids):
    from pxr import PhysxSchema
    stage = env.unwrapped.sim.stage  # o omni.usd.get_context().get_stage()
    for env_id in env_ids.tolist():
        prim = stage.GetPrimAtPath(f"/World/envs/env_{env_id}/Object/geometry/mesh")
        if prim.IsValid():
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)




            
@configclass
class PickPlaceG1InspireFTPDemoEnvCfg(PickPlaceG1InspireFTPEnvCfg):

    # Sovrascrive il None upstream: attiva il RewardManager per RL.
    # In IL questo campo è ignorato dall'imitation runner, quindi non disturba.
    rewards: RewardsCfg = RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        
        
        if hasattr(self, "idle_action"):
            self.idle_action = None  # rimuove idle_action upstream (non serve in RL)s
        
        self.observations.policy.robot_links_state = None 
        self.observations.policy.concatenate_terms = True  # concatenazione in un unico tensor (per PPO)
        
        print("ACTUATOR GROUPS:", list(self.scene.robot.actuators.keys()))
        # Subito dopo super().__post_init__()
        print("JOINT NAMES:", list(self.scene.robot.init_state.joint_pos.keys()))
        
        # Abilita contact sensors sul robot (richiesto da ContactSensorCfg)
        self.scene.robot.spawn.activate_contact_sensors = True
        
        print("=== PINK CFG ===")
        print(self.actions.pink_ik_cfg)
        
        print("=== EVENTS ===")
        for name, term in self.events.__dict__.items():
           if term is None or name.startswith("_"):
               continue
           print(f"{name}: func={getattr(term, 'func', None)}")
           print(f"  params={getattr(term, 'params', None)}")

        
        
        # DEBUG: trova dove viene definita NullSpacePostureTask
        task = self.actions.pink_ik_cfg.controller.variable_input_tasks[2]
        print("NULLSPACE MODULE:", type(task).__module__)
        print("NULLSPACE CLASS:", type(task).__name__)
        print("=== PINK CFG ===")
        print(self.actions.pink_ik_cfg)
        
        """pink_cfg = self.actions.pink_ik_cfg

        # 1) Solo EEF sinistro
        pink_cfg.target_eef_link_names = {
            "left_wrist": "left_wrist_yaw_link",
        }

        # 2) Solo joint braccio sx controllati dall'IK
        pink_cfg.pink_controlled_joint_names = [
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_yaw_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
        ]

        # 3) Solo mano sx
        pink_cfg.hand_joint_names = [
            "L_index_proximal_joint",
            "L_middle_proximal_joint",
            "L_pinky_proximal_joint",
            "L_ring_proximal_joint",
            "L_thumb_proximal_yaw_joint",
            "L_index_intermediate_joint",
            "L_middle_intermediate_joint",
            "L_pinky_intermediate_joint",
            "L_ring_intermediate_joint",
            "L_thumb_proximal_pitch_joint",
            "L_thumb_intermediate_joint",
            "L_thumb_distal_joint",
        ]

        # 4) Aggiorna num_hand_joints
        pink_cfg.controller.num_hand_joints = 12

        # 5) Ricostruisci i task: solo left wrist, nullspace senza shoulder dx
        left_wrist_frame = "g1_29dof_rev_1_0_left_wrist_yaw_link"
        pink_cfg.controller.variable_input_tasks = [
            FrameTask(
                left_wrist_frame,
                position_cost=8.0,
                orientation_cost=2.0,
                lm_damping=10,
                gain=0.5,
            ),
            NullSpacePostureTask(
                cost=0.5,
                lm_damping=1,
                controlled_frames=[left_wrist_frame],
                controlled_joints=[
                    "left_shoulder_pitch_joint",
                    "left_shoulder_roll_joint",
                    "left_shoulder_yaw_joint",
                    "waist_yaw_joint",
                    "waist_pitch_joint",
                    "waist_roll_joint",
                ],
                gain=0.3,
            ),
        ]"""
        
        # --- 5b. JOINT-SPACE action terms (no Pink IK) ---
        #from isaaclab.envs.mdp.actions import JointPositionActionCfg

        self.actions.pink_ik_cfg = None  # rimuovi Pink IK

        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
                "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                "left_elbow_joint",
                "left_wrist_yaw_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
            ],
            scale=0.5,
            use_default_offset=True,
        )
        
        """self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                # waist (indici 0-2)
                "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
                # left arm (indici 3-9)
                "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                "left_elbow_joint",
                "left_wrist_yaw_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
                # right arm (indici 10-16) — target fisso dal loop
                "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                "right_elbow_joint",
                "right_wrist_yaw_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
            ],
            scale=1.0,             # scala 1:1, mandiamo già i rad target
            use_default_offset=False,  # offset=False: l'action IS il target assoluto
        )"""

        self.actions.hand_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "L_index_proximal_joint", "L_middle_proximal_joint", "L_pinky_proximal_joint",
                "L_ring_proximal_joint", "L_thumb_proximal_yaw_joint",
                #"L_index_intermediate_joint", "L_middle_intermediate_joint", "L_pinky_intermediate_joint",
                #"L_ring_intermediate_joint", 
                "L_thumb_proximal_pitch_joint",
                #"L_thumb_intermediate_joint", "L_thumb_distal_joint",
            ],
            scale=0.5,
            use_default_offset=True,
        )




        # NOTA: la posa robot di DEBUG (0,-0.5,0) usata per isolare il bug
        # di scala è stata RIMOSSA. Ora che scrivania e oggetto sono in
        # scala corretta (mm->m fixati a monte sull'STL), il robot torna
        # alla posa upstream (ereditata da super().__post_init__()).
        # Se in futuro serve riposizionarlo rispetto alla TUA scrivania:
        self.scene.robot.init_state.pos = (0, 0, 0.793) # come upstream
        
        # --- BRACCIO DX: esteso lungo il fianco, rigido ---
        # Il gruppo "arms" copre entrambe le braccia: la stiffness alta
        # non disturba il lato sx perché arm_action lo sovrascrive ogni step.
        """self.scene.robot.init_state.joint_pos.update({
            "right_shoulder_pitch_joint":  0.20,
            "right_shoulder_roll_joint":  -0.20, # -0.1
            "right_shoulder_yaw_joint":    0.0,
            "right_elbow_joint":           -1.047,  # quasi esteso; aggiusta se ancora piegato
            "right_wrist_yaw_joint":       0.0,
            "right_wrist_roll_joint":      0.0,
            "right_wrist_pitch_joint":     0.0,
        })"""
        
        self.events.hold_right_arm = EventTerm(func=hold_right_arm_extended, mode="reset")

        print("RIGHT ELBOW in joint_pos:", self.scene.robot.init_state.joint_pos.get("right_elbow_joint"))
        
        #self.scene.robot.actuators["arms"].stiffness  = 2000.0
        #self.scene.robot.actuators["arms"].damping    = 200.0

        self.scene.robot.actuators["arms"].stiffness = {
            # Braccio SX: controllato dalla policy — gains "atletici" ma realistici
            "left_shoulder_pitch_joint": 80.0,
            "left_shoulder_roll_joint":  80.0,
            "left_shoulder_yaw_joint":   80.0,
            "left_elbow_joint":          80.0,
            "left_wrist_yaw_joint":      40.0,
            "left_wrist_roll_joint":     40.0,
            "left_wrist_pitch_joint":    40.0,
            # Braccio DX: "hold" statico — leggermente più stiff per resistere ai disturbi
            "right_shoulder_pitch_joint": 150.0,
            "right_shoulder_roll_joint":  150.0,
            "right_shoulder_yaw_joint":   150.0,
            "right_elbow_joint":          150.0,
            "right_wrist_yaw_joint":       60.0,
            "right_wrist_roll_joint":      60.0,
            "right_wrist_pitch_joint":     60.0,
        }
        self.scene.robot.actuators["arms"].damping = {
            # Regola NVIDIA: Kd ≈ Kp / 10 (baseline critico-smorzato)
            "left_shoulder_pitch_joint": 8.0,
            "left_shoulder_roll_joint":  8.0,
            "left_shoulder_yaw_joint":   8.0,
            "left_elbow_joint":          8.0,
            "left_wrist_yaw_joint":      4.0,
            "left_wrist_roll_joint":     4.0,
            "left_wrist_pitch_joint":    4.0,
            "right_shoulder_pitch_joint": 15.0,
            "right_shoulder_roll_joint":  15.0,
            "right_shoulder_yaw_joint":   15.0,
            "right_elbow_joint":          15.0,
            "right_wrist_yaw_joint":       6.0,
            "right_wrist_roll_joint":      6.0,
            "right_wrist_pitch_joint":     6.0,
        }

    
        # Rimuovo teleoperation
        # Pink IK e l'action space task-space restano intatti (in standby:
        # deciderai se sostituirli in base a SDK low-level vs high-level)
        if hasattr(self, "teleop_devices"):
            self.teleop_devices = None

        # --- 1. SCRIVANIA — sostituisce il "packing_table" upstream ---
        # Convertita con --collision-approximation none: è SOLO grafica.
        # Il collider reale lo fornisce il desk_top acubo invisibile sotto.
        self.scene.packing_table.spawn.usd_path = f"{DATA_DIR}/Props/Scrivania/scrivania_70_MeshSimplification.usd" #f"{DATA_DIR}/Props/Scrivania/scrivania_70.usd"
        self.scene.packing_table.init_state.pos = (0.72, 0.35, 0.0)
        # Ruoto la scrivania di 90° per allinearla al robot.
        # Isaac si aspetta una quaternion (w, x, y, z), non un angolo Euler.
        self.scene.packing_table.init_state.rot = (0.7071068, 0.0, 0.0, 0.7071068)

        self.scene.packing_table.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.0, 0.0, 0.0),  # nero
        )   
        # Piano fisico invisibile — collider statico per oggetto e contenitore.
        # PhysX tratta qualsiasi prim senza RigidBodyAPI come geometria statica.
        # Dimensioni scelte per stare completamente davanti al robot (root y=0):
        # depth=0.60 centrata a y=0.45 -> piano da y=0.15 a y=0.75.
        # pos.z è il CENTRO del cubo: per avere il TOP a DESK_TOP_Z si
        # sottrae metà spessore.
        self.scene.desk_top = AssetBaseCfg(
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

        # --- 2. OGGETTO DA AFFERRARE — sostituisce lo steering_wheel upstream ---
        # Dinamico, collider già nell'USD (convexDecomposition da convert_mesh,
        # con --mass e --make-instanceable). NIENTE scale qui: l'STL è già
        # stato corretto a monte, lo spawn.scale resta a default (1,1,1) —
        # non serve impostarlo esplicitamente.
        # Bottom appoggiato sul top del piano con gap anti-jitter.
        self.scene.object.spawn.usd_path = f"{DATA_DIR}/Props/Oggetto/oggetto_.usd"
        self.scene.object.init_state.pos = (
            -0.25,
            0.45,
            DESK_TOP_Z+0.02,
        )
        
        self.scene.object.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.26, 0.29, 0.30),  # grigio scuro
        )   

        # Debug: verifica path risolti (rimuovi quando la scena è stabile)
        """print("SCRIVANIA:", self.scene.packing_table.spawn.usd_path)
        print("  exists:", os.path.exists(self.scene.packing_table.spawn.usd_path))
        print("OGGETTO:", self.scene.object.spawn.usd_path)
        print("  exists:", os.path.exists(self.scene.object.spawn.usd_path))"""

        # --- 3. CONTENITORE — asset nuovo (upstream non ce l'ha) ---
        # In standby: riattivalo dopo aver convertito il mesh con
        # --collision-approximation convexDecomposition (NON convexHull,
        # altrimenti perdi la cavità interna) + --make-instanceable.
        # NB: questo deve essere un RigidObjectCfg (asset da SPAWNARE),
        # non un SceneEntityCfg (quello serve solo per RIFERIRSI ad asset
        # già esistenti nella scena, es. nei reward/observation terms).
        #
        
        self.scene.container = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Container",
            spawn=sim_utils.UsdFileCfg(
                #usd_path=f"{DATA_DIR}/Props/ScatolaCartone/scatolacartone.usd",
                usd_path=f"{DATA_DIR}/Props/ScatolaCartone_2/scatolacartone_2.usd",
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.20, 0.45, DESK_TOP_Z),
            ),
        )
        
        self.scene.container.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color= (0.71, 0.57, 0.42) #(0.65, 0.53, 0.33),  # marrone chiaro
        )   

        # --- 4. CAMERA D435i frontale + depth ---
        # Non modificare prim_path, convention="ros" né rot_offset della preset:
        # sono tarati sul link camera dell'articulation G1_INSPIRE_FTP_CFG.
        front_cam = CameraPresets.g1_front_camera()
        front_cam.data_types = ["rgb", "distance_to_image_plane"]
        self.scene.front_cam = front_cam

        # --- 5. FIXED BASE (upper-body only training) ---
        # Commentata per ora: prima verifica la scena stabile con la base
        # libera upstream, POI riattiva quando confermi che fix_root_link è
        # il nome giusto sulla tua build (altrimenti fallback rigid_props
        # .kinematic_enabled, vedi nota sotto).
        #
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        # # Se AttributeError sul tuo build, usa invece:
        # # self.scene.robot.spawn.rigid_props.kinematic_enabled = True
        
        # --- 5b. ACTION SPACE: solo braccio sx + mano sx (braccio dx fermo) ---
        #self.actions.arm_action.joint_names = [
        #    "lesft_shoulder_.*", "left_elbow_.*", "left_wrist_.*",
        #    # mano sx Inspire (adatta ai nomi reali):
        #    "left_hand_.*",
        #]
        # Il braccio dx non appare → l'agente non lo controlla
        # Tienilo fermo al default pose con alta stiffness nell'actuator cfg
        # Stiffness altissima sul braccio/mano dx → si comporta come rigido
        #elf.scene.robot.actuators["right_arm"].stiffness = 1000.0
        #self.scene.robot.actuators["right_arm"].damping = 200.0
        
        # --- 5b. STIFFNESS ALTA su braccia e mani per tenere fermo il lato dx ---
        # L'action space resta 38 (upstream). Nel loop di training si masschera
        # a 0 la parte dx dell'action vector. Qui aumenti stiffness/damping
        # di TUTTE le braccia e mani in modo che il lato dx resista a
        # eventuali comandi residui.
        
        # --- 6. CONTACT SENSOR sui polpastrelli (in standby) ---
        # Riattiva dopo aver verificato i nomi reali con
        # `print(env.scene["robot"].body_names)` a runtime.
        #
        # self.scene.fingertip_contacts = ContactSensorCfg(
        #     prim_path="{ENV_REGEX_NS}/Robot/.*(index_intermediate|middle_intermediate|pinky_intermediate|ring_intermediate|thumb_distal)_link",
        #     update_period=0.0,
        #     history_length=3,
        #     track_air_time=False,
        # )
        # Mano SINISTRA (task unimanuale al momento)
        
        for finger in FINGER_TIP_LINKS:
            setattr(self.scene, f"contact_{finger}", ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger}",
                update_period=0.0,
                history_length=3,
                track_air_time=False,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                debug_vis=True,
            ))
        print("[POST-INIT] right_elbow target:", self.scene.robot.init_state.joint_pos["right_elbow_joint"]) 
        print("RIGHT ELBOW in joint_pos:", self.scene.robot.init_state.joint_pos.get("right_elbow_joint"))
        print("=== ACTIONS FINALI ===")
        for name, term in self.actions.__dict__.items():
            if term is None or name.startswith("_"):
                continue
            joint_names = getattr(term, "joint_names", None)
            print(f"{name}: {type(term).__name__}  joint_names={joint_names}")



