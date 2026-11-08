#!/usr/bin/env python3
"""
generate_seed_demos_v8_mimic.py — DiffIK + Wrist-Lock transport
============================================================================
Genera seed demonstrations usando il DifferentialIK built-in di Isaac Lab.

v6 rispetto a v5:
  - WRIST-LOCK durante transport/release: after il lift, i giunti del polso
    vengono congelati ai values "buoni" del lift. Il DiffIK muove
    spalla/gomito for the tracking di posizione, ma il polso NOT flippa.
  - Closed-loop EE position feedback (legge posa attuale ad ogni step)
  - Decomposizione di env.step() per iniettare l'override del polso
    TRA il calcolo DiffIK e lo step fisico.

Action space env: [ee_pose(7), hand(6)] = 13
Action space dataset: [arm_joints(7), hand(6)] = 13 (per Diffusion Policy)

Usage:
  ./isaaclab.sh -p scripts/generate_seed_demos_v6.py \
      --num-demos 10 --output-dir datasets/seed_demos \
      --num-envs 1 --enable_cameras --headless
"""

import argparse
import json
import os
import time
from dataclasses import dataclass

import h5py
import numpy as np
import torch

from isaaclab.app import AppLauncher

# ─── CLI ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Generate seed demos (DiffIK)")
parser.add_argument("--num-demos", type=int, default=10)
parser.add_argument("--output-dir", type=str, default="datasets/seed_demos")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-PickPlace-G1-InspireFTP-Mimic-v0",
    help=(
        "Gym task id da incapsulare in data.attrs['env_args'] (JSON). DEVE "
        "combaciare esattamente con il nome registrato per "
        "PickPlaceG1InspireFTPMimicEnvCfg, altrimenti annotate_demos.py/"
        "generate_dataset.py non riusciranno a risolvere l'env corretto a "
        "partire da questo file."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ─── Post-launch imports ────────────────────────────────────────────────────
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

# ⚠️  Update this import to the env cfg v2 path
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_demo_env_cfg_scripted import (
    DESK_TOP_Z,
    DATA_DIR,
    PickPlaceG1InspireFTPDemoEnvCfg,
)


# =============================================================================
# FRAME CONVERSION: World ↔ Robot Root
# =============================================================================
# Robot base: pos=(0, 0, 0.793), rot=90° Z → quat=(0.707, 0, 0, 0.707)
# R_z(90°) = [[0,-1,0],[1,0,0],[0,0,1]]
# R_z(90°)^T = [[0,1,0],[-1,0,0],[0,0,1]]
#
# world_to_root: p_root = R^T @ (p_world - t_base)
#   root_x = world_y
#   root_y = -world_x
#   root_z = world_z - 0.793

BASE_POS = np.array([0.0, 0.0, 0.793])
# Quaternion del root: (w,x,y,z) = (0.707, 0, 0, 0.707)
# Inverso: (0.707, 0, 0, -0.707)
BASE_QUAT_INV_WXYZ = np.array([0.7071068, 0.0, 0.0, -0.7071068])


def world_to_root_pos(pos_world: np.ndarray) -> np.ndarray:
    """Converti posizione da world frame a robot root frame."""
    wx, wy, wz = pos_world
    return np.array([wy, -wx, wz - 0.793], dtype=np.float32)


def quat_multiply(q1, q2):
    """Quaternion multiplication. q = (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float32)


def world_to_root_quat(quat_world_wxyz: np.ndarray) -> np.ndarray:
    """Converti quaternion da world frame a robot root frame."""
    return quat_multiply(BASE_QUAT_INV_WXYZ, quat_world_wxyz)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical Linear Interpolation tra due quaternioni.

    Args:
        q0: quaternione di partenza (w, x, y, z), NOT necessariamente normalizzato
        q1: quaternione di arrivo   (w, x, y, z)
        t:  parametro di interpolazione in [0, 1]

    Returns:
        Quaternione interpolato, normalizzato, float32.
        Segue sempre il cammino more corto on the sfera unitaria.
    """
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)

    dot = float(np.dot(q0, q1))

    # Shortest path: se il prodotto scalare is negativo, inverti q1
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    # Quaternioni quasi identici → lerp + normalizzazione (evita divisione per ~0)
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return (result / np.linalg.norm(result)).astype(np.float32)

    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))   # angolo totale
    theta = theta_0 * t                              # angolo parziale
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0

    result = s0 * q0 + s1 * q1
    return (result / np.linalg.norm(result)).astype(np.float32)


# =============================================================================
# INITIAL STATE — cattura/serializzazione di env.scene.get_state(is_relative=True)
# =============================================================================
# Formato atteso (vedi isaaclab.scene.InteractiveScene.get_state):
#   {
#     "articulation": {"<name>": {"root_pose", "root_velocity",
#                                  "joint_position", "joint_velocity"}},
#     "rigid_object": {"<name>": {"root_pose", "root_velocity"}},
#   }
# this is esattamente il formato che annotate_demos.py / generate_dataset.py
# si aspettano below data/demo_N/initial_state/... per poter fare un reset
# esatto of the scena previously del replay of the azioni registrate.

def capture_initial_state_np(env) -> dict:
    """Cattura lo stato scena corrente (env singolo, num_envs=1) come numpy.

    IMPORTANTE: mantiene la dimensione env (shape (1, ...) NOT (...,)).
    env.reset_to() / InteractiveScene.reset_to() indicizzano lo stato con
    root_pose[:, :3] += env_origins[env_ids] — si aspettano un tensore 2D
    with the dimensione batch, also per un only env. NOT fare x[0] here:
    a differenza di actions/obs (che togliamo di dimensione a hand step per
    step), initial_state va tenuto in the forma "raw" restituita da
    scene.get_state().
    """
    state = env.scene.get_state(is_relative=True)

    def _to_np(x):
        if isinstance(x, dict):
            return {k: _to_np(v) for k, v in x.items()}
        return x.detach().cpu().numpy()

    return _to_np(state)


def write_state_tree(h5_group, state_dict: dict):
    """Scrive ricorsivamente un dict annidato di array numpy in un gruppo HDF5."""
    for key, value in state_dict.items():
        if isinstance(value, dict):
            sub_grp = h5_group.create_group(key)
            write_state_tree(sub_grp, value)
        else:
            h5_group.create_dataset(key, data=value)


# =============================================================================
# GRASP CONFIGURATION — Inspire RH56DFTP
# =============================================================================
# alpha 0.00 / 0.25 / 1.00 on the retta del teacher
HAND_OPEN      = np.array([0.000, 0.000, 0.000, 0.000, -0.090, 0.025], dtype=np.float32)
HAND_PRE_SHAPE = np.array([0.404, 0.404, 0.404, 0.404,  0.255, 0.141], dtype=np.float32)
HAND_CLOSED    = np.array([1.615, 1.615, 1.615, 1.615,  1.290, 0.490], dtype=np.float32)


# =============================================================================
# SUBTASK DEFINITIONS
# =============================================================================
SUBTASK_REACH = 0
SUBTASK_GRASP = 1
SUBTASK_LIFT = 2
SUBTASK_TRANSPORT = 3
SUBTASK_RELEASE = 4
SUBTASK_NAMES = ["reach", "grasp", "lift", "transport", "release"]


# =============================================================================
# ARM JOINT NAMES (per leggere joint positions dall'env)
# =============================================================================
ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
]

# Indici dei giunti del polso dentro ARM_JOINT_NAMES (4,5,6)
WRIST_JOINT_NAMES = ARM_JOINT_NAMES[4:]   # yaw, roll, pitch
WRIST_IDX_IN_ARM = [4, 5, 6]

HAND_JOINT_NAMES = [
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_pinky_proximal_joint",
    "L_ring_proximal_joint",
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
]


# =============================================================================
# WAYPOINT POLICY
# =============================================================================
@dataclass
class WaypointConfig:
    pre_grasp_height: float = 0.12
    approach_height: float = 0.01
    """lift_height: float = 0.18
    transport_height: float = 0.20"""
    lift_height: float = 0.35       # era 0.18
    transport_height: float = 0.45  # era 0.20
    release_height: float = 0.3

    # Palm-down orientation in WORLD frame (w,x,y,z).
    # from the diagnostica: (0, 0.707, 0.707, 0) → Z-axis DOWN ✓
    grasp_quat_world: tuple = (0.47424233, 0.18915595, 0.83357406, 0.21087621) #(0.0, 0.0, 0.0, 0.0)
    # grasp_quat_world: tuple = (0.707, -0.707, 0.0, 0.0)

    # Orientamento per transport/release — polso more disteso
    # Prova come punto di partenza un palm-down "puro"
    # transport_quat_world: tuple = (0.0, 0.707, 0.707, 0.0) # palmo guarda di lato rivolto verso sx
    #transport_quat_world = (0.0, 1.0, 0.0, 0.0) #180° attorno a X - palmo frontale a dx
    # transport_quat_world = (0.0, 0.0, 1.0, 0.0) #180° attorno a Y - palmo verso di me
    # transport_quat_world = (0.0, 0.0, 0.0, 1.0) # 180° attorno a Z - palmo frontale a sx
    transport_quat_world = (0.5, 0.5, 0.5, 0.5) # ruotato -90° in Z -> palm-down perfetto
    # transport_quat_world = (0.707, 0.0, 0.707, 0.0) #può essere un opzione ma bisogna alzare z leggermente

    # Steps per fase (~50Hz control)
    reach_steps: int = 80
    approach_steps: int = 40
    grasp_steps: int = 80 #30
    lift_steps: int = 50 #50
    transport_steps: int = 60
    release_steps: int = 25
    retract_steps: int = 40


def compute_waypoints(
    object_pos: np.ndarray,
    container_pos: np.ndarray,
    cfg: WaypointConfig,
) -> list[dict]:
    """Computa waypoint EE in ROBOT ROOT FRAME for the DiffIK.

    Il DiffIK di Isaac Lab aspetta target in root frame.
    Le posizioni vengono convertite da world a root internamente.
    """
    quat_grasp_root = world_to_root_quat(np.array(cfg.grasp_quat_world, dtype=np.float32))
    quat_transport_root = world_to_root_quat(np.array(cfg.transport_quat_world, dtype=np.float32))

    ox, oy, oz = object_pos  # world frame
    cx, cy, cz = container_pos  # world frame
    cx = cx + 0.25
    cy = cy + 0.20

    def wp(pos_world, hand, steps, subtask, quat_root):
        return {
            "ee_pos_root": world_to_root_pos(pos_world),
            "ee_quat_root": quat_root,
            "hand": hand,
            "steps": steps,
            "subtask": subtask,
            "ee_pos_world": np.array(pos_world, dtype=np.float32),  # per debug
        }


    return [
        wp([ox, oy, oz + cfg.pre_grasp_height], HAND_PRE_SHAPE, cfg.reach_steps, SUBTASK_REACH, quat_grasp_root),
        wp([ox, oy, oz + cfg.approach_height],   HAND_PRE_SHAPE, cfg.approach_steps, SUBTASK_REACH, quat_grasp_root),
        wp([ox, oy, oz + cfg.approach_height],   HAND_CLOSED,    cfg.grasp_steps, SUBTASK_GRASP, quat_grasp_root),
       # wp([ox, oy, oz + cfg.approach_height], HAND_CLOSED, 20, SUBTASK_GRASP, quat_grasp_root),  # new: hold
        wp([ox, oy, DESK_TOP_Z + cfg.lift_height], HAND_CLOSED,  cfg.lift_steps, SUBTASK_LIFT, quat_transport_root),  # transizione here
        # new: forzo a salire per "scavalcare" la scrivania
        wp([ox, oy, DESK_TOP_Z + 0.45], HAND_CLOSED, 40, SUBTASK_TRANSPORT, quat_transport_root),
        wp([cx, cy, DESK_TOP_Z + cfg.transport_height], HAND_CLOSED, cfg.transport_steps, SUBTASK_TRANSPORT, quat_transport_root),
        wp([cx, cy, cz + cfg.release_height],    HAND_OPEN,      cfg.release_steps, SUBTASK_RELEASE, quat_transport_root),
        wp([cx, cy, DESK_TOP_Z + cfg.transport_height], HAND_OPEN, cfg.retract_steps, SUBTASK_RELEASE, quat_transport_root),
    ]

    
    # quat_world = np.array(cfg.grasp_quat_world, dtype=np.float32)
    # quat_root = world_to_root_quat(quat_world)

    # ox, oy, oz = object_pos  # world frame
    # cx, cy, cz = container_pos  # world frame
    # cx = cx + 0.20
    # cy = cy + 0.15

    # def wp(pos_world, hand, steps, subtask):
    #     return {
    #         "ee_pos_root": world_to_root_pos(pos_world),
    #         "ee_quat_root": quat_root,
    #         "hand": hand,
    #         "steps": steps,
    #         "subtask": subtask,
    #         "ee_pos_world": np.array(pos_world, dtype=np.float32),  # per debug
    #     }

    # return [
    #     wp([ox, oy, oz + cfg.pre_grasp_height], HAND_PRE_SHAPE, cfg.reach_steps, SUBTASK_REACH),
    #     wp([ox, oy, oz + cfg.approach_height], HAND_PRE_SHAPE, cfg.approach_steps, SUBTASK_REACH),
    #     wp([ox, oy, oz + cfg.approach_height], HAND_CLOSED, cfg.grasp_steps, SUBTASK_GRASP),
    #     wp([ox, oy, DESK_TOP_Z + cfg.lift_height], HAND_CLOSED, cfg.lift_steps, SUBTASK_LIFT),
    #     wp([cx, cy, DESK_TOP_Z + cfg.transport_height], HAND_CLOSED, cfg.transport_steps, SUBTASK_TRANSPORT),
    #     wp([cx, cy, cz + cfg.release_height], HAND_OPEN, cfg.release_steps, SUBTASK_RELEASE),
    #     wp([cx, cy, DESK_TOP_Z + cfg.transport_height], HAND_OPEN, cfg.retract_steps, SUBTASK_RELEASE),
    # ]


# =============================================================================
# DATASET RECORDER (HDF5)
# =============================================================================
class DatasetRecorder:

    def __init__(self, output_dir: str, env_name: str):
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(output_dir, f"seed_demos_{timestamp}.hdf5")
        self.h5 = h5py.File(self.filepath, "w")
        data_grp = self.h5.create_group("data")
        # Richiesto da annotate_demos.py/generate_dataset.py (HDF5DatasetFileHandler
        # .get_env_name()) per risolvere quale MimicEnvCfg istanziare a partire da
        # this file. NOT is un attr "env_name" diretto: is una stringa JSON "env_args"
        # con lo stesso formato prodotto da ManagerBasedRLMimicEnv.serialize()
        # (dict(env_name=..., type=2, env_kwargs=dict())) — convenzione stile robomimic.
        env_args = json.dumps({"env_name": env_name, "type": 2, "env_kwargs": {}})
        data_grp.attrs["env_args"] = env_args
        meta = self.h5.create_group("metadata")
        meta.attrs["subtask_names"] = SUBTASK_NAMES
        meta.attrs["desk_top_z"] = DESK_TOP_Z
        self.demo_count = 0
        self._pending_initial_state = None
        print(f"[Recorder] Saving to: {self.filepath}")
        print(f"[Recorder] data.attrs['env_args']: {env_args}")

    def start_demo(self, initial_state: dict | None = None):
        self._buf = {k: [] for k in [
            "actions", "joint_actions", "joint_pos", "ee_pos", "ee_quat",
            "object_pos", "object_quat", "rgb", "depth",
            "hand_joints", "subtask_labels",
        ]}
        # Bufferizzato here, scritto su disco in save_demo() (il gruppo
        # HDF5 of the demo NOT esiste ancora finché NOT chiamiamo save_demo).
        self._pending_initial_state = initial_state

    def record_step(self, action, joint_action, joint_pos, ee_pos, ee_quat,
                     object_pos, object_quat, rgb, depth, hand_joints, subtask):
        self._buf["actions"].append(action)
        self._buf["joint_actions"].append(joint_action)
        self._buf["joint_pos"].append(joint_pos)
        self._buf["ee_pos"].append(ee_pos)
        self._buf["ee_quat"].append(ee_quat)
        self._buf["object_pos"].append(object_pos)
        self._buf["object_quat"].append(object_quat)
        self._buf["rgb"].append(rgb)
        self._buf["depth"].append(depth)
        self._buf["hand_joints"].append(hand_joints)
        self._buf["subtask_labels"].append(subtask)

    def save_demo(self, success: bool):
        grp = self.h5.create_group(f"data/demo_{self.demo_count}")

        # ── initial_state: OBBLIGATORIO for the replay in annotate_demos.py ──
        if self._pending_initial_state is None:
            raise RuntimeError(
                "Nessun initial_state bufferizzato: start_demo() deve essere "
                "chiamato con initial_state=capture_initial_state_np(env) "
                "SUBITO dopo env.reset(), prima di eseguire i waypoint."
            )
        state_grp = grp.create_group("initial_state")
        write_state_tree(state_grp, self._pending_initial_state)

        grp.create_dataset("actions", data=np.stack(self._buf["actions"]))
        grp.create_dataset("joint_actions", data=np.stack(self._buf["joint_actions"]))
        grp.create_dataset("subtask_labels", data=np.array(self._buf["subtask_labels"], dtype=np.int32))
        grp.attrs["success"] = success
        grp.attrs["num_steps"] = len(self._buf["actions"])

        obs = grp.create_group("obs")
        obs.create_dataset("joint_pos", data=np.stack(self._buf["joint_pos"]))
        obs.create_dataset("ee_pos", data=np.stack(self._buf["ee_pos"]))
        obs.create_dataset("ee_quat", data=np.stack(self._buf["ee_quat"]))
        obs.create_dataset("object_pos", data=np.stack(self._buf["object_pos"]))
        obs.create_dataset("object_quat", data=np.stack(self._buf["object_quat"]))
        obs.create_dataset("hand_joints", data=np.stack(self._buf["hand_joints"]))
        obs.create_dataset(
            "rgb", data=np.stack(self._buf["rgb"]),
            chunks=(1, *self._buf["rgb"][0].shape),
            compression="gzip", compression_opts=4,
        )
        obs.create_dataset(
            "depth", data=np.stack(self._buf["depth"]),
            chunks=(1, *self._buf["depth"][0].shape),
            compression="gzip", compression_opts=4,
        )

        self.demo_count += 1
        print(f"  [Recorder] Demo {self.demo_count - 1}: "
              f"{len(self._buf['actions'])} steps, success={success}")

    def close(self):
        self.h5["metadata"].attrs["num_demos"] = self.demo_count
        self.h5.close()
        print(f"[Recorder] {self.demo_count} demos → {self.filepath}")


# =============================================================================
# WRIST-LOCK STEP — decomposizione di env.step() con override del polso
# =============================================================================
def step_with_wrist_lock(
    env,
    action_tensor: torch.Tensor,
    wrist_lock_values: torch.Tensor,
    wrist_joint_ids: torch.Tensor,
):
    """Esegue un env step con DiffIK per spalla/gomito, ma BLOCCA il polso.

    Flusso:
      1. action_manager.process_action() — imposta il target EE in the DiffIK
      2. Per ogni decimation sub-step:
         a. action_manager.apply_action() — il DiffIK calcola joint targets
         b. OVERRIDE: sovrascrive i target dei giunti polso con i values congelati
         c. scene.write_data_to_sim() + sim.step()
      3. scene.update()

    Il DiffIK continua a gestire la posizione EE (spalla/gomito si muovono),
    ma il polso rimane in the configuration "buona" del lift.
    """
    # 1. Invia il target EE al DiffIK
    env.action_manager.process_action(action_tensor)

    # 2. Decimation loop con override
    robot = env.scene["robot"]
    for _ in range(env.cfg.decimation):
        # 2a. DiffIK calcola i joint targets (all, incluso polso)
        env.action_manager.apply_action()

        # 2b. OVERRIDE polso → values congelati
        robot.set_joint_position_target(
            wrist_lock_values,          # shape (1, 3)
            joint_ids=wrist_joint_ids,  # indici dei 3 giunti polso
        )

        # 2c. Scrivi e simula
        env.scene.write_data_to_sim()
        env.sim.step(render=False)

    # 3. Render + update
    if env.sim.has_gui() or env.sim.has_rtx_sensors():
        env.sim.render()
    env.scene.update(env.physics_dt * env.cfg.decimation)

    # 4. Update contatori interni dell'env
    env.common_step_counter += 1
    env.episode_length_buf += 1


# =============================================================================
# UTILITY
# =============================================================================
def extract_obs(env) -> dict:
    obs_dict = env.observation_manager.compute()["policy"]
    cam = env.scene["front_cam"]
    return {
        "joint_pos": obs_dict["robot_joint_pos"][0].cpu().numpy(),
        "ee_pos": obs_dict["left_eef_pos"][0].cpu().numpy(),
        "ee_quat": obs_dict["left_eef_quat"][0].cpu().numpy(),
        "object_pos": obs_dict["object_pos"][0].cpu().numpy(),
        "object_quat": obs_dict["object_rot"][0].cpu().numpy(),
        "rgb": cam.data.output["rgb"][0].cpu().numpy().astype(np.uint8),
        "depth": cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy(),
    }


def read_arm_joints(env) -> np.ndarray:
    robot = env.scene["robot"]
    q_all = robot.data.joint_pos[0].cpu().numpy()
    indices = [robot.data.joint_names.index(n) for n in ARM_JOINT_NAMES]
    return q_all[indices].astype(np.float32)


def read_ee_pose_root(env) -> tuple[np.ndarray, np.ndarray]:
    """Leggi EE pose corrente in ROOT frame (per confronto con target DiffIK)."""
    obs = env.observation_manager.compute()["policy"]
    ee_pos_w = obs["left_eef_pos"][0].cpu().numpy()
    ee_quat_w = obs["left_eef_quat"][0].cpu().numpy()
    return world_to_root_pos(ee_pos_w), world_to_root_quat(ee_quat_w)


# =============================================================================
# MAIN
# =============================================================================
def main():
    env_cfg = PickPlaceG1InspireFTPDemoEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRLEnv(cfg=env_cfg)

    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(list(env.scene["robot"].data.joint_names),
          open(os.path.join(args.output_dir, "joint_names.json"), "w"))

    recorder = DatasetRecorder(args.output_dir, env_name=args.task)
    container_pos = np.array([-0.04, 0.31, DESK_TOP_Z], dtype=np.float64)
    recorder.h5["metadata"].attrs["container_pos"] = container_pos
    wp_cfg = WaypointConfig()

    # ── Diagnostica initial ──
    obs, _ = env.reset()
    init_obs = extract_obs(env)
    ee_pos_root, ee_quat_root = read_ee_pose_root(env)

    print(f"\n{'='*60}")
    print(f"DIAGNOSTIC v2 (DiffIK)")
    print(f"{'='*60}")
    print(f"EE world pos:  {init_obs['ee_pos']}")
    print(f"EE world quat: {init_obs['ee_quat']}")
    print(f"EE root pos:   {ee_pos_root}")
    print(f"EE root quat:  {ee_quat_root}")
    print(f"Grasp quat (world): {wp_cfg.grasp_quat_world}")
    grasp_quat_root = world_to_root_quat(np.array(wp_cfg.grasp_quat_world, dtype=np.float32))
    print(f"Grasp quat (root):  {grasp_quat_root}")
    print(f"Object pos:  {init_obs['object_pos']}")
    print(f"{'='*60}\n")

    # ── Cache indici giunti polso (per wrist-lock) ──
    robot = env.scene["robot"]
    _wrist_ids = [robot.data.joint_names.index(n) for n in WRIST_JOINT_NAMES]
    wrist_joint_ids_t = torch.tensor(_wrist_ids, device=env.device)

    # ── Generation loop ──
    demos_generated = 0
    demos_attempted = 0

    while demos_generated < args.num_demos:
        demos_attempted += 1
        print(f"\n{'='*60}")
        print(f"Demo {demos_generated}/{args.num_demos} (attempt {demos_attempted})")
        print(f"{'='*60}")

        obs, info = env.reset()

        # ── Cattura stato scena previously di muovere qualunque waypoint ──
        # (fondamentale: object_pos è randomizzato ad ogni reset da
        # reset_root_state_uniform, therefore va congelato here esattamente
        # come si presenta in this demo, per permettere il replay esatto
        # in annotate_demos.py)
        initial_state_np = capture_initial_state_np(env)
        recorder.start_demo(initial_state=initial_state_np)

        init_obs = extract_obs(env)
        object_pos = init_obs["object_pos"]
        print(f"  Object pos: {object_pos}")

        # Computa waypoints (in root frame)
        waypoints = compute_waypoints(object_pos, container_pos, wp_cfg)

        # Stato EE corrente in root frame (per interpolazione)
        current_ee_pos_root, current_quat_root = read_ee_pose_root(env)
        current_hand = HAND_OPEN.copy()
        success = True

        # Wrist-lock: verrà settato alla fine del LIFT
        wrist_lock_np = None        # np array (3,)
        wrist_lock_t = None         # torch tensor (1, 3) on device
        use_wrist_lock = False

        for wp_idx, wp in enumerate(waypoints):
            target_pos_root = wp["ee_pos_root"]
            target_quat_root = wp["ee_quat_root"]
            target_hand = wp["hand"]
            subtask = wp["subtask"]
            n_steps = wp["steps"]

            print(f"  WP {wp_idx} ({SUBTASK_NAMES[subtask]}): "
                  f"{n_steps} steps, world={wp['ee_pos_world']}"
                  f"{' [WRIST-LOCK]' if use_wrist_lock else ''}")

            for step in range(n_steps):
                alpha = (step + 1) / n_steps

                # ── Closed-loop: leggi posa EE ATTUALE all'inizio del waypoint ──
                if step == 0:
                    actual_ee_pos_root, actual_ee_quat_root = read_ee_pose_root(env)
                    step_start_pos = actual_ee_pos_root.copy()
                    step_start_quat = actual_ee_quat_root.copy()

                # Interpola posizione (lineare)
                interp_pos = step_start_pos + alpha * (target_pos_root - step_start_pos)
                interp_hand = current_hand + alpha * (target_hand - current_hand)

                # Orientamento: SLERP only durante il LIFT (transizione grasp→transport).
                # Per all le altre fasi il target va comandato al 100% fin dal primo
                # step, so il DiffIK ha il massimo tempo per convergere (come v5).
                if subtask == SUBTASK_LIFT:
                    interp_quat = quat_slerp(step_start_quat, target_quat_root, alpha)
                else:
                    interp_quat = target_quat_root

                # Azione per DiffIK env: [pos(3), quat(4), hand(6)] = 13
                # arm_action = np.concatenate([interp_pos, interp_quat]).astype(np.float32)
                # action = np.concatenate([arm_action, interp_hand]).astype(np.float32)
                # action_tensor = torch.from_numpy(env_action).unsqueeze(0).to(env.device)

                # Azione per DiffIK env: [pos(3), quat(4), hand(6)] = 13
                env_action = np.concatenate(
                    [
                        interp_pos,
                        interp_quat,
                        interp_hand,
                    ]
                ).astype(np.float32)

                assert env_action.shape == (13,), (
                    f"env_action shape errata: {env_action.shape}"
                )

                action_tensor = (
                    torch.from_numpy(env_action)
                    .unsqueeze(0)
                    .to(device=env.device, dtype=torch.float32)
                )

                # ── Step: normale vs wrist-locked ──
                if use_wrist_lock:
                    step_with_wrist_lock(
                        env, action_tensor,
                        wrist_lock_t, wrist_joint_ids_t,
                    )
                else:
                    obs, _, terminated, truncated, info = env.step(action_tensor)

                # Osservazioni (world frame)
                step_obs = extract_obs(env)

                # for the dataset: registra JOINT POSITIONS come "azioni"
                arm_joints = read_arm_joints(env)
                recorded_action = np.concatenate([arm_joints, interp_hand]).astype(np.float32)

                # # Azione realmente inviata al DiffIK
                # env_action = np.concatenate(
                #     [interp_pos, interp_quat, interp_hand]
                # ).astype(np.float32)

                # Rappresentazione articolare for the Diffusion Policy
                joint_action = np.concatenate(
                    [arm_joints, interp_hand]
                ).astype(np.float32)

                recorder.record_step(
                    action=env_action,
                    joint_action=joint_action,
                    joint_pos=step_obs["joint_pos"],
                    ee_pos=step_obs["ee_pos"],
                    ee_quat=step_obs["ee_quat"],
                    object_pos=step_obs["object_pos"],
                    object_quat=step_obs["object_quat"],
                    rgb=step_obs["rgb"],
                    depth=step_obs["depth"],
                    hand_joints=interp_hand,
                    subtask=subtask,
                )

                # Debug
                if step == 0:
                    print(f"    EE target root: {interp_pos}")
                    print(f"    EE actual world: {step_obs['ee_pos']}")
                    print(f"    arm joints: {arm_joints}")
                    if use_wrist_lock:
                        print(f"    wrist LOCKED at: {wrist_lock_np}")

                # Check drop
                if step_obs["object_pos"][2] < 0.60:
                    print(f"  ⚠ Object dropped at WP {wp_idx}, step {step}")
                    success = False
                    break

            if not success:
                break

            # ── Post-waypoint: attiva wrist-lock after il LIFT ──
            if subtask == SUBTASK_LIFT and wrist_lock_np is None:
                q_arm = read_arm_joints(env)
                wrist_lock_np = q_arm[WRIST_IDX_IN_ARM].copy()
                wrist_lock_t = (
                    torch.from_numpy(wrist_lock_np)
                    .unsqueeze(0).float().to(env.device)
                )
                use_wrist_lock = True
                print(f"  ✦ WRIST-LOCK attivato: {wrist_lock_np}")

            # Update stato corrente per prossimo waypoint
            # (closed-loop: pos e quat reali vengono letti all'inizio del prossimo WP)
            current_ee_pos_root = target_pos_root.copy()
            current_quat_root = target_quat_root.copy()
            current_hand = target_hand.copy()

        recorder.save_demo(success=success)
        if success:
            demos_generated += 1
        else:
            print(f"  ✗ Demo fallita, retry...")

    recorder.close()
    env.close()
    simulation_app.close()

    print(f"\n✓ {demos_generated} demo generate in {args.output_dir}")
    print(f"  Tentativi: {demos_attempted}")


if __name__ == "__main__":
    main()