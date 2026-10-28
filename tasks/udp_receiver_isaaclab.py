"""
udp_receiver_isaaclab.py

Receive OpenXR hand poses via UDP and control G1 Inspire left hand
directly in IsaacLab -- NO dex-retargeting, NO Pink IK, NO URDF conversion.
"""
import pinocchio
import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import torch
import numpy as np
import socket
import pickle
from collections import OrderedDict

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # aggiunto ManagerBasedRLEnvCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.unitree import G1_INSPIRE_FTP_CFG

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
HOST = "0.0.0.0"
PORT = 5005

# Left hand joint names in IsaacLab (12 DOF)
LEFT_HAND_JOINTS = [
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

# Right arm joints (7 DOF) — kept static
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
]

# Waist joints (3 DOF)
WAIST_JOINTS = [
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
]

# Left arm joints (7 DOF)
LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
]

# All joints we control
ALL_JOINTS = WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + LEFT_HAND_JOINTS


# ------------------------------------------------------------------
# Scene
# ------------------------------------------------------------------
@configclass
class SimpleSceneCfg(InteractiveSceneCfg):
    """Minimal scene with G1 robot only."""

    robot: ArticulationCfg = G1_INSPIRE_FTP_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0, 0, 0.793),
            joint_pos={j: 0.0 for j in ALL_JOINTS},
            joint_vel={".*": 0.0},
        ),
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


# ------------------------------------------------------------------
# Actions
# ------------------------------------------------------------------
@configclass
class SimpleActionsCfg:
    """Direct joint position control for all joints."""

    joint_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=ALL_JOINTS,
        scale=1.0,
        use_default_offset=False,  # action IS absolute target
    )


@configclass
class SimpleObservationsCfg:
    """Empty observation manager for direct control."""

    pass


@configclass
class SimpleRewardsCfg:
    """Empty reward manager for direct control."""

    pass


@configclass
class SimpleTerminationsCfg:
    """Empty termination manager for direct control."""

    pass


# ------------------------------------------------------------------
# Events
# ------------------------------------------------------------------
@configclass
class SimpleEventsCfg:
    reset_all = EventTerm(func=lambda env, env_ids: None, mode="reset")


# ------------------------------------------------------------------
# Env Config
# ------------------------------------------------------------------
@configclass
class SimpleG1EnvCfg(ManagerBasedRLEnvCfg):  # <-- eredita da ManagerBasedRLEnvCfg
    scene: SimpleSceneCfg = SimpleSceneCfg(num_envs=1, env_spacing=2.5)
    actions: SimpleActionsCfg = SimpleActionsCfg()
    observations: SimpleObservationsCfg = SimpleObservationsCfg()
    rewards: SimpleRewardsCfg = SimpleRewardsCfg()
    terminations: SimpleTerminationsCfg = SimpleTerminationsCfg()
    events: SimpleEventsCfg = SimpleEventsCfg()

    def __post_init__(self):
        super().__post_init__()  # <-- chiama il post_init del parent
        self.decimation = 6
        self.episode_length_s = 20.0
        self.sim.dt = 1 / 120
        self.sim.render_interval = 2


# ------------------------------------------------------------------
# Geometry helpers (same as before)
# ------------------------------------------------------------------
def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = np.linalg.norm(v1) + 1e-8
    n2 = np.linalg.norm(v2) + 1e-8
    c = np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0)
    return float(np.arccos(c))


def openxr_to_inspire_left(hand_pose: OrderedDict) -> dict:
    """Convert OpenXR hand pose to Inspire left-hand joint angles (radians)."""
    angles = {}
    p = lambda name: hand_pose[name][:3].astype(np.float64)

    wrist = p("wrist")
    thumb_meta = p("thumb_metacarpal")
    thumb_prox = p("thumb_proximal")
    thumb_dist = p("thumb_distal")
    index_mcp = p("index_metacarpal")
    little_mcp = p("little_metacarpal")

    v_thumb = thumb_prox - wrist
    v_index = index_mcp - wrist
    v_little = little_mcp - wrist

    palm_normal = np.cross(v_index, v_little)
    pn = np.linalg.norm(palm_normal)
    palm_normal = palm_normal / pn if pn > 1e-8 else np.array([0.0, 0.0, 1.0])

    v_thumb_proj = v_thumb - np.dot(v_thumb, palm_normal) * palm_normal
    v_index_proj = v_index - np.dot(v_index, palm_normal) * palm_normal
    yaw = angle_between(v_thumb_proj, v_index_proj)
    if np.dot(np.cross(v_index_proj, v_thumb_proj), palm_normal) < 0:
        yaw = -yaw
    angles["L_thumb_proximal_yaw_joint"] = np.clip(yaw, -1.2, 1.2)

    angles["L_thumb_proximal_pitch_joint"] = angle_between(
        thumb_meta - wrist, thumb_prox - thumb_meta
    )
    angles["L_thumb_intermediate_joint"] = angle_between(
        thumb_prox - thumb_meta, thumb_dist - thumb_prox
    )
    angles["L_thumb_distal_joint"] = angles["L_thumb_intermediate_joint"] * 0.5

    for finger in ["index", "middle", "ring", "little"]:
        meta = p(f"{finger}_metacarpal")
        prox = p(f"{finger}_proximal")
        inter = p(f"{finger}_intermediate")
        dist = p(f"{finger}_distal")

        angles[f"L_{finger}_proximal_joint"] = angle_between(prox - meta, inter - prox)
        angles[f"L_{finger}_intermediate_joint"] = angle_between(inter - prox, dist - inter)

    return angles


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    print("Creating simple G1 environment...")
    env_cfg = SimpleG1EnvCfg()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    device = env.device
    print(f"Environment ready on {device}")

    # UDP socket (non-blocking)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((HOST, PORT))
    sock.setblocking(False)
    print(f"UDP receiver listening on {HOST}:{PORT}")

    # Default action: all zeros (neutral pose)
    action = torch.zeros(len(ALL_JOINTS), dtype=torch.float32, device=device)

    # Set right arm to extended pose
    right_arm_targets = {
        "right_shoulder_pitch_joint": 0.0,
        "right_shoulder_roll_joint": -0.1,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": -1.047,
        "right_wrist_yaw_joint": 0.0,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
    }
    for j_name, val in right_arm_targets.items():
        idx = ALL_JOINTS.index(j_name)
        action[idx] = val

    obs, info = env.reset()

    frame = 0
    while simulation_app.is_running():
        # ---- receive UDP ----
        try:
            data, addr = sock.recvfrom(65535)
            hand_pose = pickle.loads(data)

            if isinstance(hand_pose, OrderedDict):
                hand_angles = openxr_to_inspire_left(hand_pose)

                # Update left hand joints in action
                for j_name, val in hand_angles.items():
                    if j_name in ALL_JOINTS:
                        idx = ALL_JOINTS.index(j_name)
                        action[idx] = float(val)

                if frame % 30 == 0:
                    print("Left hand angles (rad):",
                          {k: round(v, 3) for k, v in hand_angles.items()})
            else:
                print("Warning: received non-OrderedDict data")

        except BlockingIOError:
            pass
        except Exception as e:
            print(f"UDP error: {e}")

        # ---- step simulation ----
        obs, reward, terminated, truncated, info = env.step(action.unsqueeze(0))

        if terminated.any() or truncated.any():
            print("Episode ended -> reset")
            obs, info = env.reset()

        frame += 1

    sock.close()
    simulation_app.close()
    print("Shutdown complete.")


if __name__ == "__main__":
    main()