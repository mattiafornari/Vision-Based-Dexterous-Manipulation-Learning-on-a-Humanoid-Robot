"""
udp_receiver_demo_retargeting.py
Teleoperazione mano G1 Inspire — retargeting geometrico veloce.
"""
import os
import sys
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

sim_config = {"headless": False}
if "--enable_cameras" in sys.argv:
    sim_config["enable_cameras"] = False
    sys.argv.remove("--enable_cameras")

from isaacsim import SimulationApp
simulation_app = SimulationApp(sim_config)

import carb.settings
settings = carb.settings.get_settings()
cloud_root = settings.get("/persistent/isaac/asset_root/cloud")
if cloud_root is None or str(cloud_root).startswith("None"):
    default_root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
    settings.set("/persistent/isaac/asset_root/cloud", default_root)

import torch
import numpy as np
import socket
import json
from collections import OrderedDict

from isaaclab.envs import ManagerBasedRLEnv
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_demo_env_cfg import (
    PickPlaceG1InspireFTPDemoEnvCfg,
)

HOST = "0.0.0.0"
PORT = 5005

def decode_hand_pose(data_bytes):
    plain_dict = json.loads(data_bytes.decode('utf-8'))
    return OrderedDict({k: np.array(v, dtype=np.float32) for k, v in plain_dict.items()})

def angle_between(v1, v2):
    v1_u = v1 / (np.linalg.norm(v1) + 1e-8)
    v2_u = v2 / (np.linalg.norm(v2) + 1e-8)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

class JointFilter:
    def __init__(self, alpha=0.7, deadzone=0.02):
        self.alpha = alpha
        self.deadzone = deadzone
        self.state = {}
    
    def __call__(self, name, value):
        if name not in self.state:
            self.state[name] = value
            return value
        diff = abs(value - self.state[name])
        if diff < self.deadzone:
            return self.state[name]
        self.state[name] = self.alpha * value + (1 - self.alpha) * self.state[name]
        return self.state[name]

def compute_angles(hand_pose, jf):
    def p(k):
        return hand_pose[k][:3]
    
    angles = {}
    
    # --- 4 dita (invarianti per rotazione, niente quaternione) ---
    for finger, (prox, inter) in {
        "index": ("L_index_proximal_joint", "L_index_intermediate_joint"),
        "middle": ("L_middle_proximal_joint", "L_middle_intermediate_joint"),
        "ring": ("L_ring_proximal_joint", "L_ring_intermediate_joint"),
        "little": ("L_pinky_proximal_joint", "L_pinky_intermediate_joint"),
    }.items():
        m = p(f"{finger}_metacarpal")
        pr = p(f"{finger}_proximal")
        i = p(f"{finger}_intermediate")
        d = p(f"{finger}_distal")
        
        a1 = angle_between(pr - m, i - pr)
        a2 = angle_between(i - pr, d - i)
        
        angles[prox] = jf(prox, float(np.clip(a1 * 1.3, 0.0, 1.8)))
        angles[inter] = jf(inter, float(np.clip(a2 * 1.3, 0.0, 1.8)))
    
    # --- Pollice ---
    tmc = p("thumb_metacarpal")
    tp  = p("thumb_proximal")
    td  = p("thumb_distal")
    tt  = p("thumb_tip")
    imc = p("index_metacarpal")
    wrist = p("wrist")
    mid_mc = p("middle_metacarpal")
    
    v1 = tp - tmc
    v2 = td - tp
    v3 = tt - td
    
    angles["L_thumb_proximal_pitch_joint"] = jf("L_thumb_proximal_pitch_joint", float(np.clip(angle_between(v1, v2) * 1.2, 0.0, 1.5)))
    ti = angle_between(v2, v3)
    angles["L_thumb_intermediate_joint"] = jf("L_thumb_intermediate_joint", float(np.clip(ti * 1.2, 0.0, 1.5)))
    angles["L_thumb_distal_joint"] = jf("L_thumb_distal_joint", float(np.clip(ti * 0.8, 0.0, 1.5)))
    
    # Thumb yaw: piano mano da vettori ossei (stabile, niente quaternione)
    n = np.cross(mid_mc - wrist, imc - wrist)
    n = n / (np.linalg.norm(n) + 1e-8)
    v_thumb = tmc - wrist
    v_index = imc - wrist
    t_proj = v_thumb - np.dot(v_thumb, n) * n
    i_proj = v_index - np.dot(v_index, n) * n
    if np.linalg.norm(t_proj) > 1e-6 and np.linalg.norm(i_proj) > 1e-6:
        yaw = angle_between(t_proj, i_proj)
    else:
        yaw = 0.3
    angles["L_thumb_proximal_yaw_joint"] = jf("L_thumb_proximal_yaw_joint", float(np.clip((yaw - 0.25) * 2.2, 0.0, 1.5)))
    
    return angles

def main():
    print("Creating env...")
    env_cfg = PickPlaceG1InspireFTPDemoEnvCfg()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    device = env.device
    num_actions = env.action_manager.total_action_dim
    
    hand_term = env.action_manager.get_term("hand_action")
    action_names = hand_term._joint_names
    
    robot = env.scene["robot"]
    left_names = [n for n in action_names if n.startswith("L_")]
    left_idx = [robot.joint_names.index(n) for n in left_names]
    
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((HOST, PORT))
    sock.setblocking(False)
    
    jf = JointFilter(alpha=0.7, deadzone=0.02)  # molto più reattivo
    obs, info = env.reset()
    frame = 0
    
    while simulation_app.is_running():
        action = torch.zeros(1, num_actions, device=device)
        angles = None
        
        try:
            data, _ = sock.recvfrom(65535)
            hand_pose = decode_hand_pose(data)
            angles = compute_angles(hand_pose, jf)
        except BlockingIOError:
            pass
        except Exception as e:
            print(f"err: {e}")
        
        if angles:
            ha = np.zeros(24, dtype=np.float32)
            for i, n in enumerate(action_names):
                if n in angles:
                    ha[i] = angles[n]
            action[0, 10:34] = torch.from_numpy(ha).to(device=device, dtype=torch.float32)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if angles and frame % 60 == 0:
            target = robot.data.joint_pos_target[0, left_idx].cpu().numpy()
            print(f"F{frame}: " + " ".join([f"{n.split('_')[1][0]}{n.split('_')[2][0]}={target[i]:.2f}" for i,n in enumerate(left_names)]))
        
        if terminated.any() or truncated.any():
            obs, info = env.reset()
        frame += 1
    
    sock.close()
    simulation_app.close()

if __name__ == "__main__":
    main()