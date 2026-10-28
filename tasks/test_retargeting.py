import os
os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})  # False per vedere

import torch
import numpy as np
import socket
import pickle
from collections import OrderedDict

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_unitree_g1_inspire_hand_env_cfg import (
    PickPlaceG1InspireFTPEnvCfg,
)

# Crea l'ambiente
env_cfg = PickPlaceG1InspireFTPEnvCfg()
env = ManagerBasedRLEnv(cfg=env_cfg)

# Joint names della mano sinistra (12 joint)
LEFT_HAND_JOINTS = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
    "L_thumb_intermediate_joint",
    "L_thumb_distal_joint",
    "L_index_proximal_joint",
    "L_index_intermediate_joint",
    "L_middle_proximal_joint",
    "L_middle_intermediate_joint",
    "L_ring_proximal_joint",
    "L_ring_intermediate_joint",
    "L_pinky_proximal_joint",
    "L_pinky_intermediate_joint",
]

# Indici delle joint della mano sinistra nel robot
robot = env.scene["robot"]
left_hand_indices = [robot.data.joint_names.index(j) for j in LEFT_HAND_JOINTS]

# Socket UDP
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
sock.setblocking(False)

print("Ambiente pronto. In attesa di comandi UDP sulla porta 5005...")
print("Formato atteso: OrderedDict con chiavi 'L_<joint_name>' e valori float (radianti)")

# Reset
obs, info = env.reset()

while simulation_app.is_running():
    # Prova a ricevere dati UDP (non bloccante)
    try:
        data, addr = sock.recvfrom(65535)
        hand_cmd = pickle.loads(data)
        
        # hand_cmd è un dict/OrderedDict con valori per le joint
        if isinstance(hand_cmd, dict):
            # Estrai valori per la mano sinistra
            left_q = np.zeros(12)
            for i, jname in enumerate(LEFT_HAND_JOINTS):
                left_q[i] = hand_cmd.get(jname, 0.0)
            
            # Crea azione completa (braccia + mani)
            # L'azione del task ha shape: [left_arm_pos(3), left_arm_quat(4), 
            #                               right_arm_pos(3), right_arm_quat(4),
            #                               left_hand(12), right_hand(12)]
            # Per semplicità, mantieni pose default per braccia e mano destra
            action = torch.zeros(38)  # 3+4+3+4+12+12 = 38
            
            # Posizione default polsi (dall'idle_action del task)
            action[0:3] = torch.tensor([-0.1487, 0.2038, 1.0952])
            action[3:7] = torch.tensor([0.707, 0.0, 0.0, 0.707])
            action[7:10] = torch.tensor([0.1487, 0.2038, 1.0952])
            action[10:14] = torch.tensor([0.707, 0.0, 0.0, 0.707])
            
            # Mano sinistra (dall'indice 14)
            action[14:26] = torch.tensor(left_q, dtype=torch.float32)
            # Mano destra resta a 0
            
            # Step ambiente
            obs, reward, terminated, truncated, info = env.step(action.unsqueeze(0))
            
            print("Mano sinistra q:", np.round(left_q, 3))
            
    except BlockingIOError:
        pass  # Nessun dato disponibile
    
    # Render
    simulation_app.update()

sock.close()
simulation_app.close()