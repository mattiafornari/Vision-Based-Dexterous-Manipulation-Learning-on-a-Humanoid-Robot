import os

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import carb.settings
settings = carb.settings.get_settings()

# Fix: imposta il cloud asset root se è None
cloud_root = settings.get("/persistent/isaac/asset_root/cloud")
if cloud_root is None or cloud_root == "None":
    # Usa lo stesso default che funziona per ISAAC_NUCLEUS_DIR
    default_root = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1"
    settings.set("/persistent/isaac/asset_root/cloud", default_root)
    print(f"Fixed cloud asset root to: {default_root}")

# Ora importa tutto il resto
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
print("ISAACLAB_NUCLEUS_DIR =", ISAACLAB_NUCLEUS_DIR)


import socket
import pickle
import numpy as np

import sys

sys.path.append(
    "/home/alberto/IsaacLab/source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/unitree/inspire"
)

from g1_dex_retargeting_utils import UnitreeG1DexRetargeting

HOST = "0.0.0.0"
PORT = 5005


# devi mettere i nomi reali della tua mano sinistra Inspire
hand_joint_names = [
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


retargeter = UnitreeG1DexRetargeting(
    hand_joint_names,
    #left_hand_urdf_path="/home/nome/IsaacLab/source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/unitree/inspire/retarget_inspire_white_left_hand.urdf",
    #right_hand_urdf_path="/home/nome/IsaacLab/source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/unitree/inspire/retarget_inspire_white_right_hand.urdf",
)


sock = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

sock.bind(
    (
        HOST,
        PORT
    )
)


print("Waiting hand poses...")


while True:

    data, addr = sock.recvfrom(
        65535
    )


    hand_pose = pickle.loads(
        data
    )


    left_q = retargeter.compute_left(
        hand_pose
    )


    print(
        "left hand q:",
        np.round(left_q, 3)
    )