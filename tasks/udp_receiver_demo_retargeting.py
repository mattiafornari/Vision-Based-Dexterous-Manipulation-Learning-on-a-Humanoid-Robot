"""
udp_receiver_demo_retargeting.py

Teleoperation of Unitree G1 Inspire RH56DFTP using

MediaPipe
    ↓
MediaPipeOpenXRAdapter
    ↓
UDP
    ↓
NeutralPoseCalibration
    ↓
UnitreeG1DexRetargeting (DexPilot)
    ↓
IsaacLab hand_action

Author: Mattia + ChatGPT
"""

import pinocchio
import os
import sys

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"


# -------------------------------------------------------
# Isaac Sim
# -------------------------------------------------------

sim_config = {"headless": False}

if "--enable_cameras" in sys.argv:
    sim_config["enable_cameras"] = False
    sys.argv.remove("--enable_cameras")


from isaacsim import SimulationApp

simulation_app = SimulationApp(sim_config)


# -------------------------------------------------------
# Isaac settings
# -------------------------------------------------------

import carb.settings

settings = carb.settings.get_settings()

cloud_root = settings.get("/persistent/isaac/asset_root/cloud")

if cloud_root is None or str(cloud_root).startswith("None"):
    settings.set(
        "/persistent/isaac/asset_root/cloud",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
    )


# -------------------------------------------------------
# Python
# -------------------------------------------------------

import keyboard
import numpy as np
import torch


from isaaclab.envs import ManagerBasedRLEnv


from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_demo_env_cfg import (
    PickPlaceG1InspireFTPDemoEnvCfg,
)


# -------------------------------------------------------
# Local modules
# -------------------------------------------------------

from udp_receiver import UDPHandReceiver
from calibration import NeutralPoseCalibration
from action_builder import ActionBuilder


# NVIDIA DexPilot wrapper
from isaaclab.devices.openxr.retargeters.humanoid.unitree.g1_dex_retargeting_utils import (
    UnitreeG1DexRetargeting,
)


# -------------------------------------------------------
# Config
# -------------------------------------------------------

HOST = "0.0.0.0"
PORT = 5005

CALIBRATION_SAMPLES = 30

PRINT_EVERY = 60



def main():

    print("=" * 80)
    print("Creating IsaacLab environment...")
    print("=" * 80)


    env_cfg = PickPlaceG1InspireFTPDemoEnvCfg()

    env = ManagerBasedRLEnv(cfg=env_cfg)

    device = env.device


    # ----------------------------------------------------
    # hand action
    # ----------------------------------------------------

    num_actions = env.action_manager.total_action_dim

    hand_term = env.action_manager.get_term("hand_action")

    hand_joint_names = hand_term._joint_names


    # ATTENZIONE:
    # lo slice deve corrispondere al tuo env_cfg
    # qui assumiamo che hand_action sia dopo i 10 DOF arm

    hand_slice = slice(
        10,
        10 + len(hand_joint_names)
    )


    print()
    print("[INFO] Hand action")
    print("----------------------------")
    print("dim :", len(hand_joint_names))

    for i, j in enumerate(hand_joint_names):
        print(i, j)

    print("slice :", hand_slice)



    # ----------------------------------------------------
    # modules
    # ----------------------------------------------------

    receiver = UDPHandReceiver(
        host=HOST,
        port=PORT,
    )


    calibration = NeutralPoseCalibration(
        num_samples=CALIBRATION_SAMPLES
    )


    builder = ActionBuilder(
        device=device,
        num_actions=num_actions,
        hand_slice=hand_slice,
    )


    retargeter = UnitreeG1DexRetargeting()


    print()
    print("[INFO] DexPilot retargeter loaded.")


    print()
    print("===================================================")
    print("Controls")
    print("---------------------------------------------------")
    print(" C : capture neutral pose")
    print(" R : reset environment")
    print(" Q : quit")
    print("===================================================")


    obs, info = env.reset()


    # ----------------------------------------------------
    # Calibration phase
    # ----------------------------------------------------

    calibrated = False

    collecting_calibration = False



    frame = 0

    left_q = None



    # ----------------------------------------------------
    # Main loop
    # ----------------------------------------------------

    while simulation_app.is_running():


        if keyboard.is_pressed("q"):
            break


        if keyboard.is_pressed("c") and not collecting_calibration:

            calibration.begin()

            collecting_calibration = True

            print()
            print("[Calibration]")
            print("---------------------------------------")
            print("Open LEFT hand.")
            print("Keep steady.")
            print(f"Collecting {CALIBRATION_SAMPLES} frames...")
            print("---------------------------------------")


        packet = receiver.receive()


        action = builder.empty()



        if packet is not None:


            hand = packet.joints



            # ------------------------------------------------
            # calibration
            # ------------------------------------------------

            if collecting_calibration:


                calibration.add_sample(hand)


                if len(calibration._samples) >= CALIBRATION_SAMPLES:


                    calibration.finish()

                    collecting_calibration = False

                    calibrated = True


                    print("[OK] Neutral pose calibrated.")



            elif calibrated:


                # --------------------------------------------
                # Normalize
                # --------------------------------------------

                hand = calibration.normalize(hand)



                # --------------------------------------------
                # DexPilot
                # --------------------------------------------

                left_q = retargeter.compute_left(hand)



                # --------------------------------------------
                # IsaacLab action
                # --------------------------------------------

                action = builder.build(left_q)



        # ----------------------------------------------------
        # simulation step
        # ----------------------------------------------------

        obs, reward, terminated, truncated, info = env.step(action)



        # ----------------------------------------------------
        # Debug
        # ----------------------------------------------------

        if (
            calibrated
            and left_q is not None
            and frame % PRINT_EVERY == 0
        ):


            print(
                f"[Frame {frame}] "
                f"thumb_yaw={left_q[0]:.3f} "
                f"thumb_pitch={left_q[1]:.3f} "
                f"thumb_int={left_q[2]:.3f} "
                f"thumb_dist={left_q[3]:.3f}"
            )



        if terminated.any() or truncated.any():

            obs, info = env.reset()



        frame += 1



    env.close()

    simulation_app.close()



if __name__ == "__main__":

    main()