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
UnitreeG1DexRetargeting (DexPilot NVIDIA)
    ↓
InspireHandCalibrator
    ↓
IsaacLab hand_action


Author:
Mattia + ChatGPT
"""

import time  # FIX: era "from time import time" -> rompeva time.sleep()

import pinocchio
import os
import sys
import numpy as np


os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"



# -------------------------------------------------------
# Isaac Sim
# -------------------------------------------------------

sim_config = {
    "headless": False
}


from isaacsim import SimulationApp


simulation_app = SimulationApp(
    sim_config
)



# -------------------------------------------------------
# Isaac settings
# -------------------------------------------------------

import carb.settings


settings = carb.settings.get_settings()


cloud_root = settings.get(
    "/persistent/isaac/asset_root/cloud"
)


if cloud_root is None or str(cloud_root).startswith("None"):

    settings.set(
        "/persistent/isaac/asset_root/cloud",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1",
    )



# -------------------------------------------------------
# IsaacLab
# -------------------------------------------------------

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

from inspire_hand_calibration import InspireHandCalibrator



# NVIDIA DexPilot

from isaaclab.devices.openxr.retargeters.humanoid.unitree.inspire.g1_dex_retargeting_utils import (
    UnitreeG1DexRetargeting,
)



# -------------------------------------------------------
# Config
# -------------------------------------------------------

HOST = "0.0.0.0"

PORT = 5005


CALIBRATION_SAMPLES = 30


PRINT_EVERY = 60


# DIAGNOSTICA: se True, bypassa NeutralPoseCalibration.normalize() e
# manda i landmark grezzi di MediaPipe direttamente al retargeter.
# Serve per isolare se il bug e' in calibration.py (wrist frame
# degenere) oppure a monte (adapter/retargeter). Se con
# BYPASS_NORMALIZE=True i valori open/close iniziano a differire in
# modo sensato, il bug e' in calibration.py.
BYPASS_NORMALIZE = True


def run_neutral_calibration(receiver, neutral_calibration):
    """
    Raccoglie CALIBRATION_SAMPLES pacchetti per la calibrazione della
    pose neutra (wrist reference frame). Bloccante.

    NOTA: se BYPASS_NORMALIZE=True questa calibrazione viene comunque
    eseguita (per non rompere l'oggetto NeutralPoseCalibration) ma il
    suo output NON viene usato nel loop principale.
    """
    print("[CALIB] Raccolta pose neutra: tieni la mano ferma davanti alla camera...")

    neutral_calibration.begin()

    while True:
        packet = receiver.receive()

        if packet is not None:
            neutral_calibration.add_sample(packet)

            if neutral_calibration.num_samples >= neutral_calibration.target_samples:
                neutral_calibration.finish()
                print("[OK] Neutral pose calibrated")
                return

        time.sleep(1 / 30)


def run_inspire_calibration(inspire_calib, receiver, retargeter, neutral_calibration):
    """
    Calibrazione interattiva OPEN/CLOSE della mano Inspire.
    Bloccante: usa input() invece di keyboard.is_pressed (che su
    Linux spesso non funziona senza permessi elevati / focus X11).
    """

    def get_left_q():
        while True:
            packet = receiver.receive()
            if packet is not None:
                if BYPASS_NORMALIZE:
                    hand = packet
                else:
                    hand = neutral_calibration.normalize(packet)
                q = retargeter.compute_left(hand)
                return np.asarray(q, dtype=np.float32)
            time.sleep(1 / 30)

    input("\n[CALIB] Apri la mano completamente e premi INVIO...")
    left_q = get_left_q()
    inspire_calib.set_open(left_q)
    print(f"[CALIB] OPEN stored: {left_q}")

    input("[CALIB] Chiudi la mano a pugno e premi INVIO...")
    left_q = get_left_q()
    inspire_calib.set_close(left_q)
    inspire_calib.save()
    print(f"[CALIB] CLOSE stored: {left_q}")
    print("[CALIB] Calibrazione completata e salvata.\n")


def main():

    print("=" * 80)
    print("Creating IsaacLab environment")
    print("=" * 80)

    if BYPASS_NORMALIZE:
        print("[DIAG] BYPASS_NORMALIZE = True -> uso landmark grezzi, "
              "NeutralPoseCalibration.normalize() NON viene applicato nel loop")

    env_cfg = PickPlaceG1InspireFTPDemoEnvCfg()

    env = ManagerBasedRLEnv(cfg=env_cfg)

    device = env.device

    # ----------------------------------------------------
    # Inspire calibration
    # ----------------------------------------------------

    inspire_calib = InspireHandCalibrator()
    inspire_calib.load()

    # ----------------------------------------------------
    # Hand action
    # ----------------------------------------------------

    num_actions = env.action_manager.total_action_dim

    hand_term = env.action_manager.get_term("hand_action")

    hand_joint_names = hand_term._joint_names

    hand_slice = slice(0, 24)

    print()
    print("[INFO] Hand joints")
    print("----------------")

    for i, j in enumerate(hand_joint_names):
        print(i, j)

    # ----------------------------------------------------
    # Modules
    # ----------------------------------------------------

    receiver = UDPHandReceiver(host=HOST, port=PORT)

    neutral_calibration = NeutralPoseCalibration(num_samples=CALIBRATION_SAMPLES)

    retargeter = UnitreeG1DexRetargeting(hand_joint_names)

    builder = ActionBuilder(
        device=device,
        num_actions=num_actions,
        hand_slice=hand_slice,
        hand_joint_names=hand_joint_names,
    )

    print()
    print("[OK] DexPilot loaded")

    obs, info = env.reset()

    # ----------------------------------------------------
    # Calibrazione (una tantum, PRIMA del loop)
    # ----------------------------------------------------

    # 1) Neutral pose: raccolta sempre eseguita, ma usata solo se
    #    BYPASS_NORMALIZE=False (vedi nota sopra).
    run_neutral_calibration(receiver, neutral_calibration)

    # 2) Inspire OPEN/CLOSE: solo se non gia' salvata su disco.
    if not inspire_calib.ready():
        print("==============================")
        print("INSPIRE CALIBRATION")
        print("==============================")
        run_inspire_calibration(inspire_calib, receiver, retargeter, neutral_calibration)
    else:
        print("[CHECK] Calibration ready: True")
        print("[CHECK] open_q:", inspire_calib.open_q)
        print("[CHECK] close_q:", inspire_calib.close_q)

    frame = 0
    left_q = None

    # ----------------------------------------------------
    # Loop
    # ----------------------------------------------------

    while simulation_app.is_running():

        packet = receiver.receive()

        action = builder.empty()

        if packet is not None:

            if BYPASS_NORMALIZE:
                hand = packet
            else:
                hand = neutral_calibration.normalize(packet)

            # --------------------------------------------
            # NVIDIA DexPilot
            # --------------------------------------------

            left_q = retargeter.compute_left(hand)
            left_q = np.asarray(left_q, dtype=np.float32)

            # --------------------------------------------
            # Inspire range calibration
            # --------------------------------------------

            if inspire_calib.ready():
                left_q = inspire_calib.normalize(left_q)

            # --------------------------------------------
            # IsaacLab action
            # --------------------------------------------

            action = builder.build(left_q)

        # ----------------------------------------------------
        # Simulation
        # ----------------------------------------------------

        obs, reward, terminated, truncated, info = env.step(action)

        if left_q is not None and frame % PRINT_EVERY == 0:
            print("[FRAME]", frame)
            print(left_q)

        if terminated.any() or truncated.any():
            obs, info = env.reset()

        frame += 1

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()