# safety_guardrail_filter.py
import numpy as np
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_

# -- Joint limits reali G1 EDU U6 (da specifica ufficiale) -----------------
# Solo upper body usato dalla policy (indici SDK)
JOINT_LIMITS = {
    # idx: (min_rad, max_rad, name)
    15: (-3.0892,  2.6704, "L_SHOULDER_PITCH"),
    16: (-1.5882,  2.2515, "L_SHOULDER_ROLL"),
    17: (-2.6180,  2.6180, "L_SHOULDER_YAW"),
    18: (-1.0472,  2.0944, "L_ELBOW"),
    19: (-1.9722,  1.9722, "L_WRIST_ROLL"),
    20: (-1.6144,  1.6144, "L_WRIST_PITCH"),
    21: (-1.6144,  1.6144, "L_WRIST_YAW"),
    # Lower body frozen: non toccarli, ma includiamo per completezza
    0:  (-2.5307,  2.8798, "L_LEG_HIP_PITCH"),
    1:  (-0.5236,  2.9671, "L_LEG_HIP_ROLL"),
    2:  (-2.7576,  2.7576, "L_LEG_HIP_YAW"),
    3:  (-0.0873,  2.8798, "L_LEG_KNEE"),
    4:  (-0.8727,  0.5236, "L_LEG_ANKLE_PITCH"),
    5:  (-0.2618,  0.2618, "L_LEG_ANKLE_ROLL"),
    6:  (-2.5307,  2.8798, "R_LEG_HIP_PITCH"),
    7:  (-2.9671,  0.5236, "R_LEG_HIP_ROLL"),
    8:  (-2.7576,  2.7576, "R_LEG_HIP_YAW"),
    9:  (-0.0873,  2.8798, "R_LEG_KNEE"),
    10: (-0.8727,  0.5236, "R_LEG_ANKLE_PITCH"),
    11: (-0.2618,  0.2618, "R_LEG_ANKLE_ROLL"),
    12: (-2.6180,  2.6180, "WAIST_YAW"),
    13: (-0.5200,  0.5200, "WAIST_ROLL"),
    14: (-0.5200,  0.5200, "WAIST_PITCH"),
}

# Indici gestiti dalla policy (braccio sx)
POLICY_JOINTS = [15, 16, 17, 18, 19, 20, 21]

# Max delta per step (rad) - conservativo per prima prova
MAX_DELTA = {
    15: 0.05, 16: 0.05, 17: 0.05,  # shoulder
    18: 0.06,                        # elbow
    19: 0.04, 20: 0.04, 21: 0.04,  # wrist - più conservativo
}

# Margine di sicurezza dai limiti (evita satturazione hardware)
SAFETY_MARGIN = 0.05  # rad


class SafetyFilter:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self._violation_count = 0

    def filter(
        self,
        policy_action: np.ndarray,   # [7] - ordine POLICY_JOINTS
        current_state: LowState_,
    ) -> dict[int, float]:
        """
        Ritorna {joint_idx: safe_q_target} solo per POLICY_JOINTS.
        Non tocca mai lower body o waist.
        """
        safe_targets = {}

        for i, idx in enumerate(POLICY_JOINTS):
            q_min, q_max, name = JOINT_LIMITS[idx]
            q_now = current_state.motor_state[idx].q

            # Target raw dalla policy
            q_target = policy_action[i]

            # 1. Clip ai limiti hardware con margine
            q_target = np.clip(
                q_target,
                q_min + SAFETY_MARGIN,
                q_max - SAFETY_MARGIN,
            )

            # 2. Clip al max delta per step
            delta = np.clip(
                q_target - q_now,
                -MAX_DELTA[idx],
                +MAX_DELTA[idx],
            )
            q_safe = q_now + delta

            # 3. Double-check finale
            q_safe = np.clip(q_safe, q_min + SAFETY_MARGIN, q_max - SAFETY_MARGIN)

            if self.verbose and abs(q_safe - policy_action[i]) > 1e-4:
                self._violation_count += 1
                print(f"[SafetyFilter] {name}(idx={idx}): "
                      f"raw={policy_action[i]:.3f} => safe={q_safe:.3f} "
                      f"(now={q_now:.3f}, lim=[{q_min:.2f},{q_max:.2f}])")

            safe_targets[idx] = float(q_safe)

        return safe_targets

    @property
    def violation_count(self):
        return self._violation_count


def build_lowcmd(
    safe_targets: dict[int, float],
    current_state: LowState_,
    kp: float = 60.0,   # inizia al 60% del nominal sim
    kd: float = 5.0,
) -> LowCmd_:
    """
    Costruisce LowCmd_ completo:
    - POLICY_JOINTS: position control con kp/kd
    - Lower body + waist: damping puro (non toccare)
    """
    cmd = LowCmd_()

    # Lower body + waist: damping passivo, mantieni posizione attuale
    for idx in range(15):  # 0-14: gambe + waist
        cmd.motor_cmd[idx].mode = 0x01
        cmd.motor_cmd[idx].kp   = 0.0
        cmd.motor_cmd[idx].kd   = 2.0   # smorzamento leggero
        cmd.motor_cmd[idx].q    = current_state.motor_state[idx].q
        cmd.motor_cmd[idx].dq   = 0.0
        cmd.motor_cmd[idx].tau  = 0.0

    # Braccio sinistro: position control
    for idx, q_safe in safe_targets.items():
        cmd.motor_cmd[idx].mode = 0x01
        cmd.motor_cmd[idx].kp   = kp
        cmd.motor_cmd[idx].kd   = kd
        cmd.motor_cmd[idx].q    = q_safe
        cmd.motor_cmd[idx].dq   = 0.0
        cmd.motor_cmd[idx].tau  = 0.0

    # Braccio destro: damping (mano dx non usata in questa fase)
    for idx in range(22, 29):
        cmd.motor_cmd[idx].mode = 0x01
        cmd.motor_cmd[idx].kp   = 0.0
        cmd.motor_cmd[idx].kd   = 2.0
        cmd.motor_cmd[idx].q    = current_state.motor_state[idx].q
        cmd.motor_cmd[idx].dq   = 0.0
        cmd.motor_cmd[idx].tau  = 0.0

    return cmd