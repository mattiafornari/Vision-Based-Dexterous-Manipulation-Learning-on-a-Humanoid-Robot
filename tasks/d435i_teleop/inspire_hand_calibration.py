"""
inspire_hand_calibration.py

Calibrazione OPEN/CLOSE per la mano Inspire RH56DFTP, nello spazio di
output di UnitreeG1DexRetargeting.compute_left() (12 valori, ordine
_LEFT_HAND_JOINT_NAMES):

    [0] thumb_proximal_yaw
    [1] thumb_proximal_pitch
    [2] thumb_intermediate   (mimic di [1], mult=1.334)
    [3] thumb_distal         (mimic di [1], mult=0.667)
    [4] index_proximal
    [5] index_intermediate   (mimic di [4], mult=1.06399, offset=-0.04545)
    [6] middle_proximal
    [7] middle_intermediate  (mimic di [6], stessa formula)
    [8] ring_proximal
    [9] ring_intermediate    (mimic di [8], stessa formula)
    [10] pinky_proximal
    [11] pinky_intermediate  (mimic di [10], stessa formula)

Limiti verificati da dex-urdf/robots/hands/inspire_hand/inspire_hand_right.urdf
(dexsuite, sorgente ufficiale usata da dex-retargeting/IsaacLab).

NOTA IMPORTANTE:
Questi limiti sono presi dall'URDF pubblico dexsuite. IsaacLab scarica a
runtime un proprio URDF di retargeting da Nucleus
(/tmp/retarget_inspire_white_left_hand.urdf, vedi
unitree_hand_left_dexpilot.yml) che POTREBBE avere limiti leggermente
diversi. Se i valori raw che ricevi da compute_left() escono
sistematicamente da questi bound (es. ~1.7 rad quando l'upper limit
atteso e' 1.56), e' un segnale che l'ottimizzatore sta divergendo
(target IK irraggiungibile) piuttosto che un problema di questi bound
statici. Vedi il check di sanita' in `sanity_check()`.
"""

import json
import os
import numpy as np

CALIB_FILE = "/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/d435i_teleop/inspire_hand_calibration.json"

# Ordine: _LEFT_HAND_JOINT_NAMES (compute_left() output order)
JOINT_LABELS = [
    "thumb_proximal_yaw",
    "thumb_proximal_pitch",
    "thumb_intermediate",
    "thumb_distal",
    "index_proximal",
    "index_intermediate",
    "middle_proximal",
    "middle_intermediate",
    "ring_proximal",
    "ring_intermediate",
    "pinky_proximal",
    "pinky_intermediate",
]

# Limiti da URDF ufficiale dexsuite/dex-urdf (radianti)
URDF_LOWER = np.array(
    [0.0, 0.0, 0.0, 0.0, 0.0, -0.04545, 0.0, -0.04545, 0.0, -0.04545, 0.0, -0.04545],
    dtype=np.float32,
)
URDF_UPPER = np.array(
    [1.308, 0.6, 0.8, 0.4, 1.47, 1.56, 1.47, 1.56, 1.47, 1.56, 1.47, 1.56],
    dtype=np.float32,
)

# Fallback statico: mano aperta = tutti i lower limit, mano chiusa = upper limit.
# Usato SOLO se non esiste un file di calibrazione salvato E l'utente
# non ha ancora fatto una calibrazione runtime valida.
DEFAULT_OPEN_Q = URDF_LOWER.copy()
DEFAULT_CLOSE_Q = URDF_UPPER.copy()

# Tolleranza oltre la quale un valore raw viene considerato "fuori range"
# (segnale di IK divergente, non di semplice rumore di calibrazione).
SANITY_MARGIN = 0.05  # rad


class InspireHandCalibrator:
    def __init__(self):
        self.open_q = None
        self.close_q = None
        self.filtered = None
        self.alpha_filter = 0.25

    # --------------------------------------------------------------
    # Persistenza
    # --------------------------------------------------------------

    def load(self):
        if not os.path.exists(CALIB_FILE):
            print("[INFO] No Inspire calibration file")
            return False

        with open(CALIB_FILE, "r") as f:
            data = json.load(f)

        self.open_q = np.asarray(data["open"], dtype=np.float32)
        self.close_q = np.asarray(data["close"], dtype=np.float32)

        print("[OK] Inspire calibration loaded")
        self.sanity_check(self.open_q, "open_q (from file)")
        self.sanity_check(self.close_q, "close_q (from file)")
        return True

    def save(self):
        assert self.open_q is not None
        assert self.close_q is not None
        data = {
            "open": self.open_q.tolist(),
            "close": self.close_q.tolist(),
        }
        with open(CALIB_FILE, "w") as f:
            json.dump(data, f, indent=4)
        print("[OK] Calibration saved")

    def use_urdf_defaults(self):
        """
        Usa i limiti URDF noti invece di catturare a runtime.
        Utile per bypassare un retargeter sospettato di essere rotto/divergente,
        e isolare se il problema sta nella normalizzazione o altrove.
        """
        self.open_q = DEFAULT_OPEN_Q.copy()
        self.close_q = DEFAULT_CLOSE_Q.copy()
        print("[CALIB] Using static URDF-derived open/close values (no runtime capture)")

    # --------------------------------------------------------------
    # Calibrazione runtime
    # --------------------------------------------------------------

    def set_open(self, q):
        q = np.asarray(q, dtype=np.float32)
        self.sanity_check(q, "open_q (captured)")
        self.open_q = q
        print("[CALIB] OPEN stored")

    def set_close(self, q):
        q = np.asarray(q, dtype=np.float32)
        self.sanity_check(q, "close_q (captured)")
        self.close_q = q
        print("[CALIB] CLOSE stored")

    def ready(self):
        return self.open_q is not None and self.close_q is not None

    # --------------------------------------------------------------
    # Normalizzazione
    # --------------------------------------------------------------

    def normalize(self, q):
        q = np.asarray(q, dtype=np.float32)

        if self.open_q is None or self.close_q is None:
            return q

        denom = self.close_q - self.open_q
        denom[np.abs(denom) < 1e-5] = 1e-5

        x = (q - self.open_q) / denom
        x = np.clip(x, 0, 1)

        if self.filtered is None:
            self.filtered = x
        else:
            self.filtered = self.alpha_filter * x + (1 - self.alpha_filter) * self.filtered

        return self.filtered

    # --------------------------------------------------------------
    # Diagnostica
    # --------------------------------------------------------------

    def sanity_check(self, q, label=""):
        """
        Confronta q contro i limiti URDF noti. Se q esce sistematicamente
        dal range atteso, stampa un warning esplicito: e' il sintomo di un
        ottimizzatore DexPilot che diverge (target IK irraggiungibile),
        non un semplice problema di calibrazione.
        """
        q = np.asarray(q, dtype=np.float32)

        below = q < (URDF_LOWER - SANITY_MARGIN)
        above = q > (URDF_UPPER + SANITY_MARGIN)
        out_of_range = below | above

        if not out_of_range.any():
            return True

        print(f"[SANITY WARNING] {label}: valori fuori dai limiti URDF noti!")
        for i in np.where(out_of_range)[0]:
            print(
                f"    {JOINT_LABELS[i]}: valore={q[i]:.4f}  "
                f"atteso=[{URDF_LOWER[i]:.4f}, {URDF_UPPER[i]:.4f}]"
            )
        print(
            "    -> Se questo accade su PIU' giunti contemporaneamente e "
            "in modo consistente, il retargeter sta probabilmente "
            "divergendo (IK target geometricamente irraggiungibile), "
            "non e' un problema di calibrazione. Controlla "
            "NeutralPoseCalibration.normalize() e il frame del polso."
        )
        return False