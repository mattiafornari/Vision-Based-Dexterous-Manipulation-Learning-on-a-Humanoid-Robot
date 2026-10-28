"""
camera_cfg.py — TiledCamera allineata alla Intel RealSense D435i (RGB).

DECISIONI E CORREZIONI RISPETTO A `student_baseline_preparativi.md` §1.2-1.3
---------------------------------------------------------------------------
1. `update_period` in IsaacLab e' in SECONDI, non in step. Il documento scrive
   `update_period=2` intendendo "ogni 2 step": sarebbe un update ogni 2 SECONDI
   (= 1 frame ogni 100 step di policy). Valore corretto per ~25 Hz: 0.04 s.
   Il frame-hold stocastico residuo (D435i a 30 Hz vs policy a 50 Hz) e'
   modellato esplicitamente lato wrapper (`frame_hold.py`), non dal sensore.

2. Camera NON parentata al link testa, ma prim indipendente per-env con posa
   scritta al reset. Motivazione: in questo task il waist e' congelato e la base
   e' fissa (`fix_root_link=True`), quindi la posa del link testa e' COSTANTE.
   Una camera parentata richiederebbe scrivere il transform locale via API
   privata (`camera._view.set_local_poses`) per randomizzare gli estrinseci;
   una camera standalone usa `set_world_poses()`, che e' API pubblica e stabile.
   >>>Se in futuro attui waist o testa, questa scelta va invertita. <<<

3. Convenzione `"world"` (X avanti, Y sinistra, Z su) invece di `"ros"`:
   con "world" un pitch verso il basso e' una rotazione POSITIVA attorno a +Y
   locale, verificabile a mente. Con "ros" (X destra, Y giu', Z avanti) i segni
   si invertono ed e' la sorgente numero uno di camere che guardano il soffitto.

INTRINSECI (verificati su datasheet D400-series, Tab. 4-2 / 4-5)
---------------------------------------------------------------
    RGB sensor OV2740, HFOV 69.4 deg, focal length 1.88 mm
    horizontal_aperture = 2 * 1.88 * tan(69.4/2 deg) = 2.6035 mm
    render 424x240 (16:9 nativo, 60 fps sul reale)
    center-crop 240x240  -> FOV del crop = 42.80 deg  (VFOV reale = 42.5 deg: ok)
    resize 240 -> 224     (downscale 7%, nessun upscale)
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Costanti geometriche e di risoluzione — SINGLE SOURCE OF TRUTH
# Importate anche dal codice di deploy (real_state_provider) per garantire che
# la catena crop->resize sul frame reale sia bit-identica a quella in sim.
# ---------------------------------------------------------------------------
RGB_HFOV_DEG: float = 69.4
FOCAL_LENGTH_MM: float = 1.88
HORIZONTAL_APERTURE_MM: float = 2.0 * FOCAL_LENGTH_MM * math.tan(math.radians(RGB_HFOV_DEG / 2.0))  # 2.6035

RENDER_W: int = 424
RENDER_H: int = 240
CROP_SIZE: int = 240          # center-crop quadrato
BACKBONE_INPUT: int = 224     # input DINOv3

CLIP_NEAR: float = 0.10       # D435i RGB non ha Min-Z come il depth; 10 cm e' cautelativo
CLIP_FAR: float = 3.0

CAMERA_UPDATE_PERIOD_S: float = 0.04   # 25 Hz nominali (policy 50 Hz -> 1 frame ogni 2 step)

# ---------------------------------------------------------------------------
# Estrinseci nominali (rispetto al link testa) e randomizzazione
# ---------------------------------------------------------------------------
# Offset di montaggio del mount D435i sulla testa del G1. VALORE DA VERIFICARE
# sul robot reale in fase di deploy; in sim serve solo che sia coerente col
# framing atteso (vedi scripts/check_camera_frames.py).
CAM_OFFSET_POS: tuple[float, float, float] = (0.05, 0.0, 0.05)   # m, frame del link testa
CAM_PITCH_DOWN_RAD: float = math.radians(15.0)                    # tilt verso il basso

# VIRAL Tab. 7 — camera extrinsics randomization
EXTRINSICS_POS_NOISE: tuple[float, float, float] = (0.02, 0.05, 0.02)   # +/- m su X, Y, Z
EXTRINSICS_ROT_NOISE: tuple[float, float, float] = (0.05, 0.10, 0.05)   # +/- rad roll, pitch, yaw

# Nome del prim testa nello USD `g1_29dof_inspire_hand.usd`.
# >>> BLOCCANTE: verificare con scripts/check_camera_frames.py --list-bodies. <<<
# Il G1 29dof espone tipicamente `torso_link` (+ `d435_link` come figlio fisso);
# `head_link` NON e' garantito. Il fallback e' gestito a runtime.
HEAD_LINK_CANDIDATES: tuple[str, ...] = ("head_link", "d435_link", "torso_link")


def pitch_down_quat(pitch_rad: float) -> tuple[float, float, float, float]:
    """Quaternione (w, x, y, z) di una rotazione di `pitch_rad` verso il BASSO.

    Convenzione "world": X avanti, Y sinistra, Z su. Una rotazione positiva
    attorno a +Y porta +X verso -Z, cioe' inclina lo sguardo verso il basso.
    """
    h = 0.5 * pitch_rad
    return (math.cos(h), 0.0, math.sin(h), 0.0)


CAM_NOMINAL_QUAT: tuple[float, float, float, float] = pitch_down_quat(CAM_PITCH_DOWN_RAD)
# = (0.991445, 0.0, 0.130526, 0.0) per 15 deg


def make_tiled_camera_cfg(prim_path: str = "{ENV_REGEX_NS}/HeadCam"):
    """Costruisce la `TiledCameraCfg`. Import locale: richiede Isaac Sim avviato."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    return TiledCameraCfg(
        prim_path=prim_path,
        update_period=CAMERA_UPDATE_PERIOD_S,
        height=RENDER_H,
        width=RENDER_W,
        data_types=["rgb"],
        # CRITICO, trovato in doc/issue IsaacLab: senza questo flag TiledCamera
        # ritorna SEMPRE la posa di inizializzazione nei dati, anche se
        # set_world_poses() viene chiamato ad ogni reset (issue #3177,
        # changelog "Fixed return_latest_camera_pose"). Costa una query
        # XformPrimView extra a runtime (piu' lento), ma senza questo flag la
        # randomizzazione degli estrinseci sarebbe un no-op silenzioso: il
        # frame renderizzato resterebbe sempre dalla posa nominale.
        return_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH_MM,
            horizontal_aperture=HORIZONTAL_APERTURE_MM,
            clipping_range=(CLIP_NEAR, CLIP_FAR),
        ),
        # La posa reale viene scritta al reset da `randomize_camera_extrinsics`.
        # Questo offset e' solo un placeholder per lo spawn iniziale.
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 1.4), rot=CAM_NOMINAL_QUAT, convention="world"
        ),
    )


def make_semantic_camera_cfg(prim_path: str = "{ENV_REGEX_NS}/HeadCamSeg"):
    """Variante con segmentazione semantica — SOLO per il probing §1.4.

    Non va inclusa nell'env di training: raddoppia il costo di rendering.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    return TiledCameraCfg(
        prim_path=prim_path,
        update_period=0.0,
        height=RENDER_H,
        width=RENDER_W,
        data_types=["rgb", "semantic_segmentation"],
        colorize_semantic_segmentation=False,
        return_latest_camera_pose=True,   # stesso motivo di make_tiled_camera_cfg
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH_MM,
            horizontal_aperture=HORIZONTAL_APERTURE_MM,
            clipping_range=(CLIP_NEAR, CLIP_FAR),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 1.4), rot=CAM_NOMINAL_QUAT, convention="world"
        ),
    )