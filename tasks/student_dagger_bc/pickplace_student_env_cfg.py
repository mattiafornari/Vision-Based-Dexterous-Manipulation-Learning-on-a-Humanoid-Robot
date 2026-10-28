"""
pickplace_student_env_cfg.py — env per la distillazione vision-based.

Deriva da `PickPlaceG1InspireEnvCfg` (v30) cambiando SOLO:
  + sensore `head_cam` (TiledCamera D435i-aligned)
  + gruppi osservazione -> {teacher, student, vision}
  + eventi: posa/estrinseci camera, dome light, materiali
  + RSI pinnata al valore di fine training del teacher
  + render_interval allineato al periodo camera (dimezza il costo RTX)
  - critic obs group (inutile in distillazione)

Tutto il resto — fisica, gain, reward, terminazioni, RSI, randomizzazione di
massa/attrito/gain — resta IDENTICO al teacher. Ogni divergenza qui e' una
divergenza fra la distribuzione su cui il teacher e' ottimale e quella su cui
lo si interroga.
"""

from __future__ import annotations

import importlib
import os

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.common_config.camera_configs import (
    CameraPresets,
)

from .envs import camera_events
from .envs.camera_cfg import CAMERA_UPDATE_PERIOD_S
from .envs.domain_randomization import randomize_dome_light
from .envs.student_obs_cfg import StudentObservationsCfg

_BASE_ENV_MODULE = os.environ.get(
    "G1_BASE_ENV_MODULE",
    "Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace."
    "pickplace_g1_inspireftp_flat_env_cfg_new",
)
base_cfg = importlib.import_module(_BASE_ENV_MODULE)

# --------------------------------------------------------------------------- #
# RSI: pin esplicito.
#
# `_p_scratch()` legge `env.common_step_counter`, che si azzera ad ogni restart
# di processo (pitfall gia' documentato nel progetto). In distillazione NON
# vogliamo che l'annealing riparta: vogliamo esattamente la distribuzione di
# stati su cui il teacher e' stato validato a fine training, cioe' t = 1.0.
#
# Con RSI_OFFSET = -RSI_ANNEAL_STEPS si ottiene t=1.0 gia' a counter=0.
# Lo scriviamo esplicitamente invece di ereditarlo: un domani qualcuno cambia
# il default nel modulo teacher e la distillazione slitta senza accorgersene.
# --------------------------------------------------------------------------- #
base_cfg.RSI_OFFSET = -base_cfg.RSI_ANNEAL_STEPS
P_SCRATCH_STUDENT = base_cfg.P_SCRATCH_1   # 0.85 cold-start, 0.15 seeded


@configclass
class PickPlaceStudentSceneCfg(base_cfg.PickPlaceSceneCfg):
    head_cam = None   # sostituito in __post_init__ (serve Isaac Sim gia' avviato)


@configclass
class StudentEventCfg(base_cfg.EventCfg):
    """Eventi teacher + camera + DR visiva.

    ORDINE: gli EventTerm 'reset' sono eseguiti in ordine di dichiarazione e
    `rsi_seed` deve restare l'ULTIMO che tocca robot/oggetto. La camera e la
    luce non toccano ne' robot ne' oggetto, quindi possono stare dopo.
    """

    set_camera = EventTerm(
        func=camera_events.set_camera_pose,
        mode="reset",
        params={"sensor_name": "head_cam", "randomize": True},
    )
    dome_light = EventTerm(
        func=randomize_dome_light,
        mode="reset",
        params={"light_prim": "/World/light", "randomize_texture": True},
    )


@configclass
class PickPlaceG1InspireStudentEnvCfg(base_cfg.PickPlaceG1InspireEnvCfg):

    scene: PickPlaceStudentSceneCfg = PickPlaceStudentSceneCfg(
        num_envs=1024, env_spacing=2.5, replicate_physics=True # False causa vari bug divergenza obs e indici env
    )
    observations: StudentObservationsCfg = StudentObservationsCfg()
    events: StudentEventCfg = StudentEventCfg()

    # randomizzazione materiali: opzionale, richiede Replicator + --enable_cameras
    #enable_material_randomization: bool = True
    enable_material_randomization: bool = False # per smoke test

    def __post_init__(self):
        super().__post_init__()

        # sensore camera (import differito: richiede Isaac Sim)
        self.scene.head_cam = CameraPresets.g1_student_head_camera()

        # Rendering allineato al periodo camera.
        # decimation=2, sim.dt=1/100 -> policy dt = 0.02 s (50 Hz).
        # render_interval=4 -> render ogni 0.04 s (25 Hz), esattamente il periodo
        # del sensore. Con il valore ereditato (2) si renderizzerebbe a 50 Hz
        # buttando via meta' dei frame: ~2x di costo RTX a parita' di dati.
        assert abs(CAMERA_UPDATE_PERIOD_S - 4 * self.sim.dt) < 1e-9
        self.sim.render_interval = 4

        if self.enable_material_randomization:
            from .envs.domain_randomization import make_material_randomization_terms

            for name, term in make_material_randomization_terms().items():
                setattr(self.events, name, term)


@configclass
class PickPlaceG1InspireStudentEnvCfg_EVAL(PickPlaceG1InspireStudentEnvCfg):
    """Env di eval: nessuna augmentation di dominio, camera nominale.

    E' il set su cui si misura il success rate riportato in tesi. Va tenuto
    deterministico: se lo si randomizza, la curva SR misura anche il rumore di
    dominio e non e' piu' confrontabile fra run.
    """

    enable_material_randomization: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.scene.replicate_physics = False
        self.events.set_camera.params["randomize"] = False
        self.events.dome_light = None
        self.events.randomize_object_mass = None
        self.events.randomize_object_friction = None
        self.events.randomize_actuator_gains = None


@configclass
class PickPlaceG1InspireStudentEnvCfg_HELDOUT(PickPlaceG1InspireStudentEnvCfg_EVAL):
    """Held-out set (§4.4 punto 2): stesse pose nominali, seed diverso.

    Surrogato del validation set in un regime DAgger online dove non esiste uno
    split statico. La differenza rispetto a EVAL e' solo il seed dell'env:
    la finestra di spawn +/-3 cm resta quella del teacher (allargarla misurerebbe
    generalizzazione che il teacher non ha).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        #self.scene.replicate_physics = False


@configclass
class PickPlaceG1InspireStudentEnvCfg_PROFILE(PickPlaceG1InspireStudentEnvCfg):
    """Config per scripts/profile_render.py — nessuna reward inutile."""

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 1000.0   # niente reset durante il profiling