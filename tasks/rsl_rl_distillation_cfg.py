"""
rsl_rl_distillation_cfg.py — entry point per `--agent rsl_rl_distillation_cfg_entry_point`
sul task student. Vive nella cartella pickplace/, accanto a rsl_rl_ppo_cfg.py e
pickplace_g1_inspireftp_flat_env_cfg_new.py.

CORREZIONI rispetto alla versione precedente, tutte confermate da sorgente reale:

1. Nessuna RslRlDistillationRunnerCfg separata. Confermato da
   agile/algorithms/rsl_rl/rsl_rl/runners/on_policy_runner.py: una SOLA classe
   (OnPolicyRunner) gestisce sia PPO che Distillation, leggendo
   alg_cfg["class_name"] a runtime. Il runner cfg e' lo STESSO
   RslRlOnPolicyRunnerCfg del teacher (agile/rl_env/rsl_rl/rl_cfg.py) — qui
   si sovrascrivono solo policy/algorithm.

2. eval(class_name) gira nel namespace di rsl_rl.runners.on_policy_runner
   (non "distillation_runner", che non esiste come file runner in questo
   fork — quel nome era la mia ricostruzione sbagliata di qualche turno fa).
   Il monkeypatch (in train.py) inietta VisionStudentTeacher li'.

3. Distillation.__init__ (sorgente reale, agile/algorithms/rsl_rl/rsl_rl/
   algorithms/distillation.py) accetta SOLO:
       policy, num_learning_epochs, gradient_length, learning_rate,
       max_grad_norm, loss_type, device, symmetry_cfg, multi_gpu_cfg
   NESSUN weight_decay — la versione precedente di questo file lo passava,
   avrebbe fatto crashare l'istanziazione con TypeError (Distillation.__init__
   non ha **kwargs di raccolta, a differenza di VisionStudentTeacher).

4. empirical_normalization=False: il nostro obs e' un TensorDict multi-gruppo
   (student/teacher/vision), non un tensore flat. RSL-RL applicherebbe
   EmpiricalNormalization(shape=[num_obs]) dove num_obs qui sarebbe la
   struttura TensorDict vuota, non una shape valida. Disabilitato: la
   normalizzazione la fa gia' VisionStudentTeacher.obs_norm internamente,
   solo sul gruppo `student` (36-dim) — nn.Identity() (il fallback quando
   empirical_normalization=False) e' sicuro su TensorDict, ritorna l'input
   invariato qualunque sia il tipo.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from agile.rl_env.rsl_rl.rl_cfg import RslRlOnPolicyRunnerCfg
from agile.rl_env.rsl_rl.teacher_stundent_distillation_cfg import (
    RslRlDistillationAlgorithmCfg,
    RslRlStudentTrainedTeacherCfg,
)


@configclass
class G1StudentPolicyCfg(RslRlStudentTrainedTeacherCfg):
    class_name: str = "VisionStudentTeacher"
    # teacher_path va passato da CLI (--teacher_jit) in train.py, non hardcoded
    # qui: lo stesso file di cfg deve restare valido per run diversi/checkpoint
    # diversi del teacher senza editare codice.
    teacher_path: str = ""
    # student_hidden_dims e' MISSING nella cfg base (pensata per MLP puro):
    # VisionStudentTeacher lo ignora (**_ignored cattura tutto ciò che non usa),
    # ma il dataclass lo richiede non-MISSING per validare — placeholder innocuo.
    student_hidden_dims: list[int] = [128]
    activation: str = "elu"
    dropout_rate: float = 0.1


@configclass
class G1StudentAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "Distillation"
    num_learning_epochs: int = 1
    gradient_length: int = 15   # step di rollout bufferizzati (incluso RGB) prima
                                 # del backward — verifica VRAM in profile_render.py
    learning_rate: float = 3e-4   # override iniziale: il vero schedule (warmup+
                                   # cosine) e' applicato da training_hooks.py,
                                   # questo valore e' solo il punto di partenza
                                   # prima che il primo update() lo sovrascriva
    max_grad_norm: float = 1.0
    loss_type: str = "mse"   # huber disponibile (Distillation._init_ reale la gestisce), da provare come ablation
    symmetry_cfg = None   # niente symmetry loss nella baseline


@configclass
class G1StudentDistillationRunnerCfg(RslRlOnPolicyRunnerCfg):
    """Stessa classe cfg del teacher — solo policy/algorithm cambiano."""

    # Seed
    seed: int = 42
    #num_steps_per_env: int = 1
    num_steps_per_env: int = 30   # era 1 (residuo smoke test). Multiplo di gradient_length=15
                                # -> esattamente 2 gradient step per epoch, nessun rollout sprecato.
    max_iterations: int = 20000
    empirical_normalization: bool = False
    #save_interval: int = 2000
    save_interval: int = 100
    experiment_name: str = "g1_student_dagger_bc_v1"
    policy: G1StudentPolicyCfg = G1StudentPolicyCfg()
    algorithm: G1StudentAlgorithmCfg = G1StudentAlgorithmCfg()
    logger: str = "tensorboard"

@configclass
class G1StudentDistillationRunnerCfg_SMOKETEST(G1StudentDistillationRunnerCfg):
    seed: int = 42
    num_steps_per_env: int = 1
    max_iterations: int = 60
    save_interval: int = 20