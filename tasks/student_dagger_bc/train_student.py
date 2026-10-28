import sys
sys.path.insert(0, "/workspace/WBC-AGILE/agile/algorithms/rsl_rl")

"""Script to train RL agent with RSL-RL."""
"""Launch Isaac Sim Simulator first."""
# flake8: noqa

import argparse
import sys

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval_iter", type=int, default=100,
                    help="Interval between video recordings (in training iterations).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
# CORRETTO: cli_args.py di WBC-AGILE non definisce --agent (verificato via grep,
# zero occorrenze). Lo aggiungo qui direttamente: e' la chiave hydra che sceglie
# fra rsl_rl_cfg_entry_point (teacher/PPO) e rsl_rl_distillation_cfg_entry_point
# (student/Distillation) — nello stock IsaacLab core c'e' di serie, in questo
# fork no.
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point",
                    help="Chiave hydra della cfg agente da usare per questo task.")
parser.add_argument("--teacher_jit", type=str, default="",
                    help="Path al teacher esportato in TorchScript (solo distillazione).")
parser.add_argument("--alpha", type=float, default=0.5,
                    help="Frazione env guidati dal teacher nel rollout (solo distillazione).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime

# CORRETTO: nessuna DistillationRunner. Confermato dal sorgente reale di
# OnPolicyRunner (agile/algorithms/rsl_rl/rsl_rl/runners/on_policy_runner.py):
# una sola classe gestisce sia PPO che Distillation, decidendo internamente
# da alg_cfg["class_name"].
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import agile.isaaclab_extras.monkey_patches
import agile.rl_env.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401, E402
import Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks  # noqa

from agile.rl_env.rsl_rl import (  # isort: skip
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
)
from noise_std_clamp import patch_noise_clamp
from entropy_safeguard import patch_entropy_stop, EntropySafeGuard
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.training_hooks import preflight_checks, patch_training_hooks, KillCriteriaTriggered
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.alpha_mix_distillation import patch_alpha_mix
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.post_hoc_eval import evaluate_all_checkpoints
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.utils.misc import set_seed

# CORRETTO: eval(class_name) gira nel namespace di rsl_rl.runners.on_policy_runner
# (confermato: "policy_class = eval(self.policy_cfg.pop('class_name'))" in quel
# file), non in un modulo distillation_runner separato che non esiste.
import rsl_rl.runners.on_policy_runner as _opr
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.vision_student_teacher import VisionStudentTeacher
_opr.VisionStudentTeacher = VisionStudentTeacher

class _TBLogger:
    """Adapter minimo: scrive le metriche custom di training_hooks su TensorBoard
    (stesso writer del runner) E su stdout (che via nohup finisce nel file di
    log) — un solo punto, entrambe le destinazioni, nessuna duplicazione I/O."""
    def __init__(self, runner):
        self.runner = runner

    """def log(self, logs: dict, step: int):
        w = self.runner.writer
        if w is not None:
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    w.add_scalar(k, v, step)
        main = {k: v for k, v in logs.items() if "per_dim" not in k}
        print(f"[metrics] it {step:6d} | " + " ".join(f"{k}={v:.4f}" for k, v in main.items()))"""
    def log(self, logs: dict, step: int):
        w = self.runner.writer
        if w is not None:
            for k, v in logs.items():
                if isinstance(v, (int, float)):
                    w.add_scalar(k, v, step)
                elif torch.is_tensor(v):
                    w.add_histogram(k, v, step)
        main = {k: v for k, v in logs.items() if isinstance(v, (int, float)) and "per_dim" not in k}
        print(f"[metrics] it {step:6d} | " + " ".join(f"{k}={v:.4f}" for k, v in main.items()))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlOnPolicyRunnerCfg,
):
    """Train with RSL-RL agent (PPO o Distillation, stesso entry point, stessa
    classe runner — la distinzione vive in agent_cfg.algorithm.class_name)."""
    is_distillation = getattr(agent_cfg.algorithm, "class_name", "") == "Distillation"

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    if any("physics_freq" in arg or "controller_freq" in arg for arg in hydra_args):
        env_cfg.decimation = int(env_cfg.physics_freq / env_cfg.controller_freq)
        env_cfg.sim.dt = 1.0 / env_cfg.physics_freq
        env_cfg.sim.render_interval = env_cfg.decimation
        for attr_name in dir(env_cfg.scene):
            attr = getattr(env_cfg.scene, attr_name)
            if hasattr(attr, "update_period"):
                prev_update_period = attr.update_period
                if hasattr(attr, "force_threshold"):
                    attr.update_period = 1.0 / env_cfg.physics_freq
                else:
                    attr.update_period = 1.0 / env_cfg.controller_freq
                print(f"{attr_name} update period changed from {prev_update_period} to {attr.update_period}")

    env_cfg.seed = agent_cfg.seed
    set_seed(agent_cfg.seed, deterministic = False)   # <-- aggiungere qui, torch/np/random pieni, cudnn resta come già impostato sopra (deterministic=False)
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if agent_cfg.resume:
        if os.path.isfile(agent_cfg.load_checkpoint):
            resume_path = os.path.abspath(agent_cfg.load_checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    if args_cli.video:
        video_interval_steps = args_cli.video_interval_iter * agent_cfg.num_steps_per_env
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % video_interval_steps == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    pre_learn_entry_point = gym.spec(args_cli.task).kwargs.get("pre_learn_entry_point")
    if pre_learn_entry_point is not None:
        import importlib
        mod_name, fn_name = pre_learn_entry_point.split(":")
        mod = importlib.import_module(mod_name)
        pre_learn_fn = getattr(mod, fn_name)
        pre_learn_fn(env.unwrapped, args_cli.task, agent_cfg)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if is_distillation:
        from tensordict import TensorDict

        def _to_student_tensordict(obs_dict):
            n = obs_dict["policy"].shape[0]
            vision_td = TensorDict({"rgb": obs_dict["vision"]["rgb"]}, batch_size=[n])
            return TensorDict({"student": obs_dict["policy"], "vision": vision_td}, batch_size=[n])

        def _wrap_teacher(obs_dict):
            n = obs_dict["policy"].shape[0]
            return TensorDict({"teacher": obs_dict["teacher"]}, batch_size=[n])

        _orig_get_obs = env.get_observations
        _orig_step = env.step

        def get_observations():
            _, extras = _orig_get_obs()
            obs_dict = extras["observations"]
            extras = {**extras, "observations": {**obs_dict, "teacher": _wrap_teacher(obs_dict)}}
            return _to_student_tensordict(obs_dict), extras

        def step(actions):
            _, rew, dones, extras = _orig_step(actions)
            obs_dict = extras["observations"]
            extras = {**extras, "observations": {**obs_dict, "teacher": _wrap_teacher(obs_dict)}}
            return _to_student_tensordict(obs_dict), rew, dones, extras

        env.get_observations = get_observations
        env.step = step

    if is_distillation:
        # ================= RAMO STUDENT (distillazione, BC+DAgger alpha-mixed) =================
        if not args_cli.teacher_jit:
            raise ValueError("--teacher_jit e' obbligatorio con --agent rsl_rl_distillation_cfg_entry_point")

        import Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new as base_cfg

        preflight_checks(env.unwrapped, teacher_jit_path=args_cli.teacher_jit, sanity_steps=200)
        agent_cfg.policy.teacher_path = args_cli.teacher_jit

    

    # UNIFICATO: stessa classe per teacher e student, la cfg (via class_name)
    # decide internamente il training_type ("rl" vs "distillation").
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path, load_optimizer=agent_cfg.load_optimizer)

    if is_distillation:
        patch_alpha_mix(runner.alg, env.unwrapped, alpha=args_cli.alpha)
        patch_training_hooks(
            runner, env.unwrapped,
            R=base_cfg.R, table_z=base_cfg.TABLE_REF_Z, container_pos=base_cfg.CONTAINER_POS,
            z_in=base_cfg.Z_IN, inner_r=base_cfg.INNER_R,
            base_lr=agent_cfg.algorithm.learning_rate,
            max_iterations=agent_cfg.max_iterations,
            logger=_TBLogger(runner),   # <-- aggiunta
            sr_log_interval=50,       # era 100 (default) — SR/fase più fitto, costo zero
            metrics_interval=200,     # era 500 — regression metrics/backbone/motion più frequenti
            eval_interval=1000,       # era 2000 — early-stop check più reattivo
            start_iteration=runner.current_learning_iteration,   # <-- nuovo
        )
    else:
        patch_noise_clamp(runner, max_std_arm=0.35, max_std_hand=0.16)
        patch_entropy_stop(runner, ent_max=9.0, min_iter=500)

    runner.add_git_repo_to_log(__file__)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    except EntropySafeGuard as e:
        print(f"[EARLY STOP - teacher] {e}")
    except KillCriteriaTriggered as e:
        print(f"[EARLY STOP - student] {e}")

    env.close()

    if is_distillation:
        # Sequenziale, non concorrente: l'env di training e' GIA' chiuso sopra.
        evaluate_all_checkpoints(log_dir, base_cfg, num_envs=64, episodes=2)


if __name__ == "__main__":
    main()
    simulation_app.close()