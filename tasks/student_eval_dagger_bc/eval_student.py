# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# =============================================================================
# eval_student.py — eval AGILE-style (metrics + HTML report) per lo student
# DAgger/BC (VisionStudentTeacher, checkpoint nativo RSL-RL: model_XXXX.pt).
#
# DIFF rispetto a eval.py teacher (all marchiate >>> STUDENT EVAL):
#
#   [A] TASK/ENV
#       --task is sempre "Isaac-PickPlace-G1-InspireFTP-Student-v0" (unico
#       gym.register esistente). L'env cfg viene sostituita con
#       PickPlaceG1InspireStudentEnvCfg_EVAL subito after parse_env_cfg(), esatta-
#       mente come fa eval_vision_counterfactual.py. PickPlaceG1InspireStudentEnvCfg_EVAL
#       ha already RSI controllata (P_SCRATCH_STUDENT = P_SCRATCH_1 = 0.85 cold-start),
#       camera nominale (no randomize), no DR massa/attrito/gain — uguale al
#       cold-start used for the teacher.
#
#   [B] LOAD POLICY
#       no OnPolicyRunner. Il checkpoint is un dict nativo RSL-RL con chiave
#       "model_state_dict", loaded via VisionStudentTeacher.load_state_dict().
#
#   [C] OBS ROUTING — BUG CORRETTO
#       RslRlVecEnvWrapper.get_observations() e .step() restituiscono
#       obs_dict["policy"] come tensore flat (36-dim), NON il dict completo con
#       vision/rgb. Per lo student, l'obs completo (student+vision) is available
#       only in extras["observations"], che step() popola ad ogni call. therefore:
#         - init: after env.reset(), ottengo il dict da obs_manager.compute()
#         - loop: uso extras["observations"] after ogni env.step(), NON il tensore
#           flat restituito come primo elemento
#       this is lo stesso pattern di eval_vision_counterfactual.py (verified).
#
#   [D] RESET HISTORY
#       policy.reset(dones=dones) chiamato after ogni step per azzerare la
#       history dell'history-buffer VisionStudentTeacher per gli env terminati.
#
#   [E] NO JIT/ONNX EXPORT — non applicabile allo student.
#
# Task da use: "Isaac-PickPlace-G1-InspireFTP-Student-v0"
# Env var richiesta:
#   G1_BASE_ENV_MODULE=Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo\
#     .tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new
#
# Lancio (per seed, un processo per seed — stesso pattern di eval_vision_counterfactual.py):
#   for s in 0 1 2; do
#     G1_BASE_ENV_MODULE=... \
#     ./isaaclab.sh -p eval_student.py \
#       --task Isaac-PickPlace-G1-InspireFTP-Student-v0 \
#       --checkpoint .../model_3600.pt \
#       --history_len 2 --num_actions 9 \
#       --num_envs 16 --target_episodes 320 \
#       --eval_seed $s \
#       --run_evaluation --save_trajectories --generate_report \
#       --headless \
#       --pickplace_metrics_out /workspace/eval_student_seed${s}.json \
#     > /workspace/eval_student_seed${s}.log 2>&1
#   done
# =============================================================================

import os
import sys

sys.path.insert(0, "/home/alberto/WBC-AGILE/agile/algorithms/rsl_rl")

# >>> PICKPLACE (unchanged dal teacher)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.teacher_eval.pickplace_eval_metrics import (
    PickPlaceMetricsCollector, PickPlaceEvalGeometry, JointGroup
)

import argparse
from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Eval AGILE-style: student DAgger/BC (VisionStudentTeacher).")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument(
    "--task", type=str,
    default="Isaac-PickPlace-G1-InspireFTP-Student-v0",
    help="Task registrato. Default: Isaac-PickPlace-G1-InspireFTP-Student-v0. "
         "L'env cfg viene sostituita internamente con PickPlaceG1InspireStudentEnvCfg_EVAL.",
)
parser.add_argument("--run_evaluation", action="store_true")
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--num_steps", type=int, default=10000)
parser.add_argument("--metrics_file", type=str, default=None)
parser.add_argument("--save_trajectories", action="store_true", default=False)
parser.add_argument("--trajectory_fields", type=str, nargs="+", default=None)
parser.add_argument("--eval_config", type=str, default=None)
parser.add_argument("--generate_report", action="store_true", default=False)
parser.add_argument("--noise_scale", type=float, default=None)
parser.add_argument("--noise_seed", type=int, default=None)

# >>> PICKPLACE (unchanged dal teacher)
parser.add_argument("--eval_seed", type=int, default=None)
parser.add_argument("--pickplace_metrics_out", type=str, default=None)
parser.add_argument("--target_episodes", type=int, default=None)

# >>> STUDENT EVAL
parser.add_argument(
    "--student_checkpoint", type=str, required=True,
    help="Path a model_XXXX.pt — checkpoint nativo RSL-RL (chiave 'model_state_dict'). "
         "Nome diverso da --checkpoint apposta: quest'ultimo e' gia' registrato da "
         "cli_args.add_rsl_rl_args() per l'ActorCritic RL, non usato qui.",
)
parser.add_argument(
    "--history_len", type=int, default=2,
    help="Deve combaciare col run: model_3600.pt -> 2. "
         "Valore sbagliato = size-mismatch esplicito a load_state_dict.",
)
parser.add_argument(
    "--num_actions", type=int, default=9,
    help="Dim azione student (arm 7 + hand-alpha 2 = 9).",
)
parser.add_argument(
    "--log_dir", type=str, default=None,
    help="Output dir. Default: dirname(--checkpoint).",
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# Lo student richiede la camera SEMPRE — enable_cameras obbligatorio
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- post-launch imports ----
import gymnasium as gym
import time
import torch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import parse_env_cfg

import agile.rl_env.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401

import Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks  # noqa

# >>> PICKPLACE (unchanged dal teacher)
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new_v31 import (
    TABLE_REF_Z, CONTAINER_POS, Z_IN, INNER_R,
    LEFT_ARM_JOINTS, FINGER_JOINTS, THUMB_JOINTS,
)
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import (
    rewards_viral_v26 as R,
)

if args_cli.eval_seed is not None:
    import random, numpy as np
    random.seed(args_cli.eval_seed)
    np.random.seed(args_cli.eval_seed)
    torch.manual_seed(args_cli.eval_seed)
    torch.cuda.manual_seed_all(args_cli.eval_seed)
    print(f"[INFO] Eval seed: {args_cli.eval_seed}")

import agile.isaaclab_extras.monkey_patches
from agile.algorithms.evaluation.evaluator import PolicyEvaluator
from agile.rl_env.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

# >>> STUDENT EVAL: import of the classe real e STUDENT_OBS_DIM
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.vision_student_teacher import (
    VisionStudentTeacher,
)
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.envs.student_obs_cfg import (
    STUDENT_OBS_DIM,
)
# >>> STUDENT EVAL: env cfg EVAL (used per override below)
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_student_env_cfg import (
    PickPlaceG1InspireStudentEnvCfg_EVAL,
)


# =============================================================================
# LOAD POLICY
# =============================================================================
def load_student_policy(
    checkpoint_path: str,
    device: torch.device,
    history_len: int,
    num_actions: int,
) -> VisionStudentTeacher:
    """load VisionStudentTeacher da checkpoint nativo RSL-RL (model_state_dict).

    because NON torch.jit.load: model_3600.pt is saved by runner.save() come
    dict Python, non come TorchScript. (Confermato: chat 'Valutazione progresso
    training studente' 2026-09, chiavi effettive: model_state_dict /
    optimizer_state_dict / iter / infos.)

    because NON StudentPolicy.load_trainable_state_dict: StudentPolicy is codice
    morto — il path di training real usa VisionStudentTeacher via Distillation.
    """
    ckpt_path = os.path.abspath(checkpoint_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint student non trovato: {ckpt_path}")

    print(f"[INFO] Loading student checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ck, dict) or "model_state_dict" not in ck:
        raise KeyError(
            "'model_state_dict' non trovata. Atteso checkpoint nativo RSL-RL "
            "di VisionStudentTeacher (runner.save()), non un TorchScript JIT."
        )
    state = ck["model_state_dict"]
    # enable_augment dedotto dal checkpoint stesso: se non combacia col run
    # -> size/key mismatch esplicito a load_state_dict(strict=True)
    has_aug = any(k.startswith("vision.aug.") for k in state)

    policy = VisionStudentTeacher(
        num_actor_obs=1,    # ignorato from the classe (usa STUDENT_OBS_DIM interno)
        num_critic_obs=1,   # idem
        num_actions=num_actions,
        teacher_path="",    # eval student-only: no teacher JIT
        proprio_dim=STUDENT_OBS_DIM,
        enable_augment=has_aug,
        device=device,
        history_len=history_len,
    ).to(device)

    try:
        policy.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(
            f"load_state_dict(strict=True) fallito — verifica che --history_len="
            f"{history_len} e --num_actions={num_actions} combacino con il run "
            f"che ha prodotto il checkpoint. Errore: {e}"
        ) from e

    policy.eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    iter_saved = ck.get("iter", "N/A")
    print(f"[INFO] VisionStudentTeacher caricata OK | iter_saved={iter_saved} | "
          f"history_len={history_len} | num_actions={num_actions} | "
          f"enable_augment={has_aug} (disattivo in eval())")
    return policy


# =============================================================================
# OBS ROUTING
# =============================================================================
def _extract_student_obs_from_dict(obs_dict: dict, env) -> tuple[torch.Tensor, torch.Tensor]:
    """(proprio_36, rgb) dal dict completo dell'ObservationManager.

    obs_dict ha struttura: {"policy": Tensor[N,36], "student": Tensor[N,36],
                             "teacher": Tensor[N,49], "vision": {"rgb": Tensor[N,H,W,3]}}
    Usiamo "student" se presente, altrimenti "policy" (alias in StudentObservationsCfg).
    """
    proprio = obs_dict.get("student", obs_dict.get("policy"))
    if proprio is None:
        raise KeyError(f"Chiavi disponibili: {list(obs_dict.keys())}")

    rgb = env.unwrapped.scene["head_cam"].data.output["rgb"]
    if not torch.is_tensor(rgb) or rgb.ndim != 4:
        raise ValueError(f"RGB atteso Tensor (N,H,W,3), shape ricevuta: {getattr(rgb, 'shape', type(rgb))}")
    return proprio, rgb


def _get_initial_obs_dict(env: RslRlVecEnvWrapper) -> dict:
    """Ottiene il dict completo after reset().

    RslRlVecEnvWrapper.reset() restituisce obs_dict["policy"] (flat) come primo
    elemento, non il dict completo. Usiamo direttamente observation_manager.compute()
    for the dict con vision/rgb — stesso pattern di eval_vision_counterfactual.py.
    """
    env.env.reset()
    env.unwrapped.sim.render()
    obs_dict = env.unwrapped.observation_manager.compute()
    rgb = env.unwrapped.scene["head_cam"].data.output["rgb"]
    obs_dict["vision"] = {"rgb": rgb}
    return obs_dict


def _apply_env_overrides(env_cfg, eval_config):
    """unchanged dal teacher eval.py."""
    if eval_config is None:
        return
    overrides = eval_config.env_overrides
    episode_length = None
    if overrides and overrides.episode_length_s is not None:
        episode_length = overrides.episode_length_s
    elif eval_config.episode_length_s is not None:
        episode_length = eval_config.episode_length_s
    if episode_length is not None and hasattr(env_cfg, "episode_length_s"):
        env_cfg.episode_length_s = episode_length
        print(f"[INFO] Overriding episode_length_s -> {episode_length:.1f}s")
    num_envs = None
    if overrides and overrides.num_envs is not None:
        num_envs = overrides.num_envs
    elif eval_config.num_envs is not None:
        num_envs = eval_config.num_envs
    if num_envs is not None and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
        print(f"[INFO] Overriding num_envs -> {num_envs}")
    if overrides and overrides.events and hasattr(env_cfg, "events") and env_cfg.events is not None:
        if overrides.events.disable_all:
            env_cfg.events = None
        elif overrides.events.disable_interval_events:
            for ename in [n for n in dir(env_cfg.events) if not n.startswith("_")]:
                ev = getattr(env_cfg.events, ename, None)
                if ev and hasattr(ev, "mode") and ev.mode == "interval":
                    delattr(env_cfg.events, ename)
        elif overrides.events.disable_specific:
            for ename in overrides.events.disable_specific:
                if hasattr(env_cfg.events, ename):
                    delattr(env_cfg.events, ename)


# =============================================================================
# MAIN
# =============================================================================
def main():
    # >>> STUDENT EVAL [A]: parse_env_cfg on the task registrato, poi sostituisci
    # la cfg con PickPlaceG1InspireStudentEnvCfg_EVAL (non ha gym.register
    # proprio). parse_env_cfg restituisce PickPlaceG1InspireStudentEnvCfg; la
    # sostituiamo direttamente con l'istanza EVAL previously di gym.make().
    _ = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env_cfg = PickPlaceG1InspireStudentEnvCfg_EVAL()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    print(f"[INFO] Usando PickPlaceG1InspireStudentEnvCfg_EVAL "
          f"(num_envs={args_cli.num_envs}, device={args_cli.device})")

    eval_config = None
    if args_cli.eval_config:
        from agile.algorithms.evaluation.eval_config import EvalConfig
        eval_config = EvalConfig.from_yaml(args_cli.eval_config)
        _apply_env_overrides(env_cfg, eval_config)

    # agent_cfg: per compatibilità con cli_args (device, seed) — non avvia PPO
    #agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    agent_cfg = None
    log_dir = args_cli.log_dir or os.path.dirname(os.path.abspath(args_cli.student_checkpoint))
    os.makedirs(log_dir, exist_ok=True)
    resume_path = os.path.abspath(args_cli.student_checkpoint)
    print(f"[INFO] log_dir = {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        env = gym.wrappers.RecordVideo(env, **{
            "video_folder": os.path.join(log_dir, "videos", "eval_student"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        })

    env = RslRlVecEnvWrapper(env)

    # >>> STUDENT EVAL [B]: carico VisionStudentTeacher, non ActorCritic/JIT
    policy = load_student_policy(
        resume_path, env.unwrapped.device,
        history_len=args_cli.history_len,
        num_actions=args_cli.num_actions,
    )
    print("[INFO] Nessun JIT/ONNX export (student non è ActorCritic RSL-RL).")

    dt = env.unwrapped.step_dt

    metrics_path = None
    if args_cli.metrics_file:
        metrics_path = os.path.dirname(args_cli.metrics_file)
        os.makedirs(metrics_path, exist_ok=True)

    if args_cli.run_evaluation:
        print("[INFO] Running default motion metrics evaluator (AGILE PolicyEvaluator).")
        if eval_config is not None:
            total_episodes = eval_config.num_envs * eval_config.num_episodes
        else:
            total_episodes = args_cli.num_envs
        print(f"[INFO] Total episodes target: {total_episodes}")

        joint_group_config = (eval_config.joint_groups
                              if eval_config is not None and eval_config.joint_groups else None)

        evaluator = PolicyEvaluator(
            env,
            task_name=args_cli.task,
            metrics_path=metrics_path,
            total_envs_target=total_episodes,
            verbose=True,
            save_trajectories=args_cli.save_trajectories,
            trajectory_fields=args_cli.trajectory_fields,
            joint_group_config=joint_group_config,
            provenance={
                "checkpoint": resume_path,
                "policy_class": "VisionStudentTeacher",
                "task": args_cli.task,
                "env_cfg_class": "PickPlaceG1InspireStudentEnvCfg_EVAL",
                "eval_config": args_cli.eval_config,
                "num_envs": env.num_envs,
                "num_steps": args_cli.num_steps,
                "history_len": args_cli.history_len,
                "num_actions": args_cli.num_actions,
                "noise_scale": args_cli.noise_scale,
                "noise_seed": args_cli.noise_seed,
                "eval_seed": args_cli.eval_seed,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "command_line": " ".join(sys.argv),
            },
        )

    # >>> PICKPLACE collector (unchanged dal teacher)
    joint_groups = [
        JointGroup(name="arm", joint_names=LEFT_ARM_JOINTS),
        JointGroup(name="hand", joint_names=FINGER_JOINTS + THUMB_JOINTS),
    ]
    pickplace_collector = PickPlaceMetricsCollector(
        env=env,
        R_module=R,
        geometry=PickPlaceEvalGeometry(
            table_ref_z=TABLE_REF_Z,
            container_pos=CONTAINER_POS,
            z_in=Z_IN,
            inner_r=INNER_R,
        ),
        joint_groups=joint_groups,
        dt=dt,
        provenance={
            "checkpoint": resume_path,
            "policy_class": "VisionStudentTeacher",
            "task": args_cli.task,
            "env_cfg_class": "PickPlaceG1InspireStudentEnvCfg_EVAL",
            "eval_seed": args_cli.eval_seed,
            "num_envs": env.num_envs,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        verbose=True,
    )

    # >>> STUDENT EVAL [C]: primo obs_dict con rgb — via observation_manager,
    # non da env.reset() (che restituisce only il tensore "policy" flat)
    obs_dict = _get_initial_obs_dict(env)

    print("[INFO] Running evaluation...")
    timestep = 0
    num_steps = 0

    noise_generator = None
    if args_cli.noise_scale is not None and args_cli.noise_scale > 0:
        noise_generator = torch.Generator(device=env.unwrapped.device)
        if args_cli.noise_seed is not None:
            noise_generator.manual_seed(args_cli.noise_seed)
        print(f"[INFO] Obs noise: scale={args_cli.noise_scale}, seed={args_cli.noise_seed}")

    while simulation_app.is_running() and num_steps < args_cli.num_steps:
        start_time = time.time()

        with torch.inference_mode():
            # >>> STUDENT EVAL [C]: estrai proprio+rgb dal dict completo
            proprio, rgb = _extract_student_obs_from_dict(obs_dict, env)

            if noise_generator is not None:
                proprio = proprio + args_cli.noise_scale * torch.randn(
                    proprio.shape, device=proprio.device, generator=noise_generator
                )

            # act_inference: deterministico (no sampling, no update_norm, no sensor delay)
            actions = policy.act_inference({"student": proprio, "vision": {"rgb": rgb}})

            # >>> PICKPLACE: azione pre-step per action-rate/accel
            pickplace_collector.observe_action(actions)

            # env step: il tensore flat (obs["policy"]) viene ignorato;
            # obs_dict completo (con vision/rgb) is in extras["observations"]
            _, _, dones, extras = env.step(actions)

            # >>> STUDENT EVAL [C]: Update obs_dict for the prossimo step
            obs_dict = extras["observations"]

            pickplace_collector.step(dones, extras)

            # >>> STUDENT EVAL [D]: reset history per gli env terminati
            policy.reset(dones=dones)

        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

        num_steps += 1

        if args_cli.run_evaluation:
            done = evaluator.collect(dones, extras)
            if done:
                break

        if (args_cli.target_episodes is not None
                and pickplace_collector.num_episodes_done >= args_cli.target_episodes):
            print(f"[INFO] Target episodi raggiunto ({pickplace_collector.num_episodes_done}), interrompo.")
            break

    if args_cli.run_evaluation:
        if evaluator._num_envs_evaluated < evaluator._total_envs_target:
            print(f"[INFO] Eval incompleta: {evaluator._num_envs_evaluated}/"
                  f"{evaluator._total_envs_target} episodi completati")
        evaluator.conclude()

        if args_cli.save_trajectories and args_cli.generate_report:
            print("\n[INFO] Generating HTML report...")
            try:
                from agile.algorithms.evaluation.report_generator import TrajectoryReportGenerator
                if evaluator._metrics_path:
                    generator = TrajectoryReportGenerator(evaluator._metrics_path)
                    report_path = generator.generate_full_report(
                        episode_ids="all", include_all_joints=True, open_browser=False,
                    )
                    print(f"[INFO] Report: {report_path}")
                else:
                    print("[WARNING] No metrics_path, report skipped.")
            except Exception as e:
                import traceback
                print(f"[ERROR] Report generation failed: {e}")
                traceback.print_exc()

    pp_out = args_cli.pickplace_metrics_out or os.path.join(log_dir, "pickplace_metrics.json")
    pickplace_collector.conclude(out_path=pp_out)

    env.close()


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Evaluation failed: {e}", flush=True)
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()

    if exit_code != 0:
        sys.exit(exit_code)