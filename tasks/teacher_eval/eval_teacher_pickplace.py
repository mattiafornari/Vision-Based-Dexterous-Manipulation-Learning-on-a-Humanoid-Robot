# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# =============================================================================
# FORK di scripts/eval.py (WBC-AGILE) per l'evaluation del teacher pick&place
# G1 + Inspire RH56DFTP. Le sezioni aggiunte rispetto all'originale sono
# delimitate da `# >>> PICKPLACE EVAL ADDITION START/END`.
# Dettaglio delle modifiche: v. EVAL_TEACHER_PATCH.md
# =============================================================================

import os
import sys

sys.path.insert(0, "/home/alberto/WBC-AGILE/agile/algorithms/rsl_rl")

# >>> PICKPLACE EVAL ADDITION START
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.teacher_eval.pickplace_eval_metrics import (
    PickPlaceMetricsCollector, PickPlaceEvalGeometry, JointGroup
)
# >>> PICKPLACE EVAL ADDITION END

"""Script to evaluate a checkpoint of an RL agent from RSL-RL (pick&place teacher)."""

"""Launch Isaac Sim Simulator first."""

# flake8: noqa

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent trained with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument(
    "--video_length",
    type=int,
    default=200,
    help="Length of the recorded video (in steps).",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--run_evaluation",
    action="store_true",
    help="Run evaluation.",
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=False,
    help="Run in real-time, if possible.",
)
parser.add_argument(
    "--num_steps",
    type=int,
    default=10000,
    help="Number of steps to run the agent.",
)
parser.add_argument(
    "--metrics_file",
    type=str,
    default=None,
    help="Path to save metrics JSON file directly.",
)
parser.add_argument(
    "--save_trajectories",
    action="store_true",
    default=False,
    help="Save episode trajectory data to parquet files for offline analysis.",
)
parser.add_argument(
    "--trajectory_fields",
    type=str,
    nargs="+",
    default=None,
    help="Specific fields to save in trajectories (e.g., joint_pos joint_vel root_pos). Default: save all fields.",
)
parser.add_argument(
    "--eval_config",
    type=str,
    default=None,
    help="Path to YAML file with deterministic evaluation scenario configuration.",
)
parser.add_argument(
    "--generate_report",
    action="store_true",
    default=False,
    help="Automatically generate HTML report after evaluation (requires --save_trajectories).",
)
parser.add_argument(
    "--export_io",
    action="store_true",
    default=False,
    help="Export IO descriptor YAML file to the exported policy directory.",
)
parser.add_argument(
    "--random_commands",
    type=str,
    nargs="+",
    default=None,
    help=(
        "Enable random command scheduling. Specify which fields to randomize: "
        "lin_vel_x, lin_vel_y, ang_vel_z, base_height, or 'all'. "
        "Example: --random_commands lin_vel_x ang_vel_z"
    ),
)
parser.add_argument(
    "--random_interval",
    type=float,
    default=2.0,
    help="Seconds between random command resamples (default: 2.0).",
)
parser.add_argument(
    "--random_seed",
    type=int,
    default=None,
    help="RNG seed for random command scheduling (default: non-deterministic).",
)
parser.add_argument(
    "--noise_scale",
    type=float,
    default=None,
    help="Gaussian noise standard deviation to add to observations before policy inference. "
    "Useful for stress-testing policy robustness.",
)
parser.add_argument(
    "--noise_seed",
    type=int,
    default=None,
    help="RNG seed for observation noise injection (default: non-deterministic).",
)

# >>> PICKPLACE EVAL ADDITION START
parser.add_argument(
    "--eval_seed", type=int, default=None,
    help="Seed globale (torch/numpy/random) per riproducibilità dell'eval "
         "pick&place. Indipendente dal --seed di rsl_rl.",
)
parser.add_argument(
    "--pickplace_metrics_out", type=str, default=None,
    help="Path JSON di output per le metriche custom pick&place. "
         "Default: <log_dir>/pickplace_metrics.json",
)
parser.add_argument(
    "--target_episodes", type=int, default=None,
    help="Numero totale di episodi da raccogliere per le metriche pick&place; "
         "il loop si interrompe appena raggiunto.",
)
# >>> PICKPLACE EVAL ADDITION END

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import pickle
import time
import torch

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

import agile.rl_env.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401, E402

import Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks  # noqa

# >>> PICKPLACE EVAL ADDITION START
# Import DIRETTO dal file env cfg — MAI dai default interni a rewards_viral_v26.py
# (default STALE confermati dal dump di config reale: Z_IN=0.728, INNER_R=0.08,
# usati tuttora dal reward `place`, ma NON da nessuna funzione chiamata da
# questo collector). Costanti correnti confermate: TABLE_REF_Z=0.72,
# CONTAINER_POS=(0.071,0.526,0.756), Z_IN=0.756, INNER_R=0.09 — verifica solo
# il path del modulo secondo la struttura reale del pacchetto task nel tuo repo.
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new_v31 import (
    TABLE_REF_Z, CONTAINER_POS, Z_IN, INNER_R,
    LEFT_ARM_JOINTS, FINGER_JOINTS, THUMB_JOINTS,
)
# Modulo reward confermato: rewards_viral_v26.py (import riga 71 di
# pickplace_g1_inspireftp_flat_env_cfg_new.py, confermato anche dal dump di
# configurazione: tutti i RewardsCfg.func puntano a questo modulo).
"""from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import (
    rewards_viral_v26 as R,
)"""
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import (
    rewards_viral as R,
)

if args_cli.eval_seed is not None:
    import random
    import numpy as np
    random.seed(args_cli.eval_seed)
    np.random.seed(args_cli.eval_seed)
    torch.manual_seed(args_cli.eval_seed)
    torch.cuda.manual_seed_all(args_cli.eval_seed)
    print(f"[INFO] Eval seed impostato: {args_cli.eval_seed}")
# >>> PICKPLACE EVAL ADDITION END

import agile.isaaclab_extras.monkey_patches
from rsl_rl.runners import OnPolicyRunner
from agile.algorithms.evaluation.evaluator import PolicyEvaluator
from agile.rl_env.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from agile.rl_env.rsl_rl import export_policy_as_jit, export_policy_as_onnx


def _apply_env_overrides(env_cfg, eval_config):
    """Apply environment overrides from eval config."""
    if eval_config is None:
        return

    overrides = eval_config.env_overrides

    episode_length = None
    if overrides and overrides.episode_length_s is not None:
        episode_length = overrides.episode_length_s
    elif eval_config.episode_length_s is not None:
        episode_length = eval_config.episode_length_s

    if episode_length is not None and hasattr(env_cfg, "episode_length_s"):
        original_length = env_cfg.episode_length_s
        env_cfg.episode_length_s = episode_length
        print(f"[INFO] Overriding episode length: {original_length:.1f}s -> {episode_length:.1f}s")

    num_envs = None
    if overrides and overrides.num_envs is not None:
        num_envs = overrides.num_envs
    elif eval_config.num_envs is not None:
        num_envs = eval_config.num_envs

    if num_envs is not None and hasattr(env_cfg.scene, "num_envs"):
        original_num_envs = env_cfg.scene.num_envs
        env_cfg.scene.num_envs = num_envs
        print(f"[INFO] Overriding num_envs: {original_num_envs} -> {num_envs}")

    if overrides and overrides.events and hasattr(env_cfg, "events") and env_cfg.events is not None:
        if overrides.events.disable_all:
            env_cfg.events = None
            print("[INFO] Disabled all environment events")

        elif overrides.events.disable_interval_events:
            events_to_remove = []
            for event_name in dir(env_cfg.events):
                if not event_name.startswith("_"):
                    event = getattr(env_cfg.events, event_name, None)
                    if event and hasattr(event, "mode") and event.mode == "interval":
                        events_to_remove.append(event_name)

            for event_name in events_to_remove:
                delattr(env_cfg.events, event_name)

            if events_to_remove:
                print(f"[INFO] Disabled interval events: {events_to_remove}")

        elif overrides.events.disable_specific:
            disabled_events = []
            for event_name in overrides.events.disable_specific:
                if hasattr(env_cfg.events, event_name):
                    delattr(env_cfg.events, event_name)
                    disabled_events.append(event_name)
                else:
                    print(f"[WARNING] Event '{event_name}' not found in env config")

            if disabled_events:
                print(f"[INFO] Disabled events: {disabled_events}")


def load_policy(resume_path, env, agent_cfg):
    """Load policy from either TorchScript or regular checkpoint."""
    device = env.unwrapped.device

    try:
        policy = torch.jit.load(resume_path, map_location=device)
        policy.eval()

        if hasattr(policy, "is_recurrent") and policy.is_recurrent:
            print(
                "[INFO] Detected recurrent TorchScript policy, falling back to regular checkpoint for batched evaluation"
            )
        else:
            print(f"[INFO] Loaded TorchScript policy from: {resume_path}")
            print("[INFO] TorchScript policies are self-contained (include normalizer)")
            return policy, None

    except (RuntimeError, AttributeError, pickle.UnpicklingError) as e:
        print(f"[INFO] Not a TorchScript file (error: {type(e).__name__}), loading as regular checkpoint...")

    try:
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        ppo_runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=None,
            device=agent_cfg.device,
        )
        ppo_runner.load(resume_path)

        policy = ppo_runner.get_inference_policy(device=device)
        print("[INFO] Successfully loaded regular checkpoint")
        return policy, ppo_runner

    except Exception as e:
        raise RuntimeError(
            f"Failed to load checkpoint from {resume_path}. "
            f"Tried both TorchScript and regular checkpoint formats. Error: {e}"
        ) from e


def main():
    """Evaluate RSL-RL agent (pick&place teacher)."""
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )

    if hasattr(env_cfg, "eval"):
        env_cfg.eval()

    eval_config = None
    if args_cli.eval_config:
        from agile.algorithms.evaluation.eval_config import EvalConfig

        print(f"[INFO] Loading evaluation scenario from: {args_cli.eval_config}")
        eval_config = EvalConfig.from_yaml(args_cli.eval_config)
        _apply_env_overrides(env_cfg, eval_config)

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        try:
            from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
        except ImportError:
            print("[ERROR] Pretrained checkpoint feature not available in this Isaac Lab version.")
            return

        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    _call_pre_learn_hook(env.unwrapped, args_cli.task, agent_cfg)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env)

    policy, ppo_runner = load_policy(resume_path, env, agent_cfg)

    export_model_dir = None
    if ppo_runner is not None:
        try:
            export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
            export_policy_as_jit(
                ppo_runner.alg.policy,
                ppo_runner.obs_normalizer,
                path=export_model_dir,
                filename="policy.pt",
            )
            export_policy_as_onnx(
                ppo_runner.alg.policy,
                normalizer=ppo_runner.obs_normalizer,
                path=export_model_dir,
                filename="policy.onnx",
            )
            print("[INFO] Successfully exported policy to JIT and ONNX")
        except Exception as e:
            print(f"[WARNING] Failed to export policy (continuing evaluation anyway): {e}")
    else:
        print("[INFO] Skipping export (policy already in TorchScript format)")
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if args_cli.export_io:
        if export_model_dir:
            print(f"[INFO] Exporting IO descriptor to {export_model_dir}...")
            try:
                import subprocess

                script_dir = os.path.dirname(os.path.abspath(__file__))
                export_script = os.path.join(script_dir, "export_IODescriptors.py")

                cmd = [
                    sys.executable,
                    export_script,
                    "--task",
                    args_cli.task,
                    "--output_dir",
                    export_model_dir,
                    "--headless",
                ]

                result = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print("[INFO] Successfully exported IO descriptor")
                if result.stdout:
                    print(result.stdout)
            except subprocess.CalledProcessError as e:
                print(f"[WARNING] Failed to export IO descriptor: {e}")
                if e.stderr:
                    print(f"[ERROR] {e.stderr}")
            except Exception as e:
                print(f"[WARNING] Failed to export IO descriptor: {e}")
        else:
            print("[WARNING] Cannot export IO descriptor: export directory not available")

    dt = env.unwrapped.step_dt

    scheduler = None
    if args_cli.random_commands is not None:
        from agile.algorithms.evaluation.random_command_scheduler import RandomCommandScheduler

        scheduler = RandomCommandScheduler(
            env,
            randomize_fields=args_cli.random_commands,
            interval=args_cli.random_interval,
            seed=args_cli.random_seed,
            verbose=True,
        )
    elif eval_config is not None:
        # >>> PICKPLACE EVAL ADDITION START
        # Task fixed-base senza CommandManager (commands=None in
        # PickPlaceG1InspireEnvCfg): VelocityHeightScheduler richiede
        # cfg.commands.base_velocity.ranges, strutturalmente assente qui.
        # env_overrides (episode_length/num_envs/eventi) e' gia' applicato
        # da _apply_env_overrides() prima della creazione dell'env: nessuno
        # scheduler serve per questo task.
        if getattr(env.unwrapped.cfg, "commands", None) is None:
            print("[INFO] Task senza command manager — skip VelocityHeightScheduler.")
            scheduler = None
        else:
            from agile.algorithms.evaluation.velocity_height_scheduler import VelocityHeightScheduler

            # Validate num_envs matches
            if eval_config.num_envs != args_cli.num_envs:
                print(f"[INFO] Config specifies {eval_config.num_envs} envs but {args_cli.num_envs} was used.")
                if env.num_envs != eval_config.num_envs:
                    print(
                        f"[WARNING] Config specifies {eval_config.num_envs} envs but "
                        f"{env.num_envs} were created. Using {env.num_envs}."
                    )
                    eval_config.num_envs = env.num_envs

            scheduler = VelocityHeightScheduler(env, eval_config, verbose=True)
        # >>> PICKPLACE EVAL ADDITION END

    metrics_path = None
    if args_cli.metrics_file:
        metrics_path = os.path.dirname(args_cli.metrics_file)
        os.makedirs(metrics_path, exist_ok=True)

    if args_cli.run_evaluation:
        print("[INFO] Running default motion metrics evaluator.")
        if args_cli.save_trajectories and args_cli.trajectory_fields:
            print(f"[INFO] Saving fields: {args_cli.trajectory_fields}")
        else:
            print("[INFO] Saving all trajectory fields.")

        joint_group_config = None
        if eval_config is not None and eval_config.joint_groups:
            joint_group_config = eval_config.joint_groups
            print(f"[INFO] Using joint groups from config: {list(joint_group_config.keys())}")
        else:
            print("[INFO] No joint groups specified, using 'default' group with all joints")

        if eval_config is not None:
            total_episodes = eval_config.num_envs * eval_config.num_episodes
            print(
                f"[INFO] Will collect {total_episodes} episodes ({eval_config.num_envs} envs × {eval_config.num_episodes} episodes each)"
            )
        else:
            total_episodes = args_cli.num_envs
            print(f"[INFO] Will collect {total_episodes} episodes")

        provenance = {
            "checkpoint": str(resume_path),
            "task": args_cli.task,
            "eval_config": args_cli.eval_config,
            "num_envs": env.num_envs,
            "num_steps": args_cli.num_steps,
            "noise_scale": args_cli.noise_scale,
            "noise_seed": args_cli.noise_seed,
            "random_commands": args_cli.random_commands,
            "random_interval": args_cli.random_interval,
            "random_seed": args_cli.random_seed,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "command_line": " ".join(sys.argv),
        }

        evaluator = PolicyEvaluator(
            env,
            task_name=args_cli.task,
            metrics_path=metrics_path,
            total_envs_target=total_episodes,
            verbose=True,
            save_trajectories=args_cli.save_trajectories,
            trajectory_fields=args_cli.trajectory_fields,
            joint_group_config=joint_group_config,
            provenance=provenance,
        )

    # >>> PICKPLACE EVAL ADDITION START
    joint_groups = [
        JointGroup(name="arm", joint_names=LEFT_ARM_JOINTS),
        JointGroup(name="hand", joint_names=FINGER_JOINTS + THUMB_JOINTS),
    ]
    geometry = PickPlaceEvalGeometry(
        table_ref_z=TABLE_REF_Z,
        container_pos=CONTAINER_POS,
        z_in=Z_IN,
        inner_r=INNER_R,
    )
    pickplace_collector = PickPlaceMetricsCollector(
        env=env,
        R_module=R,
        geometry=geometry,
        joint_groups=joint_groups,
        dt=dt,
        provenance={
            "checkpoint": str(resume_path),
            "task": args_cli.task,
            "eval_config": args_cli.eval_config,
            "eval_seed": args_cli.eval_seed,
            "num_envs": env.num_envs,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        verbose=True,
    )
    # >>> PICKPLACE EVAL ADDITION END

    env.reset()
    if scheduler:
        scheduler.reset()

    print("[INFO] Running evaluation...")
    obs, _ = env.get_observations()
    timestep = 0
    num_steps = 0

    is_tensordict_obs = isinstance(obs, dict) or (
        hasattr(obs, "values") and callable(getattr(obs, "values", None)) and not isinstance(obs, torch.Tensor)
    )

    noise_generator = None
    if args_cli.noise_scale is not None and args_cli.noise_scale > 0:
        noise_generator = torch.Generator(device=env.unwrapped.device)
        if args_cli.noise_seed is not None:
            noise_generator.manual_seed(args_cli.noise_seed)
        print(f"[INFO] Observation noise enabled: scale={args_cli.noise_scale}, seed={args_cli.noise_seed}")

    while simulation_app.is_running() and num_steps < args_cli.num_steps:
        start_time = time.time()

        with torch.inference_mode():
            if scheduler:
                scheduler.update(dt)
            if is_tensordict_obs and ppo_runner is None:
                obs_tensor = torch.cat([v.flatten(start_dim=1) for v in obs.values()], dim=-1)
            else:
                obs_tensor = obs

            if noise_generator is not None:
                if isinstance(obs_tensor, torch.Tensor):
                    obs_tensor = obs_tensor + args_cli.noise_scale * torch.randn(
                        obs_tensor.shape, device=obs_tensor.device, generator=noise_generator
                    )
                else:
                    for key in obs_tensor:
                        val = obs_tensor[key]
                        obs_tensor[key] = val + args_cli.noise_scale * torch.randn(
                            val.shape, device=val.device, generator=noise_generator
                        )

            # agent stepping
            actions = policy(obs_tensor)
            # >>> PICKPLACE EVAL ADDITION: azione RAW pre-step, per action-rate/accel
            pickplace_collector.observe_action(actions)
            # env stepping
            obs, _, dones, extras = env.step(actions)
            pickplace_collector.step(dones, extras)
            
            if scheduler:
                scheduler.reapply_commands()
                obs, extras = env.get_observations()

                if "observations" in extras:
                    obs_dict = extras["observations"]
                    if "eval" in obs_dict:
                        eval_obs = obs_dict["eval"]
                        obs_manager = env.unwrapped.observation_manager

                        if isinstance(eval_obs, dict) and "commands" in eval_obs:
                            commands_tensor = eval_obs["commands"]
                            for env_id, command_tensor in scheduler.active_commands.items():
                                if command_tensor is not None:
                                    if commands_tensor.dim() == 3:
                                        commands_tensor[env_id, 0, :] = command_tensor
                                    elif commands_tensor.dim() == 2:
                                        commands_tensor[env_id, :] = command_tensor
                        elif isinstance(eval_obs, torch.Tensor) and "eval" in obs_manager.active_terms:
                            term_names = obs_manager.active_terms["eval"]
                            term_dims = obs_manager.group_obs_term_dim["eval"]

                            if "commands" in term_names:
                                cmd_idx = term_names.index("commands")
                                start_idx = sum((d[0] if isinstance(d, tuple) else d) for d in term_dims[:cmd_idx])
                                cmd_dim = (
                                    term_dims[cmd_idx][0]
                                    if isinstance(term_dims[cmd_idx], tuple)
                                    else term_dims[cmd_idx]
                                )

                                for env_id, command_tensor in scheduler.active_commands.items():
                                    if command_tensor is not None:
                                        eval_obs[env_id, start_idx : start_idx + cmd_dim] = command_tensor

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

        if (
            args_cli.target_episodes is not None
            and pickplace_collector.num_episodes_done >= args_cli.target_episodes
        ):
            print(
                f"[INFO] Target episodi pick&place raggiunto "
                f"({pickplace_collector.num_episodes_done}), interrompo."
            )
            break
        # >>> PICKPLACE EVAL ADDITION END

    if args_cli.run_evaluation:
        if evaluator._num_envs_evaluated < evaluator._total_envs_target:
            print(
                f"[INFO] Evaluation incomplete: {evaluator._num_envs_evaluated}/{evaluator._total_envs_target} episodes completed"
            )
        evaluator.conclude()

        if args_cli.save_trajectories and args_cli.generate_report:
            print("\n[INFO] Generating HTML report...")
            try:
                from agile.algorithms.evaluation.report_generator import TrajectoryReportGenerator

                if evaluator._metrics_path:
                    generator = TrajectoryReportGenerator(evaluator._metrics_path)
                    report_path = generator.generate_full_report(
                        episode_ids="all",
                        include_all_joints=True,
                        open_browser=False,
                    )
                    print(f"[INFO] Report generated: {report_path}")
                else:
                    print("[WARNING] Cannot generate report: no metrics path available")
            except Exception as e:
                print(f"[ERROR] Failed to generate report: {e}")
                import traceback

                traceback.print_exc()

    # >>> PICKPLACE EVAL ADDITION START
    pp_out = args_cli.pickplace_metrics_out or os.path.join(log_dir, "pickplace_metrics.json")
    pickplace_collector.conclude(out_path=pp_out)
    # >>> PICKPLACE EVAL ADDITION END

    # close the simulator
    env.close()


def _call_pre_learn_hook(env, task_name: str, agent_cfg=None) -> None:
    """Call pre_learn hook if the task provides one."""
    import importlib

    pre_learn_entry_point = gym.spec(task_name).kwargs.get("pre_learn_entry_point")
    if pre_learn_entry_point is None:
        return

    if agent_cfg is None:
        agent_cfg_entry_point = gym.spec(task_name).kwargs.get("rsl_rl_cfg_entry_point")
        if agent_cfg_entry_point is None:
            print(f"[WARN] Task {task_name} has pre_learn but no rsl_rl_cfg_entry_point, skipping")
            return
        mod_name, class_name = agent_cfg_entry_point.split(":")
        mod = importlib.import_module(mod_name)
        agent_cfg = getattr(mod, class_name)()

    mod_name, fn_name = pre_learn_entry_point.split(":")
    mod = importlib.import_module(mod_name)
    pre_learn_fn = getattr(mod, fn_name)
    pre_learn_fn(env, task_name, agent_cfg)


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception as e:
        import traceback

        print(f"\n[ERROR] Evaluation failed with exception: {e}", flush=True)
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close()

    if exit_code != 0:
        sys.exit(exit_code)