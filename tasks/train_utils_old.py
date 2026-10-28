"""
Utility per il training loop del teacher pick-place G1 + Inspire.

Fornisce:
- `save_stage_checkpoint()`: salva pt + onnx ad ogni transizione di stage
  del curriculum (segnalata da `env.extras["curriculum_stage_changed"]`).
- `make_train_step_hook()`: factory per il hook da inserire nel training
  loop AGILE (post-step callback).

USO nel training script:
    from train_utils import make_train_step_hook

    runner = OnPolicyRunner(env, cfg, ...)
    hook = make_train_step_hook(runner, env, log_dir)

    # Nel loop di training, dopo ogni iterazione:
    hook(iteration)
"""

from __future__ import annotations

import os

import torch


def save_stage_checkpoint(
    runner,
    stage: int,
    iteration: int,
    log_dir: str,
    export_onnx: bool = True,
):
    """Salva checkpoint pt + onnx per una transizione di stage del curriculum.

    Args:
        runner: OnPolicyRunner di agile.algorithms.rsl_rl
        stage: numero dello stage appena raggiunto (2, 3, 4)
        iteration: iterazione PPO corrente
        log_dir: directory di logging del run
        export_onnx: se True, esporta anche ONNX (per deploy/sim-to-sim)
    """
    ckpt_dir = os.path.join(log_dir, "stage_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # --- PyTorch checkpoint ---
    pt_path = os.path.join(ckpt_dir, f"model_stage{stage}_iter{iteration}.pt")
    runner.save(pt_path)
    print(f"[Curriculum] Stage {stage} checkpoint (pt): {pt_path}")

    # --- ONNX export ---
    if export_onnx:
        try:
            from agile.rl_env.rsl_rl import export_policy_as_onnx

            onnx_path = os.path.join(ckpt_dir, f"policy_stage{stage}_iter{iteration}.onnx")
            export_policy_as_onnx(
                runner.alg.policy,
                path=ckpt_dir,
                normalizer=runner.obs_normalizer if hasattr(runner, "obs_normalizer") else None,
                filename=f"policy_stage{stage}_iter{iteration}.onnx",
            )
            print(f"[Curriculum] Stage {stage} checkpoint (onnx): {onnx_path}")
        except Exception as e:
            print(f"[Curriculum] ONNX export fallito per stage {stage}: {e}")


def make_train_step_hook(runner, env, log_dir: str, export_onnx: bool = True):
    """Factory per il post-step hook del training loop.

    Ritorna una callable `hook(iteration)` da chiamare dopo ogni iterazione
    PPO. Controlla `env.extras["curriculum_stage_changed"]` e salva
    checkpoint se c'e' stata una transizione.

    USO:
        hook = make_train_step_hook(runner, env, log_dir)
        for it in range(max_iterations):
            ...  # training step
            hook(it)
    """
    _seen_stages: set[int] = set()

    def hook(iteration: int):
        # L'env puo' essere wrappato; accediamo all'unwrapped
        raw_env = env.unwrapped if hasattr(env, "unwrapped") else env
        extras = getattr(raw_env, "extras", {})
        stage = extras.pop("curriculum_stage_changed", None)
        if stage is not None and stage not in _seen_stages:
            _seen_stages.add(stage)
            save_stage_checkpoint(runner, stage, iteration, log_dir, export_onnx)

    return hook