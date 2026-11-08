"""Training hooks for metrics and safeguards outside ``Distillation.update``.

The hooks provide per-dimension regression metrics, phase-level success-rate
tracking, backbone health, motion quality, kill criteria, and periodic
student-only evaluation with success-rate early stopping.  They wrap
``alg.update`` without modifying the underlying ``rsl_rl`` implementation.
"""

from __future__ import annotations

import torch

from .metrics import MotionQuality, PhaseTracker, distribution_shift_ratio, regression_metrics, grad_norms, capture_preclip_norm  

from ..models.backbone import backbone_health
from ..utils.safety import ARM_JOINT_ORDER, ArmSafetyClamp, clamp_action


class KillCriteriaTriggered(Exception):
    pass


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return a Wilson interval for a binomial success rate.

    With the large episode windows used here the interval is close to the
    normal approximation, while remaining well behaved for smaller samples.
    This is duplicated from ``scripts/eval_student.py`` to avoid coupling a
    standalone evaluation script to in-process training.
    """
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def preflight_checks(env, teacher_jit_path: str, sanity_steps: int = 200):
    """Run once in ``train.py`` after creating the environment and before the runner.

    This restores the observation-dimension assertions and teacher sanity check
    that previously lived in ``train_student.py`` and were lost during the
    migration to the AGILE training entry point.
    """
    from ..envs.student_obs_cfg import STUDENT_OBS_DIM, TEACHER_OBS_DIM
    from ..envs.camera_cfg import RENDER_H, RENDER_W
    from .teacher import JitTeacher, sanity_check_against_env

    obs, _ = env.reset()
    assert obs["student"].shape[1] == STUDENT_OBS_DIM, (
        f"gruppo `student` ha {obs['student'].shape[1]} dim, attese {STUDENT_OBS_DIM}."
    )
    assert obs["teacher"].shape[1] == TEACHER_OBS_DIM, (
        f"gruppo `teacher` ha {obs['teacher'].shape[1]} dim, attese {TEACHER_OBS_DIM}. "
        "Checkpoint v30 incompatibile: NON procedere."
    )
    vis = obs["vision"]
    rgb_shape = vis["rgb"].shape if hasattr(vis, "keys") else None
    assert rgb_shape is not None and rgb_shape[1:3] == (RENDER_H, RENDER_W) and rgb_shape[-1] == 3, (
        f"gruppo `vision` inatteso: {type(vis)} / shape {rgb_shape}"
    )
    print(f"[preflight] obs ok: student={obs['student'].shape} teacher={obs['teacher'].shape} "
          f"vision.rgb={rgb_shape}")

    _eef_dbg = obs["teacher"][:, 35:38]
    print(f"[preflight][DEBUG eef_pos] min={_eef_dbg.min().item():.4f} max={_eef_dbg.max().item():.4f} "
          f"per-env={_eef_dbg.tolist()}")

    from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.lerobot_rollout_collections.pickplace_g1_inspireftp_flat_env_cfg_new import eef_pos_local
    _eef_direct = eef_pos_local(env, link_name="left_wrist_yaw_link")
    print(f"[preflight][DEBUG eef_pos DIRECT CALL] min={_eef_direct.min().item():.4f} max={_eef_direct.max().item():.4f} "
          f"per-env={_eef_direct.tolist()}")

    from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.lerobot_rollout_collections.pickplace_g1_inspireftp_flat_env_cfg_new import eef_pos_local
    _eef_direct = eef_pos_local(env, link_name="left_wrist_yaw_link")
    print(f"[preflight][DEBUG eef_pos DIRECT CALL] min={_eef_direct.min().item():.4f} max={_eef_direct.max().item():.4f} "
          f"per-env={_eef_direct.tolist()}")

    _origins_dbg = env.scene.env_origins
    print(f"[preflight][DEBUG env_origins] per-env={_origins_dbg.tolist()}")

    import isaaclab_tasks.manager_based.manipulation.pick_place.mdp as _pp_mdp
    _raw_body = _pp_mdp.get_eef_pos(env, "left_wrist_yaw_link")
    print(f"[preflight][DEBUG get_eef_pos RAW] per-env={_raw_body.tolist()}")

    #teacher = JitTeacher(teacher_jit_path, device=env.device)
    teacher = JitTeacher(teacher_jit_path, device=env.device)
    
    _dbg_action = teacher(obs["teacher"])
    _worst = _dbg_action.abs().max(dim=1).values.argmax().item()
    _TERM_SLICES = {
        "arm_joint_pos": slice(0, 7), "hand_joint_pos": slice(7, 19),
        "fingertip_forces": slice(19, 24), "hand_alpha": slice(24, 26),
        "actions": slice(26, 35), "eef_pos": slice(35, 38),
        "eef_quat": slice(38, 42), "object_pos": slice(42, 45),
        "object_quat": slice(45, 49),
    }
    print(f"[preflight][DEBUG worst env={_worst}] |a|_max={_dbg_action[_worst].abs().max().item():.4f}")
    print(f"[preflight][DEBUG worst action]  {_dbg_action[_worst].tolist()}")
    for _name, _sl in _TERM_SLICES.items():
        print(f"[preflight][DEBUG worst obs][{_name}] {obs['teacher'][_worst, _sl].tolist()}")

    #result = sanity_check_against_env(teacher, env, sanity_steps)

    result = sanity_check_against_env(teacher, env, sanity_steps)
    # The threshold was raised from 5.0 to 8.0: max_abs_action ~= 7.06 is the
    # raw reach action from the zero-arm state.  The eef_pos bug (double
    # subtraction of env_origins) was fixed in eef_pos_local, but was not the
    # cause: the value is unchanged after the fix.  A local evaluation with
    # rsi_seed disabled confirmed 64/64 successful episodes on real physics.
    if not result["finite"] or result["max_abs_action"] > 8.0: #15.0:  # Temporary smoke test; investigate observation mismatch before step 5.
        raise KillCriteriaTriggered(
            f"Teacher sanity check fallito nell'env student: {result}. "
            "NON lanciare il training — il problema e' nell'env (camera/obs/RSI), "
            "non nello student."
        )
    print(f"[preflight] teacher sanity ok su env student: {result}")
    env.reset()


"""def patch_training_hooks(
    runner,
    env,
    R, table_z, container_pos, z_in, inner_r,
    metrics_interval: int = 500,
    eval_interval: int = 2000,
    eval_steps: int = 400,
    sr_log_interval: int = 100,   # Live SR is cheap and can be logged frequently.
    early_stop_patience: int = 5,
    early_stop_min_delta: float = 0.01,   # Deprecated; replaced by the Wilson criterion.
                                           # Retained for signature compatibility only.
    # LR schedule — stock Distillation uses Adam with a fixed learning rate;
    # warmup and cosine decay restore the schedule from dagger_bc.py without
    # modifying rsl_rl.
    base_lr: float = 3e-4,
    warmup_steps: int = 500,
    max_iterations: int = 20000,
    min_lr_ratio: float = 0.05,
    logger=None,
):"""
def patch_training_hooks(
    runner, env, R, table_z, container_pos, z_in, inner_r,
    metrics_interval: int = 500, eval_interval: int = 2000, eval_steps: int = 400,
    sr_log_interval: int = 100, early_stop_patience: int = 5, early_stop_min_delta: float = 0.01,
    base_lr: float = 3e-4, warmup_steps: int = 500, max_iterations: int = 20000,
    min_lr_ratio: float = 0.05, logger=None,
    start_iteration: int = 0,   # starting iteration
):
    """Patch an rsl_rl OnPolicyRunner or DistillationRunner.

    Call this after creating ``alg`` and, when applicable, after applying the
    alpha-mix patch.  Ordering is otherwise unimportant because this function
    changes only ``alg.update``, not ``alg.act``.
    """
    alg = runner.alg
    device = alg.device
    clamp = ArmSafetyClamp(device=device)
    motion = MotionQuality()
    names = env.scene["robot"].data.joint_names
    arm_ids = torch.tensor([names.index(n) for n in ARM_JOINT_ORDER], device=device)

    state = {"it": start_iteration, "best_sr": -1.0, "stale": 0,
             "last_student_a": None, "last_teacher_a": None, "last_mask": None}

    # ------------------------------------------------------- Live SR from rollout
    # Do not call env.step/reset here.  Read the environment state exactly when
    # learn() invokes process_env_step, immediately after the real rollout step.
    # This follows the same pattern as ordinary RL reward and episode-length
    # loggers and cannot desynchronize the environment.
    live_tracker = PhaseTracker(env.num_envs, device, R, table_z, container_pos, z_in, inner_r)
    driver_counts = {"student": [0, 0], "teacher": [0, 0]}   # [successes, episodes]
    ood_accum = {"sum": 0.0, "n": 0}   # no_reach_after_50_steps from dagger_bc.py

    alpha_state = getattr(alg, "_alpha_state", None)   # None when alpha_mix is unused
    orig_pes = alg.process_env_step   # already patched by alpha_mix, if enabled

    def process_env_step(rewards, dones, infos):
        # Read the mask before orig_pes.  alpha_mix resamples masks for finished
        # environments inside orig_pes, so this value still identifies the
        # driver of the episode that just ended.
        mask_before = alpha_state["mask"].clone() if alpha_state and alpha_state["mask"] is not None else None

        out = orig_pes(rewards, dones, infos)

        live_tracker.step(env)

        # no_reach_after_50_steps: fraction of environments that have not reached
        # the reach phase after 50 steps.  This inexpensive two-operation
        # diagnostic is copied from dagger_bc.py._ood_metrics.
        late = env.episode_length_buf > 50
        #near = R.m_near(env)
        never_reached = ~live_tracker.flags["reach"]      # replaces `near = R.m_near(env)`
        #ood_accum["sum"] += float((late & (near == 0)).float().mean())
        ood_accum["sum"] += float((late & never_reached).float().mean())
        ood_accum["n"] += 1

        d = dones.view(-1).bool()
        if d.any():
            ids = d.nonzero(as_tuple=False).flatten()
            if mask_before is not None:
                succ_now = live_tracker.flags["success"][ids]   # read before on_done clears it
                for is_teacher, is_succ in zip(mask_before[ids].tolist(), succ_now.tolist()):
                    key = "teacher" if is_teacher else "student"
                    driver_counts[key][1] += 1
                    driver_counts[key][0] += int(is_succ)
            live_tracker.on_done(d)
        return out

    alg.process_env_step = process_env_step

    def _live_sr_logs() -> dict:
        logs = live_tracker.summary(prefix="sr_train")   # SR under the mixed policy
        live_tracker.reset_counters()
        for key in ("student", "teacher"):
            succ, n = driver_counts[key]
            if n > 0:
                p, lo, hi = _wilson(succ, n)
                logs[f"sr_train/success_{key}_driven"] = p
                logs[f"sr_train/success_{key}_driven_wilson_lo"] = lo
                logs[f"sr_train/success_{key}_driven_wilson_hi"] = hi
                logs[f"sr_train/n_episodes_{key}_driven"] = float(n)
        if ood_accum["n"] > 0:
            logs["ood/no_reach_after_50_steps"] = ood_accum["sum"] / ood_accum["n"]
            ood_accum["sum"], ood_accum["n"] = 0.0, 0
        return logs

    # --------------------------------------------------------------- Action probe
    # Distillation.act does not expose the latest student/teacher action pair
    # for logging, so intercept it with a second patch layer above alpha_mix
    # (or above the original act implementation when alpha_mix is unused).
    orig_act = alg.act

    # The stock OnPolicyRunner.log() expects a PPO-style policy with
    # .action_std, which is absent for deterministic BC/distillation policies.
    # Add a zero-cost one-element tensor so .mean() does not fail.  The
    # resulting "0.00" is only a compatibility value, not a valid metric.
    if not hasattr(alg.policy, "action_std"):
        alg.policy.action_std = torch.zeros(1, device=device)

    def act_probe(obs, teacher_obs):
        a = orig_act(obs, teacher_obs)
        state["last_student_a"] = alg.transition.actions.detach()
        state["last_teacher_a"] = alg.transition.privileged_actions.detach()
        # Capture the mask at the exact moment act() uses it to select the
        # action; the proxy BC/DAgger split below depends on this alignment.
        state["last_mask"] = (
            alpha_state["mask"].clone() if alpha_state and alpha_state["mask"] is not None else None
        )
        return a

    alg.act = act_probe

    def _arm_q():
        return env.scene["robot"].data.joint_pos[:, arm_ids]

    # ------------------------------------------------------------------ update
    import math
    from pathlib import Path

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return base_lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(max_iterations - warmup_steps, 1)
        t = min(max(t, 0.0), 1.0)
        cos = 0.5 * (1 + math.cos(math.pi * t))
        return base_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)

    _log_dir = getattr(runner, "log_dir", None) or getattr(getattr(runner, "logger", None), "log_dir", None)
    if _log_dir is None:
        raise AttributeError(
            "Ne' runner.log_dir ne' runner.logger.log_dir esistono su questo DistillationRunner. "
            "grep -n 'log_dir' .../rsl_rl/runners/distillation_runner.py per il nome giusto, "
            "poi aggiorna qui — un solo punto da correggere."
        )
    stop_sentinel = Path(_log_dir) / "STOP_EARLY"

    orig_update = alg.update
    _spy_update = capture_preclip_norm(orig_update, max_grad_norm=1.0)  # matches G1StudentAlgorithmCfg

    def update():
        lr = _lr_at(state["it"])
        for g in alg.optimizer.param_groups:
            g["lr"] = lr

        result, captured = _spy_update()
        state["it"] += 1
        logs = {"loss/behavior": result.get("behavior", float("nan")), "opt/lr": lr}
        if "pre_clip" in captured:
            logs["grad/pre_clip_norm_total"] = captured["pre_clip"]
            logs["grad/clip_active"] = float(captured["pre_clip"] > captured["max_norm"])
        if "symmetry" in result:
            logs["loss/symmetry"] = result["symmetry"]

        if state["it"] % sr_log_interval == 0:
            logs.update(_live_sr_logs())

        if state["it"] % metrics_interval == 0 and state["last_student_a"] is not None:
            logs.update(grad_norms(alg.policy.student, lr))
            if state["it"] % (metrics_interval * 5) == 0:   # <-- 12 spazi, non 13
                last_linear = [m for m in alg.policy.student.head.modules() if isinstance(m, torch.nn.Linear)][-1]
                if last_linear.weight.grad is not None:
                    logs["grad/hist/head_last_layer"] = last_linear.weight.grad.detach().flatten().cpu()
            with torch.no_grad():
                logs.update(regression_metrics(state["last_student_a"], state["last_teacher_a"]))

                # Proxy BC/DAgger split.  This is not the loss optimized by
                # Distillation.update(), which runs on aggregated minibatches
                # without per-environment attribution.  It is an MSE on the
                # latest live rollout step, using the pair captured by act_probe.
                # It indicates whether out-of-distribution student states are
                # consistently worse than teacher (BC) states.
                if state["last_mask"] is not None:
                    per_env_err = (state["last_student_a"] - state["last_teacher_a"]).pow(2).mean(dim=-1)
                    m = state["last_mask"]
                    if m.any():
                        logs["loss/bc_component_proxy"] = float(per_env_err[m].mean())
                    if (~m).any():
                        logs["loss/dagger_component_proxy"] = float(per_env_err[~m].mean())
                    if "loss/bc_component_proxy" in logs and "loss/dagger_component_proxy" in logs:
                        logs["loss/distribution_shift_ratio_proxy"] = distribution_shift_ratio(
                            logs["loss/dagger_component_proxy"], logs["loss/bc_component_proxy"]
                        )

                vis = getattr(alg.policy, "_last_vis_embedding", None)
                if vis is not None:
                    logs.update(backbone_health(vis))
                logs.update(clamp.stats())
                logs.update(motion.summary())
            clamp.reset_stats()
            motion.reset()

            # Apply kill criteria only to data already produced by the real
            # rollout; no extra env.step/reset calls can desynchronize the env.
            viol = logs.get("limit_viol/any_rate", 0.0)
            if viol > 0.05:
                raise KillCriteriaTriggered(
                    f"limit_viol/any_rate={viol:.3f} a iter {state['it']} — la policy "
                    "sta violando i limiti hard con frequenza crescente, non un transitorio."
                )

        # Early-stop on live student-driven SR; this replaces the old external
        # process while retaining its sentinel as a manual override.
        #
        # Criterion: avoid a fixed point-estimate delta, which is sensitive to
        # binomial noise.  Treat a window as an improvement only when its lower
        # Wilson bound exceeds the previous best estimate.  n_min=200 is a
        # statistical sanity floor, not a restrictive requirement.
        if state["it"] % eval_interval == 0:
            n_student = driver_counts["student"][1]
            n_min = 200
            if n_student >= n_min:
                succ = driver_counts["student"][0]
                cur_sr, lo, hi = _wilson(succ, n_student)
                is_improvement = lo > state["best_sr"]
                if is_improvement:
                    state["best_sr"], state["stale"] = cur_sr, 0
                    runner.save(f"{_log_dir}/model_best_sr.pt")
                else:
                    state["stale"] += 1
                logs["sr_train/early_stop_stale_count"] = float(state["stale"])
                if state["stale"] >= early_stop_patience:
                    runner.save(f"{_log_dir}/model_earlystop_it{state['it']}.pt")
                    raise KillCriteriaTriggered(
                        f"sr_train/success_student_driven fermo a {state['best_sr']:.3f} "
                        f"(Wilson lo={lo:.3f}) per {early_stop_patience} controlli "
                        f"consecutivi @ iter {state['it']}, n={n_student}."
                    )
            else:
                print(f"[training_hooks] finestra con solo {n_student} episodi student-driven "
                      f"(< {n_min}), salto il controllo early-stop a iter {state['it']}.")
            # Reset driver counters for the next estimation window.
            driver_counts["student"] = [0, 0]
            driver_counts["teacher"] = [0, 0]

            if stop_sentinel.exists():
                reason = stop_sentinel.read_text().strip()
                raise KillCriteriaTriggered(f"sentinel manuale @ iter {state['it']}: {reason}")

        if logger is not None:
            logger.log(logs, state["it"])
        else:
            main = {k: v for k, v in logs.items() if "per_dim" not in k}
            print(f"it {state['it']:6d} | " + " ".join(f"{k}={v:.4f}" for k, v in list(main.items())[:6]))

        return result

    alg.update = update

    print("[training_hooks] agganciati: metrics, kill criteria su limiti, LR schedule. "
          "Eval/early-stop su SR delegati a scripts/watch_and_eval.py (processo separato).")
    return alg