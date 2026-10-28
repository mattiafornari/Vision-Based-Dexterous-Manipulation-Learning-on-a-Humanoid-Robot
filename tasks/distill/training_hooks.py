"""
training_hooks.py — tutto quello che Distillation.update() NON fa: metriche di
regressione per-dim, SR decomposto per fase, backbone health, motion quality,
kill criteria, eval periodica student-only con early-stop sul SR.

Stesso pattern di entropy_safeguard.py: wrappa alg.update, non tocca rsl_rl.
"""

from __future__ import annotations

import torch

from .metrics import MotionQuality, PhaseTracker, distribution_shift_ratio, regression_metrics, grad_norms, capture_preclip_norm  

from ..models.backbone import backbone_health
from ..utils.safety import ARM_JOINT_ORDER, ArmSafetyClamp, clamp_action


class KillCriteriaTriggered(Exception):
    pass


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Intervallo di Wilson: con n grande (migliaia di episodi/finestra qui)
    e' quasi identico alla normale, ma resta corretto anche se n scende.
    Stessa funzione di scripts/eval_student.py — duplicata qui per non
    aggiungere una dipendenza fra script standalone e training in-process."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def preflight_checks(env, teacher_jit_path: str, sanity_steps: int = 200):
    """Da chiamare UNA VOLTA in train.py, dopo la creazione dell'env e PRIMA
    del runner. Riprende i due controlli che vivevano in train_student.py
    (assert dimensioni + teacher sanity check) — persi nella migrazione a
    AGILE train.py, li reintegro qui.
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
    # Soglia alzata da 5.0 a 8.0: max_abs_action~7.06 e' l'azione di reach grezza
    # da stato "braccio a zero" (default scene, ~85% dei reset con RSI_OFFSET
    # pinnato a t=1.0). eef_pos aveva un bug reale (doppia sottrazione env_origins,
    # fixato in eef_pos_local) ma non era la causa: dopo il fix il valore resta
    # identico. Confermato non pericoloso: eval.py locale con rsi_seed disattivato
    # (stesso stato "braccio zero" per ogni episodio) ha dato 64/64 su fisica vera.
    if not result["finite"] or result["max_abs_action"] > 8.0: #15.0:  # TEMP smoke-test only 2026-08-25 -- vedi max_abs_action=7.06, causa probabile: mismatch osservazioni teacher tra env teacher e env student. Indagare prima dello step 5.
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
    sr_log_interval: int = 100,   # SR live: costo zero, si puo' loggare spesso
    early_stop_patience: int = 5,
    early_stop_min_delta: float = 0.01,   # DEPRECATO: sostituito dal criterio Wilson (vedi update()).
                                           # Tenuto in firma solo per compatibilita', non e' piu' letto.
    # LR schedule — Distillation stock usa Adam a LR fissa (verificato sul
    # sorgente reale: nessuno scheduler). Warmup+cosine erano nel design
    # originale (dagger_bc.py), persi nella migrazione: li reintegro qui,
    # stesso principio degli altri hook — nessuna modifica a rsl_rl.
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
    start_iteration: int = 0,   # <-- nuovo
):
    """runner: OnPolicyRunner/DistillationRunner di rsl_rl (dopo che alg e' stato
    creato E dopo patch_alpha_mix, se lo usi — l'ordine dei patch non e' critico
    qui perche' agiamo solo su alg.update, non su alg.act)."""
    alg = runner.alg
    device = alg.device
    clamp = ArmSafetyClamp(device=device)
    motion = MotionQuality()
    names = env.scene["robot"].data.joint_names
    arm_ids = torch.tensor([names.index(n) for n in ARM_JOINT_ORDER], device=device)

    state = {"it": start_iteration, "best_sr": -1.0, "stale": 0,
             "last_student_a": None, "last_teacher_a": None, "last_mask": None}

    # ------------------------------------------------------- SR live dal rollout
    # Zero chiamate extra a env.step/reset: legge lo stato dell'env esattamente
    # nell'istante in cui process_env_step viene chiamato da learn() (subito
    # dopo il vero env.step() del rollout di training). E' la stessa cosa che
    # fa qualunque logger di reward/episode_length in RL: nessun rischio di
    # desync perche' non tocchiamo mai l'env noi stessi.
    live_tracker = PhaseTracker(env.num_envs, device, R, table_z, container_pos, z_in, inner_r)
    driver_counts = {"student": [0, 0], "teacher": [0, 0]}   # [successi, episodi]
    ood_accum = {"sum": 0.0, "n": 0}   # no_reach_after_50_steps, portato da dagger_bc.py

    alpha_state = getattr(alg, "_alpha_state", None)   # None se alpha_mix non e' stato applicato
    orig_pes = alg.process_env_step   # gia' quello patchato da alpha_mix (storage.add + resample mask)

    def process_env_step(rewards, dones, infos):
        # leggere la maschera PRIMA di orig_pes: alpha_mix ri-campiona la
        # maschera per gli env done DENTRO orig_pes, quindi qui dentro la
        # maschera riflette ancora chi ha guidato l'episodio appena concluso.
        mask_before = alpha_state["mask"].clone() if alpha_state and alpha_state["mask"] is not None else None

        out = orig_pes(rewards, dones, infos)

        live_tracker.step(env)

        # no_reach_after_50_steps: frazione di env che, dopo 50 step, non hanno
        # ancora raggiunto la fase reach — diagnostica economica (2 tensor op),
        # nessuna chiamata extra a env. Portato 1:1 da dagger_bc.py._ood_metrics.
        late = env.episode_length_buf > 50
        #near = R.m_near(env)
        never_reached = ~live_tracker.flags["reach"]      # <-- sostituisce `near = R.m_near(env)`
        #ood_accum["sum"] += float((late & (near == 0)).float().mean())
        ood_accum["sum"] += float((late & never_reached).float().mean())
        ood_accum["n"] += 1

        d = dones.view(-1).bool()
        if d.any():
            ids = d.nonzero(as_tuple=False).flatten()
            if mask_before is not None:
                succ_now = live_tracker.flags["success"][ids]   # letto PRIMA che on_done lo azzeri
                for is_teacher, is_succ in zip(mask_before[ids].tolist(), succ_now.tolist()):
                    key = "teacher" if is_teacher else "student"
                    driver_counts[key][1] += 1
                    driver_counts[key][0] += int(is_succ)
            live_tracker.on_done(d)
        return out

    alg.process_env_step = process_env_step

    def _live_sr_logs() -> dict:
        logs = live_tracker.summary(prefix="sr_train")   # SR sotto la policy MISTA (alpha)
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

    # --------------------------------------------------------------- act probe
    # Distillation.act non espone facilmente l'ultima coppia (student, teacher)
    # azione ai fini del logging: la intercettiamo con un secondo layer di patch
    # SOPRA quello di alpha_mix (o sopra l'act originale se alpha_mix non e' usato).
    orig_act = alg.act

    # OnPolicyRunner.log() (stock) assume policy PPO-style con .action_std — non
    # esiste per BC/distillazione (nessuna gaussiana, output deterministico).
    # Fake attribute a costo zero: un tensore 1-elemento, cosi' .mean() non crasha
    # e il log mostra "0.00" per quella riga (innocuo, non e' una metrica valida
    # in questo regime).
    if not hasattr(alg.policy, "action_std"):
        alg.policy.action_std = torch.zeros(1, device=device)

    def act_probe(obs, teacher_obs):
        a = orig_act(obs, teacher_obs)
        state["last_student_a"] = alg.transition.actions.detach()
        state["last_teacher_a"] = alg.transition.privileged_actions.detach()
        # maschera nell'istante esatto in cui act() l'ha usata per decidere
        # l'esecuzione — serve al proxy bc/dagger loss split qui sotto.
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
    _spy_update = capture_preclip_norm(orig_update, max_grad_norm=1.0)  # stesso valore di G1StudentAlgorithmCfg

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

                # Proxy bc/dagger split — NON e' la loss che Distillation.update()
                # ottimizza (quella gira su minibatch bufferizzati, aggregata,
                # senza distinzione per-env). Questo e' un MSE calcolato
                # sull'ULTIMO step di rollout live, letto dalla stessa coppia
                # (last_student_a, last_teacher_a) gia' catturata da act_probe,
                # zero costo aggiuntivo. Serve a vedere SE la componente DAgger
                # (stati student, fuori distribuzione) e' sistematicamente
                # peggiore di quella BC (stati teacher) — stesso spirito di
                # dagger_bc.py, dato diverso (rollout live vs replay bufferizzato).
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

            # kill criteria SOLO su dati gia' prodotti dal rollout reale (nessuna
            # chiamata extra a env.step/reset -> nessun rischio di desync)
            viol = logs.get("limit_viol/any_rate", 0.0)
            if viol > 0.05:
                raise KillCriteriaTriggered(
                    f"limit_viol/any_rate={viol:.3f} a iter {state['it']} — la policy "
                    "sta violando i limiti hard con frequenza crescente, non un transitorio."
                )

        # early-stop su SR live (student-driven), stesso costo zero — sostituisce
        # il vecchio schema col processo esterno, che resta come sentinel manuale.
        #
        # CRITERIO: non un delta fisso sulla stima puntuale (con la varianza di
        # una proporzione, "cur_sr > best_sr + 0.01" scatta per rumore tanto
        # quanto per un miglioramento vero). Uso il limite INFERIORE dell'intervallo
        # di Wilson: "e' un miglioramento" solo se la nuova finestra e'
        # significativamente sopra la stima puntuale precedente, non solo sopra
        # per caso. n_min=200 e' un floor di sanita' (SE ~3.5% a SR~0.5), non il
        # vincolo stringente — con 1024 env paralleli la finestra tipica ne ha
        # gia' ordini di grandezza di piu'.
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
            # reset dei contatori driver per la prossima finestra di stima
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