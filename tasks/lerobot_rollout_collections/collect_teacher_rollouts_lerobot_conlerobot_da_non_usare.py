#!/usr/bin/env python3
"""
collect_teacher_rollouts_lerobot.py

Genera un dataset offline in formato LeRobotDataset (v3.0) da rollout del
teacher v30 (JIT), da usare per un'ablation di ALGORITMO IL (ACT / Diffusion
Policy) rispetto alla pipeline online DAgger+BC che gira su L40S.

VINCOLO METODOLOGICO (per confrontabilità in tesi):
Questo script usa l'env dello STUDENT (PickPlaceG1InspireStudentEnvCfg_EVAL),
non un env ad-hoc. Motivo: la EVAL env ha camera nominale (nessuna
randomizzazione), quindi il dataset generato è "pulito" e comparabile — non
introduce DR aggiuntiva che il confronto con DAgger+BC non avrebbe. Se in
futuro si vuole un dataset con DR (per rendere ACT/DP più robusto), va usata
la env di training (PickPlaceG1InspireStudentEnvCfg), MA allora va dichiarato
esplicitamente in tesi che il dataset offline include DR e il confronto con
DAgger+BC (che la vede comunque online) resta valido, mentre un confronto
"DR sì vs DR no" tra i due sarebbe un secondo asse di ablation, non lo stesso.

Il teacher NON vede RGB (osserva lo stato privilegiato). Le azioni salvate nel
dataset sono quelle del teacher (9-D: 7 arm delta + alpha fingers + alpha
thumb), le stesse che lo student online impara a imitare via MSE — quindi
l'azione target per ACT/DP è identica a quella usata da DAgger+BC. Le
osservazioni salvate per ACT/DP sono la RGB dello student + il gruppo
proprio-osservazione dello student (36-dim, non i 49-dim privilegiati del
teacher) — così l'input space coincide con quello che lo student online
riceve, ed è l'unico modo per un confronto onesto "stesso input, algoritmo
diverso".

--------------------------------------------------------------------------
CAMBIAMENTI RISPETTO ALLA VERSIONE PRECEDENTE (tutti derivati da file/info
ora disponibili, non ipotesi nuove):

1. TASK_ID: "Isaac-PickPlace-G1-InspireFTP-Student-Eval-v0" non è mai stato
   registrato — il tuo __init__.py registra solo
   "Isaac-PickPlace-G1-InspireFTP-Student-v0". Dato che lo script passa
   `cfg=env_cfg` esplicito a `gym.make` (l'env_cfg _EVAL costruito in Python,
   non quello del registro), il task id serve solo a risolvere
   l'entry_point (`isaaclab.envs:ManagerBasedRLEnv`) — quello registrato va
   benissimo. DEFAULT_TASK_ID corretto di conseguenza.

2. Gruppi osservazione: `pickplace_student_env_cfg.py` dichiara nel suo
   stesso docstring "gruppi osservazione -> {teacher, student, vision}" — NON
   "policy". Il gruppo che alimenta il teacher JIT (49-dim, concatenato) è
   quindi `obs["teacher"]`, non `obs["policy"]`. Rinominato ovunque.

3. Proprio 36-dim dello student: prima veniva presa (erroneamente, era già
   marcato ADATTA QUI nel codice) da `obs["policy"]` — cioè i 49-dim
   privilegiati del teacher, non i 36-dim dello student. Confermato via dry
   run: `obs["student"]` è già il tensore (36,) diretto, concatenato
   (`concatenate_terms=True` in `StudentPolicyCfg`) — nessuna sotto-chiave.
   L'RGB invece NON sta dentro "student": è un gruppo a parte,
   `obs["vision"]["rgb"]` (non concatenato).

4. Success: sostituito il placeholder `info.get("success", ...)` con
   `rewards_viral_v26.success()` (`R.success`), con container_pos/z_in/radius
   presi da pickplace_g1_inspireftp_flat_env_cfg_new.py (ground truth, vedi
   punto 5 sotto) invece che dai default interni della funzione.
--------------------------------------------------------------------------

PUNTI DI AGGANCIO ANCORA APERTI (marcati "ADATTA QUI" sotto)
--------------------------------------------------------------------------
2. Caricamento del teacher JIT: qui uso torch.jit.load diretto + chiamata
   diretta sul tensore di osservazione gruppo "teacher" (49-dim). L'help di
   --teacher_jit dice "JIT, con normalizer incluso" — se è vero (export
   standard Isaac Lab: normalizer fuso nel grafo prima dell'export), questo
   blocco è corretto così com'è. Se invece esiste una classe wrapper tipo
   JitTeacher nel repo (vedi README.md) che fa normalizzazione esterna,
   USARE QUELLA — altrimenti si rischia di alimentare il teacher con
   osservazioni non normalizzate (fallisce silenziosamente: non crasha, ma
   produce azioni degradate).

4b. RGB/proprio: RISOLTO via dry run — vedi punto 3 sopra.

5. GOAL_XY/Z_IN/INNER_R — RISOLTO, fonte definitiva trovata.
   `pickplace_g1_inspireftp_flat_env_cfg_new.py` (env base del TEACHER, quello
   usato per produrre il checkpoint v30) li definisce come costanti di modulo
   e li passa ESPLICITAMENTE come kwarg ad ogni RewardTermCfg/TerminationTermCfg
   che li usa (`container_pos=CONTAINER_POS, z_in=Z_IN, radius=INNER_R`, righe
   903-1181 del file). Questo è ground truth: sono i valori che il reward/
   termination manager della sim usa DAVVERO, non un default di comodo mai
   invocato. Sostituiscono sia quelli di rewards_viral_v26.py (i default
   interni alla funzione non contano: vengono sempre sovrascritti dal kwarg
   esplicito) sia quelli precedentemente ipotizzati da memoria:
       Z_IN = 0.756  (confermato, combaciava già con memoria)
       GOAL_XY = (0.071, 0.526)   (NON (0.035,0.420) né (-0.144,0.529))
       INNER_R = 0.09             (NON 0.08 né 0.18)
   CONTAINER_POS_OVERRIDE sotto aggiornato di conseguenza.

5b. Timing dell'auto-reset — RISOLTO con un probe, non più un rischio aperto.
   `ManagerBasedRLEnv.step()` (docstring ufficiale Isaac Lab) esegue, in
   ordine: (4) reward/termination, (5) reset degli env terminati, (6)
   osservazioni. Quindi interrogare `R.success()` DOPO che `step()` è
   tornato leggerebbe stato già resettato per gli env "done" — confermato,
   non un'ipotesi. Fix: un reward term custom con `weight=0.0` calcola
   `R.success()` alla fase (4), prima del reset, e lo salva in
   `env._collect_success_buffer` (attributo Python, non toccato dal reset
   che agisce solo su stato scena/manager registrato). Letto dopo `step()`
   in sicurezza.
--------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.teacher import JitTeacher

# ============================================================================
# ADATTA QUI (1): task id gym — corretto per matchare la registrazione reale
# ("Isaac-PickPlace-G1-InspireFTP-Student-v0"), non quella ipotizzata prima.
# L'env_cfg _EVAL viene comunque costruito esplicitamente sotto e passato a
# gym.make(cfg=...), quindi il task id serve solo a risolvere l'entry_point.
# ============================================================================
DEFAULT_TASK_ID = "Isaac-PickPlace-G1-InspireFTP-Student-v0"

# ============================================================================
# Nomi gruppo osservazione — da student_obs_cfg.py, confermato via dry run:
#   obs["teacher"] = (N,49) tensore, input JIT
#   obs["student"] = (N,36) tensore GIA' concatenato (concatenate_terms=True)
#   obs["vision"]  = dict {"rgb": (N,H,W,3) uint8}, NON concatenato
# ============================================================================
TEACHER_OBS_GROUP = "teacher"
STUDENT_OBS_GROUP = "student"   # tensore diretto, NESSUNA sotto-chiave
VISION_OBS_GROUP = "vision"
RGB_KEY = "rgb"

# ============================================================================
# Container position per R.success — valori presi da
# pickplace_g1_inspireftp_flat_env_cfg_new.py (righe 81-92), dove sono
# ESPLICITAMENTE i kwarg passati al reward/termination manager del teacher
# v30 reale. Fonte definitiva, non più da verificare.
# ============================================================================
CONTAINER_GOAL_XY = (0.071, 0.526)
CONTAINER_Z_IN = 0.756
CONTAINER_INNER_R = 0.09
CONTAINER_POS_OVERRIDE = (*CONTAINER_GOAL_XY, CONTAINER_Z_IN)

# ============================================================================
# ADATTA QUI (6): parametri camera per il probe FOV geometrico.
# Presi dai valori già confermati nel progetto (camera_cfg.py /
# CameraPresets.g1_student_head_camera). VERIFICARE segno del pitch e
# convenzione contro il vero prim a runtime (vedi warning stampato al primo
# step del probe) — g1_student_head_camera usa convenzione "ros" (parentato
# su torso_link/d435_link/front_cam), NON "world" standalone: se il probe
# sembra sistematicamente sbagliato, il pitch/convenzione qui sotto sono il
# primo sospetto.
# ============================================================================
CAMERA_FOCAL_LENGTH_MM = 1.88
CAMERA_HORIZONTAL_APERTURE_MM = 2.60          # -> HFOV reale D435i ~69.4 deg
CAMERA_PITCH_DOWN_RAD = 0.26                  # ~15 deg, nominale
CAMERA_ASPECT = 240.0 / 240.0                 # render 424x240 -> crop quadrato 240x240
FOV_MARGIN = 0.05                             # margine da [-1,1] per "vicino al bordo"


def project_to_camera_frame(
    points_world: torch.Tensor,      # (N, 3) posizione mondo, gia' relativa a env_origins
    cam_pos_local: torch.Tensor,     # (3,) posizione camera relativa a head_link (dal preset)
    pitch_down_rad: float,
    hfov_rad: float,
    vfov_rad: float,
) -> torch.Tensor:
    """Proietta punti 3D (frame robot/env-locale) nel piano immagine normalizzato.

    Ritorna (N, 2) in coordinate normalizzate [-1, 1] x [-1, 1] (x=orizzontale,
    y=verticale); un punto con |x|>1 o |y|>1 e' fuori dal FOV.

    Semplificazione dichiarata: assume la camera nella posa nominale (pitch
    fisso, nessuna randomizzazione estrinseci) coerente con l'uso della EVAL
    env in questo script. Non tiene conto della distanza focale per la
    proiezione prospettica esatta oltre l'angolo (approssimazione pinhole
    standard, sufficiente per un probe di "dentro/fuori FOV").
    """
    device = points_world.device
    p = points_world - cam_pos_local.to(device)

    cos_p, sin_p = np.cos(pitch_down_rad), np.sin(pitch_down_rad)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    x_cam = x * cos_p + z * sin_p
    z_cam = -x * sin_p + z * cos_p
    y_cam = y

    x_cam = torch.clamp(x_cam, min=1e-4)

    x_norm = (y_cam / x_cam) / np.tan(hfov_rad / 2.0)
    y_norm = (z_cam / x_cam) / np.tan(vfov_rad / 2.0)
    return torch.stack([x_norm, y_norm], dim=-1)


def compute_fov_flags(x_norm_y_norm: torch.Tensor, margin: float = FOV_MARGIN):
    """Da coordinate normalizzate, ritorna (out_of_frame, near_edge) come bool tensor (N,)."""
    out_of_frame = (x_norm_y_norm.abs() > 1.0).any(dim=-1)
    near_edge = (x_norm_y_norm.abs() > (1.0 - margin)).any(dim=-1) & ~out_of_frame
    return out_of_frame, near_edge


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=str, default=DEFAULT_TASK_ID)
    p.add_argument("--teacher_jit", type=str, required=True,
                    help="Path al policy.pt esportato (JIT, con normalizer incluso)")
    p.add_argument("--num_envs", type=int, default=32,
                    help="Rollout paralleli. Basso perché qui si registra RGB per ogni env "
                         "ogni step: costo memoria host cresce linearmente.")
    p.add_argument("--num_episodes", type=int, default=500,
                    help="Episodi totali da raccogliere (solo successi salvati, vedi --keep_failures)")
    p.add_argument("--keep_failures", action="store_true",
                    help="Se assente (default), salva SOLO episodi con successo — coerente con "
                         "l'uso delle 200 demo teleoperate VIRAL come da §2.1 (traiettorie pulite).")
    p.add_argument("--max_episode_steps", type=int, default=400,
                    help="Deve combaciare con episode_length_s * (1/decimation/sim.dt) del cfg, "
                         "cioè 8.0s @ 50Hz = 400 step (vedi pickplace_g1_inspireftp_flat_env_cfg_new.py)")
    p.add_argument("--out_dir", type=str, default="./lerobot_dataset_teacher_rollouts")
    p.add_argument("--repo_id", type=str, default="local/g1_pickplace_teacher_rollouts",
                    help="repo_id LeRobotDataset (locale, non serve push HF per l'ablation)")
    p.add_argument("--fps", type=int, default=50,
                    help="Frequenza policy loop, per i metadati video del dataset LeRobot")
    p.add_argument("--seed", type=int, default=42,
                    help="Stesso seed del teacher (coerenza con checkpoint v30, seed=42 in memoria)")
    p.add_argument("--debug_print_obs_shapes", action="store_true",
                    help="Stampa le shape/chiavi dei dict di osservazione, poi verifica il success "
                         "probe con un passo di step. USARE PRIMA DI UN RUN LUNGO.")
    p.add_argument("--fov_probe", action="store_true", default=True,
                    help="Calcola ad ogni step se mano/oggetto escono dal FOV geometrico "
                         "della camera (ADATTA QUI 6). Costo trascurabile, attivo di default.")
    p.add_argument("--no_fov_probe", action="store_false", dest="fov_probe")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--sanity_check", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True)
    simulation_app = app_launcher.app

    import gymnasium as gym

    import Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_student_env_cfg as student_cfg  # noqa: E402
    from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import (  # noqa: E402
        rewards_viral_v26 as R,
    )

    # ------------------------------------------------------------------
    # ADATTA QUI (2): caricamento teacher JIT.
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    #teacher = torch.jit.load(args.teacher_jit, map_location=device)
    teacher = JitTeacher(args.teacher_jit, device=device, obs_dim=49, action_dim=9)
    #teacher.eval()

    # ------------------------------------------------------------------
    # Crea l'env EVAL (nessuna DR, camera nominale) con num_envs paralleli.
    # ------------------------------------------------------------------
    env_cfg = student_cfg.PickPlaceG1InspireStudentEnvCfg_EVAL()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed

    env = gym.make(args.task, cfg=env_cfg)

    # ------------------------------------------------------------------
    # Success probe — SECONDO TENTATIVO. Il primo (reward term custom via
    # setattr su env_cfg.rewards PRIMA di gym.make) non si è registrato per
    # un motivo non identificato (sospetto: gym.make copia/ricostruisce il
    # cfg internamente, perdendo l'attributo dinamico — non verificato).
    #
    # Approccio più robusto: monkeypatch diretto sul metodo bound
    # `reward_manager.compute()` dell'istanza env GIÀ COSTRUITA (dopo
    # gym.make, non prima) — bypassa qualunque cosa faccia gym.make al cfg,
    # perché agisce sull'oggetto reward_manager realmente in uso.
    # `compute(self, dt)` è chiamato da ManagerBasedRLEnv.step() nella fase
    # (4) — reward/termination — PRIMA del reset (fase 5), stesso timing di
    # sicurezza di prima, verificato contro il sorgente reale di
    # reward_manager.py.
    # ------------------------------------------------------------------
    _success_holder: dict[str, torch.Tensor | None] = {"v": None}
    _orig_reward_compute = env.unwrapped.reward_manager.compute

    def _patched_reward_compute(dt, *a, **kw):
        _success_holder["v"] = R.success(
            env.unwrapped,
            container_pos=CONTAINER_POS_OVERRIDE,
            z_in=CONTAINER_Z_IN,
            radius=CONTAINER_INNER_R,
        ).detach().clone()
        return _orig_reward_compute(dt, *a, **kw)

    env.unwrapped.reward_manager.compute = _patched_reward_compute

    obs, _ = env.reset(seed=args.seed)
    
    from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.teacher import sanity_check_against_env

    if args.sanity_check:
        result = sanity_check_against_env(teacher, env, n_steps=200)
        print(f"[sanity] finite={result['finite']} max_abs_action={result['max_abs_action']:.4f}")
        env.close(); simulation_app.close()
        return
    
    if args.debug_print_obs_shapes:
        print("=== DEBUG: struttura dict osservazioni ===")

        def _describe(d, prefix=""):
            if isinstance(d, dict):
                for k, v in d.items():
                    _describe(v, prefix=f"{prefix}{k}.")
            elif torch.is_tensor(d):
                rng = f"min={d.min().item():.4f} max={d.max().item():.4f}" if d.numel() else "empty"
                print(f"{prefix[:-1]:40s} shape={tuple(d.shape)} dtype={d.dtype} {rng}")
            else:
                print(f"{prefix[:-1]:40s} type={type(d)}")

        _describe(obs)

        print("\n=== DEBUG: un passo di step, verifica del success probe ===")
        with torch.no_grad():
            teacher_obs = obs[TEACHER_OBS_GROUP]
            action = teacher(teacher_obs)
            if isinstance(action, tuple):
                action = action[0]
            _, _, _, _, info = env.step(action)
        probe = _success_holder["v"]
        if probe is None:
            print("[ERRORE] il success probe (monkeypatch su reward_manager.compute) non ha "
                  "prodotto nulla — reward_manager.compute potrebbe non essere chiamato da "
                  "env.step() con questo nome/firma. Mandami l'errore completo se questo fallisce.")
        else:
            print(f"success probe: shape={tuple(probe.shape)} valori={probe.tolist()}")
        env.close()
        simulation_app.close()
        return

    # ------------------------------------------------------------------
    # Verifica i gruppi (confermati via dry run — non più "candidati").
    # ------------------------------------------------------------------
    assert TEACHER_OBS_GROUP in obs, (
        f"Gruppo '{TEACHER_OBS_GROUP}' non trovato in obs. Chiavi disponibili: {list(obs.keys())}."
    )
    assert STUDENT_OBS_GROUP in obs, (
        f"Gruppo '{STUDENT_OBS_GROUP}' non trovato in obs. Chiavi disponibili: {list(obs.keys())}."
    )
    assert VISION_OBS_GROUP in obs and RGB_KEY in obs[VISION_OBS_GROUP], (
        f"obs['{VISION_OBS_GROUP}']['{RGB_KEY}'] non trovato. Chiavi disponibili: {list(obs.keys())}."
    )

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        raise ImportError(
            "Pacchetto 'lerobot' non trovato in questo ambiente. Questo script va "
            "eseguito nell'env Isaac Lab (per il rollout) — se lerobot non è "
            "installabile lì per conflitti di dipendenze, salvare invece in .npz "
            "grezzo (vedi funzione save_npz_fallback sotto) e convertire in "
            "formato LeRobot in un secondo momento, nell'ambiente A100/lerobot-gpu."
        ) from e

    student_obs = obs[STUDENT_OBS_GROUP]
    sample_rgb = obs[VISION_OBS_GROUP][RGB_KEY]
    img_h, img_w = sample_rgb.shape[-3], sample_rgb.shape[-2]  # (N,H,W,C), confermato via dry run
    proprio_dim = student_obs.shape[-1]  # 36, tensore diretto

    features = {
        "observation.image": {
            "dtype": "video",
            "shape": (img_h, img_w, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (proprio_dim,),
            "names": [f"proprio_{i}" for i in range(proprio_dim)],
        },
        "action": {
            "dtype": "float32",
            "shape": (9,),  # 7 arm delta + alpha_fingers + alpha_thumb
            "names": ["arm_0", "arm_1", "arm_2", "arm_3", "arm_4", "arm_5", "arm_6",
                      "alpha_fingers", "alpha_thumb"],
        },
    }

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=out_path,
        features=features,
        use_videos=True,
    )

    # ------------------------------------------------------------------
    # Loop di rollout
    # ------------------------------------------------------------------
    episodes_collected = 0
    episodes_attempted = 0
    active_buffers = {i: [] for i in range(args.num_envs)}

    print(f"[collect] target episodi salvati: {args.num_episodes} "
          f"(keep_failures={args.keep_failures})")

    fov_stats = {
        "steps_total": 0,
        "steps_hand_out": 0,
        "steps_hand_near_edge": 0,
        "steps_object_out": 0,
        "episodes_with_hand_out_of_frame": 0,
        "episodes_with_hand_out_of_frame_during_reach": 0,
    }
    hfov_rad = 2.0 * np.arctan(CAMERA_HORIZONTAL_APERTURE_MM / (2.0 * CAMERA_FOCAL_LENGTH_MM))
    vfov_rad = hfov_rad / CAMERA_ASPECT
    cam_pos_local = torch.tensor([0.05, 0.0, 0.05])  # ADATTA QUI (6): valore nominale, verificare
    episode_hand_out_flags = {i: [] for i in range(args.num_envs)}
    fov_warned = False

    success_path_logged = False  # stampa una volta sola quale path di success si sta usando

    with torch.no_grad():
        while episodes_collected < args.num_episodes:
            teacher_obs = obs[TEACHER_OBS_GROUP]
            action = teacher(teacher_obs)
            if isinstance(action, tuple):
                action = action[0]

            rgb = obs[VISION_OBS_GROUP][RGB_KEY]
            proprio = obs[STUDENT_OBS_GROUP]

            if args.fov_probe:
                try:
                    hand_pos = env.unwrapped.scene["robot"].data.body_pos_w[
                        :, env.unwrapped.scene["robot"].data.body_names.index("left_wrist_yaw_link")
                    ] - env.unwrapped.scene.env_origins
                    object_pos = env.unwrapped.scene["object"].data.root_pos_w - env.unwrapped.scene.env_origins

                    hand_norm = project_to_camera_frame(hand_pos, cam_pos_local, CAMERA_PITCH_DOWN_RAD, hfov_rad, vfov_rad)
                    obj_norm = project_to_camera_frame(object_pos, cam_pos_local, CAMERA_PITCH_DOWN_RAD, hfov_rad, vfov_rad)

                    hand_out, hand_edge = compute_fov_flags(hand_norm)
                    obj_out, _ = compute_fov_flags(obj_norm)

                    fov_stats["steps_total"] += args.num_envs
                    fov_stats["steps_hand_out"] += int(hand_out.sum().item())
                    fov_stats["steps_hand_near_edge"] += int(hand_edge.sum().item())
                    fov_stats["steps_object_out"] += int(obj_out.sum().item())

                    for i in range(args.num_envs):
                        episode_hand_out_flags[i].append(bool(hand_out[i].item()))
                except Exception as e:
                    if not fov_warned:
                        print(f"[collect][WARN] fov_probe fallito ({e}). "
                              "Verificare nomi body/scene entities (ADATTA QUI 6). "
                              "Continuo la raccolta SENZA il probe.")
                        fov_warned = True
                    args.fov_probe = False

            for i in range(args.num_envs):
                active_buffers[i].append({
                    "observation.image": rgb[i].detach().cpu().numpy(),
                    "observation.state": proprio[i].detach().cpu().numpy().astype(np.float32),
                    "action": action[i].detach().cpu().numpy().astype(np.float32),
                })

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated | truncated

            # --------------------------------------------------------------
            # Success dal probe (weight=0.0), calcolato dentro step() PRIMA
            # del reset interno degli env terminati — vedi commento alla
            # registrazione del reward term sopra. Sicuro per timing,
            # confermato contro la docstring ufficiale di
            # ManagerBasedRLEnv.step (fase 4: reward/termination, fase 5:
            # reset, fase 6: observations — in quest'ordine).
            # --------------------------------------------------------------
            success_tensor = _success_holder["v"]
            if success_tensor is None and not success_path_logged:
                print("[collect][WARN] success probe vuoto — le etichette di successo saranno "
                      "tutte None. Verifica con --debug_print_obs_shapes prima di fidarti del dataset.")
                success_path_logged = True

            done_ids = torch.nonzero(done, as_tuple=False).flatten().tolist()
            for i in done_ids:
                episodes_attempted += 1
                success = bool(success_tensor[i]) if success_tensor is not None else None

                should_save = args.keep_failures or (success is True) or (success is None)
                if success is None and episodes_attempted <= 3:
                    print("[collect][WARN] criterio 'success' non disponibile: salvo comunque, "
                          "ma VERIFICARE prima di fidarsi del dataset finale.")

                if should_save and episodes_collected < args.num_episodes:
                    for frame in active_buffers[i]:
                        dataset.add_frame(frame)
                    dataset.save_episode()
                    episodes_collected += 1
                    if episodes_collected % 20 == 0:
                        print(f"[collect] {episodes_collected}/{args.num_episodes} "
                              f"(tentati: {episodes_attempted})")

                if args.fov_probe and episode_hand_out_flags[i]:
                    flags = episode_hand_out_flags[i]
                    if any(flags):
                        fov_stats["episodes_with_hand_out_of_frame"] += 1
                        last_quarter = flags[int(len(flags) * 0.75):]
                        if any(last_quarter):
                            fov_stats["episodes_with_hand_out_of_frame_during_reach"] += 1

                active_buffers[i] = []
                episode_hand_out_flags[i] = []

    print(f"[collect] Fatto. Episodi salvati: {episodes_collected}, "
          f"tentati: {episodes_attempted}, tasso successo osservato: "
          f"{episodes_collected/max(1,episodes_attempted):.2%}")
    print(f"[collect] Dataset in: {out_path.resolve()}")

    if args.fov_probe and fov_stats["steps_total"] > 0:
        import json
        report = {
            "pct_steps_hand_out_of_frame": fov_stats["steps_hand_out"] / fov_stats["steps_total"],
            "pct_steps_hand_near_edge": fov_stats["steps_hand_near_edge"] / fov_stats["steps_total"],
            "pct_steps_object_out_of_frame": fov_stats["steps_object_out"] / fov_stats["steps_total"],
            "n_episodes_with_hand_out_of_frame": fov_stats["episodes_with_hand_out_of_frame"],
            "n_episodes_with_hand_out_of_frame_during_reach_phase": fov_stats["episodes_with_hand_out_of_frame_during_reach"],
            "n_episodes_attempted": episodes_attempted,
            "note": "Probe geometrico approssimato (ADATTA QUI 6): verificare segno pitch "
                    "e cam_pos_local contro il vero camera_cfg.py/CameraPresets prima di citare "
                    "questi numeri in tesi. 'reach_phase' = ultimo 25% degli step dell'episodio.",
        }
        report_path = out_path / "fov_probe_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[collect][FOV PROBE] mano fuori frame: {report['pct_steps_hand_out_of_frame']:.1%} degli step "
              f"({report['n_episodes_with_hand_out_of_frame']}/{episodes_attempted} episodi coinvolti, "
              f"di cui {report['n_episodes_with_hand_out_of_frame_during_reach_phase']} nella fase finale/grasp)")
        print(f"[collect][FOV PROBE] report completo salvato in: {report_path}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()