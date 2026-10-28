#!/usr/bin/env python3
"""
collect_teacher_rollouts_lerobot.py

Genera un dataset offline (LeRobotDataset v3.0, o fallback .npz se `lerobot`
non e' installabile nell'env Isaac Lab) da rollout del teacher v30 (JIT), da
usare per un'ablation di ALGORITMO IL (ACT / Diffusion Policy) rispetto alla
pipeline online DAgger+BC che gira su L40S.

VINCOLO METODOLOGICO (per confrontabilita' in tesi):
Questo script usa l'env dello STUDENT (PickPlaceG1InspireStudentEnvCfg_EVAL),
non un env ad-hoc. Motivo: la EVAL env ha camera nominale (nessuna
randomizzazione), quindi il dataset generato e' "pulito" e comparabile.

Salva SOLO episodi con successo per default (--keep_failures per includere
anche i falliti) — coerente con l'uso, in VIRAL, di 200 demo teleoperate
tutte pulite (§2.1): ACT/DP sono puro BC, senza correzione online, quindi
traiettorie fallite nel dataset verrebbero imitate come comportamento
normale, non evitate.

--------------------------------------------------------------------------
NOVITA' DI QUESTA VERSIONE
--------------------------------------------------------------------------
1. Teacher caricato via `JitTeacher` (teacher.py) invece di torch.jit.load
   grezzo: fa uno smoke test obbligatorio al load (shape/NaN/Inf) — se il
   normalizer non e' fuso bene nel grafo JIT, lo scopri subito, non dopo
   500 episodi. `JitTeacher.__init__` chiama gia' `self.module.eval()`
   internamente: NON chiamare `teacher.eval()` a parte, non esiste come
   metodo pubblico della classe.

2. Flag `--sanity_check`: fa girare `sanity_check_against_env` (200 step,
   stesso teacher, stessa env) e stampa {finite, max_abs_action}, poi esce.
   Da lanciare PRIMA di tutto il resto.

3. Fallback `.npz`: `lerobot` non e' installabile nell'env Isaac Lab su
   A4000 (conflitti di dipendenze con lo stack Isaac Lab — confermato).
   Workflow concordato: si salva qui in .npz grezzo per episodio +
   metadata.json, poi si converte in LeRobotDataset v3.0 in un secondo
   momento nel container A100 (dove `lerobot` convive senza conflitti),
   con uno script di conversione separato (ancora da scrivere) che legge
   metadata.json + gli episode_*.npz e ricostruisce il dataset.
   `NpzDatasetWriter` espone la stessa interfaccia minima usata qui
   (`add_frame`/`save_episode`), quindi il loop di raccolta e' identico
   sia che si usi `lerobot` sia che si usi il fallback.
--------------------------------------------------------------------------

PUNTI DI AGGANCIO ANCORA APERTI
--------------------------------------------------------------------------
- FOV probe (ADATTA QUI 6, sotto): la geometria camera in questo probe e'
  quella VECCHIA (pre-fix del bug camera dello student) — cam_pos_local e
  CAMERA_PITCH_DOWN_RAD sono i valori dello standalone design deprecato di
  camera_cfg.py, non del preset attivo g1_student_head_camera() in
  camera_configs.py (pos=(0,0,0), rot=(0.5,-0.5,0.5,-0.5), convention="ros").
  Inoltre CAMERA_ASPECT assume erroneamente il render intero (424x240)
  invece dell'FOV del center-crop 240x240 che il backbone vede davvero
  (~42.8 deg, non 69.4 deg). Il dataset (RGB/proprio/azioni) NON e' toccato
  da questo bug — solo `fov_probe_report.json` (diagnostico, opzionale) lo
  e'. Finche' non e' sistemato: lanciare con `--no_fov_probe`.
--------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
#from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.rewards_viral_v26 import success
import torch

# ============================================================================
DEFAULT_TASK_ID = "Isaac-PickPlace-G1-InspireFTP-Student-v0"

TEACHER_OBS_GROUP = "teacher"
STUDENT_OBS_GROUP = "student"   # tensore diretto, NESSUNA sotto-chiave
VISION_OBS_GROUP = "vision"
RGB_KEY = "rgb"

# ============================================================================
# Container position per R.success — ground truth da
# pickplace_g1_inspireftp_flat_env_cfg_new.py (righe 903-1181, kwarg
# ESPLICITI passati al reward/termination manager del teacher v30 reale).
# ============================================================================
CONTAINER_GOAL_XY = (0.071, 0.526)
CONTAINER_Z_IN = 0.756
CONTAINER_INNER_R = 0.09
CONTAINER_POS_OVERRIDE = (*CONTAINER_GOAL_XY, CONTAINER_Z_IN)

# ============================================================================
# ADATTA QUI (6): parametri camera per il probe FOV geometrico — NON ANCORA
# corretti (vedi nota in cima al file). Non usare fov_probe_report.json in
# tesi finche' non sono sistemati. Lanciare con --no_fov_probe nel frattempo.
# ============================================================================
CAMERA_FOCAL_LENGTH_MM = 1.88
CAMERA_HORIZONTAL_APERTURE_MM = 2.60          # -> HFOV sensore pieno ~69.4 deg
CAMERA_PITCH_DOWN_RAD = 0.26                  # ~15 deg — VALORE VECCHIO, da rifare con quaternion
CAMERA_ASPECT = 240.0 / 240.0                 # assume crop quadrato ma hfov sotto e' del sensore pieno: da rifare
FOV_MARGIN = 0.05


def project_to_camera_frame(
    points_world: torch.Tensor,
    cam_pos_local: torch.Tensor,
    pitch_down_rad: float,
    hfov_rad: float,
    vfov_rad: float,
) -> torch.Tensor:
    """Proiezione pinhole semplificata (pitch scalare) — vedi nota FOV probe in cima al file."""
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
    out_of_frame = (x_norm_y_norm.abs() > 1.0).any(dim=-1)
    near_edge = (x_norm_y_norm.abs() > (1.0 - margin)).any(dim=-1) & ~out_of_frame
    return out_of_frame, near_edge


# ============================================================================
# Fallback .npz — vedi nota "NOVITA' DI QUESTA VERSIONE" (3) in cima al file.
# Stessa interfaccia minima di LeRobotDataset (add_frame/save_episode), cosi'
# il loop di raccolta sotto resta identico indipendentemente dal backend.
# ============================================================================
class NpzDatasetWriter:
    """Un episodio = un file episode_NNNNNN.npz (osservazioni+azioni impilate
    lungo il tempo). metadata.json accompagna il dataset con fps/features/
    repo_id/lista episodi, necessari per la conversione a LeRobotDataset v3.0
    nel container A100."""

    def __init__(self, out_dir: Path, features: dict, fps: int, repo_id: str):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.features = features
        self.fps = fps
        self.repo_id = repo_id
        self._buf: list[dict] = []
        self._episode_idx = 0
        self._episodes_meta: list[dict] = []

    def add_frame(self, frame: dict):
        self._buf.append(frame)

    def save_episode(self):
        if not self._buf:
            return
        ep = {
            "observation.image": np.stack([f["observation.image"] for f in self._buf]),
            "observation.state": np.stack([f["observation.state"] for f in self._buf]),
            "action": np.stack([f["action"] for f in self._buf]),
        }
        ep_path = self.out_dir / f"episode_{self._episode_idx:06d}.npz"
        np.savez_compressed(ep_path, **ep)
        self._episodes_meta.append({
            "episode_index": self._episode_idx,
            "length": len(self._buf),
            "file": ep_path.name,
        })
        self._episode_idx += 1
        self._buf = []
        self._flush_meta()

    def _flush_meta(self):
        meta = {
            "repo_id": self.repo_id,
            "fps": self.fps,
            "features": self.features,
            "num_episodes": self._episode_idx,
            "episodes": self._episodes_meta,
            "format": "npz_fallback_v1",
            "note": (
                "Convertire in LeRobotDataset v3.0 nel container A100 (script di "
                "conversione da scrivere: legge questo file + episode_*.npz, "
                "ricrea LeRobotDataset.create(repo_id=repo_id, fps=fps, "
                "features=features, use_videos=True) e riaggiunge i frame "
                "episodio per episodio nello stesso ordine)."
            ),
        }
        with open(self.out_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=str, default=DEFAULT_TASK_ID)
    p.add_argument("--teacher_jit", type=str, required=True,
                    help="Path al policy.pt esportato (JIT, con normalizer incluso)")
    p.add_argument("--num_envs", type=int, default=32)
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--keep_failures", action="store_true",
                    help="Se assente (default), salva SOLO episodi con successo.")
    p.add_argument("--max_episode_steps", type=int, default=400)
    p.add_argument("--out_dir", type=str, default="./lerobot_dataset_teacher_rollouts")
    p.add_argument("--repo_id", type=str, default="local/g1_pickplace_teacher_rollouts")
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debug_print_obs_shapes", action="store_true",
                    help="Stampa shape/chiavi obs + verifica success probe con 1 step. USARE PRIMA di un run lungo.")
    p.add_argument("--sanity_check", action="store_true",
                    help="Fa girare sanity_check_against_env (200 step) e stampa {finite, max_abs_action}, poi esce. "
                         "USARE PRIMA di tutto il resto.")
    p.add_argument("--fov_probe", action="store_true", default=True,
                    help="Diagnostico, geometria camera non ancora corretta (vedi nota in cima al file).")
    p.add_argument("--no_fov_probe", action="store_false", dest="fov_probe")
    p.add_argument("--headless", action="store_true", default=True)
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
    from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.distill.teacher import (  # noqa: E402
        JitTeacher, sanity_check_against_env,
    )

    # ------------------------------------------------------------------
    # Teacher via JitTeacher: fa lo smoke test obbligatorio internamente.
    # NON chiamare teacher.eval() dopo — JitTeacher.__init__ lo fa gia' su
    # self.module, e la classe non espone .eval() come metodo pubblico.
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = JitTeacher(args.teacher_jit, device=device, obs_dim=49, action_dim=9)

    # ------------------------------------------------------------------
    # Crea l'env EVAL (nessuna DR, camera nominale) con num_envs paralleli.
    # ------------------------------------------------------------------
    #env_cfg = student_cfg.PickPlaceG1InspireStudentEnvCfg_EVAL()
    env_cfg = student_cfg.PickPlaceG1InspireStudentEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.events.rsi_seed = None

    env = gym.make(args.task, cfg=env_cfg)

    if args.sanity_check:
        result = sanity_check_against_env(teacher, env, n_steps=200)
        print(f"[sanity] finite={result['finite']} max_abs_action={result['max_abs_action']:.4f}")
        env.close()
        simulation_app.close()
        return

    # ------------------------------------------------------------------
    # Success probe — monkeypatch su reward_manager.compute (istanza env gia'
    # costruita, dopo gym.make). compute(dt) e' chiamato da
    # ManagerBasedRLEnv.step() in fase (4) reward/termination, PRIMA del
    # reset (fase 5) — timing sicuro, verificato contro il sorgente reale di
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
            print("[ERRORE] success probe non ha prodotto nulla — reward_manager.compute "
                  "potrebbe non essere chiamato da env.step() con questo nome/firma.")
        else:
            print(f"success probe: shape={tuple(probe.shape)} valori={probe.tolist()}")
        env.close()
        simulation_app.close()
        return

    # ------------------------------------------------------------------
    # Verifica i gruppi.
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

    # ------------------------------------------------------------------
    # Backend dataset: lerobot se disponibile, altrimenti fallback .npz
    # (concordato per A4000 — vedi nota "NOVITA' DI QUESTA VERSIONE" (3)).
    # ------------------------------------------------------------------
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        USE_LEROBOT = True
    except ImportError:
        USE_LEROBOT = False
        print("[collect] 'lerobot' non trovato in questo ambiente — uso il fallback .npz "
              "(concordato per l'env Isaac Lab su A4000). La conversione a LeRobotDataset "
              "v3.0 va fatta nel container A100.")

    student_obs = obs[STUDENT_OBS_GROUP]
    sample_rgb = obs[VISION_OBS_GROUP][RGB_KEY]
    img_h, img_w = sample_rgb.shape[-3], sample_rgb.shape[-2]  # (N,H,W,C)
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

    if USE_LEROBOT:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=args.fps,
            root=out_path,
            features=features,
            use_videos=True,
        )
    else:
        dataset = NpzDatasetWriter(out_path, features, args.fps, args.repo_id)

    # ------------------------------------------------------------------
    # Loop di rollout — identico indipendentemente dal backend (stessa
    # interfaccia add_frame/save_episode).
    # ------------------------------------------------------------------
    episodes_collected = 0
    episodes_attempted = 0
    active_buffers = {i: [] for i in range(args.num_envs)}

    print(f"[collect] target episodi salvati: {args.num_episodes} "
          f"(keep_failures={args.keep_failures}, backend={'lerobot' if USE_LEROBOT else 'npz'})")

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
    ever_success = torch.zeros(args.num_envs, dtype=torch.bool, device=device)
    cam_pos_local = torch.tensor([0.05, 0.0, 0.05])  # ADATTA QUI (6): vedi nota in cima al file
    episode_hand_out_flags = {i: [] for i in range(args.num_envs)}
    fov_warned = False

    success_path_logged = False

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
                        print(f"[collect][WARN] fov_probe fallito ({e}). Continuo senza il probe.")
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

            success_tensor = _success_holder["v"]
            if success_tensor is not None:
                ever_success |= success_tensor.bool()
            if success_tensor is None and not success_path_logged:
                print("[collect][WARN] success probe vuoto — le etichette di successo saranno "
                      "tutte None. Verifica con --debug_print_obs_shapes prima di fidarti del dataset.")
                success_path_logged = True

            done_ids = torch.nonzero(done, as_tuple=False).flatten().tolist()
            for i in done_ids:
                episodes_attempted += 1
               #success = bool(success_tensor[i]) if success_tensor is not None else None
                success = bool(ever_success[i]) if success_tensor is not None else None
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
                ever_success[i] = False

    print(f"[collect] Fatto. Episodi salvati: {episodes_collected}, "
          f"tentati: {episodes_attempted}, tasso successo osservato: "
          f"{episodes_collected/max(1,episodes_attempted):.2%}")
    print(f"[collect] Dataset in: {out_path.resolve()} (backend={'lerobot' if USE_LEROBOT else 'npz'})")

    if args.fov_probe and fov_stats["steps_total"] > 0:
        report = {
            "pct_steps_hand_out_of_frame": fov_stats["steps_hand_out"] / fov_stats["steps_total"],
            "pct_steps_hand_near_edge": fov_stats["steps_hand_near_edge"] / fov_stats["steps_total"],
            "pct_steps_object_out_of_frame": fov_stats["steps_object_out"] / fov_stats["steps_total"],
            "n_episodes_with_hand_out_of_frame": fov_stats["episodes_with_hand_out_of_frame"],
            "n_episodes_with_hand_out_of_frame_during_reach_phase": fov_stats["episodes_with_hand_out_of_frame_during_reach"],
            "n_episodes_attempted": episodes_attempted,
            "note": "Geometria camera NON ancora corretta (vedi nota in cima al file) — "
                    "non citare questi numeri in tesi cosi' come sono.",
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