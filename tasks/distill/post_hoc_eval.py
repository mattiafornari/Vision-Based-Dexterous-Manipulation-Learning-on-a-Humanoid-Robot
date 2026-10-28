"""
post_hoc_eval.py — selezione del checkpoint migliore per SR reale, SEQUENZIALE
rispetto al training (non concorrente): va chiamata DOPO env.close() dell'env
di training, nello stesso processo/SimulationApp.

Perche' sequenziale e non un secondo processo (watch_and_eval.py resta come
alternativa opzionale, non piu' necessaria di default):
  - nessun rischio di desync (il rollout di training e' GIA' finito quando
    questo gira: non esiste piu' un `obs` locale di learn() da disallineare)
  - un solo env vivo alla volta -> nessun dubbio sul singleton SimulationContext
  - zero VRAM aggiuntiva concorrente (l'env di training e' gia' stato liberato)
  - riusa la stessa logica di eval_student.py invece di duplicarla

Costo accettato: nessun early-stop su SR DURANTE il training (resta solo
quello su limit_viol, gia' in-process e sicuro). Il training gira per intero
fino a max_iterations o al kill criteria sui limiti; la selezione del miglior
checkpoint avviene qui, a valle.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from .metrics import PhaseTracker


@torch.no_grad()
def _rollout_sr(env, student, tracker_kwargs, horizon: int) -> dict:
    tracker = PhaseTracker(env.num_envs, env.device, **tracker_kwargs)
    obs, _ = env.reset()
    student.reset_history(env.num_envs)
    for _ in range(horizon):
        a = student.act_inference(obs["vision"]["rgb"], obs["student"]).float()
        obs, _, term, trunc, _ = env.step(a)
        tracker.step(env)
        d = term | trunc
        if d.any():
            tracker.on_done(d)
            student.reset_history(env.num_envs, env_ids=d.nonzero().flatten())
    return tracker.summary(prefix="sr")


def evaluate_all_checkpoints(
    run_dir: str,
    base_cfg_module,
    num_envs: int = 64,
    episodes: int = 2,
    keep_top_k: int = 3,
):
    """Va chiamata a env di training gia' chiuso. Apre un NUOVO env (leggero,
    64 env di default), valuta ogni model_*.pt salvato, scrive un report JSON
    e copia il migliore come model_best_sr.pt. Poi chiude il suo stesso env.

    Import di isaaclab/ManagerBasedRLEnv fatti qui dentro (locale), non in
    cima al modulo: questo file puo' essere importato anche PRIMA che
    SimulationApp esista (es. per test unitari sulla sola logica di scoring).
    """
    from ..pickplace_student_env_cfg import PickPlaceG1InspireStudentEnvCfg_EVAL
    from ..envs.student_obs_cfg import STUDENT_OBS_DIM
    from ..models.student_policy import StudentPolicy
    from isaaclab.envs import ManagerBasedRLEnv

    run_path = Path(run_dir)
    ckpts = sorted(run_path.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    ckpts = [c for c in ckpts if c.name not in ("model_best_sr.pt",)]
    if not ckpts:
        print(f"[post_hoc_eval] nessun checkpoint trovato in {run_path}, skip.")
        return

    cfg = PickPlaceG1InspireStudentEnvCfg_EVAL()
    cfg.scene.num_envs = num_envs
    env = ManagerBasedRLEnv(cfg)
    horizon = int(env.max_episode_length) * episodes
    tracker_kwargs = dict(
        R=base_cfg_module.R, table_z=base_cfg_module.TABLE_REF_Z,
        container_pos=base_cfg_module.CONTAINER_POS,
        z_in=base_cfg_module.Z_IN, inner_r=base_cfg_module.INNER_R,
    )

    results = []
    print(f"[post_hoc_eval] valuto {len(ckpts)} checkpoint su {num_envs} env, "
          f"{episodes} episodi ciascuno...")
    for ck_path in ckpts:
        ck = torch.load(ck_path, map_location=env.device, weights_only=False)
        student = StudentPolicy(
            proprio_dim=STUDENT_OBS_DIM,
            history_len=ck["io_descriptor"]["history_len"],
            enable_augment=False,
            device=env.device,
        )
        student.load_trainable_state_dict(ck["student"])
        student.eval()

        sr = _rollout_sr(env, student, tracker_kwargs, horizon)
        entry = {"checkpoint": ck_path.name, "iter": ck.get("iter"), **sr}
        results.append(entry)
        print(f"  {ck_path.name} (iter {ck.get('iter')}): SR={sr.get('sr/success', 0):.3f}")

    env.close()

    results.sort(key=lambda r: r.get("sr/success", 0.0), reverse=True)
    (run_path / "post_hoc_eval_report.json").write_text(json.dumps(results, indent=2))

    if results:
        best = results[0]
        best_path = run_path / best["checkpoint"]
        shutil.copy(best_path, run_path / "model_best_sr.pt")
        print(f"[post_hoc_eval] migliore: {best['checkpoint']} "
              f"(SR={best.get('sr/success', 0):.3f}) -> copiato come model_best_sr.pt")

        for r in results[keep_top_k:]:
            print(f"  (non tra i top-{keep_top_k}, valuta se rimuovere manualmente: {r['checkpoint']})")

    print(f"[post_hoc_eval] report completo: {run_path / 'post_hoc_eval_report.json'}")