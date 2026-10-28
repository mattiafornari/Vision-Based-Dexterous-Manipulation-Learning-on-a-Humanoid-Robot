#!/usr/bin/env python3
"""
npz_to_lerobot_v3.py

Converte i rollout del teacher salvati in .npz grezzo (via NpzDatasetWriter,
generati da collect_teacher_rollouts_lerobot.py sull'A4000/Isaac Lab, dove
`lerobot` non e' installabile) nel formato LeRobotDataset v3.0. Da eseguire
nel container A100 (huggingface/lerobot-gpu), dove `lerobot` convive senza
conflitti con lo stack Isaac Lab.

Legge:
  <npz_dir>/metadata.json         (repo_id, fps, features, episodes[])
  <npz_dir>/episode_{idx:06d}.npz (observation.image, observation.state, action)

Scrive:
  <out_dir>/  (LeRobotDataset v3.0 completo: parquet + video mp4 + meta/)

NOTA: l'API v3 di LeRobot richiede una chiave "task" (stringa) in ogni frame
passato ad add_frame() — non presente nello schema npz_fallback_v1 (non
esisteva ancora quando i file sono stati salvati sull'A4000). Va fornita qui
esplicitamente con --task.

Uso:
  python npz_to_lerobot_v3.py \
      --npz_dir /workspace/npz_rollouts/lerobot_dataset_teacher_rollouts_TEST \
      --out_dir /workspace/lerobot_v3/g1_pickplace_teacher_rollouts_TEST \
      --task "pick the object from the desk and place it in the container"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz_dir", type=str, required=True,
                    help="Cartella con metadata.json + episode_*.npz (dal fallback A4000).")
    p.add_argument("--out_dir", type=str, required=True,
                    help="Cartella di output per il LeRobotDataset v3.0 (root=).")
    p.add_argument("--repo_id", type=str, default=None,
                    help="Override del repo_id in metadata.json (default: quello salvato).")
    p.add_argument("--fps", type=int, default=None,
                    help="Override dell'fps in metadata.json (default: quello salvato).")
    p.add_argument("--task", type=str, required=True,
                    help="Descrizione testuale del task, richiesta da LeRobot in ogni frame.")
    p.add_argument("--use_videos", action="store_true", default=True)
    p.add_argument("--no_videos", action="store_false", dest="use_videos")
    p.add_argument("--skip_errors", action="store_true",
                    help="Se un episodio fallisce (npz corrotto/mancante/incoerente), salta "
                         "invece di fermarsi.")
    return p.parse_args()


def main():
    args = parse_args()
    npz_dir = Path(args.npz_dir)
    out_dir = Path(args.out_dir)

    meta_path = npz_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json non trovato in {npz_dir}")
    with open(meta_path) as f:
        meta = json.load(f)

    if meta.get("format") != "npz_fallback_v1":
        print(f"[WARN] metadata.json ha format='{meta.get('format')}', atteso 'npz_fallback_v1'. "
              f"Continuo comunque, ma verifica lo schema a mano se qualcosa non torna.")

    repo_id = args.repo_id or meta["repo_id"]
    fps = args.fps or meta["fps"]
    features = meta["features"]
    episodes = sorted(meta["episodes"], key=lambda e: e["episode_index"])

    expected_keys = set(features.keys())
    print(f"[convert] repo_id={repo_id} fps={fps} "
          f"n_episodi_dichiarati={meta['num_episodes']} n_episodi_su_disco={len(episodes)} "
          f"features={sorted(expected_keys)}")
    if meta["num_episodes"] != len(episodes):
        print(f"[WARN] num_episodes dichiarato ({meta['num_episodes']}) "
              f"!= voci in 'episodes' ({len(episodes)}).")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=out_dir,
        features=features,
        use_videos=args.use_videos,
    )

    n_ok, n_failed, n_frames_total = 0, 0, 0

    for ep_meta in episodes:
        ep_path = npz_dir / ep_meta["file"]
        try:
            with np.load(ep_path) as data:
                missing = expected_keys - set(data.files)
                if missing:
                    raise KeyError(f"chiavi mancanti in {ep_path.name}: {missing}")
                arrays = {k: data[k] for k in expected_keys}

            lengths = {k: v.shape[0] for k, v in arrays.items()}
            if len(set(lengths.values())) != 1:
                raise ValueError(f"lunghezze incoerenti tra feature in {ep_path.name}: {lengths}")
            t_len = next(iter(lengths.values()))
            if t_len != ep_meta["length"]:
                print(f"[WARN] {ep_path.name}: length in metadata ({ep_meta['length']}) "
                      f"!= length reale nel file ({t_len}). Uso quella reale.")

            for t in range(t_len):
                frame = {k: arrays[k][t] for k in expected_keys}
                frame["task"] = args.task
                dataset.add_frame(frame)

            dataset.save_episode()
            n_ok += 1
            n_frames_total += t_len
            if n_ok % 20 == 0:
                print(f"[convert] {n_ok}/{len(episodes)} episodi convertiti "
                      f"({n_frames_total} frame totali finora)")

        except Exception as e:
            n_failed += 1
            msg = f"[convert][ERRORE] episodio {ep_meta['episode_index']} ({ep_path.name}): {e}"
            if args.skip_errors:
                print(msg + " — SALTATO (--skip_errors attivo)")
                continue
            else:
                print(msg)
                raise

    dataset.finalize()

    print(f"[convert] Fatto. {n_ok} episodi convertiti, {n_failed} falliti/saltati, "
          f"{n_frames_total} frame totali.")
    print(f"[convert] Dataset LeRobot v3.0 in: {out_dir.resolve()}")
    print(f"[convert] NB: push_to_hub() non chiamato — dataset resta locale. "
          f"Se vuoi caricarlo: dataset.push_to_hub() (richiede 'huggingface-cli login').")


if __name__ == "__main__":
    main()
