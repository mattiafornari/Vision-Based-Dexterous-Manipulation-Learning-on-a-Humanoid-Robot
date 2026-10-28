#!/usr/bin/env python3
"""act_server.py — gira nell'env `lerobot_eval` (Python 3.12, ha lerobot).

Carica il checkpoint ACT UNA VOLTA, poi risponde a richieste predict via
socket TCP locale da `brief_eval.py` (env `env_isaaclab`, niente lerobot lì).

Stateless per-request, di proposito: nessuna coda di chunk (niente
`select_action()`), nessuno stato per-env da tracciare qui — stessa scelta
di design di `brief_eval.py` (si ri-interroga il modello ad ogni step, si usa
solo `chunk[:, 0, :]`). Il server quindi non deve sapere nulla su episodi o
reset di nessun env: ogni richiesta è indipendente dalle precedenti.

Uso:
    python3 act_server.py --checkpoint /path/to/pretrained_model_ema --port 5555 --device cuda

Poi, in un altro terminale (env_isaaclab):
    python3 brief_eval.py --host 127.0.0.1 --port 5555 --num_envs 64 --episodes 3 --headless
"""
from __future__ import annotations

import argparse
import os
import socket

import numpy as np
import torch
import torch.nn.functional as F

from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.brief_eval_student_act.per_resnet18.act_ipc_protocol import recv_msg, send_msg

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_STATE

try:
    from lerobot.policies.factory import make_pre_post_processors
    _HAS_PROCESSOR_FACTORY = True
except Exception:
    _HAS_PROCESSOR_FACTORY = False


def build_image_batch(rgb_uint8: np.ndarray, target_hw: tuple[int, int], device: torch.device) -> torch.Tensor:
    """rgb_uint8: (N,H,W,3) uint8. Ritorna (N,3,h,w) float32 in [0,1].

    NIENTE crop: verificato che il dataset ACT contiene il frame raw
    (424x240 tipicamente), non il crop 240x240 della pipeline student — vedi
    docstring di `brief_eval.py`. Solo resize diretto alla shape attesa dal
    checkpoint.
    """
    t = torch.from_numpy(rgb_uint8).to(device)
    t = t.permute(0, 3, 1, 2).float() / 255.0
    t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
    return t


def main():
    ap = argparse.ArgumentParser(description="Server ACT (lerobot) per brief_eval.py.")
    ap.add_argument("--checkpoint", type=str, required=True,
                     help="Cartella pretrained_model[_ema] (contiene config.json, model.safetensors).")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.to(device)
    policy.eval()
    policy.reset()

    image_keys = list(policy.config.image_features.keys())
    if len(image_keys) != 1:
        raise RuntimeError(
            f"Il checkpoint si aspetta {len(image_keys)} camere ({image_keys}); "
            "questo server/bridge assume esattamente 1 camera (head_cam). "
            "Se ne servono di più, va esteso sia qui sia nel client."
        )
    img_key = image_keys[0]
    target_hw = tuple(int(x) for x in policy.config.image_features[img_key].shape[-2:])

    state_feature = policy.config.robot_state_feature
    use_state = state_feature is not None
    expected_state_dim = int(state_feature.shape[-1]) if use_state else -1

    has_processor_files = os.path.exists(os.path.join(args.checkpoint, "policy_preprocessor.json"))
    if _HAS_PROCESSOR_FACTORY and has_processor_files:
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=args.checkpoint
        )
        print("[info] normalizzazione: pipeline preprocessor/postprocessor esterna (LeRobot recente).")
    else:
        preprocessor, postprocessor = None, None
        print("[info] normalizzazione: nessun preprocessor/postprocessor esterno trovato — "
              "assumo normalizzazione interna alla policy (API precedente). Se i risultati sono "
              "palesemente sballati, controlla qui per primo.")

    print(f"[info] chiave immagine attesa dal checkpoint: '{img_key}', shape target: {target_hw}")
    print(f"[info] stato atteso dal checkpoint: {'dim=' + str(expected_state_dim) if use_state else 'nessuno'}")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"[info] in ascolto su {args.host}:{args.port} — avvia ora brief_eval.py dall'altro env.")

    conn, addr = srv.accept()
    print(f"[info] client connesso da {addr}")

    n_requests = 0
    try:
        while True:
            try:
                req = recv_msg(conn)
            except ConnectionError:
                print("[info] client disconnesso, chiudo il server.")
                break

            if int(req["probe"][0]) == 1:
                # Handshake: il client chiede dim stato / shape immagine attese,
                # per fare un fail-fast check PRIMA di lanciare l'intero eval loop.
                send_msg(
                    conn,
                    state_dim=np.array([expected_state_dim], dtype=np.int32),
                    target_h=np.array([target_hw[0]], dtype=np.int32),
                    target_w=np.array([target_hw[1]], dtype=np.int32),
                )
                continue

            batch = {}
            if use_state:
                batch[OBS_STATE] = torch.from_numpy(req["state"]).to(device).float()
            batch[img_key] = build_image_batch(req["image"], target_hw, device)

            if preprocessor is not None:
                batch = preprocessor(batch)

            with torch.no_grad():
                chunk = policy.predict_action_chunk(batch)  # (N, chunk_size, action_dim)
            action_raw = chunk[:, 0, :]
            action = action_raw
            if postprocessor is not None:
                action = postprocessor(action)
            action_np = action.detach().cpu().numpy().astype(np.float32)

            n_requests += 1
            if n_requests % 200 == 1:
                names = ["sh_pitch", "sh_roll", "sh_yaw", "elbow", "wr_yaw", "wr_roll", "wr_pitch", "alpha_f", "alpha_t"]
                raw_mean = action_raw.mean(dim=0).detach().cpu().numpy()
                post_mean = action.mean(dim=0).detach().cpu().numpy()
                print(f"[debug] richiesta {n_requests} — media sul batch, per dimensione:")
                print("[debug]   dim        : " + " ".join(f"{n:>9s}" for n in names))
                print("[debug]   pre-postproc: " + " ".join(f"{v:9.4f}" for v in raw_mean))
                print("[debug]   post-postproc: " + " ".join(f"{v:9.4f}" for v in post_mean))

            send_msg(conn, action=action_np)

    finally:
        conn.close()
        srv.close()
        print("[info] server chiuso.")


if __name__ == "__main__":
    main()