#!/usr/bin/env python3
"""act_server_dinov3.py — gira nell'env `lerobot_eval` (Python 3.12, ha lerobot).

Carica il checkpoint ACT+DINOv3-frozen UNA VOLTA, poi risponde a richieste
predict via socket TCP locale da `evaluate_act_rollout_client.py` (env
IsaacLab, niente lerobot lì). Stesso schema già collaudato per il baseline
ACT+ResNet18 (act_server.py in una chat precedente), adattato qui per:
  - il backbone DINOv3-frozen (swap_in_dinov3_backbone, stesso codice del
    training/eval offline — NESSUNA reimplementazione)
  - CHUNK COMPLETO per risposta: il client manda un'osservazione ogni
    CHUNK_SIZE step (non ad ogni step come il baseline ResNet18), il server
    ritorna l'INTERO chunk (CHUNK_SIZE, 9) già post-processato in unita'
    fisiche — il client lo esegue in autonomia senza altre chiamate di rete,
    coerente con la decisione "chunk completo, non receding horizon" presa
    in chat. Riduce i round-trip di rete di un fattore CHUNK_SIZE rispetto
    al design per-step del baseline.

NOTA — nessuna diagnostica VAE qui: `predict_action_chunk` NON esegue mai il
ramo vae_encoder (serve l'azione ground-truth, che durante un rollout live
NON esiste — e' il motivo stesso per cui si fa inferenza). `active_units_frac`
resta quindi una metrica SOLO offline (evaluate_act_final.py); non e'
calcolabile qui per costruzione, non e' un'omissione.

act_server_dinov3.py — gira nell'env `lerobot_eval` (Python 3.12, ha lerobot).
...
  - il backbone DINOv3-frozen (swap_in_dinov3_backbone, stesso codice del
    training/eval offline — NESSUNA reimplementazione)
  - Preprocessing immagine: resize diretto 424x240 -> 224x224 (NIENTE
    center-crop — verificato che il dataset di training contiene il frame
    raw intero, il crop 240x240 e' solo lato student RSL-RL e non e' mai
    entrato nella pipeline ACT). Vedi build_image_batch().
...


Stateless per-request: nessuna coda interna, nessuno stato per-env — ogni
richiesta è indipendente. Il server non sa nulla di episodi/reset, quella
logica resta interamente lato client (IsaacLab).

Uso:
    python3 act_server_dinov3.py \
        --checkpoint /workspace/runs/act_dinov3_frozen_bs128_chunk10_refine_final/final_best_retrain_frozen_refine/checkpoint_best.pt \
        --dataset_meta_path /path/dataset_meta_act_dinov3.pt \
        --port 5556 --device cuda

(dataset_meta_act_dinov3.pt si genera UNA VOLTA sulla macchina di training
con export_dataset_stats.py, poi si copia qui — vedi quel file.)

Poi, in un altro terminale (env IsaacLab):
    python3 evaluate_act_rollout_client.py --host 127.0.0.1 --port 5556 --headless
"""
from __future__ import annotations

import argparse
import socket

import numpy as np
import torch
import torch.nn.functional as F

from act_ipc_protocol import recv_msg, send_msg

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

# --- SOLO la definizione dell'architettura, zero side-effect all'import ---
# (niente training script: non ci serve, il checkpoint e' un raw state_dict —
# vedi act_dinov3_model_def.py per il perche')
from act_dinov3_model_def import (
    build_policy,
    swap_in_dinov3_backbone,
    BackboneFeatureHook,
    CHUNK_SIZE,
    FIXED_HPARAMS,
)


"""def build_image_batch(rgb_uint8: np.ndarray, device: torch.device, target_hw: tuple[int, int] | None = None) -> torch.Tensor:
    t = torch.from_numpy(rgb_uint8).to(device)
    t = t.permute(0, 3, 1, 2).float() / 255.0   # (N,3,H,W)

    # Replica ESATTA della pipeline di training (camera_cfg.py):
    # render 424x240 -> center-crop 240x240 -> resize 224
    _, _, h, w = t.shape
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    t = t[:, :, top:top + side, left:left + side]   # center-crop quadrato

    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return t"""
def build_image_batch(rgb_uint8: np.ndarray, device: torch.device, target_hw: tuple[int, int] | None = None) -> torch.Tensor:
    """rgb_uint8: (N, H, W, 3) uint8 dal sensore. Ritorna (N, 3, 224, 224) float32 in [0,1].

    NIENTE center-crop: il dataset LeRobot di training contiene il frame
    RAW 424x240 intero (verificato: vision.rgb e' (N, 240, 424, 3) su
    disco, mai croppato — il crop 240x240 esiste solo nella VisualPipeline
    RSL-RL dello student, mai scritto a disco, ACT non l'ha mai visto).
    act_dinov3_model_def.DinoV3BackboneAdapter.forward() fa solo
    F.interpolate diretto sul frame intero, stirando l'aspect ratio —
    replicato identico qui.
    """
    t = torch.from_numpy(rgb_uint8).to(device)
    t = t.permute(0, 3, 1, 2).float() / 255.0   # (N,3,H,W)
    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    return t


def main():
    ap = argparse.ArgumentParser(description="Server ACT+DINOv3-frozen per evaluate_act_rollout_client.py.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path a checkpoint_best.pt (state_dict raw, non pretrained_model dir).")
    ap.add_argument("--dataset_meta_path", type=str, required=True,
                     help="File .pt prodotto da export_dataset_stats.py sulla macchina di training (features + dataset_stats).")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--image_hw", type=int, nargs=2, default=None,
                     help="Resize esplicito (H W) prima del preprocessor, se il client manda una risoluzione diversa da quella di training. Default: nessun resize.")
    args = ap.parse_args()

    device = torch.device(args.device)

    from lerobot.configs.types import PolicyFeature
    torch.serialization.add_safe_globals([PolicyFeature])
    meta = torch.load(args.dataset_meta_path, map_location="cpu", weights_only=False)
    input_features = meta["input_features"]
    output_features = meta["output_features"]
    #dataset_stats = meta["dataset_stats"]
    dataset_stats = meta["dataset_stats"]

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    dataset_stats["observation.image"]["mean"] = torch.tensor(
        IMAGENET_MEAN, dtype=torch.float32
    ).reshape(dataset_stats["observation.image"]["mean"].shape)
    dataset_stats["observation.image"]["std"] = torch.tensor(
        IMAGENET_STD, dtype=torch.float32
    ).reshape(dataset_stats["observation.image"]["std"].shape)
    
    print(input_features["observation.image"].shape) 

    shape_only_params = {**FIXED_HPARAMS, "kl_weight": 0.01, "kl_anneal_frac": 0.5}
    cfg = build_policy(shape_only_params, input_features, output_features)
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)
    #ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    #policy.load_state_dict(ckpt["model"])
    policy.load_state_dict(ckpt["ema"])
    policy.to(device)
    policy.eval()
    print(f"[act_server_dinov3] checkpoint caricato: step={ckpt.get('step')}, best_val={ckpt.get('best_val')}")

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)
    target_hw = tuple(args.image_hw) if args.image_hw is not None else None
    backbone_hook = BackboneFeatureHook(policy.model.backbone)   # per restituire l'embedding pooled al client (backbone_health lato client)

    # --- handshake info (probe) -------------------------------------------------
    # DinoV3BackboneAdapter fa GIA' un F.interpolate interno a 224x224 (vedi
    # train_act_dinov3_frozen_bs128_chunk10_refine.py) — quindi il modello
    # tollera qualunque risoluzione in ingresso. Il numero utile da riportare
    # al client non e' quindi "a cosa devi ridimensionare", ma "a quale
    # risoluzione erano le immagini del dataset di training" (per un sanity
    # check visivo, non un vincolo hard) — la leggiamo dalle input_features.
    state_dim = int(input_features["observation.state"].shape[0]) if "observation.state" in input_features else -1
    img_shape = None
    for k, ft in input_features.items():
        if k != "observation.state":
            img_shape = tuple(ft.shape)   # (C, H, W) atteso dal dataset di training
            break
    print(f"[act_server_dinov3] atteso dal checkpoint: state_dim={state_dim}, "
          f"image_shape_training={img_shape} (nota: il backbone resiza comunque a 224x224 internamente, "
          f"non e' un vincolo hard sull'input del client).")

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    print(f"[act_server_dinov3] in ascolto su 0.0.0.0:{args.port} — CHUNK_SIZE={CHUNK_SIZE}")

    try:
        while True:
            conn, addr = srv.accept()
            print(f"[act_server_dinov3] connesso: {addr}")
            try:
                with conn:
                    while True:
                        try:
                            msg = recv_msg(conn)
                        except ConnectionError:
                            print("[act_server_dinov3] client disconnesso.")
                            break

                        if "probe" in msg:
                            # Handshake: risposta immediata, nessuna inferenza.
                            # Il client la usa per un fail-fast check PRIMA di
                            # lanciare l'intero eval loop (centinaia di episodi).
                            #h, w = (img_shape[-2], img_shape[-1]) if img_shape is not None else (-1, -1)
                            h, w = (img_shape[0], img_shape[1]) if img_shape is not None else (-1, -1)
                            send_msg(conn,
                                     state_dim=np.array([state_dim], dtype=np.int32),
                                     target_h=np.array([h], dtype=np.int32),
                                     target_w=np.array([w], dtype=np.int32))
                            continue

                        state = torch.from_numpy(msg["state"]).float().to(device)          # (N, 36)
                        img = build_image_batch(msg["rgb"], device, target_hw)              # (N, 3, H, W)

                        with torch.no_grad():
                            batch = {"observation.state": state, "observation.image": img}
                            # Confermato in una sessione precedente (baseline
                            # ACT+ResNet18): il preprocessor NON richiede la
                            # chiave 'action' in inferenza pura — batch senza
                            # target ha girato senza errori.
                            batch = preprocessor(batch)
                            pred_chunk = policy.predict_action_chunk(batch)
                            chunk = postprocessor(pred_chunk)   # (N, CHUNK_SIZE, 9) unita' fisiche
                            pooled = backbone_hook.pooled()

                        send_msg(conn, chunk=chunk.cpu().numpy().astype(np.float32),
                                 pooled=(pooled.cpu().numpy().astype(np.float32)
                                         if pooled is not None else np.zeros((state.shape[0], 0), dtype=np.float32)))
            except Exception as e:  # noqa: BLE001
                print(f"[act_server_dinov3][WARN] connessione terminata con errore: {e}")
    except KeyboardInterrupt:
        print("[act_server_dinov3] interrotto da tastiera, chiudo.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()