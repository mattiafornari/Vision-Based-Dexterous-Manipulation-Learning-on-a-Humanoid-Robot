#!/usr/bin/env python3
"""brief_eval.py — valutazione RAPIDA della policy ACT in Isaac Lab.

CLIENT del server `act_server.py` (che gira nell'env `lerobot_eval`, Python
3.12, con lerobot installato). Questo script gira in `env_isaaclab` (Python
3.11) e NON importa lerobot — non può, non è installabile lì (lerobot>=0.5.0
richiede Python >=3.12; verificato). Comunica con il server via socket
locale (`act_ipc_protocol.py`, deve stare nella stessa cartella).

NON è play.py (RSL-RL) e NON è post_hoc_eval.py (StudentPolicy): quelli hanno
un'interfaccia di inferenza incompatibile con ACT.

Uso (in questo ordine):
    1. In un altro terminale/env (lerobot_eval):
       python3 act_server.py --checkpoint /path/to/pretrained_model_ema --port 5555 --device cuda
    2. Qui (env_isaaclab), quando il server stampa "in ascolto":
       python3 brief_eval.py --host 127.0.0.1 --port 5555 --num_envs 64 --episodes 3 --headless

Posizionare questo file NELLA STESSA cartella di post_hoc_eval.py (import
relativo identico: "from ..pickplace_student_env_cfg import ...") E insieme
ad act_ipc_protocol.py (import diretto, stessa cartella).

DECISIONI DI DESIGN (leggere prima di lanciare)
------------------------------------------------
1. NIENTE coda FIFO di chunk (niente `select_action()` lato server). Con N
   env paralleli e reset asincroni, la coda interna di LeRobot (pensata per
   UNA traiettoria seriale) si disallinea silenziosamente fra un env e
   l'altro. Il server ri-interroga il modello ad OGNI step
   (`predict_action_chunk()`) e usa solo action[:, 0, :]. Costa più compute
   (niente temporal ensembling / chunk reuse), ma è correttamente
   vettorizzato per N env e non ha stato nascosto da tenere sincronizzato.
   Conseguenza utile: il server è stateless per-request, quindi anche il
   bridge di rete non deve sincronizzare reset/episodi fra client e server.

2. Normalizzazione, chiavi immagine/stato: gestite TUTTE lato server (ha
   accesso a `policy.config`). Il client fa un handshake (`probe=1`) prima
   del loop principale per farsi dire la dim di stato attesa e verificarla
   subito contro l'obs "student" (36-dim) — fail-fast, non un mismatch
   silenzioso scoperto a posteriori.

3. "Successo" = oggetto entra nella scatola (bounding box), non i gate
   reach/touch/grasp/... della reward (quelli sono in `metrics.PhaseTracker`
   e servono al training, non a questo check rapido). Il bbox del
   contenitore è hardcoded qui sotto (misurato via BBoxCache, vedi commento
   in `pickplace_g1_inspireftp_flat_env_cfg_new.py` riga ~88). ATTENZIONE:
   `rewards_viral_v26.py` riporta un x_min leggermente diverso (-0.04 invece
   di -0.09) — la riga di stampa "container root local pos" qui sotto è un
   check di sanità veloce e sicuro (root_pos_w, API certa), non una query
   bbox live. Se il numero stampato non torna con quanto ti aspetti,
   aggiusta CONTAINER_BBOX_LOCAL a mano.

4. Immagine: NIENTE crop lato client (verificato: il dataset ACT contiene il
   frame raw 424x240, non il crop 240x240 della pipeline student/DINOv3 —
   quel crop è downstream, mai scritto su disco). Il client manda il frame
   RGB così com'è; il resize alla shape attesa dal checkpoint lo fa il
   server (che conosce quella shape da `policy.config`).
"""

# flake8: noqa

import argparse
import socket
import sys

# --------------------------------------------------------------------------- #
# 1) CLI + AppLauncher (va fatto PRIMA di qualunque import isaaclab)
# --------------------------------------------------------------------------- #
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Eval rapida ACT su Isaac Lab (client del server lerobot).")
parser.add_argument("--host", type=str, default="127.0.0.1", help="Host di act_server.py.")
parser.add_argument("--port", type=int, default=5555, help="Porta di act_server.py.")
parser.add_argument("--num_envs", type=int, default=None,
                     help="Override di scene.num_envs (default: quello della cfg EVAL, 64).")
parser.add_argument("--episodes", type=int, default=3,
                     help="Episodi per env (horizon totale = max_episode_length * episodes).")
parser.add_argument("--seed", type=int, default=42)
# NOTA: niente --device manuale qui. AppLauncher.add_app_launcher_args()
# aggiunge GIA' un --device (per il device di simulazione) — dichiararlo
# due volte sullo stesso parser fa crashare argparse in avvio
# ("conflicting option string: --device"). Si riusa args_cli.device.
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # ACT ha bisogno dell'RGB, non è opzionale qui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --------------------------------------------------------------------------- #
# 2) Import pesanti (richiedono Isaac Sim già avviato)
# --------------------------------------------------------------------------- #
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv

# Import assoluto (non relativo): funziona sia lanciato direttamente
# (python3 brief_eval.py) sia importato come modulo. Adatta il prefisso di
# pacchetto se il tuo extension ha un nome diverso.
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_student_env_cfg import (
    PickPlaceG1InspireStudentEnvCfg_EVAL,
)

# Import diretto (niente pacchetto): act_ipc_protocol.py deve stare nella
# stessa cartella di questo file. Non ha dipendenze lerobot/isaaclab, quindi
# nessun problema di import qui.
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.brief_eval_student_act.per_resnet18.act_ipc_protocol import send_msg, recv_msg


# --------------------------------------------------------------------------- #
# 3) Geometria contenitore — vedi punto 3 del docstring sopra.
#    Bounds LOCALI (già relativi a env_origins, stessa convenzione di
#    rewards_viral_v26.success()/d_place_xy()).
# --------------------------------------------------------------------------- #
CONTAINER_BBOX_LOCAL = {
    "x": (-0.04, 0.36),  # aggiornato: confermato dal [sanity] print (root a -0.04, non -0.09)
    "y": (0.31, 0.91),
    "z": (0.70, 0.90),
}
MARGIN_M = 0.0  # positivo = restringe il volume valido (piu' severo), negativo = allarga


def object_in_box(obj_local_pos: torch.Tensor) -> torch.Tensor:
    """obj_local_pos: (N, 3) posizione oggetto relativa a env_origins. Ritorna (N,) bool."""
    x0, x1 = CONTAINER_BBOX_LOCAL["x"]
    y0, y1 = CONTAINER_BBOX_LOCAL["y"]
    z0, z1 = CONTAINER_BBOX_LOCAL["z"]
    m = MARGIN_M
    in_x = (obj_local_pos[:, 0] > x0 + m) & (obj_local_pos[:, 0] < x1 - m)
    in_y = (obj_local_pos[:, 1] > y0 + m) & (obj_local_pos[:, 1] < y1 - m)
    in_z = (obj_local_pos[:, 2] > z0 + m) & (obj_local_pos[:, 2] < z1 - m)
    return in_x & in_y & in_z


class ACTClient:
    """Wrapper socket verso act_server.py. Connessione singola, sincrona."""

    def __init__(self, host: str, port: int):
        print(f"[info] connessione ad act_server.py su {host}:{port}...")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))
        print("[info] connesso.")

    def probe(self) -> tuple[int, tuple[int, int]]:
        """Ritorna (expected_state_dim [-1 se nessuno], (target_h, target_w))."""
        send_msg(self.sock, probe=np.array([1], dtype=np.int32),
                  image=np.zeros((1, 1, 1, 3), dtype=np.uint8))  # placeholder, ignorato dal server in probe mode
        resp = recv_msg(self.sock)
        return int(resp["state_dim"][0]), (int(resp["target_h"][0]), int(resp["target_w"][0]))

    def predict(self, image_np: np.ndarray, state_np: np.ndarray | None) -> np.ndarray:
        kwargs = dict(probe=np.array([0], dtype=np.int32), image=image_np)
        if state_np is not None:
            kwargs["state"] = state_np
        send_msg(self.sock, **kwargs)
        resp = recv_msg(self.sock)
        return resp["action"]

    def close(self):
        self.sock.close()


def main():
    device = torch.device(args_cli.device)  # stesso device passato ad AppLauncher (--device)
    torch.manual_seed(args_cli.seed)

    # --- env -----------------------------------------------------------------
    cfg = PickPlaceG1InspireStudentEnvCfg_EVAL()
    if args_cli.num_envs is not None:
        cfg.scene.num_envs = args_cli.num_envs
    # Disattivato per l'eval ACT: senza, il 15% degli episodi parte da uno
    # stato seminato a meta' task (RSI), non da cold-start. Per "ACT risolve
    # il task da zero sì/no" serve 100% cold-start — stesso principio di
    # `success_from_scratch` già usato altrove nel progetto (DEPLOY_NOTES.md).
    cfg.events.rsi_seed = None
    env = ManagerBasedRLEnv(cfg)

    # Check di sanità sul contenitore — puramente diagnostico, non deve MAI
    # far crashare l'eval se l'API non è quella attesa. "container" è un
    # asset statico (AssetBaseCfg): in scena è un XformPrimView grezzo, non
    # ha `.data.root_pos_w` (quello esiste solo per RigidObject/Articulation)
    # — usa `get_world_poses()`.
    try:
        container_pos_w, _ = env.scene["container"].get_world_poses()
        container_pos_w = torch.as_tensor(container_pos_w, device=env.device)
        container_local = container_pos_w[0] - env.scene.env_origins[0]
        print(f"[sanity] container root (env 0, local): {container_local.tolist()}")
    except Exception as e:
        print(f"[sanity] check container saltato ({type(e).__name__}: {e}) — non blocca l'eval.")
    print(f"[sanity] bbox atteso: x{CONTAINER_BBOX_LOCAL['x']} "
          f"y{CONTAINER_BBOX_LOCAL['y']} z{CONTAINER_BBOX_LOCAL['z']}")

    # --- policy (via server) ----------------------------------------------
    client = ACTClient(args_cli.host, args_cli.port)
    expected_state_dim, target_hw = client.probe()
    use_state = expected_state_dim >= 0
    print(f"[info] server: stato atteso={'dim='+str(expected_state_dim) if use_state else 'nessuno'}, "
          f"shape immagine target={target_hw}")

    # --- loop --------------------------------------------------------------
    horizon = int(env.max_episode_length) * args_cli.episodes
    obs, _ = env.reset()
    n = env.num_envs
    ever_in_box = torch.zeros(n, dtype=torch.bool, device=env.device)
    n_episodes_done = 0
    n_success = 0

    print(f"[run] {n} env, {args_cli.episodes} episodi/env, horizon totale {horizon} step...")

    for step in range(horizon):
        state_np = None
        if use_state:
            state = obs["student"].float()
            if state.shape[-1] != expected_state_dim:
                raise RuntimeError(
                    f"Mismatch stato: env produce dim={state.shape[-1]}, "
                    f"server si aspetta dim={expected_state_dim}. "
                    "Non procedo: verifica la composizione esatta usata nella conversione "
                    "npz->LeRobot dataset (chiavi/ordine potrebbero non essere il gruppo "
                    "'student' di student_obs_cfg.py)."
                )
            state_np = state.cpu().numpy().astype(np.float32)

        image_np = obs["vision"]["rgb"].cpu().numpy()  # (N,H,W,3) uint8, raw — resize lato server
        action_np = client.predict(image_np, state_np)
        action = torch.from_numpy(action_np).to(env.device)

        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated | truncated

        obj_local = env.scene["object"].data.root_pos_w - env.scene.env_origins
        ever_in_box |= object_in_box(obj_local)

        if done.any():
            ids = done.nonzero(as_tuple=False).flatten()
            n_episodes_done += len(ids)
            n_success += int(ever_in_box[ids].sum())
            ever_in_box[ids] = False  # l'env si auto-resetta dentro env.step(); resettiamo solo il nostro flag

        if (step + 1) % 20 == 0:
            sr_running = n_success / max(n_episodes_done, 1)
            a_abs = action.abs()
            print(f"  step {step + 1}/{horizon} — episodi completati: {n_episodes_done}, "
                  f"SR oggetto-in-scatola finora: {sr_running:.3f}, "
                  f"|action| min/mean/max: {a_abs.min().item():.4f}/{a_abs.mean().item():.4f}/{a_abs.max().item():.4f}")

    env.close()
    client.close()

    if n_episodes_done == 0:
        print("[risultato] nessun episodio completato nell'horizon dato — aumenta --episodes.")
    else:
        sr = n_success / n_episodes_done
        print(f"\n[risultato] episodi completati: {n_episodes_done}")
        print(f"[risultato] successi (oggetto entrato nella scatola almeno una volta): {n_success}")
        print(f"[risultato] SR = {sr:.4f}")


if __name__ == "__main__":
    main()
    simulation_app.close()