#!/usr/bin/env python3
"""evaluate_act_rollout_client.py — gira nell'env IsaacLab (niente lerobot).

SOSTITUISCE la versione monolitica evaluate_act_rollout.py: quella
assumeva un unico processo con sia IsaacLab sia lerobot importabili
insieme, che non è il tuo caso (conflitto Python 3.11 vs 3.12, stesso
problema già risolto per il baseline ACT+ResNet18 con l'architettura a due
processi — vedi act_server_dinov3.py per i dettagli). Qui il client:
  - fa girare l'env IsaacLab (PickPlaceG1InspireStudentEnvCfg_EVAL, STESSO
    env gia' usato per la eval del DAgger+BC in post_hoc_eval.py)
  - manda (state, rgb) al server ogni CHUNK_SIZE step, riceve il chunk
    completo di azioni + l'embedding pooled del backbone
  - calcola LOCALMENTE (nessuna dipendenza lerobot): PhaseTracker,
    MotionQuality, ArmSafetyClamp.stats(), regression_metrics(student vs
    teacher) col JitTeacher caricato in-process, backbone_health
    sull'embedding ricevuto dal server

Uso (due terminali, o vedi i comandi nohup in fondo al file):
    # terminale 1 — env lerobot_eval
    python3 act_server_dinov3.py --checkpoint <path> --port 5556 --device cuda

    # terminale 2 — env IsaacLab
    python3 evaluate_act_rollout_client.py --host 127.0.0.1 --port 5556 --headless
"""

# flake8: noqa
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1) CLI + AppLauncher — PRIMA di qualunque import isaaclab
# --------------------------------------------------------------------------- #
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Rollout closed-loop ACT+DINOv3 (client del server lerobot).")
parser.add_argument("--host", type=str, default="127.0.0.1")
parser.add_argument("--port", type=int, default=5556)
parser.add_argument("--target_episodes", type=int, default=320)
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--teacher_jit_path", type=str, default=None,
                     help="Path all'export TorchScript del teacher (vedi teacher.py). Se omesso, salta regression vs teacher.")
parser.add_argument("--chunk_size", type=int, default=10)
parser.add_argument("--out_dir", type=str, default="/home/alberto/eval/act_final_rollout")
# NOTA: niente --device manuale — AppLauncher.add_app_launcher_args() lo
# aggiunge gia' (device di simulazione); dichiararlo due volte crasha argparse.
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True   # ACT ha bisogno dell'RGB, non opzionale

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --------------------------------------------------------------------------- #
# 2) Import pesanti (richiedono Isaac Sim gia' avviato) + import locali
# --------------------------------------------------------------------------- #
import torch

from isaaclab.envs import ManagerBasedRLEnv

from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_student_env_cfg import PickPlaceG1InspireStudentEnvCfg_EVAL
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import pickplace_g1_inspireftp_flat_env_cfg_new as base_cfg   # stesso modulo di post_hoc_eval.py

# Diretti, stessa cartella, nessuna dipendenza lerobot/isaaclab in questi file:
from act_ipc_protocol import send_msg, recv_msg
from metrics import PhaseTracker, MotionQuality, regression_metrics
from backbone import backbone_health
from safety import ArmSafetyClamp, ARM_JOINT_ORDER
from teacher import JitTeacher
from eval_plots import plot_sr_per_phase_bar   # nessun import lerobot in eval_plots.py, sicuro qui


# ============================================================================
# Runner: comunica col server, esegue il chunk completo localmente
# ============================================================================
class IPCChunkedACTRunner:
    def __init__(self, sock: socket.socket, chunk_size: int, device: torch.device):
        self.sock = sock
        self.sock.settimeout(30.0)   # mai piu' hang infinito: se il server muore, alziamo un errore chiaro
        self.chunk_size = chunk_size
        self.device = device
        self._chunk: torch.Tensor | None = None
        self._pooled_last: torch.Tensor | None = None
        self._idx = 0

    def reset(self):
        self._chunk = None
        self._idx = 0

    def act(self, obs_student: torch.Tensor, obs_rgb: torch.Tensor) -> torch.Tensor:
        if self._chunk is None or self._idx >= self._chunk.shape[1]:
            try:
                send_msg(self.sock,
                         state=obs_student.cpu().numpy().astype("float32"),
                         rgb=obs_rgb.cpu().numpy())   # uint8, nessuna conversione lato client
                resp = recv_msg(self.sock)
            except (socket.timeout, ConnectionError) as e:
                raise RuntimeError(
                    f"[IPCChunkedACTRunner] server non ha risposto entro il timeout "
                    f"(controlla il terminale/log di act_server_dinov3.py per l'errore reale): {e}"
                ) from e
            self._chunk = torch.from_numpy(resp["chunk"]).to(self.device)         # (N, chunk_size, 9)
            pooled = resp.get("pooled")
            self._pooled_last = (torch.from_numpy(pooled).to(self.device)
                                  if pooled is not None and pooled.shape[-1] > 0 else None)
            self._idx = 0
        a = self._chunk[:, self._idx, :]
        self._idx += 1
        return a

    def last_pooled(self) -> torch.Tensor | None:
        return self._pooled_last


# ============================================================================
# Rollout — un seed
# ============================================================================
def run_rollout_one_seed(env, runner: IPCChunkedACTRunner, teacher: JitTeacher | None,
                          tracker_kwargs: dict, clamp: ArmSafetyClamp, arm_ids: torch.Tensor,
                          target_episodes: int, seed: int) -> dict:
    tracker = PhaseTracker(env.num_envs, env.device, **tracker_kwargs)
    motion = MotionQuality()

    reg_metrics_acc: list[dict] = []
    pooled_acc: list[torch.Tensor] = []

    obs, _ = env.reset(seed=seed)
    runner.reset()
    clamp.reset_stats()
    
    import time
    t0 = time.time()
    while time.time() - t0 < 10.0:
        simulation_app.update()

    max_steps = int(env.max_episode_length) * target_episodes * 3 // env.num_envs
    step = 0
    while tracker._episodes < target_episodes and step < max_steps:
        a_student = runner.act(obs["student"], obs["vision"]["rgb"])

        if teacher is not None:
            a_teacher = teacher(obs["teacher"])
            reg_metrics_acc.append(regression_metrics(a_student, a_teacher, prefix="rollout/reg"))

        q_arm = env.scene["robot"].data.joint_pos[:, arm_ids]
        _ = clamp(a_student[:, :7], q_arm)   # solo diagnostica, non clampa l'azione eseguita

        obs, _, term, trunc, _ = env.step(a_student)
        tracker.step(env)
        motion.step(a_student)

        pooled = runner.last_pooled()
        if pooled is not None and step % 20 == 0:
            pooled_acc.append(pooled.detach().cpu())

        d = term | trunc
        if d.any():
            tracker.on_done(d)
            runner.reset()   # semplice e sicuro: un chunk in corso su un env resettato userebbe
                              # osservazioni stale per quell'env — costo: re-inferenza un po'
                              # piu' frequente della stretta necessita', accettabile qui.

        step += 1
        if step % 50 == 0:
            print(f"  [seed={seed}] step={step}/{max_steps} episodi={tracker._episodes}/{target_episodes}", flush=True)

    result: dict = {"seed": seed, "n_steps": step}
    result.update(tracker.summary(prefix="sr"))
    result.update(motion.summary(prefix="rollout/motion"))
    result.update(clamp.stats())

    if reg_metrics_acc:
        keys = reg_metrics_acc[0].keys()
        agg = {k: sum(m[k] for m in reg_metrics_acc) / len(reg_metrics_acc) for k in keys}
        result.update(agg)
        # Vedi nota gia' fatta in chat: questo NON e' la distribution_shift_ratio
        # originale di metrics.py (quella confronta due loss scalari). Qui e'
        # l'nrmse medio student-vs-teacher sugli stessi stati del rollout —
        # rinominato esplicitamente per non confondere le due cose in tesi.
        result["rollout/distribution_shift_nrmse"] = agg.get("rollout/reg/nrmse_mean", float("nan"))

    if pooled_acc:
        pooled_cat = torch.cat(pooled_acc, dim=0)
        try:
            result.update({f"rollout/{k}": v for k, v in backbone_health(pooled_cat).items()})
        except Exception as e:  # noqa: BLE001
            print(f"[rollout][WARN] backbone_health fallita ({e}), salto.")

    return result


# ============================================================================
# Helpers post-processing
# ============================================================================
def _mean_std(all_results: list[dict], key: str):
    vals = [r[key] for r in all_results if key in r]
    if not vals:
        return None, None
    t = torch.tensor(vals, dtype=torch.float32)   # FIX: cast esplicito, evita "Long has no mean()"
    return float(t.mean()), (float(t.std(unbiased=False)) if len(vals) > 1 else 0.0)


def build_summary(all_results: list[dict]) -> dict:
    summary: dict = {"per_seed": all_results}
    all_keys = {k for r in all_results for k in r if isinstance(r[k], (int, float))}
    for k in sorted(all_keys):
        m, s = _mean_std(all_results, k)
        summary[f"{k}_mean"] = m
        summary[f"{k}_std"] = s
    return summary


# ============================================================================
# Main
# ============================================================================
def main():
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args_cli.device if hasattr(args_cli, "device") else "cuda")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((args_cli.host, args_cli.port))
    print(f"[main] connesso a act_server_dinov3.py su {args_cli.host}:{args_cli.port}")

    # --- handshake probe: fail-fast PRIMA di lanciare centinaia di episodi ---
    import numpy as np
    send_msg(sock, probe=np.array([1], dtype=np.int32))
    probe_resp = recv_msg(sock)
    print(f"[main] handshake server: state_dim atteso={int(probe_resp['state_dim'][0])}, "
          f"image_shape_training(H,W)=({int(probe_resp['target_h'][0])},{int(probe_resp['target_w'][0])}) "
          f"— nota: il backbone DINOv3 resiza internamente, non e' un vincolo hard; "
          f"verifica solo che state_dim combaci con obs['student'] (36) prima di procedere.")

    runner = IPCChunkedACTRunner(sock, args_cli.chunk_size, device)

    teacher = None
    if args_cli.teacher_jit_path is not None:
        teacher = JitTeacher(args_cli.teacher_jit_path, device=device)
    else:
        print("[main][WARN] --teacher_jit_path non passato — salto regression_metrics/distribution_shift vs teacher.")

    env_cfg = PickPlaceG1InspireStudentEnvCfg_EVAL()
    #env_cfg.scene.num_envs = 16
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRLEnv(env_cfg)
    #from omni.kit.viewport.utility import get_active_viewport
    #viewport = get_active_viewport()
   # viewport.set_active_camera("/World/envs/env_0/Robot/torso_link/d435_link/front_cam")
    
    arm_ids = torch.tensor([env.scene["robot"].data.joint_names.index(n) for n in ARM_JOINT_ORDER],
                            device=env.device)
    clamp = ArmSafetyClamp(device=env.device)
    tracker_kwargs = dict(
        R=base_cfg.R, table_z=base_cfg.TABLE_REF_Z,
        container_pos=base_cfg.CONTAINER_POS, z_in=base_cfg.Z_IN, inner_r=base_cfg.INNER_R,
    )

    all_results = []
    for seed in args_cli.seeds:
        print(f"[main] seed={seed} — target_episodes={args_cli.target_episodes}, num_envs={env.num_envs}")
        res = run_rollout_one_seed(env, runner, teacher, tracker_kwargs, clamp, arm_ids,
                                    args_cli.target_episodes, seed)
        all_results.append(res)
        print(f"  seed={seed}: sr/success={res.get('sr/success', float('nan')):.4f} "
              f"n_episodes={res.get('sr/n_episodes')} bottleneck_stage_idx={res.get('sr/bottleneck_stage_idx')}")

        # --- salvataggio incrementale: sopravvive a QUALUNQUE crash nel post-processing
        # o nei seed successivi. Non serve rilanciare la sim da zero se qualcosa
        # rompe più avanti: i risultati grezzi di ogni seed sono già su disco. ---
        (out_dir / f"raw_seed{seed}.json").write_text(json.dumps(res, indent=2, default=str))
        # e ricostruiamo/aggiorniamo anche il summary cumulativo ad ogni seed,
        # cosi' anche un crash a meta' del seed successivo lascia un JSON valido
        # con la media sui seed completati finora.
        partial_summary = build_summary(all_results)
        (out_dir / "rollout_metrics_partial.json").write_text(json.dumps(partial_summary, indent=2, default=str))

    env.close()
    sock.close()

    summary = build_summary(all_results)

    out_json = out_dir / "rollout_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[main] metriche salvate in {out_json}")

    print(f"\n=== RIEPILOGO (mean ± std su {len(args_cli.seeds)} seed) ===")
    for k in ("sr/success_mean", "sr/reach_mean", "sr/touch_mean", "sr/grasp_mean",
              "sr/lift_mean", "sr/release_mean", "sr/place_mean",
              "rollout/motion/action_rate_rms_mean", "rollout/motion/action_accel_rms_mean",
              "limit_viol/any_rate_mean", "rollout/reg/nrmse_mean_mean"):
        if k in summary and summary[k] is not None:
            std_key = k.replace("_mean", "_std")
            print(f"  {k:40s} = {summary[k]:.4f} ± {summary.get(std_key, 0):.4f}")

    sr_for_plot = {k.replace("_mean", ""): v for k, v in summary.items()
                   if k.startswith("sr/") and k.endswith("_mean")}
    if sr_for_plot:
        plot_sr_per_phase_bar(sr_for_plot, out_dir / "sr_per_phase.png",
                               title="ACT — Success rate per fase (media multi-seed)")

    simulation_app.close()   # SEMPRE per ultimo, dopo ogni salvataggio (vedi ways-of-working)


if __name__ == "__main__":
    main()