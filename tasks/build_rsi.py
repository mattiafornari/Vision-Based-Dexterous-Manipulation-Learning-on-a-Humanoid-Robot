#!/usr/bin/env python3
"""
build_rsi_buffer.py — demo HDF5 (DiffIK) -> buffer RSI per il teacher PPO.

COSA FA
-------
Legge le demo generate da `generate_seed_demos_v8_mimic.py`, estrae per ogni
frame lo STATO (non l'azione: gli spazi d'azione dei due env sono diversi e
irrilevanti per RSI) e lo salva in un .npz che il teacher carica al boot.

Per frame vengono estratti:
    arm_q     (7,)  giunti braccio SX MISURATI
    alpha     (2,)  [alpha_fingers, alpha_thumb] nello spazio del teacher
    obj_pos   (3,)  posizione oggetto, world (= locale, le demo hanno 1 env)
    obj_quat  (4,)  orientamento oggetto (w,x,y,z)
    phase     ()    subtask label 0..4

MISURA ANCHE (stampati a fine run, da copiare in pickplace_env_cfg.py):
    GOAL_XY, Z_IN   dalla posizione finale dell'oggetto nelle demo riuscite
Questi NON vanno inventati: sono il punto dove l'oggetto ATTERRA davvero,
quindi l'unico punto per cui il reward di success e' coerente con cio' che
la RSI semina.

ALPHA: PERCHE' NON SI COPIA IL COMANDO
--------------------------------------
Le demo comandano HAND_CLOSED = [2.5 x4, 1.0, 2.5], molto oltre i limiti di
giunto del teacher (1.615 dita, 1.290/0.490 pollice). Scrivere quei valori
come STATO produce compenetrazione dita-oggetto al reset -> impulso PhysX ->
esplosione dell'entropia dall'iter 0. Quindi:
  - se `--joint-names` e' fornito e `obs/joint_pos` contiene tutti i giunti,
    alpha viene ricostruito dai giunti MISURATI (percorso preferito);
  - altrimenti si ricade sul comando, riscalato sul range del teacher e
    CAPPATO ad ALPHA_CAP (nessuna sovra-chiusura scritta come stato).

USO
---
    python build_rsi_buffer.py \
        --demos datasets/seed_demos/*.hdf5 \
        --out   datasets/rsi_buffer.npz \
        --stride 2

    # percorso preferito, se hai l'elenco ordinato dei giunti dell'USD:
    python build_rsi_buffer.py --demos ... --out ... \
        --joint-names datasets/joint_names.json

Per generare joint_names.json (una volta sola, in Isaac Sim o in un qualsiasi
script che istanzia l'env):
    import json; json.dump(list(env.scene["robot"].data.joint_names),
                           open("joint_names.json", "w"))
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Ordine giunti — DEVE combaciare con pickplace_env_cfg.py
# ---------------------------------------------------------------------------
ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
]
FINGER_JOINT_NAMES = [
    "L_index_proximal_joint",
    "L_middle_proximal_joint",
    "L_pinky_proximal_joint",
    "L_ring_proximal_joint",
]
THUMB_JOINT_NAMES = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
]
# ordine mano nelle demo: [index, middle, pinky, ring, thumb_yaw, thumb_pitch]
# identico a FINGER + THUMB: nessuna permutazione necessaria.

# Range del TEACHER (pickplace_env_cfg.py). Alpha e' definito su questi.
FINGERS_OPEN = np.array([0.0, 0.0, 0.0, 0.0])
FINGERS_CLOSE = np.array([1.615, 0.0, 0.0, 0.0])   # era [1.615]*4
#FINGERS_CLOSE = np.array([1.615, 1.615, 1.615, 1.615])
THUMB_OPEN = np.array([-0.09, 0.025])
THUMB_CLOSE = np.array([1.290, 0.490])

# Nessun frame RSI viene seminato oltre questa chiusura: il margine residuo
# e' cio' che il PD converte in forza DOPO il reset, senza compenetrare.
ALPHA_CAP = 0.75

SUBTASK_NAMES = ["reach", "grasp", "lift", "transport", "release"]


def _alpha_from_q(q_fingers: np.ndarray, q_thumb: np.ndarray,
                  cap: float = 1.0) -> np.ndarray:
    """(T,4),(T,2) -> (T,2) alpha in [0, cap].

    cap=1.0 sui giunti MISURATI: con l'oggetto in mano le dita si fermano al
    contatto, quindi la posa misurata e' per costruzione priva di
    compenetrazione — cappare qui aprirebbe la mano rispetto alla demo e
    farebbe cadere l'oggetto al reset.
    cap=ALPHA_CAP solo sul fallback da COMANDO, dove il valore e' la
    sovra-chiusura richiesta e non quella raggiunta.
    """
    """a_f = (q_fingers - FINGERS_OPEN) / (FINGERS_CLOSE - FINGERS_OPEN)
    a_t = (q_thumb - THUMB_OPEN) / (THUMB_CLOSE - THUMB_OPEN)
    alpha = np.stack([a_f.mean(axis=1), a_t.mean(axis=1)], axis=1)
    return np.clip(alpha, 0.0, cap).astype(np.float32)"""
    # solo index: middle/pinky/ring hanno OPEN == CLOSE (range nullo)
    a_f = (q_fingers[:, 0] - FINGERS_OPEN[0]) / (FINGERS_CLOSE[0] - FINGERS_OPEN[0])
    a_t = (q_thumb - THUMB_OPEN) / (THUMB_CLOSE - THUMB_OPEN)
    alpha = np.stack([a_f, a_t.mean(axis=1)], axis=1)
    return np.clip(alpha, 0.0, cap).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="+", required=True,
                    help="file .hdf5 o glob")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2,
                    help="tieni 1 frame ogni N (2 = 25Hz effettivi)")
    ap.add_argument("--joint-names", default=None,
                    help="JSON con l'elenco ordinato dei giunti dell'USD")
    ap.add_argument("--drop-retract", action="store_true",
                    help="scarta l'ultimo waypoint (mano aperta, gia' fatto)")
    args = ap.parse_args()

    files: list[str] = []
    for pat in args.demos:
        files.extend(sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat])
    if not files:
        raise SystemExit("nessun file trovato")

    joint_names = None
    if args.joint_names:
        joint_names = json.load(open(args.joint_names))
        print(f"[i] joint_names: {len(joint_names)} giunti")

    arm_l, alpha_l, opos_l, oquat_l, phase_l = [], [], [], [], []
    final_obj, n_ok, n_skip = [], 0, 0
    used_measured = None

    for fp in files:
        with h5py.File(fp, "r") as h5:
            for name in h5["data"]:
                g = h5["data"][name]
                if not bool(g.attrs.get("success", False)):
                    n_skip += 1
                    continue
                n_ok += 1

                ja = np.asarray(g["joint_actions"])          # (T, 13)
                arm = ja[:, :7].astype(np.float32)           # MISURATI
                hand_cmd = ja[:, 7:13].astype(np.float32)    # COMANDATI
                phase = np.asarray(g["subtask_labels"]).astype(np.int64)
                opos = np.asarray(g["obs/object_pos"]).astype(np.float32)
                oquat = np.asarray(g["obs/object_quat"]).astype(np.float32)

                # --- alpha: misurato se possibile, altrimenti comando cappato
                jp = np.asarray(g["obs/joint_pos"])
                if joint_names is not None and jp.shape[1] == len(joint_names):
                    fi = [joint_names.index(n) for n in FINGER_JOINT_NAMES]
                    ti = [joint_names.index(n) for n in THUMB_JOINT_NAMES]
                    alpha = _alpha_from_q(jp[:, fi], jp[:, ti], cap=1.0)
                    used_measured = True
                else:
                    alpha = _alpha_from_q(hand_cmd[:, :4], hand_cmd[:, 4:6],
                                          cap=ALPHA_CAP)
                    used_measured = False

                if args.drop_retract:
                    # ultimo blocco contiguo di 'release' = retract
                    last = phase[-1]
                    cut = len(phase)
                    while cut > 1 and phase[cut - 1] == last:
                        cut -= 1
                    arm, alpha, opos, oquat, phase = (
                        arm[:cut], alpha[:cut], opos[:cut], oquat[:cut], phase[:cut])

                final_obj.append(np.asarray(g["obs/object_pos"])[-1])

                s = args.stride
                arm_l.append(arm[::s]); alpha_l.append(alpha[::s])
                opos_l.append(opos[::s]); oquat_l.append(oquat[::s])
                phase_l.append(phase[::s])

    if n_ok == 0:
        raise SystemExit("nessuna demo con success=True")

    arm = np.concatenate(arm_l); alpha = np.concatenate(alpha_l)
    opos = np.concatenate(opos_l); oquat = np.concatenate(oquat_l)
    phase = np.concatenate(phase_l)

    # normalizza i quaternioni: scritti come stato devono essere unitari
    oquat = oquat / np.linalg.norm(oquat, axis=1, keepdims=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, arm_q=arm, alpha=alpha,
                        obj_pos=opos, obj_quat=oquat, phase=phase)

    fo = np.stack(final_obj)
    goal_xy = fo[:, :2].mean(axis=0)
    z_in = float(fo[:, 2].mean())
    spread = float(np.linalg.norm(fo[:, :2] - goal_xy, axis=1).max())

    print(f"\n[buffer] {args.out}")
    print(f"  demo ok / scartate : {n_ok} / {n_skip}")
    print(f"  frame totali       : {len(arm)}  (stride {args.stride})")
    print(f"  alpha da           : {'giunti MISURATI' if used_measured else 'COMANDO cappato a %.2f' % ALPHA_CAP}")
    for p, nm in enumerate(SUBTASK_NAMES):
        print(f"    phase {p} {nm:<10}: {(phase == p).sum():6d}")

    print("\n[copia in pickplace_env_cfg.py] -- misurati, non stimati")
    print(f"  GOAL_XY = ({goal_xy[0]:.3f}, {goal_xy[1]:.3f})")
    print(f"  Z_IN    = {z_in:.3f}")
    print(f"  dispersione max del punto di atterraggio: {spread*100:.1f} cm")
    print(f"  -> INNER_R deve essere >= {max(0.08, spread + 0.03):.3f}")

    print("\n[diagnostica] posa media del braccio al primo frame di 'grasp'")
    m = phase == 1
    if m.any():
        q = arm[m][: max(1, int(m.sum() * 0.2))].mean(axis=0)
        print("  " + ", ".join(f"{v:.3f}" for v in q))
        print("  (NON serve come pregrasp: e' solo un riferimento visivo)")


if __name__ == "__main__":
    main()