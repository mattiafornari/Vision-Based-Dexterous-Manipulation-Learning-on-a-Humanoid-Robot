"""
camera_events.py — posa camera e randomizzazione degli estrinseci (VIRAL Tab. 7).

La camera e' un prim standalone (vedi camera_cfg.py, decisione 2). La sua posa
mondo viene riscritta ad ogni reset a partire dalla posa del link testa letta
dall'articolazione viva: cosi' l'offset nominale resta espresso nel frame del
link (fisicamente sensato) senza dipendere dal parenting USD.

Il link testa e' congelato in questo task (waist a 0, `fix_root_link=True`),
quindi la sua posa non cambia entro l'episodio: scriverla al reset e' esatto,
non un'approssimazione.
"""

from __future__ import annotations

import torch

from .camera_cfg import (
    CAM_NOMINAL_QUAT,
    CAM_OFFSET_POS,
    EXTRINSICS_POS_NOISE,
    EXTRINSICS_ROT_NOISE,
    HEAD_LINK_CANDIDATES,
)

_HEAD_BODY_IDX: dict[int, int] = {}   # cache per-env-instance (id(env) -> body idx)


def resolve_head_body_index(env, candidates: tuple[str, ...] = HEAD_LINK_CANDIDATES) -> int:
    """Trova l'indice del body testa provando i candidati in ordine.

    Solleva un errore ESPLICITO con la lista dei body disponibili se nessun
    candidato esiste: e' il modo pulito di trasformare il placeholder del
    documento (§1.2 "verificare il nome esatto del prim") in un fail-fast.
    """
    key = id(env)
    if key in _HEAD_BODY_IDX:
        return _HEAD_BODY_IDX[key]

    body_names = list(env.scene["robot"].data.body_names)
    for name in candidates:
        if name in body_names:
            _HEAD_BODY_IDX[key] = body_names.index(name)
            print(f"[camera] link testa risolto: '{name}' (body idx {_HEAD_BODY_IDX[key]})")
            return _HEAD_BODY_IDX[key]

    raise RuntimeError(
        "Nessuno dei link testa candidati esiste nello USD.\n"
        f"  candidati: {candidates}\n"
        f"  body disponibili: {body_names}\n"
        "Aggiorna HEAD_LINK_CANDIDATES in g1_student/envs/camera_cfg.py."
    )


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product, quaternioni (w, x, y, z), shape (..., 4)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Ruota v (..., 3) con q (..., 4) in convenzione (w, x, y, z)."""
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + qw * t + torch.cross(qv, t, dim=-1)


def _quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        dim=-1,
    )


def set_camera_pose(
    env,
    env_ids: torch.Tensor | None,
    sensor_name: str = "head_cam",
    randomize: bool = True,
    pos_noise: tuple[float, float, float] = EXTRINSICS_POS_NOISE,
    rot_noise: tuple[float, float, float] = EXTRINSICS_ROT_NOISE,
):
    """EventTerm mode='reset'. Scrive la posa mondo della camera per gli env dati.

    Args:
        randomize: se False usa la posa nominale esatta (eval deterministica).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return

    cam = env.scene[sensor_name]
    robot = env.scene["robot"]
    bidx = resolve_head_body_index(env)

    link_pos = robot.data.body_pos_w[env_ids, bidx]        # (M, 3) mondo
    link_quat = robot.data.body_quat_w[env_ids, bidx]      # (M, 4) (w,x,y,z)

    dev = env.device
    n = len(env_ids)

    off_pos = torch.tensor(CAM_OFFSET_POS, device=dev).expand(n, 3).clone()
    off_quat = torch.tensor(CAM_NOMINAL_QUAT, device=dev).expand(n, 4).clone()

    if randomize:
        pn = torch.tensor(pos_noise, device=dev)
        off_pos = off_pos + (torch.rand(n, 3, device=dev) * 2.0 - 1.0) * pn

        rn = torch.tensor(rot_noise, device=dev)
        d = (torch.rand(n, 3, device=dev) * 2.0 - 1.0) * rn
        dq = _quat_from_euler_xyz(d[:, 0], d[:, 1], d[:, 2])
        off_quat = _quat_mul(off_quat, dq)

    # composizione: T_world_cam = T_world_link * T_link_cam
    cam_pos = link_pos + _quat_rotate(link_quat, off_pos)
    cam_quat = _quat_mul(link_quat, off_quat)

    cam.set_world_poses(cam_pos, cam_quat, env_ids=env_ids, convention="world")


def set_camera_pose_deterministic(env, env_ids, sensor_name: str = "head_cam"):
    """Variante senza randomizzazione, per gli env di eval."""
    set_camera_pose(env, env_ids, sensor_name=sensor_name, randomize=False)