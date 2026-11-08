"""
Reward pick-place G1 + Inspire RH56DFTP (hand SX) — v9.

STRUCTURAL CHANGES FROM PREVIOUS VERSIONS:

1) DISTANZA DALLA SUPERFICIE, not dal center.
   The cube has a half-side length of 47.5 mm. Any threshold "distanza fingertip <-> center
   object < 40 mm" is geometrically impossible: a threshold of the genere
   is identically zero e qualsiasi gate che la usa not activates mai.
   The external box SDF is used here: 0 = geometric contact.

2) GRASP ADDITIVO.
   prox (continuous and never zero) + bonus of grasp. No product of three gates:
   if one reaches zero, the gradient vanishes.

3) GATE on the LIFT DURO E BASATO on force measured.
   is the only mechanism that prevents palm scooping, quindi remains booleano
   e usa force_matrix_w (filtrata sull'Object), not la prossimita'.

4) METRICHE SEPARATE geometria / force.
   m_near  = >=3 fingers near the surface
   m_touch = >=3 fingers with force > threshold
   if m_near sale e m_touch remains zero -> problema FISICO (gains, effort
   limit, mimic), not RL. A single metric loses this distinction.

5) NESSUN CURRICULUM. Pesi fissi from iteration 0. Il gating is STRUTTURALE
   (inside le reward), not temporal.
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_rotate_inverse

# ---------------------------------------------------------------------------
# Constants geometriche — must match with l'USD dell'object.
# Verifica with phase0_check.py.
# ---------------------------------------------------------------------------
OBJ_HALF_EXTENT: float = 0.0475          # cube 95 mm
FORCE_THRESHOLD: float = 0.25            # sopra il noise floor (sigma ~ 0.12 N)

_FINGERTIP_BODY_NAMES = (
    "L_index_intermediate",
    "L_middle_intermediate",
    "L_ring_intermediate",
    "L_pinky_intermediate",
    "L_thumb_distal",
)
_FINGERTIP_SENSOR_NAMES = (
    "fingertip_contact_index",
    "fingertip_contact_middle",
    "fingertip_contact_ring",
    "fingertip_contact_pinky",
    "fingertip_contact_thumb",
)

_BODY_ID_CACHE: dict[int, list[int]] = {}


def fingertip_ids(env, robot) -> list[int]:
    key = id(env)
    if key not in _BODY_ID_CACHE:
        names = robot.data.body_names
        for n in _FINGERTIP_BODY_NAMES:
            if n not in names:
                raise AssertionError(f"Fingertip body '{n}' assente. Disponibili: {names}")
        _BODY_ID_CACHE[key] = [names.index(n) for n in _FINGERTIP_BODY_NAMES]
    return _BODY_ID_CACHE[key]


# ===========================================================================
# GEOMETRIA
# ===========================================================================

def _surface_dist(env, robot, obj, half: float = OBJ_HALF_EXTENT) -> torch.Tensor:
    """Distance fingertip -> superficie of the cube, in frame object (box SDF
    external). Restituisce (N, 5). Zero = geometric contact.

    Nota: l'origine of the body fingertip is il GIUNTO, not il polpastrello.
    remains quindi a offset costante che va measured (phase0_check.py) e
    riassorbito in d_near, not stimato a occhio.
    """
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]                     # (N,5,3)
    rel = p_tips - obj.data.root_pos_w.unsqueeze(1)
    q = obj.data.root_quat_w.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4)
    rel_b = quat_rotate_inverse(q, rel.reshape(-1, 3)).reshape(-1, 5, 3)
    d = rel_b.abs() - half
    return torch.norm(torch.clamp(d, min=0.0), dim=-1)


def _grasp_center(env, robot) -> torch.Tensor:
    """center dell'apertura of grasp: midpoint between the thumb and (index+middle)."""
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]
    p_thumb = p_tips[:, 4, :]
    p_opp = p_tips[:, :2, :].mean(dim=1)
    return 0.5 * (p_thumb + p_opp)


def _opposition(env, robot, p_obj: torch.Tensor) -> torch.Tensor:
    """1 = object is geometrically BETWEEN the thumb e (index+middle). 0 = schiaffo."""
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]
    v_t = p_tips[:, 4, :] - p_obj
    v_o = p_tips[:, :2, :].mean(dim=1) - p_obj
    cos = (v_t * v_o).sum(-1) / (v_t.norm(dim=-1) * v_o.norm(dim=-1) + 1e-6)
    return torch.clamp(-cos, 0.0, 1.0)


def _contact_count(env, force_threshold: float = FORCE_THRESHOLD) -> torch.Tensor:
    """Numero of fingertip with force SULL'object above threshold.

    force_matrix_w is filtered to the object only: esclude tavolo e self-collision.
    Five separate ContactSensors are required (IsaacLab #2856: il regex-sensor single
    leaves force_matrix_w = None).
    """
    cc = torch.zeros(env.num_envs, device=env.device)
    for s in _FINGERTIP_SENSOR_NAMES:
        try:
            fm = env.scene[s].data.force_matrix_w
            if fm is None or fm.shape[1] == 0:
                continue
            cc += (torch.norm(fm[:, 0, 0, :], dim=-1) > force_threshold).float()
        except (KeyError, AttributeError):
            continue
    return cc

def contact_count(env, force_threshold: float = FORCE_THRESHOLD) -> torch.Tensor:
    """Numero of fingertip with force SULL'object above threshold.

    force_matrix_w is filtered to the object only: esclude tavolo e self-collision.
    Five separate ContactSensors are required (IsaacLab #2856: il regex-sensor single
    leaves force_matrix_w = None).
    """
    cc = torch.zeros(env.num_envs, device=env.device)
    for s in _FINGERTIP_SENSOR_NAMES:
        try:
            fm = env.scene[s].data.force_matrix_w
            if fm is None or fm.shape[1] == 0:
                continue
            cc += (torch.norm(fm[:, 0, 0, :], dim=-1) > force_threshold).float()
        except (KeyError, AttributeError):
            continue
    return cc


def _alpha(env) -> torch.Tensor:
    """Effective synergy closure, in [0,1].

    Reads alpha after the rate limit, not raw_actions. The distinction matters:
    with lo slew-rate limit active la policy puo' comandare closure piena
    mentre l'actuator is ancora a meta' motion. rewarding l'intenzione invece
    dell'execution insegna al teacher che chiudere is istantaneo, che is
    esattamente il behavior that cannot be reproduced on the real robot.

    Fallback on raw_actions for compatibilita' with i test unitari, che
    use a mock action term without a rate limitr.
    """
    term = env.action_manager.get_term("hand_action")
    alpha = getattr(term, "alpha", None)
    if alpha is not None:
        return alpha
    raw = term.raw_actions[:, 0]
    return 0.5 * (torch.clamp(raw, -1.0, 1.0) + 1.0)


# ===========================================================================
# TASK REWARDS
# ===========================================================================

def reach_object(
    env,
    beta: float = 10.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """exp(-beta * ||p_grasp_center - p_obj||^2). Coarse guidance.

    with default_joint_pos = pre-grasp this termine parte already quasi saturo:
    is a ANCORAGGIO che impedisce alla policy of allontanarsi, not il
    main driver of learning. Tienilo a weight basso.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    d2 = torch.sum((_grasp_center(env, robot) - obj.data.root_pos_w) ** 2, dim=-1)
    return torch.exp(-beta * d2)


def grasp_reward(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    d_near: float = 0.030,
    beta: float = 200.0,
    force_threshold: float = FORCE_THRESHOLD,
    w_prox: float = 0.3,
    w_touch: float = 0.7,
) -> torch.Tensor:
    """ADDITIVA: prossimita' continuous + grasp real.

      prox  = mean_k exp(-beta * sd_k^2)        continuous and never zero
      touch = (n_contatti / 5) * opposizione * alpha

    Il termine prox not si azzera mai -> a gradient is always present.
    Il termine touch is il bonus discreto che PPO must scoprire.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    p_obj = obj.data.root_pos_w

    sd = _surface_dist(env, robot, obj)
    prox = torch.exp(-beta * sd.pow(2)).mean(dim=-1)

    touch = (_contact_count(env, force_threshold) / 5.0)\
        * _opposition(env, robot, p_obj) * _alpha(env)

    return w_prox * prox + w_touch * touch


def lift_reward(
    env,
    table_z: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_contacts: int = 2,
    force_threshold: float = FORCE_THRESHOLD,
    max_lift: float = 0.15,
) -> torch.Tensor:
    """clip(z_obj - z_table, 0, max_lift) * 1[n_contatti >= min_contacts].

    Il gate remains DURO e on force measured: is l'unica difesa contro il
    palm-scooping (spingere l'object on the rim of the tavolo e raisesrlo
    with il palmo without mai afferrarlo). Il clip toglie l'incentivo a
    lanciare l'object in aria.
    """
    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0, max=max_lift)
    gate = (_contact_count(env, force_threshold) >= float(min_contacts)).float()
    return h * gate


def place_reward(
    env,
    container_pos: tuple[float, float, float],
    table_z: float,
    lift_threshold: float,
    beta: float = 10.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """exp(-beta * ||p_obj_xy - p_container_xy||^2) * frazione_di_lift.

    Gate CONTINUO on the lift (not booleano): without, c'is a dead zone fra
    "lifted ma not abbastanza" e "lifted" in cui il gradiente sparisce.
    only XY nella distanza: la componente Z la gestisce il gate.
    """
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w
    goal = torch.tensor(container_pos, device=env.device)
    d2_xy = torch.sum((p[:, :2] - goal[:2]) ** 2, dim=-1)
    lift_frac = torch.clamp(
        (p[:, 2] - table_z) / max(lift_threshold - table_z, 1e-3), 0.0, 1.0
    )
    return torch.exp(-beta * d2_xy) * lift_frac


def joint_deviation_from_default_l1(
    env,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Somma of |q - q_default| sui giunti indicati.

    Usata as PRIOR MORBIDO on the polso. with default_joint_pos = pre-grasp,
    penalizza l'allontanamento dall'orientamento of grasp calibrated without
    togliere il joint dall'action space: if ruotare il polso needed
    (transport, rilascio), la policy lo fa comunque perche' il guadagno
    on lift/place is due ordini of grandezza above.

    Deliberatamente not gated for fase: a gate temporale qui riporterebbe
    inside esattamente il tipo of curriculum che ha fatto fallire il run 7.

    Implemented locally instead of using base_mdp.joint_deviation_l1 for not
    dipendere dalla firma upstream, che is cambiata fra le versioni.
    """
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, ids]
    q0 = asset.data.default_joint_pos[:, ids]
    return torch.sum(torch.abs(q - q0), dim=-1)


def release_reward(
    env,
    container_pos: tuple[float, float, float],
    radius: float = 0.15,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Rewards RELEASE above the container: without this la policy impara a
    tenere l'object for sempre (place_reward is massima with l'object in hand
    above il container)."""
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w
    goal = torch.tensor(container_pos, device=env.device)
    over = (torch.norm(p[:, :2] - goal[:2], dim=-1) < radius).float()
    released = (_contact_count(env) == 0).float()
    settled = (p[:, 2] < container_pos[2] + 0.10).float()
    return over * released * settled


# ===========================================================================
# METRICHE (weight = 1e-3, trend only in TensorBoard)
# Geometria e force SEPARATE: is la diagnosi, not il segnale.
# ===========================================================================

def metric_near(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    d_near: float = 0.030,
    min_fingers: int = 3,
) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    sd = _surface_dist(env, robot, obj)
    return ((sd < d_near).float().sum(dim=-1) >= min_fingers).float()


def metric_touch(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_fingers: int = 3,
) -> torch.Tensor:
    return (_contact_count(env) >= float(min_fingers)).float()


def metric_grasp(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    d_near: float = 0.030,
    min_fingers: int = 3,
) -> torch.Tensor:
    """True grasp: near AND in contact."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    sd = _surface_dist(env, robot, obj)
    near = (sd < d_near).float().sum(dim=-1) >= min_fingers
    touch = _contact_count(env) >= float(min_fingers)
    return (near & touch).float()


def metric_lift(
    env,
    table_z: float,
    height: float = 0.10,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    return (env.scene[object_cfg.name].data.root_pos_w[:, 2] > table_z + height).float()


def metric_place(
    env,
    container_pos: tuple[float, float, float],
    radius: float = 0.15,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    p = env.scene[object_cfg.name].data.root_pos_w
    goal = torch.tensor(container_pos, device=env.device)
    in_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    in_z = (p[:, 2] < container_pos[2] + 0.08) & (p[:, 2] > container_pos[2] - 0.05)
    return (in_xy & in_z).float()


def metric_mean_surface_dist(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Direct diagnostic in METERS. if this not scende, la policy not
    si sta avvicinando: exponential terms do not need interpretation."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return _surface_dist(env, robot, obj).mean(dim=-1)