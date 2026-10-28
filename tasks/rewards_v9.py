"""
Reward pick-place G1 + Inspire RH56DFTP (mano SX) — v9.

CAMBIAMENTI STRUTTURALI vs versioni precedenti:

1) DISTANZA DALLA SUPERFICIE, non dal centro.
   Il cubo ha semi-lato 47.5 mm. Ogni soglia "distanza fingertip <-> centro
   oggetto < 40 mm" e' geometricamente impossibile: una soglia del genere
   e' identicamente zero e qualsiasi gate che la usa non scatta mai.
   Qui si usa la SDF esterna del box: 0 = contatto geometrico.

2) GRASP ADDITIVO.
   prox (continuo, mai zero) + bonus di presa. Nessun prodotto di tre gate:
   se uno va a zero il gradiente muore.

3) GATE SUL LIFT DURO E BASATO SU FORZA MISURATA.
   E' l'unica cosa che impedisce il palm-scooping, quindi resta booleano
   e usa force_matrix_w (filtrata sull'Object), non la prossimita'.

4) METRICHE SEPARATE geometria / forza.
   m_near  = >=3 dita vicine alla superficie
   m_touch = >=3 dita con forza > soglia
   Se m_near sale e m_touch resta zero -> problema FISICO (gains, effort
   limit, mimic), non RL. Con una metrica sola questa distinzione si perde.

5) NESSUN CURRICULUM. Pesi fissi dall'iter 0. Il gating e' STRUTTURALE
   (dentro le reward), non temporale.
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_rotate_inverse

# ---------------------------------------------------------------------------
# Costanti geometriche — DEVONO combaciare con l'USD dell'oggetto.
# Verifica con phase0_check.py.
# ---------------------------------------------------------------------------
OBJ_HALF_EXTENT: float = 0.0475          # cubo 95 mm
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
    """Distanza fingertip -> superficie del cubo, in frame oggetto (box SDF
    esterno). Restituisce (N, 5). Zero = contatto geometrico.

    Nota: l'origine dei body fingertip e' il GIUNTO, non il polpastrello.
    Resta quindi un offset costante che va MISURATO (phase0_check.py) e
    riassorbito in d_near, non stimato a occhio.
    """
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]                     # (N,5,3)
    rel = p_tips - obj.data.root_pos_w.unsqueeze(1)
    q = obj.data.root_quat_w.unsqueeze(1).expand(-1, 5, -1).reshape(-1, 4)
    rel_b = quat_rotate_inverse(q, rel.reshape(-1, 3)).reshape(-1, 5, 3)
    d = rel_b.abs() - half
    return torch.norm(torch.clamp(d, min=0.0), dim=-1)


def _grasp_center(env, robot) -> torch.Tensor:
    """Centro dell'apertura di presa: midpoint fra pollice e (indice+medio)."""
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]
    p_thumb = p_tips[:, 4, :]
    p_opp = p_tips[:, :2, :].mean(dim=1)
    return 0.5 * (p_thumb + p_opp)


def _opposition(env, robot, p_obj: torch.Tensor) -> torch.Tensor:
    """1 = oggetto geometricamente FRA pollice e (indice+medio). 0 = schiaffo."""
    tip_ids = fingertip_ids(env, robot)
    p_tips = robot.data.body_pos_w[:, tip_ids, :]
    v_t = p_tips[:, 4, :] - p_obj
    v_o = p_tips[:, :2, :].mean(dim=1) - p_obj
    cos = (v_t * v_o).sum(-1) / (v_t.norm(dim=-1) * v_o.norm(dim=-1) + 1e-6)
    return torch.clamp(-cos, 0.0, 1.0)


def _contact_count(env, force_threshold: float = FORCE_THRESHOLD) -> torch.Tensor:
    """Numero di fingertip con forza SULL'OGGETTO sopra soglia.

    force_matrix_w e' filtrata sul solo Object: esclude tavolo e self-collision.
    Servono 5 ContactSensor separati (IsaacLab #2856: il regex-sensor unico
    lascia force_matrix_w = None).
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
    """Numero di fingertip con forza SULL'OGGETTO sopra soglia.

    force_matrix_w e' filtrata sul solo Object: esclude tavolo e self-collision.
    Servono 5 ContactSensor separati (IsaacLab #2856: il regex-sensor unico
    lascia force_matrix_w = None).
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
    """Grado di chiusura EFFETTIVO della sinergia, in [0,1].

    Legge l'alpha post-rate-limit, non raw_actions. La differenza conta:
    con lo slew-rate limit attivo la policy puo' comandare chiusura piena
    mentre l'attuatore e' ancora a meta' corsa. Premiare l'intenzione invece
    dell'esecuzione insegna al teacher che chiudere e' istantaneo, che e'
    esattamente il comportamento non riproducibile sul robot reale.

    Fallback su raw_actions per compatibilita' con i test unitari, che
    usano un action term finto senza rate limiter.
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
    """exp(-beta * ||p_grasp_center - p_obj||^2). Guida grossolana.

    Con default_joint_pos = pregrasp questo termine parte gia' quasi saturo:
    e' un ANCORAGGIO che impedisce alla policy di allontanarsi, non il
    driver principale dell'apprendimento. Tienilo a peso basso.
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
    """ADDITIVA: prossimita' continua + presa reale.

      prox  = mean_k exp(-beta * sd_k^2)        continuo, mai zero
      touch = (n_contatti / 5) * opposizione * alpha

    Il termine prox non si azzera mai -> gradiente sempre presente.
    Il termine touch e' il bonus discreto che PPO deve scoprire.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    p_obj = obj.data.root_pos_w

    sd = _surface_dist(env, robot, obj)
    prox = torch.exp(-beta * sd.pow(2)).mean(dim=-1)

    touch = (_contact_count(env, force_threshold) / 5.0) \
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

    Il gate resta DURO e su forza misurata: e' l'unica difesa contro il
    palm-scooping (spingere l'oggetto sul bordo del tavolo e sollevarlo
    con il palmo senza mai afferrarlo). Il clip toglie l'incentivo a
    lanciare l'oggetto in aria.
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

    Gate CONTINUO sul lift (non booleano): senza, c'e' una dead zone fra
    "sollevato ma non abbastanza" e "sollevato" in cui il gradiente sparisce.
    Solo XY nella distanza: la componente Z la gestisce il gate.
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
    """Somma di |q - q_default| sui giunti indicati.

    Usata come PRIOR MORBIDO sul polso. Con default_joint_pos = pregrasp,
    penalizza l'allontanamento dall'orientamento di presa calibrato senza
    togliere il giunto dall'action space: se ruotare il polso serve
    (transport, rilascio), la policy lo fa comunque perche' il guadagno
    su lift/place e' due ordini di grandezza sopra.

    Deliberatamente NON gated per fase: un gate temporale qui riporterebbe
    dentro esattamente il tipo di curriculum che ha fatto fallire il run 7.

    Implementata a mano invece di usare base_mdp.joint_deviation_l1 per non
    dipendere dalla firma upstream, che e' cambiata fra le versioni.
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
    """Premia il RILASCIO sopra il container: senza questo la policy impara a
    tenere l'oggetto per sempre (place_reward e' massima con l'oggetto in mano
    sopra il contenitore)."""
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w
    goal = torch.tensor(container_pos, device=env.device)
    over = (torch.norm(p[:, :2] - goal[:2], dim=-1) < radius).float()
    released = (_contact_count(env) == 0).float()
    settled = (p[:, 2] < container_pos[2] + 0.10).float()
    return over * released * settled


# ===========================================================================
# METRICHE (weight = 1e-3, solo trend in TensorBoard)
# Geometria e forza SEPARATE: e' la diagnosi, non il segnale.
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
    """Presa vera: vicino E in contatto."""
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
    """Diagnostica diretta in METRI. Se questa non scende, la policy non
    si sta avvicinando: non serve interpretare esponenziali."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return _surface_dist(env, robot, obj).mean(dim=-1)