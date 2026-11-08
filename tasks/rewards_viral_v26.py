"""
rewards_viral_v26.py — v26 — G1 + Inspire RH56DFTP, cassetta open 95x95x53 mm.

CAMBIAMENTI RISPETTO A v21
--------------------------
1. LATCH of FASE ELIMINATO. `_TRANSPORT_STARTED` / `transport_started` not
   esistono any longer. Erano il surrogato of the stage-advance of the FSM of VIRAL,
   ma with a threshold isterica on `grip` che activated on a singolo spike of
   contact e spegneva `lift` for il resto dell'episodio.
2. `lift` DIVENTA TELESCOPICO on min(h, 0.15). VIRAL usa la forma statica
   (Tab. 3: `min(h - h_table, 0.15)`, weight 200) e la spegne avanzando of
   stage. without FSM la forma statica is a attrattore of hovering. La
   difference h_t - h_{t-1} ha integrale h_finale e pays esattamente 0 a
   stationary object: stessa proprieta' of `transport_progress`, nessun gate.
3. `lift` not is any longer moltiplicato for `grip`. if la grasp not regge is
   la fisica a impedire che h salga; a moltiplicatore on a gate a rischio
   of zero strutturale annulla only il gradiente.
4. `m_carry` removed: gated on grip, ricreava la stessa diagnosi ambigua.
5. `reach` e `grasp` BI-KERNEL. with il only beta=8, |dr/dd| a d=0.09 vale
   1.35 1/m: on 1 cm of avvicinamento il segnale is 0.0135, below il noise
   for-step of the penalty' (~0.03). Il kernel end porta il gradiente utile
   a ~14 1/m a d=0.05.
6. `success` without gate on latch: la RSI mode 2 va disabled a monte
   (`_OVERBOX_ARM = None` in pickplace_env_cfg). was la sorgente of the
   m_place ~0.06 fasullo with m_place_scratch identically zero: object
   seminato a z=0.938 above il container, if la grasp not regge cade
   inside from only e atterra a z_in stationary e without contatti.

FORME
-----
  reach              0.3*exp(-8*s^2) + 0.7*exp(-200*s^2),  s = sdf center grasp
  grasp              0.4*mean_bi_kernel(sdf_tip) + 0.6*has_touched
  lift               min(h,0.15)_t - min(h,0.15)_{t-1}          [telescopico]
  transport_progress (d_prev - d) * 1[in grasp AND lifted]   [telescopico]
  release            -clamp(sum ||f||, max 6) * 1[above il container]
  drag               -||v_xy|| * 1[on the tavolo]
  slip               -|vz_obj - vz_hand| * 1[in grasp]
  success            1[inside AND released AND stationary]

Nessun termine usa il comando of closure (`alpha`): rewarding il comando
invece dell'effetto is reward hacking banale (chiudere la hand nel vuoto).

DIPENDENZA A MONTE
------------------
`transport_started_obs` va removed from ObservationsCfg (policy e critic) e la
RewTerm `m_carry` from RewardsCfg: entrambe puntano a simboli not any longer esistenti.
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from agile.rl_env import mdp as agile_mdp
import isaaclab.envs.mdp as base_mdp

# ===========================================================================
# GEOMETRIA
# ===========================================================================
# object: cassetta open in high, not a cube pieno. Le semi-estensioni e
# l'offset of the center geometrico rispetto al root are measured sull'USD.
# a SDF of solid box would reward l'insertion of the fingers nella cavity, dove
# la force is identically zero -> addestra systematically grasps cattive.
OBJ_HALF = (0.0473, 0.0473, 0.0267)
TIP_OFFSET = (0.033, 0.033, 0.029, 0.033, 0.001)   # index, middle, ring, pinky, thumb
OBJ_OFF = (-0.0025, 0.0003, 0.0087)
WALL = 0.004

# container, measured with BBoxCache in Isaac Sim:
#   bbox min (-0.04, 0.31, 0.70)   max (0.36, 0.91, 0.90)
Z_RIM = 0.90
Z_IN = 0.728
CLEAR_Z = 0.93
GOAL_XY = (0.035, 0.420)
INNER_R = 0.08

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
_IDX_THUMB = 4
_IDX_OPPOSED = (0, 1)

FINGERTIP_BODY_NAMES = _FINGERTIP_BODY_NAMES
FINGERTIP_SENSOR_NAMES = _FINGERTIP_SENSOR_NAMES
IDX_THUMB = _IDX_THUMB

_CACHE: dict[object, torch.Tensor] = {}


def fingertip_ids(env, robot) -> torch.Tensor:
    key = (id(env), "tips")
    if key not in _CACHE:
        names = robot.data.body_names
        _CACHE[key] = torch.tensor(
            [names.index(n) for n in _FINGERTIP_BODY_NAMES], device=env.device
        )
    return _CACHE[key]


# ===========================================================================
# PRIMITIVE GEOMETRICHE
# ===========================================================================
def _box_sdf_generic(local: torch.Tensor, half) -> torch.Tensor:
    d = local.abs() - torch.tensor(half, device=local.device)
    return torch.clamp(d, min=0.0).norm(dim=-1) + torch.clamp(d.amax(-1), max=0.0)


def _box_sdf(points_w: torch.Tensor, obj) -> torch.Tensor:
    """SDF a guscio: box external meno open cavity upward."""
    from isaaclab.utils.math import quat_apply_inverse

    n, k, _ = points_w.shape
    rel = points_w - obj.data.root_pos_w.unsqueeze(1)
    q = obj.data.root_quat_w.unsqueeze(1).expand(n, k, 4).reshape(-1, 4)
    local = quat_apply_inverse(q, rel.reshape(-1, 3)).reshape(n, k, 3)
    local = local - torch.tensor(OBJ_OFF, device=local.device)

    outer = _box_sdf_generic(local, OBJ_HALF)
    cav_half = (OBJ_HALF[0] - WALL, OBJ_HALF[1] - WALL, OBJ_HALF[2])
    cav_local = local - torch.tensor((0.0, 0.0, WALL), device=local.device)
    inner = _box_sdf_generic(cav_local, cav_half)
    return torch.maximum(outer, -inner)


def tip_sdf_old(env, robot, obj) -> torch.Tensor:
    """Distance (m) of ciascun fingertip dalla superficie of the guscio. (N, 5)"""
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    return _box_sdf(tips, obj)

def tip_sdf(env, robot, obj) -> torch.Tensor:
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    off = torch.tensor(TIP_OFFSET, device=env.device)
    return _box_sdf(tips, obj) - off


# --- FIX 2: grasp_center() ---
# replace la funzione grasp_center() entire with this:

def grasp_center(env, robot) -> torch.Tensor:
    """mean of all e 5 i fingertip: center of the grasp a 5 fingers.

    before usava only thumb + mean(index, middle) — coerente with a grasp
    a pinch che not facciamo. Le demo close all le fingers.
    """
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]  # (N, 5, 3)
    return tips.mean(dim=1)  # (N, 3)


def grasp_center_sdf(env, robot, obj) -> torch.Tensor:
    return _box_sdf(grasp_center(env, robot).unsqueeze(1), obj)[:, 0]


# ===========================================================================
# contact
# ===========================================================================
def _per_tip_force(env) -> list[torch.Tensor]:
    """Norma of the force fingertip->Object, for finger. Lista of 5 tensori (N,).

    Five SEPARATE ContactSensors, one for finger: with a singolo sensore a regex
    `force_matrix_w` remains None (IsaacLab #2856).
    """
    out = []
    for name in _FINGERTIP_SENSOR_NAMES:
        try:
            fm = env.scene[name].data.force_matrix_w
        except (KeyError, AttributeError):
            fm = None
        if fm is None or fm.shape[1] == 0:
            out.append(torch.zeros(env.num_envs, device=env.device))
        else:
            out.append(fm[:, 0, 0, :].norm(dim=-1))
    return out


def per_tip_force(env) -> list[torch.Tensor]:
    """Alias pubblico of _per_tip_force, usato from pickplace_env_cfg for le obs."""
    return _per_tip_force(env)


def contact_count(env, force_threshold: float = 0.25) -> torch.Tensor:
    """N fingertip with force above threshold. Noise floor measured sigma ~0.12 N."""
    f = torch.stack(_per_tip_force(env), dim=1)
    return (f > force_threshold).float().sum(dim=1)


def contact_force_sum(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1)
    return torch.where(f > force_threshold, f, torch.zeros_like(f)).sum(dim=1)


def has_touched_old(
    env, force_threshold: float = 0.25, min_contacts: float = 3.0
) -> torch.Tensor:
    """≥3 contacts of any kind. Nessun gate thumb-obbligatorio.

    Deliberate conservative choice: il gate `thumb AND >=2 altri` makes
    this function identically zero from iteration 0 in v20, e siccome entra in
    `grasp` (60% of the weight) the entire downstream chain was dead.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    return ((f > force_threshold).float().sum(dim=1) >= min_contacts).float()

def has_touched(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Pollice AND index in contact. with il pinch grasp are le UNICHE due
    fingers che close: qualunque threshold >= 3 is irraggiungibile."""
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    #return (f[:, 0] & f[:, _IDX_THUMB]).float()   # 0 = index
    return (f.float().sum(dim=1) >= 2).float()

def grip_old(env, f0: float = 1.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' of continuous grasp quality in [0,1]: mean of the 3 contatti any longer forti.

    Continuo e not binario: fornisce gradiente on the force, not only on the
    presenza of contact. Nessun fattore moltiplicativo on the thumb: if la
    grasp a 4 fingers on a only wall not is meccanicamente stabile, is la
    FISICA a impedire il lifting, not il reward.

    ATTENZIONE: from v22 `grip` not entra any longer in `lift`. remains only nel gate of
    `transport_progress` e nelle penalty' `slip` / `lateral_vel`, dove a
    falso positivo costa poco. as gate on a reward positivo was la causa
    of the collasso of `lift` a iter ~600.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    g = torch.clamp((f - thr) / f0, 0.0, 1.0)
    return g.topk(3, dim=1).values.mean(dim=1)

def grip(env, f0: float = 2.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' of continuous grasp quality in [0,1]: mean of all e 5 le fingers.

    f0=3.0: satura a thr+f0=3.25N for finger. with OBJECT_MASS=0.20kg (weight
    1.96N) e worst-case attrito mu_d=0.4, il minimum for finger is ~2.45N.
    f0=1.0 (precedente) saturava a 1.25N — below il minimum fisico.

    mean of all e 5, not topk(3): le demo close all le fingers
    (HAND_CLOSED=[1.615]*4 + [1.290, 0.490]), il reward must premiarle all.
    """
    f = torch.stack(_per_tip_force(env), dim=1)  # (N, 5)
    g = torch.clamp((f - thr) / f0, 0.0, 1.0)
    return g.mean(dim=1)

# ===========================================================================
# TASK REWARDS
# ===========================================================================
def reach(
    env,
    beta: float = 8.0,
    beta_fine: float = 200.0,
    w_coarse: float = 0.3,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Bi-kernel on the SDF of the center of grasp.

    Il kernel coarse (beta=8) is informativo fino a ~50 cm ma piatto below i
    10 cm, che is esattamente dove parte il pre-grasp. Il kernel end
    (beta=200) ha |dr/dd| ~14 1/m a d=0.05, a fattore 10 on the gradiente
    utile. maximum unchanged = 1.0 a d=0: i pesi in RewardsCfg remains
    interpretabili.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    d2 = grasp_center_sdf(env, robot, obj).pow(2)
    return w_coarse * torch.exp(-beta * d2) + (1.0 - w_coarse) * torch.exp(
        -beta_fine * d2
    )


def grasp(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    beta: float = 30.0,
    beta_fine: float = 400.0,
    w_coarse: float = 0.3,
    w_prox: float = 0.5,#4,
    #w_force: float = 0.5,
    #force_threshold: float = 0.25,
) -> torch.Tensor:
    """ADDITIVO: prossimita' fingers (bi-kernel) + measured contact (discreto).

    Additivo e not moltiplicativo: with zero contact il termine of prossimita'
    fornisce comunque gradiente for approach le fingers. a forma
    `prox * touch` ha gradiente identically nullo ovunque touch=0, cioe'
    esattamente nella regione from cui l'esplorazione must partire.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    s2 = tip_sdf(env, robot, obj).pow(2)
    prox = (
        w_coarse * torch.exp(-beta * s2)
        + (1.0 - w_coarse) * torch.exp(-beta_fine * s2)
    ).mean(dim=-1)
    #touch = has_touched(env, force_threshold)
    force_q = grip(env)   # continuo, satura a f=1.25N (thr+f0), stesso gate di transport
    #w_touch = 1.0 - w_prox - w_force
    return w_prox * prox + (1 - w_prox) * force_q


# ---- lifting potenziale -------------------------------------------------
_PREV_H: dict[int, torch.Tensor] = {}
PREV_H = _PREV_H

def _prev_h(env) -> torch.Tensor:
    key = id(env)
    if key not in _PREV_H:
        _PREV_H[key] = torch.full((env.num_envs,), float("nan"), device=env.device)
    return _PREV_H[key]


"""def lift(
    env,
    table_z: float,
    h_cap: float = 0.15,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    Progresso telescopico su min(h, h_cap). Nessun gate, nessun latch.

    VIRAL (Tab. 3) usa la forma STATICA `min(h - h_table, 0.15)` con peso 200,
    attiva solo negli stage 3-4: e' la FSM che la spegne. Senza FSM la forma
    statica e' un attrattore di hovering, e il latch che avevo usato come
    surrogato dello stage-advance scattava su un singolo spike di contatto
    (gate `grip > 0.3`) spegnendo `lift` per il resto dell'episodio.

    La differenza telescopica risolve entrambi: l'integrale su una traiettoria
    vale min(h_finale, h_cap) e restare fermi paga esattamente 0. Nessuno
    stato interno di fase, nessuna isteresi, nessuna soglia da tarare.

    h_cap=0.15 e' il valore di VIRAL, non un parametro libero: e' l'altezza
    oltre la quale sollevare ancora non serve al task.

    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0, max=h_cap)
    prev = _prev_h(env)
    r = torch.where(torch.isnan(prev), torch.zeros_like(h), h - prev)
    prev[:] = h
    return r"""

# --- FIX 3: lift() ---
# replace la funzione lift() entire with this:

# lift: statico, grip continuo as moltiplicatore [0,1]
def lift(env, table_z, h_cap=0.15,
         object_cfg=SceneEntityCfg("object")):
    """Statico with gate continuo: (h/h_cap) * grip(env).

    - Statico: compatibile with RSI (no delta, no state internal).
    - grip(env) is moltiplicatore continuo [0,1], not (grip>threshold).float().
      Il gradiente fluisce: la policy impara "stringo of any longer → lift pays
      of any longer". with f0=3.0, grip=1.0 requires ~3.25N/finger — force real
      for reggere l'object, not a spike leggero.
    - if la grasp not regge: grip(env) basso → reward basso. if l'object
      not sale: h basso → reward basso. Doppio segnale, zero gate binari.

    min_grip RIMOSSO dalla firma. if lo vedi nei params of RewardsCfg.lift,
    toglilo.
    """
    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0, max=h_cap)
    return (h / h_cap) * grip(env)



D0 = 0.42   # distanza tipica object->container al reset: MISURATA sul buffer


# ---- trasporto potenziale ---------------------------------------------------
_PREV_D: dict[int, torch.Tensor] = {}


def _prev_d(env) -> torch.Tensor:
    key = id(env)
    if key not in _PREV_D:
        _PREV_D[key] = torch.full((env.num_envs,), float("nan"), device=env.device)
    return _PREV_D[key]


"""def transport_progress(
    env,
    container_pos,
    table_z: float,
    min_grip: float = 0.3,
    min_height: float = 0.02,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    Somma telescopica (d_prev - d), gated su presa attiva + sollevamento.

    Proprieta' che serve: l'integrale su una traiettoria dipende SOLO dai
    punti di partenza e arrivo. Restare fermi paga esattamente 0, quindi
    nessun attrattore stazionario (hovering, appoggio contro la parete) e'
    esprimibile in questa forma.

    min_height=0.02 e non 0.05: e' la stessa quota di `drag_penalty`. Con due
    soglie diverse esisteva una fascia 0.02-0.05 in cui `drag` era gia' spenta
    e `transport` non ancora accesa — zona morta senza gradiente.

    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    d = torch.norm(p - goal, dim=-1)

    prev = _prev_d(env)
    gate = (
        (grip(env) > min_grip)
        & (obj.data.root_pos_w[:, 2] - table_z > min_height)
    ).float()

    r = torch.where(torch.isnan(prev), torch.zeros_like(d), prev - d)
    prev[:] = d
    return r * gate"""

# --- FIX 4: transport_progress() ---
# replace la funzione transport_progress() entire with this:

# transport: statico, soft gate continuo
def transport_progress(env, container_pos, table_z, min_height=0.02, d0=D0,
                       object_cfg=SceneEntityCfg("object")):
    """Statico with soft gate continuo: (1-d/d0) * grip * sigmoid(h).

    - Statico: compatibile with RSI (no delta, no state internal).
    - grip(env) moltiplicatore continuo [0,1]: gradiente attraversa la force.
    - sigmoid for height: transizione morbida around a min_height, not step.
    - Integrato with grip: without grasp il trasporto not pays, ma il segnale
      of "stringi of any longer" remains active.

    min_grip RIMOSSO dalla firma. if lo vedi nei params of RewardsCfg, toglilo.
    """
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    d = torch.norm(p - goal, dim=-1)

    h = obj.data.root_pos_w[:, 2] - table_z
    height_gate = torch.sigmoid((h - min_height) * 100.0)

    return (1.0 - torch.clamp(d / d0, 0.0, 1.0)) * grip(env) * height_gate


def reset_progress(env, env_ids):
    """EventTerm mode='reset'. Invalida ENTRAMBI i potenziali.

    Il NaN is il sentinella of "first step dell'episodio": without this, il
    first delta of a episodio nuovo verrebbe calcolato contro lo state
    finale dell'episodio precedente e produrrebbe a impulse spurio enorme
    (teletrasporto dell'object al reset).
    """
    prev_d = _prev_d(env)
    prev_h = _prev_h(env)
    if env_ids is None:
        prev_d[:] = float("nan")
        prev_h[:] = float("nan")
    else:
        prev_d[env_ids] = float("nan")
        prev_h[env_ids] = float("nan")


def place(env, container_pos, z_in=Z_IN, radius=INNER_R, z_tol=0.08,
          object_cfg=SceneEntityCfg("object")):
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    return ((torch.norm(p[:, :2] - goal[:2], dim=-1) < radius)
            & ((p[:, 2] - z_in).abs() < z_tol)).float()

def release(
    env,
    container_pos,
    radius: float = 0.15,
    force_cap: float = 6.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """-||f_contact|| quando l'object is above il container (VIRAL Tab. 3).

    Returns a NEGATIVE value: il weight in RewardsCfg is POSITIVO.
    La force is clampata: without clamp a singolo picco of contact genera a
    barriera of penalty' che PPO can NEVER cross during exploration.
    """
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near = (torch.norm(p[:, :2] - goal[:2], dim=-1) < radius).float()
    return -torch.clamp(contact_force_sum(env), max=force_cap) * near


def drag_penalty(
    env,
    table_z: float,
    max_height: float = 0.02,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """-||v_xy|| mentre l'object is ancora appoggiato: anti-strisciamento."""
    obj = env.scene[object_cfg.name]
    on_table = (obj.data.root_pos_w[:, 2] - table_z < max_height).float()
    return obj.data.root_lin_vel_w[:, :2].norm(dim=-1) * on_table


def slip_penalty(
    env,
    min_grip: float = 0.3,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """-|vz_obj - vz_hand| mentre in grasp: anti-slittamento."""
    obj = env.scene[object_cfg.name]
    robot = env.scene["robot"]
    vz_hand = robot.data.body_lin_vel_w[:, fingertip_ids(env, robot), 2].mean(-1)
    return (obj.data.root_lin_vel_w[:, 2] - vz_hand).abs() * (
        grip(env) > min_grip
    ).float()


def success(
    env,
    container_pos,
    z_in: float = Z_IN,
    radius: float = INNER_R,
    z_tol: float = 0.08,
    vel_tol: float = 0.05,
    force_threshold: float = 0.25,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Within the radius, at resting height, released, and stationary.

    Nessun gate on flag latchati: le pareti of the container are collision
    geometry, reaching z=z_in inside the radius requires clearing the rim.
    Il vincolo is fisico, not contabile.

    PRECONDIZIONE: RSI mode 2 disabled (`_OVERBOX_ARM = None`). with mode 2
    attiva l'object is seminato a z=0.938 above il container e, if la grasp
    seminata not regge, cade inside from only atterrando a z_in stationary e without
    contatti: success=1 for gravita'. was il 6% of m_place osservato in v21 a
    fronte of m_place_scratch identically zero for 1300 iterations.
    """
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    in_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    in_z = (p[:, 2] - z_in).abs() < z_tol
    released = contact_count(env, force_threshold) == 0
    settled = obj.data.root_lin_vel_w.norm(dim=-1) < vel_tol
    return (in_xy & in_z & released & settled).float()


# ===========================================================================
# RSI — reset modes (written by pickplace_env_cfg.rsi_seed)
# ===========================================================================
# 0 = from scratch, 1 = hand seeded in a grasp, 2 = arm above the container
# (mode 2 disabled in v22: vedi docstring of `success`)
_RSI_MODE: dict[int, torch.Tensor] = {}


def rsi_mode(env) -> torch.Tensor:
    key = id(env)
    if key not in _RSI_MODE:
        _RSI_MODE[key] = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    return _RSI_MODE[key]


# ===========================================================================
# METRICHE — weight 1e-3, TensorBoard trend only
# ===========================================================================
# m_near e m_touch are separate apposta: distinguono "il arm not arriva"
# from "il arm arriva ma la hand not genera force". Richiedono fix opposti.


def m_near(
    env, object_cfg=SceneEntityCfg("object"), thr: float = 0.02
) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return ((tip_sdf(env, robot, obj) < thr).sum(dim=-1) >= 2).float()


def m_touch(env, min_contacts: float = 2.0) -> torch.Tensor:
    return (contact_count(env) >= min_contacts).float()


def m_thumb(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Frazione of step in cui il thumb tocca l'object."""
    return (_per_tip_force(env)[_IDX_THUMB] > force_threshold).float()


def m_thumb_grasp(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Thumb in contact AND >=2 other fingers. Diagnostic only.

    if a iter 300 this is > 0.10, il gate thumb-obbligatorio si puo'
    riabilitare in `grip`/`has_touched` nel run successivo.
    """
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    thumb = f[:, _IDX_THUMB].float()
    others = f[:, [i for i in range(f.shape[1]) if i != _IDX_THUMB]].float().sum(1)
    return thumb * (others >= 2.0).float()


# --- diagnostiche CONTINUE: a binario dice "fallisce", queste "of quanto" ---
def d_reach(env, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """Errore continuo center-grasp -> superficie object (m). Reach. Dir. down."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return grasp_center_sdf(env, robot, obj).clamp(min=0.0)


def d_force(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Somma forze fingertip above threshold (N). Grasp. Dir. up."""
    return contact_force_sum(env, force_threshold)


def d_lift_h(env, table_z, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """height reached above il tavolo (m). Lift. Dir. up.

    with `lift` telescopico this is la metrica of riferimento for il
    lifting: il reward loggato is a delta e not dice a che height sei.
    """
    obj = env.scene[object_cfg.name]
    return torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0)


def d_place_xy(env, container_pos, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """Errore XY object -> center cavity (m). Place. Dir. down."""
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    return torch.norm(p[:, :2] - goal[:2], dim=-1)


def m_release(
    env, container_pos, radius: float = INNER_R, force_threshold: float = 0.25,
    object_cfg=SceneEntityCfg("object"),
) -> torch.Tensor:
    """object above il container E released (contact = 0). Dir. up.

    Metrica chiave anti-hover: l'attrattore of hovering ha near_xy=1 ma
    released=0. if d_lift_h is high e m_release remains zero, stai ricreando
    l'hovering.
    """
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    released = contact_count(env, force_threshold) == 0
    return (near_xy & released).float()


def m_lift(env, table_z, thr: float = 0.21, object_cfg=SceneEntityCfg("object")):
    """Sollevato above la height of clearance of the rim. not gated on grip.

    replaces anche m_carry (removed in v22): il gate on `grip` makes la
    metrica ambigua fra "not raises" e "raises ma i sensori not leggono".
    for la grasp c'is already m_ht.
    """
    return (
        env.scene[object_cfg.name].data.root_pos_w[:, 2] > table_z + thr
    ).float()


def m_place(
    env, container_pos, z_in=Z_IN, radius=INNER_R,
    object_cfg=SceneEntityCfg("object"),
):
    return success(env, container_pos, z_in, radius, object_cfg=object_cfg)


def m_place_scratch(
    env, container_pos, z_in=Z_IN, radius=INNER_R,
    object_cfg=SceneEntityCfg("object"),
):
    """Success restricted to environments reset from scratch (RSI mode 0).

    is l'UNICA metrica che dice if il curriculum RSI sta trasferendo o if stai
    only risolvendo la mode' seminata.
    """
    s = success(env, container_pos, z_in, radius, object_cfg=object_cfg)
    return s * (rsi_mode(env) == 0).float()


def m_success_terminal(
    env, container_pos, z_in=Z_IN, radius=INNER_R,
    object_cfg=SceneEntityCfg("object"),
):
    """Fraction of episodes that END successfully (not a for-step average)."""
    last = (env.episode_length_buf >= env.max_episode_length - 1).float()
    return (
        success(env, container_pos, z_in, radius, object_cfg=object_cfg)
        * last
        * env.max_episode_length
    )


# ===========================================================================
# REGULARIZATION and PENALTY
# ===========================================================================
"""def wrist_prior(env, default_pose: tuple[float, float, float]) -> torch.Tensor:
    L1 sulla deviazione del polso dalla posa di default. Soft freeze
    robot = env.scene["robot"]
    key = (id(env), "wrist")
    if key not in _CACHE:
        names = robot.data.joint_names
        _CACHE[key] = torch.tensor(
            [
                names.index(n)
                for n in (
                    "left_wrist_yaw_joint",
                    "left_wrist_roll_joint",
                    "left_wrist_pitch_joint",
                )
            ],
            device=env.device,
        )
    ids = _CACHE[key]
    ref = torch.tensor(default_pose, device=env.device)
    return (robot.data.joint_pos[:, ids] - ref).abs().sum(dim=-1)"""


def lean_penalty(env, container_pos, radius=INNER_R,
                 object_cfg=SceneEntityCfg("object")):
    """|roll| + |pitch| object, spenta above il container.

    VIRAL Tab.3 'Object lean during pick' (-500). without this, inclinare
    l'object for takesrlo of side is a grasp 'valida' a costo zero che
    massimizza grasp without poter mai arrivare al place.
    Il riavvolgimento with atan2 is obbligatorio: `euler_xyz_from_quat`
    restituisce [0, 2pi) e without riavvolgimento a rotazione nulla verrebbe
    penalizzata as 2pi.
    """
    from isaaclab.utils.math import euler_xyz_from_quat
    obj = env.scene[object_cfg.name]
    r, p, _ = euler_xyz_from_quat(obj.data.root_quat_w)
    r = torch.atan2(torch.sin(r), torch.cos(r))
    p = torch.atan2(torch.sin(p), torch.cos(p))
    # above il container a rotazione in fall is accettabile
    pos = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    outside = (torch.norm(pos[:, :2] - goal[:2], dim=-1) >= radius).float()
    return (r.abs() + p.abs()) * outside


def lateral_vel_penalty(env, table_z, min_grip=0.3, max_h=0.25,
                        object_cfg=SceneEntityCfg("object")):
    """||v_xy||^2 durante la grasp. VIRAL Tab.3 'Object not-z velocity during
    pick' (-500). Diverso from drag_penalty: that is gated on on_table, this
    remains active anche a object lifted, until sei below la height of
    clearance. Complementare a lean contro il ribaltamento."""
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w[:, 2] - table_z
    picking = ((grip(env) > min_grip) & (h < max_h)).float()
    return obj.data.root_lin_vel_w[:, :2].pow(2).sum(dim=-1) * picking


# ===========================================================================
# STABILITA' NUMERICA — not optional
# ===========================================================================
# All positive rewards are bounded; a return of -1.3e33 puo' venire only
# from a penalty' illimitata. At the first joint collision, joint_vel_l2 explodes -> il
# normalizzatore satura (Advantages 0.0) -> value loss inf -> log_std NaN.
def joint_vel_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=200.0):
    return torch.clamp(base_mdp.joint_vel_l2(env, asset_cfg=asset_cfg), max=max_val)


def torque_limits_safe(
    env, robot_cfg=SceneEntityCfg("robot"), max_val: float = 50.0,
    soft_limit_factor: float = 0.9,
) -> torch.Tensor:
    """Local reimplementation: agile_mdp.torque_limits indexes
    get_dof_max_forces() on the dimensione env invece che joint quando si passa
    a sottoinsieme esplicito of giunti (an upstream bug, not ours)."""
    robot = env.scene[robot_cfg.name]
    ids = robot_cfg.joint_ids
    torques = robot.data.applied_torque[:, ids]
    limits = robot.root_physx_view.get_dof_max_forces()[:, ids].to(torques.device)  # dim 1, non 0
    excess = (torques.abs() - limits * soft_limit_factor).clip(min=0.0)
    return torch.clamp(excess.sum(dim=1), max=max_val)


def action_rate_l2_safe(env, max_val=100.0):  # asset_cfg ignored by agile
    return torch.clamp(agile_mdp.action_rate_l2(env), max=max_val)


def joint_acc_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=1.0e6):
    return torch.clamp(base_mdp.joint_acc_l2(env, asset_cfg=asset_cfg), max=max_val)


def joint_vel_exploded(env, max_vel: float = 50.0) -> torch.Tensor:
    """Safety termination: discard an exploded environment instead of propaysting it."""
    return (env.scene["robot"].data.joint_vel.abs() > max_vel).any(dim=-1)

# --- FIX 5: obs for critic ---
# AGGIUNGI queste due funzioni in rewards_viral.py (in fondo, before of the
# regolarizzazioni, o dove preferisci):

def object_mass_obs(env, object_cfg=SceneEntityCfg("object")):
    """Current mass (kg), reflecting randomize_object_mass. Critic only."""
    obj = env.scene[object_cfg.name]
    return obj.root_physx_view.get_masses().sum(dim=-1, keepdim=True).to(env.device)


def object_friction_obs(env, object_cfg=SceneEntityCfg("object")):
    """(static, dynamic, restitution) correnti. only critic."""
    obj = env.scene[object_cfg.name]
    mats = obj.root_physx_view.get_material_properties().to(env.device)
    return mats.reshape(env.num_envs, -1)