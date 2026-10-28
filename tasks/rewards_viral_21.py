"""
rewards_viral.py — v21 — G1 + Inspire RH56DFTP, cassetta aperta 95x95x53 mm.

CAMBIAMENTI STRUTTURALI RISPETTO A v20
--------------------------------------
1. `_transport_flag` ELIMINATO. Era stato latchato non presente in osservazione:
   `place` e `success` erano gated su una variabile che la policy non poteva
   vedere -> MDP non markoviano.
2. `place` esponenziale statico SOSTITUITO da `transport_progress` telescopico.
   Somma telescopica: stare fermi paga esattamente 0. Nessun attrattore
   stazionario e' esprimibile. Questo uccide l'hovering per costruzione, non
   per bilanciamento di pesi.
3. `release`: -||f_contatto|| quando l'oggetto e' sopra il contenitore.
   Tenere l'oggetto in presa sopra la scatola e' ORA NEGATIVO.
4. `lift` senza il termine `sustained`: era il secondo attrattore di hovering.
5. `grip` = media dei 3 contatti piu' forti, SENZA gate moltiplicativo sul
   pollice. Il gate pollice-obbligatorio ha reso l'intera catena
   (grasp -> lift -> transport -> success) identicamente zero in v20.
   La partecipazione del pollice resta come METRICA (`m_thumb_grasp`): se a
   iter 300 e' > 0.10, si puo' riabilitare il gate nel run successivo.
6. `drag_penalty` / `slip_penalty` da VIRAL Tab. 3, entrambi markoviani.
7. RSI sintetica: `_RSI_MODE` + `m_place_scratch` per misurare il transfer.

FORME
-----
  reach              exp(-8 * sdf_centro_presa^2)
  grasp              0.4 * mean(exp(-30 * sdf_tip^2)) + 0.6 * has_touched
  lift               clamp(10 * h, max 0.2) * grip
  transport_progress (d_prev - d) * 1[in presa AND sollevato]
  release            -clamp(sum ||f||, max 6) * 1[sopra il contenitore]
  drag               -||v_xy|| * 1[sul tavolo]
  slip               -|vz_obj - vz_mano| * 1[in presa]
  success            1[dentro AND rilasciato AND fermo]

Nessun termine usa il comando di chiusura (`alpha`): premiare il comando
invece dell'effetto e' reward hacking banale (chiudere la mano nel vuoto).
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from agile.rl_env import mdp as agile_mdp
import isaaclab.envs.mdp as base_mdp

# ===========================================================================
# GEOMETRIA
# ===========================================================================
# Oggetto: cassetta APERTA in alto, non un cubo pieno. Le semi-estensioni e
# l'offset del centro geometrico rispetto al root sono misurati sull'USD.
# Un SDF di box pieno premierebbe l'inserimento delle dita nella cavita', dove
# la forza e' identicamente zero -> addestra sistematicamente prese cattive.
OBJ_HALF = (0.0473, 0.0473, 0.0267)
OBJ_OFF = (-0.0025, 0.0003, 0.0087)
WALL = 0.004

# Contenitore, misurato con BBoxCache in Isaac Sim:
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
    """SDF a guscio: box esterno meno cavita' aperta verso l'alto."""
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


def tip_sdf(env, robot, obj) -> torch.Tensor:
    """Distanza (m) di ciascun fingertip dalla superficie del guscio. (N, 5)"""
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    return _box_sdf(tips, obj)


def grasp_center(env, robot) -> torch.Tensor:
    """Midpoint(pollice, media(indice, medio)): centro dell'apertura di presa."""
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    p_thumb = tips[:, _IDX_THUMB, :]
    p_opp = tips[:, _IDX_OPPOSED, :].mean(dim=1)
    return 0.5 * (p_thumb + p_opp)


def grasp_center_sdf(env, robot, obj) -> torch.Tensor:
    return _box_sdf(grasp_center(env, robot).unsqueeze(1), obj)[:, 0]


# ===========================================================================
# CONTATTO
# ===========================================================================
def _per_tip_force(env) -> list[torch.Tensor]:
    """Norma della forza fingertip->Object, per dito. Lista di 5 tensori (N,).

    5 ContactSensor SEPARATI, uno per dito: con un singolo sensore a regex
    `force_matrix_w` resta None (IsaacLab #2856).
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
    """Alias pubblico di _per_tip_force, usato da pickplace_env_cfg per le obs."""
    return _per_tip_force(env)


def contact_count(env, force_threshold: float = 0.25) -> torch.Tensor:
    """N fingertip con forza sopra soglia. Noise floor misurato sigma ~0.12 N."""
    f = torch.stack(_per_tip_force(env), dim=1)
    return (f > force_threshold).float().sum(dim=1)


def contact_force_sum(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1)
    return torch.where(f > force_threshold, f, torch.zeros_like(f)).sum(dim=1)


def has_touched(
    env, force_threshold: float = 0.25, min_contacts: float = 3.0
) -> torch.Tensor:
    """>=3 contatti QUALSIASI. Nessun gate pollice-obbligatorio.

    Scelta conservativa consapevole: il gate `pollice AND >=2 altri` rendeva
    questa funzione identicamente zero dall'iter 0 in v20, e siccome entra in
    `grasp` (60% del peso) tutta la catena a valle era morta.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    return ((f > force_threshold).float().sum(dim=1) >= min_contacts).float()


def grip(env, f0: float = 1.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' di presa continua in [0,1]: media dei 3 contatti piu' forti.

    Continuo e non binario: fornisce gradiente sulla FORZA, non solo sulla
    presenza di contatto. Nessun fattore moltiplicativo sul pollice: se la
    presa a 4 dita su una sola parete non e' meccanicamente stabile, e' la
    FISICA a impedire il sollevamento, non il reward. Un gate a rischio di
    zero strutturale non va messo dove blocca l'intera catena.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    g = torch.clamp((f - thr) / f0, 0.0, 1.0)
    return g.topk(3, dim=1).values.mean(dim=1)


# ===========================================================================
# TASK REWARDS
# ===========================================================================
def reach(
    env,
    beta: float = 8.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """exp(-beta * sdf_centro_presa^2). beta=8 -> informativo fino a ~50 cm."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return torch.exp(-beta * grasp_center_sdf(env, robot, obj).pow(2))


def grasp(
    env,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    beta: float = 30.0,
    w_prox: float = 0.4,
    force_threshold: float = 0.25,
) -> torch.Tensor:
    """ADDITIVO: prossimita' dita (continua) + contatto misurato (discreto).

    Additivo e non moltiplicativo: con contatto zero il termine di prossimita'
    fornisce comunque gradiente per avvicinare le dita.
    """
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    prox = torch.exp(-beta * tip_sdf(env, robot, obj).pow(2)).mean(dim=-1)
    touch = has_touched(env, force_threshold)
    return w_prox * prox + (1.0 - w_prox) * touch


# in rewards_viral.py — flag di fase, monotono, PERSISTITO in obs
_TRANSPORT_STARTED: dict[int, torch.Tensor] = {}

"""def transport_started(env, table_z, thr=0.05, min_grip=0.3, object_cfg=SceneEntityCfg("object")):
    key = id(env)
    if key not in _TRANSPORT_STARTED:
        _TRANSPORT_STARTED[key] = torch.zeros(env.num_envs, device=env.device)
    obj = env.scene[object_cfg.name]
    lifted = (obj.data.root_pos_w[:, 2] - table_z > thr) & (grip(env) > min_grip)
    _TRANSPORT_STARTED[key] = torch.maximum(_TRANSPORT_STARTED[key], lifted.float())
    return _TRANSPORT_STARTED[key]"""

def transport_started(env, table_z, thr=0.02, min_grip=0.3, object_cfg=SceneEntityCfg("object")):
    key = id(env)
    if key not in _TRANSPORT_STARTED:
        _TRANSPORT_STARTED[key] = torch.zeros(env.num_envs, device=env.device)
    return _TRANSPORT_STARTED[key]   # sola lettura

def lift(
    env,
    table_z: float,
    breakaway_gain: float = 10.0,
    breakaway_cap: float = 0.2,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """One-shot: paga finche' transport_started==0, poi si spegne.

    Prima del fix pagava ad ogni step finche' h>0 e grip>0 -> incentivo a
    restare sollevati indefinitamente, in competizione debole con release.
    Ora smette di pagare non appena il flag di fase scatta (vedi
    transport_started), quindi diventa un bonus di "sblocco" e non un reward
    di stato perpetuo.
    """
    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0)
    raw = torch.clamp(breakaway_gain * h, max=breakaway_cap) * grip(env)
    gate = 1.0 - transport_started(env, table_z, object_cfg=object_cfg)
    return raw * gate


# ---- trasporto potenziale ---------------------------------------------------
_PREV_D: dict[int, torch.Tensor] = {}


def _prev_d(env) -> torch.Tensor:
    key = id(env)
    if key not in _PREV_D:
        _PREV_D[key] = torch.full(
            (env.num_envs,), float("nan"), device=env.device
        )
    return _PREV_D[key]


def transport_progress(
    env,
    container_pos,
    table_z: float,
    min_grip: float = 0.3,
    min_height: float = 0.02,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Somma telescopica (d_prev - d), gated su presa attiva + sollevamento.

    Proprieta' che serve: l'integrale su una traiettoria dipende SOLO dai
    punti di partenza e arrivo. Restare fermi paga esattamente 0, quindi
    nessun attrattore stazionario (hovering, appoggio contro la parete) e'
    esprimibile in questa forma. E' shaping potenziale: non cambia la policy
    ottima.
    """
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    d = torch.norm(p - goal, dim=-1)

    prev = _prev_d(env)
    gate = (
        (grip(env) > min_grip)
        & (obj.data.root_pos_w[:, 2] - table_z > min_height)
    ).float()
    
    # latch monotono — unico punto di scrittura
    ts_key = id(env)
    if ts_key not in _TRANSPORT_STARTED:
        _TRANSPORT_STARTED[ts_key] = torch.zeros(env.num_envs, device=env.device)
    _TRANSPORT_STARTED[ts_key] = torch.maximum(_TRANSPORT_STARTED[ts_key], gate)
    
    r = torch.where(torch.isnan(prev), torch.zeros_like(d), prev - d)
    prev[:] = d
    return r * gate

def reset_progress(env, env_ids):
    """EventTerm mode='reset'. Invalida potenziale + flag di fase."""
    prev = _prev_d(env)
    ts = _TRANSPORT_STARTED  # dict già esistente per transport_started
    if env_ids is None:
        prev[:] = float("nan")
        if id(env) in ts:
            ts[id(env)][:] = 0.0
    else:
        prev[env_ids] = float("nan")
        if id(env) in ts:
            ts[id(env)][env_ids] = 0.0


def release(
    env,
    container_pos,
    radius: float = 0.15,
    force_cap: float = 6.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """-||f_contatto|| quando l'oggetto e' sopra il contenitore (VIRAL Tab. 3).

    Restituisce un valore NEGATIVO: il peso in RewardsCfg e' POSITIVO.
    La forza e' clampata: senza clamp un singolo picco di contatto genera una
    barriera di penalita' che PPO non attraversa mai in esplorazione.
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
    """-||v_xy|| mentre l'oggetto e' ancora appoggiato: anti-strisciamento."""
    obj = env.scene[object_cfg.name]
    on_table = (obj.data.root_pos_w[:, 2] - table_z < max_height).float()
    return obj.data.root_lin_vel_w[:, :2].norm(dim=-1) * on_table


def slip_penalty(
    env,
    min_grip: float = 0.3,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """-|vz_obj - vz_mano| mentre in presa: anti-slittamento."""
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
    """Dentro il raggio, alla quota di riposo, rilasciato, fermo.

    Nessun gate su flag latchati: le pareti del contenitore sono collision
    geometry, per arrivare a z=z_in dentro il raggio devi scavalcare il bordo.
    Il vincolo e' fisico, non contabile.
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
# RSI — modalita' di reset (scritta da pickplace_env_cfg.rsi_seed)
# ===========================================================================
# 0 = da zero, 1 = mano seminata in presa, 2 = braccio sopra il contenitore
_RSI_MODE: dict[int, torch.Tensor] = {}


def rsi_mode(env) -> torch.Tensor:
    key = id(env)
    if key not in _RSI_MODE:
        _RSI_MODE[key] = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    return _RSI_MODE[key]


# ===========================================================================
# METRICHE — weight 1e-3, solo trend TensorBoard
# ===========================================================================
# m_near e m_touch sono separate apposta: distinguono "il braccio non arriva"
# da "il braccio arriva ma la mano non genera forza". Richiedono fix opposti.


def m_near(
    env, object_cfg=SceneEntityCfg("object"), thr: float = 0.02
) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return ((tip_sdf(env, robot, obj) < thr).sum(dim=-1) >= 3).float()


def m_touch(env, min_contacts: float = 2.0) -> torch.Tensor:
    return (contact_count(env) >= min_contacts).float()


def m_thumb(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Frazione di step in cui il pollice tocca l'oggetto."""
    return (_per_tip_force(env)[_IDX_THUMB] > force_threshold).float()


def m_thumb_grasp(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Pollice in contatto AND >=2 altre dita. Solo diagnostica.

    Se a iter 300 questa e' > 0.10, il gate pollice-obbligatorio si puo'
    riabilitare in `grip`/`has_touched` nel run successivo.
    """
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    thumb = f[:, _IDX_THUMB].float()
    others = f[:, [i for i in range(f.shape[1]) if i != _IDX_THUMB]].float().sum(1)
    return thumb * (others >= 2.0).float()


# --- diagnostiche CONTINUE: un binario dice "fallisce", queste "di quanto" ---
def d_reach(env, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """Errore continuo centro-presa -> superficie oggetto (m). Reach. Dir. down."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return grasp_center_sdf(env, robot, obj).clamp(min=0.0)


def d_force(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Somma forze fingertip sopra soglia (N). Grasp. Dir. up."""
    return contact_force_sum(env, force_threshold)


def d_lift_h(env, table_z, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """Altezza raggiunta sopra il tavolo (m). Lift. Dir. up."""
    obj = env.scene[object_cfg.name]
    return torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0)


def d_place_xy(env, container_pos, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """Errore XY oggetto -> centro cavita' (m). Place. Dir. down."""
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    return torch.norm(p[:, :2] - goal[:2], dim=-1)


def m_release(
    env, container_pos, radius: float = INNER_R, force_threshold: float = 0.25,
    object_cfg=SceneEntityCfg("object"),
) -> torch.Tensor:
    """Oggetto sopra il contenitore E rilasciato (contatto = 0). Dir. up.

    Metrica chiave anti-hover: l'attrattore di hovering ha near_xy=1 ma
    released=0. Se m_carry e' alto e m_release resta zero, stai ricreando
    l'hovering.
    """
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    released = contact_count(env, force_threshold) == 0
    return (near_xy & released).float()


def m_lift(env, table_z, thr: float = 0.21, object_cfg=SceneEntityCfg("object")):
    return (
        env.scene[object_cfg.name].data.root_pos_w[:, 2] > table_z + thr
    ).float()


def m_carry(
    env, table_z, thr: float = 0.21, min_grip: float = 0.3,
    object_cfg=SceneEntityCfg("object"),
):
    """Sollevato sopra il bordo E ancora in presa. Sostituisce m_transport."""
    obj = env.scene[object_cfg.name]
    return (
        (obj.data.root_pos_w[:, 2] > table_z + thr) & (grip(env) > min_grip)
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
    """Success ristretto agli env resettati da zero (RSI mode 0).

    E' l'UNICA metrica che dice se il curriculum RSI sta trasferendo o se stai
    solo risolvendo la modalita' seminata.
    """
    s = success(env, container_pos, z_in, radius, object_cfg=object_cfg)
    return s * (rsi_mode(env) == 0).float()


def m_success_terminal(
    env, container_pos, z_in=Z_IN, radius=INNER_R,
    object_cfg=SceneEntityCfg("object"),
):
    """Frazione di episodi che TERMINANO con successo (non media per step)."""
    last = (env.episode_length_buf >= env.max_episode_length - 1).float()
    return (
        success(env, container_pos, z_in, radius, object_cfg=object_cfg)
        * last
        * env.max_episode_length
    )

# ===========================================================================
# REGULARIZATION and PENALTY
# ===========================================================================
def wrist_prior(env, default_pose: tuple[float, float, float]) -> torch.Tensor:
    """L1 sulla deviazione del polso dalla posa di default. Soft freeze."""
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
    return (robot.data.joint_pos[:, ids] - ref).abs().sum(dim=-1)


# ===========================================================================
# STABILITA' NUMERICA — non opzionale
# ===========================================================================
# Tutti i reward positivi sono limitati; un return di -1.3e33 puo' venire solo
# da una penalita' illimitata. Al primo incastro joint_vel_l2 esplode -> il
# normalizzatore satura (Advantages 0.0) -> value loss inf -> log_std NaN.
def joint_vel_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=200.0):
    return torch.clamp(base_mdp.joint_vel_l2(env, asset_cfg=asset_cfg), max=max_val)

"""def torque_limits_safe(env, robot_cfg=SceneEntityCfg("robot"), max_val=50.0):
    return torch.clamp(agile_mdp.torque_limits(env, robot_cfg=robot_cfg), max=max_val)"""
    
def torque_limits_safe(
    env, asset_cfg=SceneEntityCfg("robot"), max_val: float = 50.0,
    soft_limit_factor: float = 0.9,
) -> torch.Tensor:
    """Reimplementazione locale: agile_mdp.torque_limits indicizza
    get_dof_max_forces() sulla dimensione env invece che joint quando si passa
    un sottoinsieme esplicito di giunti (bug upstream, non nostro)."""
    robot = env.scene[asset_cfg.name]
    torques = robot.data.applied_torque[:, asset_cfg.joint_ids]
    limits = robot.root_physx_view.get_dof_max_forces().to(torques.device)
    limits = limits[:, asset_cfg.joint_ids] if limits.dim() == 2 else limits[asset_cfg.joint_ids]
    soft = limits * soft_limit_factor
    excess = (torques.abs() - soft).clamp(min=0.0)
    return torch.clamp(excess.sum(dim=1), max=max_val)

def action_rate_l2_safe(env, max_val=100.0):  # asset_cfg ignorato in agile, invariato
    return torch.clamp(agile_mdp.action_rate_l2(env), max=max_val)


def joint_vel_exploded(env, max_vel: float = 50.0) -> torch.Tensor:
    """Terminazione di sicurezza: un env esploso va buttato, non propagato."""
    return (env.scene["robot"].data.joint_vel.abs() > max_vel).any(dim=-1)


def lean_penalty(env, container_pos, radius=INNER_R,
                 object_cfg=SceneEntityCfg("object")):
    """|roll| + |pitch| oggetto, spenta sopra il contenitore.
    VIRAL Tab.3 'Object lean during pick'. Senza questo, inclinare l'oggetto
    per prenderlo di lato e' una presa 'valida' a costo zero che massimizza grasp
    senza poter mai arrivare al place."""
    from isaaclab.utils.math import euler_xyz_from_quat
    obj = env.scene[object_cfg.name]
    r, p, _ = euler_xyz_from_quat(obj.data.root_quat_w)
    r = torch.atan2(torch.sin(r), torch.cos(r))
    p = torch.atan2(torch.sin(p), torch.cos(p))
    # sopra il contenitore una rotazione in caduta e' accettabile
    pos = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    outside = (torch.norm(pos[:, :2] - goal[:2], dim=-1) >= radius).float()
    return (r.abs() + p.abs()) * outside

def lateral_vel_penalty(env, table_z, min_grip=0.3, max_h=0.25,
                        object_cfg=SceneEntityCfg("object")):
    """||v_xy||^2 durante la presa. VIRAL Tab.3 'Object non-z velocity during
    pick' (-500). Diverso da drag_penalty: quello e' gated su on_table, questo
    resta attivo anche a oggetto sollevato, finche' sei sotto la quota di
    scavalco. Complementare a lean contro il ribaltamento."""
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w[:, 2] - table_z
    picking = ((grip(env) > min_grip) & (h < max_h)).float()
    return obj.data.root_lin_vel_w[:, :2].pow(2).sum(dim=-1) * picking

def joint_acc_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=1.0e6):
    return torch.clamp(base_mdp.joint_acc_l2(env, asset_cfg=asset_cfg), max=max_val)