"""
rewards_viral_v26.py — v26 — G1 + Inspire RH56DFTP, cassetta aperta 95x95x53 mm.

CAMBIAMENTI RISPETTO A v21
--------------------------
1. LATCH DI FASE ELIMINATO. `_TRANSPORT_STARTED` / `transport_started` non
   esistono piu'. Erano il surrogato dello stage-advance della FSM di VIRAL,
   ma con una soglia isterica su `grip` che scattava su un singolo spike di
   contatto e spegneva `lift` per il resto dell'episodio.
2. `lift` DIVENTA TELESCOPICO su min(h, 0.15). VIRAL usa la forma statica
   (Tab. 3: `min(h - h_table, 0.15)`, peso 200) e la spegne avanzando di
   stage. Senza FSM la forma statica e' un attrattore di hovering. La
   differenza h_t - h_{t-1} ha integrale h_finale e paga esattamente 0 a
   oggetto fermo: stessa proprieta' di `transport_progress`, nessun gate.
3. `lift` NON e' piu' moltiplicato per `grip`. Se la presa non regge e'
   la fisica a impedire che h salga; un moltiplicatore su un gate a rischio
   di zero strutturale annulla solo il gradiente.
4. `m_carry` RIMOSSA: gated su grip, ricreava la stessa diagnosi ambigua.
5. `reach` e `grasp` BI-KERNEL. Con il solo beta=8, |dr/dd| a d=0.09 vale
   1.35 1/m: su 1 cm di avvicinamento il segnale e' 0.0135, sotto il rumore
   per-step delle penalita' (~0.03). Il kernel fine porta il gradiente utile
   a ~14 1/m a d=0.05.
6. `success` senza gate su latch: la RSI mode 2 va disattivata a monte
   (`_OVERBOX_ARM = None` in pickplace_env_cfg). Era la sorgente del
   m_place ~0.06 fasullo con m_place_scratch identicamente zero: oggetto
   seminato a z=0.938 sopra il contenitore, se la presa non regge cade
   dentro da solo e atterra a z_in fermo e senza contatti.

FORME
-----
  reach              0.3*exp(-8*s^2) + 0.7*exp(-200*s^2),  s = sdf centro presa
  grasp              0.4*mean_bi_kernel(sdf_tip) + 0.6*has_touched
  lift               min(h,0.15)_t - min(h,0.15)_{t-1}          [telescopico]
  transport_progress (d_prev - d) * 1[in presa AND sollevato]   [telescopico]
  release            -clamp(sum ||f||, max 6) * 1[sopra il contenitore]
  drag               -||v_xy|| * 1[sul tavolo]
  slip               -|vz_obj - vz_mano| * 1[in presa]
  success            1[dentro AND rilasciato AND fermo]

Nessun termine usa il comando di chiusura (`alpha`): premiare il comando
invece dell'effetto e' reward hacking banale (chiudere la mano nel vuoto).

DIPENDENZA A MONTE
------------------
`transport_started_obs` va rimossa da ObservationsCfg (policy e critic) e la
RewTerm `m_carry` da RewardsCfg: entrambe puntano a simboli non piu' esistenti.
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
TIP_OFFSET = (0.033, 0.033, 0.029, 0.033, 0.001)   # index, middle, ring, pinky, thumb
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


def tip_sdf_old(env, robot, obj) -> torch.Tensor:
    """Distanza (m) di ciascun fingertip dalla superficie del guscio. (N, 5)"""
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    return _box_sdf(tips, obj)

def tip_sdf(env, robot, obj) -> torch.Tensor:
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    off = torch.tensor(TIP_OFFSET, device=env.device)
    return _box_sdf(tips, obj) - off


# --- FIX 2: grasp_center() ---
# SOSTITUISCI la funzione grasp_center() intera con questa:
 
def grasp_center(env, robot) -> torch.Tensor:
    """Media di tutti e 5 i fingertip: centro della presa a 5 dita.
 
    Prima usava solo pollice + media(indice, medio) — coerente con una presa
    a pinch che non facciamo. Le demo chiudono tutte le dita.
    """
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]  # (N, 5, 3)
    return tips.mean(dim=1)  # (N, 3)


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


def has_touched_old(
    env, force_threshold: float = 0.25, min_contacts: float = 3.0
) -> torch.Tensor:
    """>=3 contatti QUALSIASI. Nessun gate pollice-obbligatorio.

    Scelta conservativa consapevole: il gate `pollice AND >=2 altri` rendeva
    questa funzione identicamente zero dall'iter 0 in v20, e siccome entra in
    `grasp` (60% del peso) tutta la catena a valle era morta.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    return ((f > force_threshold).float().sum(dim=1) >= min_contacts).float()

def has_touched(env, force_threshold: float = 0.25) -> torch.Tensor:
    """Pollice AND indice in contatto. Con il pinch grasp sono le UNICHE due
    dita che chiudono: qualunque soglia >= 3 e' irraggiungibile."""
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    #return (f[:, 0] & f[:, _IDX_THUMB]).float()   # 0 = index
    return (f.float().sum(dim=1) >= 2).float()
    
def grip_old(env, f0: float = 1.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' di presa continua in [0,1]: media dei 3 contatti piu' forti.

    Continuo e non binario: fornisce gradiente sulla FORZA, non solo sulla
    presenza di contatto. Nessun fattore moltiplicativo sul pollice: se la
    presa a 4 dita su una sola parete non e' meccanicamente stabile, e' la
    FISICA a impedire il sollevamento, non il reward.

    ATTENZIONE: da v22 `grip` NON entra piu' in `lift`. Resta solo nel gate di
    `transport_progress` e nelle penalita' `slip` / `lateral_vel`, dove un
    falso positivo costa poco. Come gate su un reward positivo era la causa
    del collasso di `lift` a iter ~600.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    g = torch.clamp((f - thr) / f0, 0.0, 1.0)
    return g.topk(3, dim=1).values.mean(dim=1)

def grip(env, f0: float = 2.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' di presa continua in [0,1]: media di TUTTE e 5 le dita.
 
    f0=3.0: satura a thr+f0=3.25N per dito. Con OBJECT_MASS=0.20kg (peso
    1.96N) e worst-case attrito mu_d=0.4, il minimo per dito e' ~2.45N.
    f0=1.0 (precedente) saturava a 1.25N — sotto il minimo fisico.
 
    Media di tutte e 5, non topk(3): le demo chiudono tutte le dita
    (HAND_CLOSED=[1.615]*4 + [1.290, 0.490]), il reward deve premiarle tutte.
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
    """Bi-kernel sul SDF del centro di presa.

    Il kernel coarse (beta=8) e' informativo fino a ~50 cm ma piatto sotto i
    10 cm, che e' esattamente dove parte il pregrasp. Il kernel fine
    (beta=200) ha |dr/dd| ~14 1/m a d=0.05, un fattore 10 sul gradiente
    utile. Massimo invariato = 1.0 a d=0: i pesi in RewardsCfg restano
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
    """ADDITIVO: prossimita' dita (bi-kernel) + contatto misurato (discreto).

    Additivo e non moltiplicativo: con contatto zero il termine di prossimita'
    fornisce comunque gradiente per avvicinare le dita. Una forma
    `prox * touch` ha gradiente identicamente nullo ovunque touch=0, cioe'
    esattamente nella regione da cui l'esplorazione deve partire.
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


# ---- sollevamento potenziale -------------------------------------------------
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
# SOSTITUISCI la funzione lift() intera con questa:
 
# lift: statico, grip continuo come moltiplicatore [0,1]
def lift(env, table_z, h_cap=0.15,
         object_cfg=SceneEntityCfg("object")):
    """Statico con gate continuo: (h/h_cap) * grip(env).
 
    - Statico: compatibile con RSI (no delta, no stato interno).
    - grip(env) e' moltiplicatore continuo [0,1], NON (grip>soglia).float().
      Il gradiente fluisce: la policy impara "stringo di piu' → lift paga
      di piu'". Con f0=3.0, grip=1.0 richiede ~3.25N/dito — forza reale
      per reggere l'oggetto, non uno spike leggero.
    - Se la presa non regge: grip(env) basso → reward basso. Se l'oggetto
      non sale: h basso → reward basso. Doppio segnale, zero gate binari.
 
    min_grip RIMOSSO dalla firma. Se lo vedi nei params di RewardsCfg.lift,
    toglilo.
    """
    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0, max=h_cap)
    return (h / h_cap) * grip(env)
 


D0 = 0.42   # distanza tipica oggetto->container al reset: MISURATA sul buffer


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
# SOSTITUISCI la funzione transport_progress() intera con questa:
 
# transport: statico, soft gate continuo
def transport_progress(env, container_pos, table_z, min_height=0.02, d0=D0,
                       object_cfg=SceneEntityCfg("object")):
    """Statico con soft gate continuo: (1-d/d0) * grip * sigmoid(h).
 
    - Statico: compatibile con RSI (no delta, no stato interno).
    - grip(env) moltiplicatore continuo [0,1]: gradiente attraversa la forza.
    - sigmoid per height: transizione morbida attorno a min_height, non step.
    - Integrato con grip: senza presa il trasporto non paga, ma il segnale
      di "stringi di piu'" resta attivo.
 
    min_grip RIMOSSO dalla firma. Se lo vedi nei params di RewardsCfg, toglilo.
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

    Il NaN e' il sentinella di "primo step dell'episodio": senza questo, il
    primo delta di un episodio nuovo verrebbe calcolato contro lo stato
    finale dell'episodio precedente e produrrebbe un impulso spurio enorme
    (teletrasporto dell'oggetto al reset).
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

    PRECONDIZIONE: RSI mode 2 DISATTIVATA (`_OVERBOX_ARM = None`). Con mode 2
    attiva l'oggetto e' seminato a z=0.938 sopra il contenitore e, se la presa
    seminata non regge, cade dentro da solo atterrando a z_in fermo e senza
    contatti: success=1 per gravita'. Era il 6% di m_place osservato in v21 a
    fronte di m_place_scratch identicamente zero per 1300 iterazioni.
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
# (mode 2 disattivata in v22: vedi docstring di `success`)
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
    return ((tip_sdf(env, robot, obj) < thr).sum(dim=-1) >= 2).float()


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
    """Altezza raggiunta sopra il tavolo (m). Lift. Dir. up.

    Con `lift` telescopico questa e' la metrica di riferimento per il
    sollevamento: il reward loggato e' un delta e non dice a che quota sei.
    """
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
    released=0. Se d_lift_h e' alto e m_release resta zero, stai ricreando
    l'hovering.
    """
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    released = contact_count(env, force_threshold) == 0
    return (near_xy & released).float()


def m_lift(env, table_z, thr: float = 0.21, object_cfg=SceneEntityCfg("object")):
    """Sollevato sopra la quota di scavalco del bordo. Non gated su grip.

    Sostituisce anche m_carry (rimossa in v22): il gate su `grip` rendeva la
    metrica ambigua fra "non solleva" e "solleva ma i sensori non leggono".
    Per la presa c'e' gia' m_ht.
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
    """|roll| + |pitch| oggetto, spenta sopra il contenitore.

    VIRAL Tab.3 'Object lean during pick' (-500). Senza questo, inclinare
    l'oggetto per prenderlo di lato e' una presa 'valida' a costo zero che
    massimizza grasp senza poter mai arrivare al place.
    Il riavvolgimento con atan2 e' obbligatorio: `euler_xyz_from_quat`
    restituisce [0, 2pi) e senza riavvolgimento una rotazione nulla verrebbe
    penalizzata come 2pi.
    """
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


# ===========================================================================
# STABILITA' NUMERICA — non opzionale
# ===========================================================================
# Tutti i reward positivi sono limitati; un return di -1.3e33 puo' venire solo
# da una penalita' illimitata. Al primo incastro joint_vel_l2 esplode -> il
# normalizzatore satura (Advantages 0.0) -> value loss inf -> log_std NaN.
def joint_vel_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=200.0):
    return torch.clamp(base_mdp.joint_vel_l2(env, asset_cfg=asset_cfg), max=max_val)


def torque_limits_safe(
    env, robot_cfg=SceneEntityCfg("robot"), max_val: float = 50.0,
    soft_limit_factor: float = 0.9,
) -> torch.Tensor:
    """Reimplementazione locale: agile_mdp.torque_limits indicizza
    get_dof_max_forces() sulla dimensione env invece che joint quando si passa
    un sottoinsieme esplicito di giunti (bug upstream, non nostro)."""
    robot = env.scene[robot_cfg.name]
    ids = robot_cfg.joint_ids
    torques = robot.data.applied_torque[:, ids]
    limits = robot.root_physx_view.get_dof_max_forces()[:, ids].to(torques.device)  # dim 1, non 0
    excess = (torques.abs() - limits * soft_limit_factor).clip(min=0.0)
    return torch.clamp(excess.sum(dim=1), max=max_val)


def action_rate_l2_safe(env, max_val=100.0):  # asset_cfg ignorato in agile
    return torch.clamp(agile_mdp.action_rate_l2(env), max=max_val)


def joint_acc_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=1.0e6):
    return torch.clamp(base_mdp.joint_acc_l2(env, asset_cfg=asset_cfg), max=max_val)


def joint_vel_exploded(env, max_vel: float = 50.0) -> torch.Tensor:
    """Terminazione di sicurezza: un env esploso va buttato, non propagato."""
    return (env.scene["robot"].data.joint_vel.abs() > max_vel).any(dim=-1)

# --- FIX 5: obs per critic ---
# AGGIUNGI queste due funzioni in rewards_viral.py (in fondo, prima delle
# regolarizzazioni, o dove preferisci):
 
def object_mass_obs(env, object_cfg=SceneEntityCfg("object")):
    """Massa corrente (kg), riflette randomize_object_mass. Solo critic."""
    obj = env.scene[object_cfg.name]
    return obj.root_physx_view.get_masses().sum(dim=-1, keepdim=True).to(env.device)
 
 
def object_friction_obs(env, object_cfg=SceneEntityCfg("object")):
    """(static, dynamic, restitution) correnti. Solo critic."""
    obj = env.scene[object_cfg.name]
    mats = obj.root_physx_view.get_material_properties().to(env.device)
    return mats.reshape(env.num_envs, -1)