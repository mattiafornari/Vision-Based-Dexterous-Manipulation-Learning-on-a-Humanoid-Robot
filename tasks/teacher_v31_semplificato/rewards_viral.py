"""
rewards_viral.py — v26 SEMPLIFICATO — G1 + Inspire RH56DFTP, cassetta aperta 95x95x53 mm.

RISCRITTURA SEMPLICE. 5 reward di task + 2 penalita' di processo + 4 regolarizzazioni.

PRINCIPI
--------
1. NESSUN GATE ESPLICITO. La fisica e' il gate naturale:
   - lift: oggetto sul tavolo → h≈0 → reward≈0. Se h sale, qualcuno lo regge.
   - place: oggetto lontano → reward basso. drag impedisce di strisciarlo.
   - Non serve chiedere "stai stringendo?" — il fatto che sia in aria lo dimostra.

2. NESSUN PRODOTTO TRA TERMINI. Ogni reward fornisce gradiente indipendente.
   Il prodotto di due quantita' vicine a zero da' gradiente microscopico.

3. FORME STATICHE. Compatibili con RSI (nessun delta, nessuno stato interno
   tranne _PREV_H/_PREV_D rimossi).

4. TUTTE LE DITA. Le demo chiudono 5 dita (HAND_CLOSED=[1.615]*4 + [1.290,0.490]).
   grip() e grasp_center() usano tutte e 5.

REWARD
------
  reach     exp(-4 * sdf_centro_presa²)                      peso 1.0
  grasp     mean(clamp((f_i - 0.25) / 2.0, 0, 1))           peso 3.0
  lift      clamp((obj_z - table_z) / 0.15, 0, 1)            peso 5.0
  place     1 - clamp(d_obj_target / d0, 0, 1)               peso 5.0
  release   -clamp(sum_f, max=6) * near_container            peso 5.0
  success   1[in_box AND released AND settled]                peso 60.0
  drag      -||v_xy|| * on_table                              peso -20.0
  lean      -(|roll|+|pitch|) * outside_container             peso -5.0

RIMOSSI (rispetto a v22-v25)
----------------------------
  transport_progress  — sostituito da place (statico, no gate)
  slip_penalty        — la fisica e' il gate del lift
  lateral_vel_penalty — lean copre la stabilita' dell'oggetto
  bi-kernel su reach  — singolo kernel basta
  bi-kernel su grasp  — grip() continuo basta
  tutti i gate binari — (grip>soglia).float() = gradiente zero
  tutti i prodotti    — lift*grip, transport*grip*sigmoid
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from agile.rl_env import mdp as agile_mdp
import isaaclab.envs.mdp as base_mdp

# ===========================================================================
# GEOMETRIA — invariata, gia' debuggata
# ===========================================================================
OBJ_HALF = (0.0473, 0.0473, 0.0267)
TIP_OFFSET = (0.033, 0.033, 0.029, 0.033, 0.001)
OBJ_OFF = (-0.0025, 0.0003, 0.0087)
WALL = 0.004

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
# PRIMITIVE GEOMETRICHE — invariate
# ===========================================================================
def _box_sdf_generic(local: torch.Tensor, half) -> torch.Tensor:
    d = local.abs() - torch.tensor(half, device=local.device)
    return torch.clamp(d, min=0.0).norm(dim=-1) + torch.clamp(d.amax(-1), max=0.0)


def _box_sdf(points_w: torch.Tensor, obj) -> torch.Tensor:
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
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    off = torch.tensor(TIP_OFFSET, device=env.device)
    return _box_sdf(tips, obj) - off


def grasp_center(env, robot) -> torch.Tensor:
    """Media di tutti e 5 i fingertip."""
    tips = robot.data.body_pos_w[:, fingertip_ids(env, robot), :]
    return tips.mean(dim=1)


def grasp_center_sdf(env, robot, obj) -> torch.Tensor:
    return _box_sdf(grasp_center(env, robot).unsqueeze(1), obj)[:, 0]


# ===========================================================================
# CONTATTO — invariato tranne grip()
# ===========================================================================
def _per_tip_force(env) -> list[torch.Tensor]:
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
    return _per_tip_force(env)


def contact_count(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1)
    return (f > force_threshold).float().sum(dim=1)


def contact_force_sum(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1)
    return torch.where(f > force_threshold, f, torch.zeros_like(f)).sum(dim=1)


def has_touched(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    return (f.float().sum(dim=1) >= 2).float()


def grip(env, f0: float = 2.0, thr: float = 0.25) -> torch.Tensor:
    """Qualita' di presa continua [0,1]: media di TUTTE e 5 le dita.

    f0=2.0: satura a 2.25N/dito. Con 5 dita e mu_d=0.4, il minimo per dito
    e' ~peso/(5*mu)=0.98N. f0=2.0 da' margine ~2x senza saturare troppo presto.
    """
    f = torch.stack(_per_tip_force(env), dim=1)
    g = torch.clamp((f - thr) / f0, 0.0, 1.0)
    return g.mean(dim=1)


# ===========================================================================
# TASK REWARDS — 6 termini, nessun gate, nessun prodotto
# ===========================================================================
def reach(env, beta: float = 4.0,
          object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """exp(-beta * sdf²). Singolo kernel, sufficiente per guidare la mano."""
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    d2 = grasp_center_sdf(env, robot, obj).pow(2)
    return torch.exp(-beta * d2)


def grasp(env, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """grip() diretto. Continuo [0,1], nessun gate, nessun prodotto."""
    return grip(env)


def lift(env, table_z, h_cap=0.15,
         object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """clamp(h / h_cap, 0, 1). NESSUN GATE.

    Se l'oggetto e' sul tavolo, h≈0, reward≈0. Se sale, qualcuno lo regge.
    La fisica e' il gate: non serve chiedere "stai stringendo?".
    """
    obj = env.scene[object_cfg.name]
    h = torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0, max=h_cap)
    return h / h_cap


D0 = 0.42


def place(env, container_pos, d0=D0,
          object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """1 - d/d0. Premia la vicinanza al target, sempre attivo.

    Nessun gate su grip o altezza. Se l'oggetto e' sul tavolo lontano dal
    target, place≈0.5 ma drag(-20) penalizza lo strisciamento: l'unico modo
    di aumentare place senza penalita' e' sollevare e trasportare.
    """
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    d = torch.norm(p - goal, dim=-1)
    return 1.0 - torch.clamp(d / d0, 0.0, 1.0)


def release(env, container_pos, radius: float = 0.15, force_cap: float = 6.0,
            object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """-||f_contatto|| quando l'oggetto e' sopra il contenitore."""
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near = (torch.norm(p[:, :2] - goal[:2], dim=-1) < radius).float()
    return -torch.clamp(contact_force_sum(env), max=force_cap) * near


def success(env, container_pos, z_in: float = Z_IN, radius: float = INNER_R,
            z_tol: float = 0.08, vel_tol: float = 0.05,
            force_threshold: float = 0.25,
            object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """Dentro il raggio, alla quota di riposo, rilasciato, fermo."""
    obj = env.scene[object_cfg.name]
    p = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    in_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    in_z = (p[:, 2] - z_in).abs() < z_tol
    released = contact_count(env, force_threshold) == 0
    settled = obj.data.root_lin_vel_w.norm(dim=-1) < vel_tol
    return (in_xy & in_z & released & settled).float()


# ===========================================================================
# PENALITA' DI PROCESSO — 2 termini
# ===========================================================================
def drag_penalty(env, table_z: float, max_height: float = 0.02,
                 object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """-||v_xy|| mentre l'oggetto e' sul tavolo."""
    obj = env.scene[object_cfg.name]
    on_table = (obj.data.root_pos_w[:, 2] - table_z < max_height).float()
    return obj.data.root_lin_vel_w[:, :2].norm(dim=-1) * on_table


def lean_penalty(env, container_pos, radius=INNER_R,
                 object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    """-(|roll|+|pitch|) fuori dal contenitore."""
    from isaaclab.utils.math import euler_xyz_from_quat
    obj = env.scene[object_cfg.name]
    r, p, _ = euler_xyz_from_quat(obj.data.root_quat_w)
    r = torch.atan2(torch.sin(r), torch.cos(r))
    p = torch.atan2(torch.sin(p), torch.cos(p))
    pos = obj.data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    outside = (torch.norm(pos[:, :2] - goal[:2], dim=-1) >= radius).float()
    return (r.abs() + p.abs()) * outside


# ===========================================================================
# RSI
# ===========================================================================
_RSI_MODE: dict[int, torch.Tensor] = {}


def rsi_mode(env) -> torch.Tensor:
    key = id(env)
    if key not in _RSI_MODE:
        _RSI_MODE[key] = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    return _RSI_MODE[key]


def reset_progress(env, env_ids):
    """Compatibilita': EventTerm mode='reset'. Noop in v26 (nessun stato telescopico)."""
    pass


# ===========================================================================
# METRICHE — weight 1e-3, solo trend TensorBoard. Invariate.
# ===========================================================================
def m_near(env, object_cfg=SceneEntityCfg("object"), thr: float = 0.02) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return ((tip_sdf(env, robot, obj) < thr).sum(dim=-1) >= 2).float()


def m_touch(env, min_contacts: float = 2.0) -> torch.Tensor:
    return (contact_count(env) >= min_contacts).float()


def m_thumb(env, force_threshold: float = 0.25) -> torch.Tensor:
    return (_per_tip_force(env)[_IDX_THUMB] > force_threshold).float()


def m_thumb_grasp(env, force_threshold: float = 0.25) -> torch.Tensor:
    f = torch.stack(_per_tip_force(env), dim=1) > force_threshold
    thumb = f[:, _IDX_THUMB].float()
    others = f[:, [i for i in range(f.shape[1]) if i != _IDX_THUMB]].float().sum(1)
    return thumb * (others >= 2.0).float()


def d_reach(env, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    return grasp_center_sdf(env, robot, obj).clamp(min=0.0)


def d_force(env, force_threshold: float = 0.25) -> torch.Tensor:
    return contact_force_sum(env, force_threshold)


def d_lift_h(env, table_z, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    return torch.clamp(obj.data.root_pos_w[:, 2] - table_z, min=0.0)


def d_place_xy(env, container_pos, object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    return torch.norm(p[:, :2] - goal[:2], dim=-1)


def m_release(env, container_pos, radius: float = INNER_R,
              force_threshold: float = 0.25,
              object_cfg=SceneEntityCfg("object")) -> torch.Tensor:
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    goal = torch.tensor(container_pos, device=env.device)
    near_xy = torch.norm(p[:, :2] - goal[:2], dim=-1) < radius
    released = contact_count(env, force_threshold) == 0
    return (near_xy & released).float()


def m_lift(env, table_z, thr: float = 0.21, object_cfg=SceneEntityCfg("object")):
    return (
        env.scene[object_cfg.name].data.root_pos_w[:, 2] > table_z + thr
    ).float()


def m_place(env, container_pos, z_in=Z_IN, radius=INNER_R,
            object_cfg=SceneEntityCfg("object")):
    return success(env, container_pos, z_in, radius, object_cfg=object_cfg)


def m_place_scratch(env, container_pos, z_in=Z_IN, radius=INNER_R,
                    object_cfg=SceneEntityCfg("object")):
    s = success(env, container_pos, z_in, radius, object_cfg=object_cfg)
    return s * (rsi_mode(env) == 0).float()


def m_success_terminal(env, container_pos, z_in=Z_IN, radius=INNER_R,
                       object_cfg=SceneEntityCfg("object")):
    last = (env.episode_length_buf >= env.max_episode_length - 1).float()
    return (
        success(env, container_pos, z_in, radius, object_cfg=object_cfg)
        * last
        * env.max_episode_length
    )


# ===========================================================================
# CRITIC OBS — privileged, massa e attrito randomizzati
# ===========================================================================
def object_mass_obs(env, object_cfg=SceneEntityCfg("object")):
    obj = env.scene[object_cfg.name]
    return obj.root_physx_view.get_masses().sum(dim=-1, keepdim=True).to(env.device)


def object_friction_obs(env, object_cfg=SceneEntityCfg("object")):
    obj = env.scene[object_cfg.name]
    mats = obj.root_physx_view.get_material_properties().to(env.device)
    return mats.reshape(env.num_envs, -1)


# ===========================================================================
# REGOLARIZZAZIONE — invariata, gia' stabile
# ===========================================================================
def joint_vel_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=200.0):
    return torch.clamp(base_mdp.joint_vel_l2(env, asset_cfg=asset_cfg), max=max_val)


def torque_limits_safe(env, robot_cfg=SceneEntityCfg("robot"), max_val: float = 50.0,
                       soft_limit_factor: float = 0.9) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    ids = robot_cfg.joint_ids
    torques = robot.data.applied_torque[:, ids]
    limits = robot.root_physx_view.get_dof_max_forces()[:, ids].to(torques.device)
    excess = (torques.abs() - limits * soft_limit_factor).clip(min=0.0)
    return torch.clamp(excess.sum(dim=1), max=max_val)


def action_rate_l2_safe(env, max_val=100.0):
    return torch.clamp(agile_mdp.action_rate_l2(env), max=max_val)


def joint_acc_l2_safe(env, asset_cfg=SceneEntityCfg("robot"), max_val=1.0e6):
    return torch.clamp(base_mdp.joint_acc_l2(env, asset_cfg=asset_cfg), max=max_val)


def joint_vel_exploded(env, max_vel: float = 50.0) -> torch.Tensor:
    return (env.scene["robot"].data.joint_vel.abs() > max_vel).any(dim=-1)