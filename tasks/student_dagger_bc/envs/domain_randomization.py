"""
domain_randomization.py — DR di rendering, set minimo VIRAL Fig. 13 (M + D + E).

Gruppi implementati:
  M  material randomization (robot / floor / table / object)      -20% SR se assente
  D  dome light (intensity, yaw, texture HDRI)                    -15% SR se assente
  E  camera extrinsics                                            -10% SR se assente
     -> E vive in `camera_events.py`, non qui.

NON incluso di proposito nella baseline (§6.2): geometria del tavolo (fissa nel
nostro setup desktop). Mass/friction dell'oggetto restano quelle del teacher —
NON vanno rimosse: il teacher v30 e' stato addestrato CON quelle randomizzazioni
attive, quindi mantenerle e' la scelta che preserva la distribuzione, non quella
che la rompe. (Il caveat del documento §6.2 vale per randomizzazioni ASSENTI nel
teacher, non per queste.)

NOTA API: la randomizzazione della dome light passa da `isaacsim.core.utils.prims`
e non da un import diretto di `pxr` (indisponibile fuori dallo Script Editor in
questo stack). Va verificata una volta su Isaac Lab 2.3.2: e' l'unico punto del
package che tocca attributi USD.

NOTA BUG ISAACLAB (verificato su 2.3.2): `randomize_visual_texture_material` e'
una `ManagerTermBase` (classe astratta, non funzione). L'EventManager la
auto-istanzia (cfg=, env=) SOLO se il termine e' registrato con mode="prestartup"
(isaaclab/managers/event_manager.py, ramo `inspect.isclass(term_cfg.func) and
term_cfg.mode == "prestartup"`). Con mode="reset" (quello che ci serve: vogliamo
ricampionare la texture ad OGNI reset, non una volta sola all'avvio) l'EventManager
prova a chiamare la classe grezza come fosse una funzione -> TypeError su __init__.
Il mode="prestartup" inoltre richiede replicate_physics=False in InteractiveSceneCfg
(vincolo hard della classe stessa, non aggirabile: senza fisica per-env separata la
randomizzazione texture per-env sarebbe fisicamente incoerente).
Fix: `_texture_randomize_wrapper` sotto e' una funzione (non una classe), quindi
l'EventManager la tratta come termine normale in QUALSIASI mode. Al primo reset
istanzia lazy la classe vera (stesso identico __init__ che il ramo prestartup
avrebbe chiamato), la cachea per (env, event_name), e da li' in poi delega a
__call__ ad ogni reset successivo — ricampionamento per-env preservato, nessuna
modifica a IsaacLab/AGILE core, nessun impatto su replicate_physics per la scena
(resta gestito separatamente in pickplace_student_env_cfg.py).
"""

from __future__ import annotations

import math

import torch

# HDRI del catalogo Isaac. VIRAL Tab. 7: {indoor, clear, cloudy, night, studio}.
DOME_TEXTURES: tuple[str, ...] = (
    "{NUCLEUS}/NVIDIA/Assets/Skies/Indoor/ZetoCG_com_WarehouseInterior2b.hdr",
    "{NUCLEUS}/NVIDIA/Assets/Skies/Clear/evening_road_01_4k.hdr",
    "{NUCLEUS}/NVIDIA/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
    "{NUCLEUS}/NVIDIA/Assets/Skies/Night/kloppenheim_02_4k.hdr",
    "{NUCLEUS}/NVIDIA/Assets/Skies/Studio/studio_small_05_4k.hdr",
)

DOME_INTENSITY_RANGE: tuple[float, float] = (800.0, 2000.0)
DOME_YAW_RANGE: tuple[float, float] = (-math.pi, math.pi)

# VIRAL Tab. 7: roughness / metallic / specular ~ U(0, 0.8) ciascuno
MATERIAL_RANGE: tuple[float, float] = (0.0, 0.8)


def _resolve_textures() -> list[str]:
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    return [t.replace("{NUCLEUS}", ISAAC_NUCLEUS_DIR.rsplit("/Isaac", 1)[0]) for t in DOME_TEXTURES]


_dome_light_call_counter = {"n": 0}


def randomize_dome_light(
    env, env_ids, light_prim: str = "/World/light",
    intensity_range: tuple[float, float] = DOME_INTENSITY_RANGE,
    randomize_texture: bool = True,
    every_n_calls: int = 50,
):
    """EventTerm mode='reset', ora via omni.replicator.core — coerente col resto
    della DR (randomize_visual_texture_material e' gia' Replicator-backed).

    NOTA PERFORMANCE (2026-08-27): la funzione ignora env_ids e ricompila
    l'intero grafo Replicator per un'unica luce globale ad OGNI chiamata, non
    una volta per iterazione — costo pagato molto piu' spesso del necessario
    con molti env paralleli. Throttle: aggiorna solo ogni `every_n_calls`
    chiamate. Diversita' di illuminazione nel training preservata (cambia
    comunque periodicamente), costo tagliato di un fattore ~every_n_calls.
    """
    _dome_light_call_counter["n"] += 1
    if _dome_light_call_counter["n"] % every_n_calls != 0:
        return

    import omni.replicator.core as rep

    lights = rep.get.prims(path_pattern=light_prim)
    with lights:
        rep.modify.attribute("inputs:intensity", rep.distribution.uniform(*intensity_range))
        if randomize_texture:
            rep.modify.attribute("inputs:texture:file", rep.distribution.choice(_resolve_textures()))
        rep.modify.pose(
            rotation=rep.distribution.uniform((0, 0, -180), (0, 0, 180)),
        )


# ---------------------------------------------------------------------------
# Wrapper per bypassare il vincolo mode="prestartup"-only dell'EventManager
# (vedi NOTA BUG ISAACLAB in cima al file).
# ---------------------------------------------------------------------------
_texture_rand_instances: dict[tuple[int, str], object] = {}


def _texture_randomize_wrapper(
    env,
    env_ids,
    event_name: str,
    asset_cfg,
    texture_paths: list[str],
    texture_rotation: tuple[float, float] = (0.0, 0.0),
):
    """Istanzia randomize_visual_texture_material lazy al primo reset (cache
    per env+event_name), poi delega a __call__ su ogni reset successivo.
    Funzione, non classe: l'EventManager la tratta come termine normale anche
    con mode="reset", niente istanziazione automatica bloccata sul prestartup."""
    from isaaclab.envs.mdp import events as mdp_events
    from isaaclab.managers import EventTermCfg as EventTerm

    key = (id(env), event_name)
    if key not in _texture_rand_instances:
        fake_cfg = EventTerm(
            func=mdp_events.randomize_visual_texture_material,
            mode="reset",
            params={
                "asset_cfg": asset_cfg,
                "texture_paths": texture_paths,
                "event_name": event_name,
                "texture_rotation": texture_rotation,
            },
        )
        _texture_rand_instances[key] = mdp_events.randomize_visual_texture_material(
            cfg=fake_cfg, env=env
        )

    instance = _texture_rand_instances[key]
    return instance(
        env, env_ids,
        event_name=event_name,
        asset_cfg=asset_cfg,
        texture_paths=texture_paths,
        texture_rotation=texture_rotation,
    )


def make_material_randomization_terms(asset_names: tuple[str, ...] = ("robot", "object")):
    """Costruisce i termini di randomizzazione materiale con l'API IsaacLab.

    Ritorna un dict {nome_termine: EventTerm} da innestare nell'EventCfg.
    Richiede `--enable_cameras` (i termini passano da Replicator).
    Richiede scene.replicate_physics = False (impostato in
    pickplace_student_env_cfg.py, non qui — vincolo hard di
    randomize_visual_texture_material.__init__, non di questo wrapper).
    """
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    texture_root = f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns"
    terms: dict = {}
    for name in asset_names:
        terms[f"randomize_texture_{name}"] = EventTerm(
            func=_texture_randomize_wrapper,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(name),
                "texture_paths": [
                    f"{texture_root}/nv_asphalt_yellow_weathered.jpg",
                    f"{texture_root}/nv_tile_hexagonal_green_white.jpg",
                    f"{texture_root}/nv_rubber_woven_charcoal.jpg",
                    f"{texture_root}/nv_wood_siding_weathered_green.jpg",
                    f"{texture_root}/nv_brick_reclaimed.jpg",
                ],
                "event_name": f"rep_texture_{name}",
                "texture_rotation": (0.0, math.pi / 2.0),
            },
        )
    return terms