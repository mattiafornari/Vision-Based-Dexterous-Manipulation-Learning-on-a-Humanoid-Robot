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


def randomize_dome_light(
    env, env_ids, light_prim: str = "/World/light",
    intensity_range: tuple[float, float] = DOME_INTENSITY_RANGE,
    randomize_texture: bool = True,
):
    """EventTerm mode='reset', ora via omni.replicator.core — coerente col resto
    della DR (randomize_visual_texture_material e' gia' Replicator-backed).
    Prima usava Set() diretto sull'attributo USD: funzionava ma bypassava
    Replicator, incoerente col resto della pipeline."""
    import omni.replicator.core as rep

    lights = rep.get.prims(path_pattern=light_prim)
    with lights:
        rep.modify.attribute("inputs:intensity", rep.distribution.uniform(*intensity_range))
        if randomize_texture:
            rep.modify.attribute("inputs:texture:file", rep.distribution.choice(_resolve_textures()))
        rep.modify.pose(
            rotation=rep.distribution.uniform((0, 0, -180), (0, 0, 180)),
        )


def make_material_randomization_terms(asset_names: tuple[str, ...] = ("robot", "object")):
    """Costruisce i termini di randomizzazione materiale con l'API IsaacLab.

    Ritorna un dict {nome_termine: EventTerm} da innestare nell'EventCfg.
    Richiede `--enable_cameras` (i termini passano da Replicator).
    """
    from isaaclab.envs.mdp import events as mdp_events
    from isaaclab.managers import EventTermCfg as EventTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    texture_root = f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Patterns"
    terms: dict = {}
    for name in asset_names:
        terms[f"randomize_texture_{name}"] = EventTerm(
            func=mdp_events.randomize_visual_texture_material,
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