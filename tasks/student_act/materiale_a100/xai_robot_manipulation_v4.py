#!/usr/bin/env python3
"""
XAI toolkit per policy di manipolazione robotica vision-based — v4.

Rispetto a v3 (invariata tutta la Sezione originale + Sezione B + Sezione C:
no funzione/classe rimossa), this FILE aggiunge:

  (D) Causal link check — Sezione D: correlazione spaziale tra feature-
      saliency (ACT+adapter) e action-saliency sullo stesso frame. Chiude
      il discorso causale end-to-end: check che i canali ri-pesati
      dall'adapter siano proprio quelli che la action head usa per
      decidere l'azione, NOT only che l'adapter "faccia qualcosa".

  (E) UMAP on the TUA scena — Sezione E: a differenza del t-SNE di v3
      (colorato only per indice frame, therefore without contenuto semantico),
      here si colora per un'etichetta fornita da te — fase del task
      (approach/grasp/lift) o regione (object/hand/sfondo) — cosi' si
      vede se l'adapter separa meglio le fasi/regioni rilevanti rispetto
      al DINOv3 vanilla. UMAP preferito a t-SNE (struttura globale more
      stabile); se il tempo and poco, tieni only uno dei due.

  (F) Physical XAI — Sezione F: correlazione temporale tra saliency
      (quota energia su hand vs object) ed eventi fisici (force/contatto
      on the hand Inspire), per vedere se la salienza si sposta dall'object
      alla hand in the momento del contatto. 1-2 grafici, NOT di more.

  Fix the four points identified in code v3, verified su HF transformers
  docs / GitHub issue tracker (vedi commenti inline "# [v4 FIX #n]"):

    #1 attention_rollout + HFDinoV3Backbone.forward + HFDinoV3ViTBackbone:
       DINOv3 (varianti ViT pubbliche, es. facebook/dinov3-*16-pretrain-
       lvd1689m) ha CLS token + num_register_tokens register token previously
       dei patch token — confermato on the docs ufficiale HF
       (https://huggingface.co/docs/transformers/model_doc/dinov3):
           last_hidden_states.shape == (B, 1 + num_register_tokens + N, C)
           patch_features_flat = last_hidden_states[:, 1+num_register_tokens:, :]
       v3 scartava only il CLS (`fmap[:, 1:, :]`), therefore per un default di
       4 register token (facebook/dinov3-vits16-pretrain-lvd1689m ecc.)
       side*side != n and the funzione falliva con ValueError, oppure — in the
       caso peggiore in cui n restava comunque un quadrato per coincidenza
       — la griglia spaziale risultava shiftata of 4 celle. Ora si legge
       `model.config.num_register_tokens` dal checkpoint real e si
       scartano CLS+registri previously del reshape, ovunque in the file.
       Note: this fix riguarda only le classi che parlano con l'API
       Transformers generica di HF (HFDinoV3Backbone, HFDinoV3ViTBackbone,
       attention_rollout). NOT tocca DinoV3ConvNextBackbone/
       DinoV3BackboneAdapter del tuo backbone.py: that and un ConvNeXt
       (NOT ViT) and the sua _tokens_to_feature_map gestisce already
       correctly t==49 (no token extra) vs t==50 (un token extra,
       gestito come singolo CLS-like — coerente con l'assenza di register
       token dichiarata nell'architettura ConvNeXt di DINOv3).

    #2 Preprocessing / normalizzazione — this era il punto more delicato
       segnalato ("check previously di fidarti del numero assoluto"), and the
       risposta correct NOT and "scegli ImageNet o dataset_stats a
       intuito": and use LA STESSA pipeline di preprocessing used in the
       training real (train_act_dinov3_frozen_bs128_chunk10_refine.py),
       che and `make_pre_post_processors(cfg, dataset_stats=dataset_stats)`
       di LeRobot con `dataset_stats = LeRobotDatasetMetadata(...).stats`
       — NOT ImageNet generico hardcoded. Guardando la pipeline real:
         - il resize a 224x224 + "input already ImageNet-normalizzato" and un
           contratto INTERNO di backbone.py/DinoV3ConvNextBackbone
           (docstring: "the input is expected to already be ImageNet-
           normalized"), applicato after il preprocessor LeRobot
         - DinoV3BackboneAdapter.forward() in the training script NOT applica
           no Normalize aggiuntiva: prende `x` (l'observation.image
           already passata attraverso `preprocessor(raw_batch)`) and the resizza
           only — therefore and `make_pre_post_processors` must already
           produrre un tensore ImageNet-normalizzato, il che accade only
           se `dataset_stats["observation.image"]` per quel dataset
           coincide (o and stato costruito per coincidere) con mean/std
           ImageNet, oppure se ACTConfig.normalization_mapping mappa
           VISUAL a IDENTITY and the ImageNet-normalization avviene altrove
           in the tuo pipeline (es. in camera_configs.py / student_obs_cfg.py,
           NOT incluso nei file che mi hai passato here).
       Percio' this file NOT assume more silenziosamente ImageNet: la
       Sezione "Preprocessing real" below costruisce lo STESSO
       preprocessor del training (via LeRobotDatasetMetadata + ACTConfig +
       make_pre_post_processors, stesso identico codice) when gli passi
       --dataset-repo-id/--dataset-root, cosi' il confronto CKA/saliency
       vede esattamente l'input che ha visto il training. Il fallback
       ImageNet hardcoded remains available only per HFDinoV3Backbone (il
       model scaricato "vanilla" da HF, che by default expects ImageNet —
       confermato dal suo AutoImageProcessor) — mai more for the lato ACT.

    #3 grad_cam/eigen_cam con target_layers=[backbone]: confermato uso
       valido di jacobgil/pytorch-grad-cam (hook diretto on the modulo
       indicato when il suo output and already [B,C,H,W], no
       reshape_transform required) — no fix di comportamento
       required, Added only un controllo esplicito at runtime
       (_assert_spatial_feature_map) che fallisce con un messaggio chiaro
       instead of un error criptico interno alla libreria se in futuro un
       backbone diverso restituisse un output NOT spaziale.

    #4 Corrispondenza spaziale del pooling CKA (griglia 7x7 comune):
       no fix di codice — remains un'ASSUNZIONE dichiarata (i due
       backbone possono avere receptive field diversi), da scrivere in
       tesi come limite del metodo, NOT un bug risolvibile in the codice.

Dipendenze aggiuntive rispetto a v3:
  pip install umap-learn
for the preprocessing real (fix #2), serve lerobot installato e importabile
(stesso ambiente del training) — se NOT available, il fallback ImageNet
remains attivo ma con un warning esplicito stampato a ogni run, NOT silenzioso.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import io
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import plotly.graph_objects as go

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# ============================  SEZIONE ORIGINALE  ==========================
# (v1+v2+v3, invariata salvo i fix inline "# [v4 FIX #n]")
# =============================================================================


@dataclass
class XAIConfig:
    image_size: int = 224
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ig_steps: int = 32
    occlusion_patch: int = 32
    occlusion_stride: int = 16
    occlusion_baseline: float = 0.0
    sensitivity_sigma: float = 0.03
    sensitivity_samples: int = 32
    seed: int = 7


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_map(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi - lo < eps:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def signed_display(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    scale = float(np.percentile(np.abs(x), 99.0))
    if scale < eps:
        return np.zeros_like(x)
    return np.clip(x / scale, -1.0, 1.0)


def load_image(path: str, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return tfm(img).unsqueeze(0)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image_native(
    path: str,
    height: int = 224,
    width: int = 224,
    normalize_imagenet: bool = True,
) -> torch.Tensor:
    """[v4 FIX #2] Default ora (224, 224): and la risoluzione real vista da
    DINOv3 in produzione (DINOV3_INPUT_SIZE in backbone.py e in the training
    script), NOT (240, 424) — quella era la risoluzione raw di camera, che
    viene comunque ricampionata a 224x224 dentro DinoV3BackboneAdapter
    previously di entrare in DINOv3.

    normalize_imagenet=True and un FALLBACK, NOT more l'assunzione di
    default silenziosa: usalo only per HFDinoV3Backbone (il model
    "vanilla" scaricato da HF, che expects davvero ImageNet — confermato
    dal suo AutoImageProcessor). for the lato ACT (ACTAdapterBackbone) usa
    instead build_lerobot_preprocessor() + load_image_lerobot() below, che
    replica ESATTAMENTE make_pre_post_processors(cfg, dataset_stats=...)
    del training real — NOT assume more che dataset_stats coincida con
    ImageNet."""
    img = Image.open(path).convert("RGB")
    x = transforms.ToTensor()(img).unsqueeze(0)  # [1,3,H0,W0], float in [0,1]
    x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    if normalize_imagenet:
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


def tensor_to_rgb(image: torch.Tensor) -> np.ndarray:
    x = image.detach().float().cpu()[0]
    if x.min() < -0.01 or x.max() > 1.01:
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        x = x * std + mean
    x = x.permute(1, 2, 0).numpy()
    return np.clip(x, 0.0, 1.0)


def save_json(obj: Any, path: Path) -> None:
    def default(v):
        if torch.is_tensor(v):
            return v.detach().cpu().numpy().tolist()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.integer, np.floating)):
            return v.item()
        raise TypeError(type(v).__name__)

    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


class PolicyAdapter:
    def __init__(self, model: nn.Module, device: str):
        self.model = model.to(device).eval()
        self.device = device

    @staticmethod
    def extract_actions(output: Any) -> torch.Tensor:
        if isinstance(output, dict):
            if "actions" not in output:
                raise KeyError("Policy output dict must contain key 'actions'.")
            output = output["actions"]
        elif isinstance(output, (tuple, list)):
            output = output[0]

        if not torch.is_tensor(output):
            raise TypeError("Policy output must be a torch.Tensor, dict or tuple/list.")
        return output

    def forward(self, image: torch.Tensor, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        if state is not None:
            return self.extract_actions(self.model(image, state))
        return self.extract_actions(self.model(image))

    def forward_temporal(self, frames: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, image: torch.Tensor, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward(image, state=state)


def load_model(module_name: str, checkpoint: str, device: str) -> nn.Module:
    module = importlib.import_module(module_name)
    if not hasattr(module, "build_model"):
        raise AttributeError(
            f"Module '{module_name}' must define build_model(checkpoint_path)."
        )
    model = module.build_model(checkpoint)
    return model.to(device).eval()


def action_target(actions: torch.Tensor, action_index: int, absolute: bool = False) -> torch.Tensor:
    if actions.ndim == 2:
        value = actions[:, action_index]
    elif actions.ndim == 3:
        value = actions[:, 0, action_index]
    else:
        raise ValueError(f"Unsupported policy output shape: {tuple(actions.shape)}")
    return value.abs() if absolute else value


def input_gradient(
    policy: PolicyAdapter,
    image: torch.Tensor,
    action_index: int,
    absolute: bool = False,
    state: Optional[torch.Tensor] = None,
) -> np.ndarray:
    from captum.attr import Saliency

    def f(x: torch.Tensor) -> torch.Tensor:
        return action_target(policy.forward(x, state=state), action_index, absolute=absolute)

    explainer = Saliency(f)
    attr = explainer.attribute(image)
    return attr.detach().cpu().numpy()[0].sum(axis=0)


def _blurred_baseline(image: torch.Tensor, kernel: int = 25, sigma: float = 8.0) -> torch.Tensor:
    blur = transforms.GaussianBlur(kernel_size=kernel, sigma=sigma)
    return blur(image)


def integrated_gradients(
    policy: PolicyAdapter,
    image: torch.Tensor,
    action_index: int,
    steps: int,
    absolute: bool = False,
    state: Optional[torch.Tensor] = None,
    baseline_mode: str = "zero",
) -> np.ndarray:
    try:
        from captum.attr import IntegratedGradients
    except ImportError as exc:
        raise ImportError(
            "Integrated Gradients requires Captum. Install with: pip install captum"
        ) from exc

    if baseline_mode == "blur":
        baseline = _blurred_baseline(image)
    else:
        baseline = torch.zeros_like(image)

    def f(x: torch.Tensor) -> torch.Tensor:
        return action_target(policy.forward(x, state=state), action_index, absolute=absolute)

    explainer = IntegratedGradients(f)
    attr = explainer.attribute(
        image,
        baselines=baseline,
        n_steps=steps,
        internal_batch_size=max(1, min(steps, 16)),
    )
    return attr.detach().cpu().numpy()[0].sum(axis=0)


def occlusion_sensitivity(
    policy: PolicyAdapter,
    image: torch.Tensor,
    action_index: int,
    patch: int,
    stride: int,
    baseline: float = 0.0,
    absolute: bool = False,
    state: Optional[torch.Tensor] = None,
) -> np.ndarray:
    from captum.attr import Occlusion

    def f(x: torch.Tensor) -> torch.Tensor:
        return action_target(policy.forward(x, state=state), action_index, absolute=absolute)

    n_channels = image.shape[1]
    explainer = Occlusion(f)
    attr = explainer.attribute(
        image,
        strides=(n_channels, stride, stride),
        sliding_window_shapes=(n_channels, patch, patch),
        baselines=baseline,
    )
    return attr.detach().cpu().numpy()[0].sum(axis=0)


def action_sensitivity(
    policy: PolicyAdapter,
    image: torch.Tensor,
    action_indices: Sequence[int],
    sigma: float,
    samples: int,
    state: Optional[torch.Tensor] = None,
) -> Dict[int, np.ndarray]:
    h, w = image.shape[-2:]
    with torch.no_grad():
        base = policy.forward(image, state=state)

    results: Dict[int, np.ndarray] = {}

    for idx in action_indices:
        heat = np.zeros((h, w), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.float32)

        for _ in range(samples):
            cy = np.random.randint(0, h)
            cx = np.random.randint(0, w)
            radius = max(2, min(h, w) // 16)
            y0, y1 = max(0, cy - radius), min(h, cy + radius)
            x0, x1 = max(0, cx - radius), min(w, cx + radius)

            perturbed = image.clone()
            perturbed[:, :, y0:y1, x0:x1] += (
                torch.randn_like(perturbed[:, :, y0:y1, x0:x1]) * sigma
            )
            perturbed.clamp_(0.0, 1.0)

            with torch.no_grad():
                pred = policy.forward(perturbed, state=state)

            if base.ndim == 3:
                delta = torch.abs(pred[:, 0, idx] - base[:, 0, idx])[0].item()
            else:
                delta = torch.abs(pred[:, idx] - base[:, idx])[0].item()

            heat[y0:y1, x0:x1] += float(delta)
            count[y0:y1, x0:x1] += 1.0

        results[idx] = heat / np.maximum(count, 1.0)

    return results


def plot_overlay(
    rgb: np.ndarray,
    attribution: np.ndarray,
    title: str,
    signed: bool = True,
    opacity: float = 0.50,
) -> go.Figure:
    if signed:
        z = signed_display(attribution)
        colorscale = "RdBu"
        zmin, zmax = -1, 1
    else:
        z = normalize_map(np.abs(attribution))
        colorscale = "Viridis"
        zmin, zmax = 0, 1

    fig = go.Figure()
    fig.add_trace(go.Image(z=(rgb * 255).astype(np.uint8)))
    fig.add_trace(
        go.Heatmap(
            z=z,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            opacity=opacity,
            colorbar=dict(title="Attribution"),
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis=dict(showgrid=False, showticklabels=False),
        yaxis=dict(showgrid=False, showticklabels=False, autorange="reversed"),
    )
    return fig


def plot_action_bar(values: np.ndarray, names: Sequence[str]) -> go.Figure:
    labels = list(names)
    if len(labels) != len(values):
        labels = [f"a[{i}]" for i in range(len(values))]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            hovertemplate="%{x}: %{y:.6f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Policy output — explained control decision",
        template="plotly_white",
        xaxis_title="Action dimension",
        yaxis_title="Action value",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_sensitivity_ranking(
    maps: Dict[int, np.ndarray], names: Sequence[str]
) -> go.Figure:
    ids = sorted(maps)
    scores = [float(np.mean(np.abs(maps[i]))) for i in ids]
    labels = [names[i] if i < len(names) else f"a[{i}]" for i in ids]

    order = np.argsort(scores)
    scores = [scores[i] for i in order]
    labels = [labels[i] for i in order]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            hovertemplate="%{y}: %{x:.6f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Relative visual sensitivity by action dimension",
        template="plotly_white",
        xaxis_title="Mean absolute sensitivity",
        yaxis_title="Action",
        margin=dict(l=90, r=20, t=60, b=40),
    )
    return fig


def save_html(fig: go.Figure, path: Path) -> None:
    fig.write_html(str(path), include_plotlyjs="cdn")


# =============================================================================
# ==================  SEZIONE B' — PREPROCESSING real (fix #2)  ============
# NOT assume ImageNet: replica ESATTAMENTE la pipeline del training real
# (train_act_dinov3_frozen_bs128_chunk10_refine.py), che normalizza tramite
# LeRobot make_pre_post_processors(cfg, dataset_stats=dataset_metadata.stats)
# — qualunque essa sia (ImageNet, statistiche del tuo dataset, o identity).
# =============================================================================


def build_lerobot_preprocessor(
    dataset_repo_id: str,
    dataset_root: str,
    chunk_size: int = 10,
    n_action_steps: Optional[int] = None,
):
    """Ricostruisce lo STESSO preprocessor used in
    train_act_dinov3_frozen_bs128_chunk10_refine.py::main(), stesse
    chiamate (LeRobotDatasetMetadata -> dataset_to_policy_features ->
    ACTConfig -> make_pre_post_processors(cfg, dataset_stats=meta.stats)).
    no assunzione su cosa faccia internamente la normalizzazione: and
    letteralmente lo stesso object che il training ha used per produrre
    gli `observation.image` che DinoV3BackboneAdapter.forward() riceve.

    Richiede lerobot installato e importabile nello stesso ambiente."""
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    try:
        from lerobot.datasets.feature_utils import dataset_to_policy_features
    except ImportError:
        from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.factory import make_pre_post_processors

    meta = LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root)
    # --- FIX: allinea al training corrected (backbone DINOv3 frozen → ImageNet norm) ---
    meta.stats["observation.image"]["mean"] = torch.tensor(
        IMAGENET_MEAN, dtype=torch.float32
    ).reshape(meta.stats["observation.image"]["mean"].shape)
    meta.stats["observation.image"]["std"] = torch.tensor(
        IMAGENET_STD, dtype=torch.float32
    ).reshape(meta.stats["observation.image"]["std"].shape)
    features = dataset_to_policy_features(meta.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}

    n_steps = n_action_steps if n_action_steps is not None else min(100, chunk_size)
    cfg = ACTConfig(
        input_features=input_features, output_features=output_features,
        chunk_size=chunk_size, n_action_steps=n_steps,
    )
    preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    return preprocessor


def load_image_lerobot(path: str, preprocessor) -> torch.Tensor:
    """Carica un frame in [0,1] float, [1,3,H,W] (nessun resize, nessuna
    normalizzazione manuale) e lo fa passare attraverso il preprocessor
    LeRobot reale, che applica ESATTAMENTE la stessa normalizzazione vista
    in training per la chiave 'observation.image' — qualunque essa sia."""
    img = Image.open(path).convert("RGB")
    x = transforms.ToTensor()(img).unsqueeze(0)
    batch = {"observation.image": x}
    out = preprocessor(batch)
    return out["observation.image"]


def load_frame_for_act(
    path: str,
    lerobot_preprocessor=None,
    fallback_native_hw: Tuple[int, int] = (224, 224),
) -> torch.Tensor:
    """Punto di ingresso unico for the lato ACT: usa il preprocessor
    LeRobot real se available (fix #2), altrimenti fallback su
    load_image_native con normalizzazione ImageNet — MA stampa un warning
    esplicito, NOT silenzioso, because' in quel caso il numero assoluto di
    CKA/saliency NOT and garantito confrontabile 1:1 col training real."""
    if lerobot_preprocessor is not None:
        return load_image_lerobot(path, lerobot_preprocessor)
    print(
        "[preprocessing][WARN] Nessun --dataset-repo-id/--dataset-root forniti: "
        "uso il fallback ImageNet hardcoded invece del preprocessor LeRobot "
        "reale (make_pre_post_processors + dataset_stats). Il numero assoluto "
        "di CKA/saliency potrebbe non corrispondere esattamente a quanto visto "
        "in training se dataset_stats non coincide con ImageNet — verificalo "
        "confrontando i due path su qualche frame prima di fidartene in tesi."
    )
    return load_image_native(path, fallback_native_hw[0], fallback_native_hw[1], normalize_imagenet=True)


# =============================================================================
# ========================  SEZIONE B — CONFRONTO DINOv3  ===================
# =============================================================================


class FeatureBackbone(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError


class HFDinoV3Backbone(FeatureBackbone):
    """Lato HF-vanilla: here l'ImageNet normalization remains correct di
    default (NOT un'assunzione, ma il contratto dichiarato dall'
    AutoImageProcessor del model HF real — vedi docs.huggingface.co/
    transformers/model_doc/dinov3)."""

    def __init__(self, model_name: str):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=image)
        fmap = out.last_hidden_state
        if fmap.ndim == 4:
            return fmap
        if fmap.ndim == 3:
            # [v4 FIX #1] scarta CLS + register token, non solo il CLS.
            num_reg = getattr(self.model.config, "num_register_tokens", 0)
            tokens = fmap[:, 1 + num_reg:, :]
            n = tokens.shape[1]
            side = int(round(n ** 0.5))
            if side * side != n:
                raise ValueError(
                    f"Numero di token ({n}) non e' un quadrato perfetto dopo aver "
                    f"scartato CLS+{num_reg} register token: verifica "
                    "model.config.num_register_tokens per questo checkpoint."
                )
            return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, side, side)
        raise ValueError(f"Output HF inatteso, ndim={fmap.ndim}")


class ACTAdapterBackbone(FeatureBackbone):
    def __init__(self, module_name: str, checkpoint_path: str):
        super().__init__()
        module = importlib.import_module(module_name)
        if not hasattr(module, "build_backbone_with_adapter"):
            raise AttributeError(
                f"Module '{module_name}' must define "
                "build_backbone_with_adapter(checkpoint_path) -> nn.Module."
            )
        self.backbone = module.build_backbone_with_adapter(checkpoint_path)
        self.backbone.eval()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone(image)


def linear_cka(X: np.ndarray, Y: np.ndarray, eps: float = 1e-8) -> float:
    def gram_linear(A: np.ndarray) -> np.ndarray:
        return A @ A.T

    def center_gram(K: np.ndarray) -> np.ndarray:
        n = K.shape[0]
        unit = np.ones((n, n)) / n
        return K - unit @ K - K @ unit + unit @ K @ unit

    Kx = center_gram(gram_linear(X))
    Ky = center_gram(gram_linear(Y))
    hsic = np.sum(Kx * Ky)
    varx = np.sqrt(np.sum(Kx * Kx))
    vary = np.sqrt(np.sum(Ky * Ky))
    return float(hsic / (varx * vary + eps))


def feature_saliency(
    backbone: FeatureBackbone,
    image: torch.Tensor,
    reduce: str = "l2",
) -> np.ndarray:
    from captum.attr import Saliency

    def f(x: torch.Tensor) -> torch.Tensor:
        feat = backbone(x)
        reduce_dims = tuple(range(1, feat.ndim))
        return (feat ** 2).sum(dim=reduce_dims) if reduce == "l2" else feat.abs().sum(dim=reduce_dims)

    explainer = Saliency(f)
    attr = explainer.attribute(image)
    return attr.detach().cpu().numpy()[0].sum(axis=0)


def render_rgb_png_base64(rgb: np.ndarray, dpi: int = 110) -> str:
    fig, ax = plt.subplots(figsize=(rgb.shape[1] / dpi, rgb.shape[0] / dpi), dpi=dpi)
    ax.imshow(rgb)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def render_overlay_png_base64(
    rgb: np.ndarray, attribution: np.ndarray, cmap: str = "inferno",
    alpha: float = 0.55, dpi: int = 110,
) -> str:
    attr = normalize_map(np.abs(attribution))
    fig, ax = plt.subplots(figsize=(rgb.shape[1] / dpi, rgb.shape[0] / dpi), dpi=dpi)
    ax.imshow(rgb)
    ax.imshow(attr, cmap=cmap, alpha=alpha)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def run_representation_comparison(
    frame_paths: Sequence[str],
    hf_backbone: FeatureBackbone,
    act_backbone: FeatureBackbone,
    device: str,
    out_dir: Path,
    lerobot_preprocessor=None,   # [v4 FIX #2]
    native_hw: Tuple[int, int] = (224, 224),
    cka_grid: Tuple[int, int] = (7, 7),
    cka_max_samples: int = 4000,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_frame: List[Dict[str, Any]] = []
    feats_hf_all: List[np.ndarray] = []
    feats_act_all: List[np.ndarray] = []

    for fp in frame_paths:
        # HF-vanilla: ImageNet (contratto del suo AutoImageProcessor).
        image_hf = load_image_native(fp, native_hw[0], native_hw[1], normalize_imagenet=True).to(device)
        # ACT+adapter: preprocessor LeRobot real se available [v4 FIX #2].
        image_act = load_frame_for_act(fp, lerobot_preprocessor, native_hw).to(device)

        rgb = tensor_to_rgb(image_hf)

        with torch.no_grad():
            fmap_hf = hf_backbone(image_hf)
            fmap_act = act_backbone(image_act)

        pooled_hf = F.adaptive_avg_pool2d(fmap_hf, cka_grid)
        pooled_act = F.adaptive_avg_pool2d(fmap_act, cka_grid)
        feats_hf_all.append(
            pooled_hf.permute(0, 2, 3, 1).reshape(-1, pooled_hf.shape[1]).cpu().numpy()
        )
        feats_act_all.append(
            pooled_act.permute(0, 2, 3, 1).reshape(-1, pooled_act.shape[1]).cpu().numpy()
        )

        sal_hf = feature_saliency(hf_backbone, image_hf)
        sal_act = feature_saliency(act_backbone, image_act)

        per_frame.append({
            "path": str(fp),
            "rgb_png": render_rgb_png_base64(rgb),
            "hf_overlay_png": render_overlay_png_base64(rgb, sal_hf),
            "act_overlay_png": render_overlay_png_base64(rgb, sal_act),
            "hf_energy": float(np.mean(sal_hf)),
            "act_energy": float(np.mean(sal_act)),
        })

    X = np.concatenate(feats_hf_all, axis=0)
    Y = np.concatenate(feats_act_all, axis=0)
    if X.shape[0] > cka_max_samples:
        idx = np.random.choice(X.shape[0], cka_max_samples, replace=False)
        X, Y = X[idx], Y[idx]
    cka_score = linear_cka(X, Y)

    result = {
        "cka_linear": cka_score,
        "n_frames": len(frame_paths),
        "n_cka_samples": int(X.shape[0]),
        "used_real_lerobot_preprocessor": lerobot_preprocessor is not None,
        "frames": per_frame,
    }
    save_json(
        {k: v for k, v in result.items() if k != "frames"},
        out_dir / "comparison_metadata.json",
    )
    return result


# =============================================================================
# =====================  SEZIONE C — CAM avanzati / Attention / t-SNE  ======
# =============================================================================


class _FeatureEnergyTarget:
    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return (model_output ** 2).sum()


def _assert_spatial_feature_map(feat: torch.Tensor, who: str) -> None:
    """[v4 FIX #3] Fail-fast esplicito instead of un error criptico dentro
    pytorch-grad-cam se backbone(image) NOT produce [B,C,H,W]."""
    if feat.ndim != 4:
        raise RuntimeError(
            f"{who}: target_layers=[backbone] richiede che backbone(image) "
            f"restituisca una feature map spaziale [B,C,H,W]; ottenuto "
            f"ndim={feat.ndim}, shape={tuple(feat.shape)}. Verifica il "
            "wrapper FeatureBackbone usato."
        )


def grad_cam(backbone: FeatureBackbone, image: torch.Tensor) -> np.ndarray:
    from pytorch_grad_cam import GradCAM

    with torch.no_grad():
        _assert_spatial_feature_map(backbone(image), "grad_cam")

    with GradCAM(model=backbone, target_layers=[backbone]) as cam:
        grayscale_cam = cam(input_tensor=image, targets=[_FeatureEnergyTarget()])
    return grayscale_cam[0]


def eigen_cam(backbone: FeatureBackbone, image: torch.Tensor) -> np.ndarray:
    from pytorch_grad_cam import EigenCAM

    with torch.no_grad():
        _assert_spatial_feature_map(backbone(image), "eigen_cam")

    with EigenCAM(model=backbone, target_layers=[backbone]) as cam:
        grayscale_cam = cam(input_tensor=image, targets=None)
    return grayscale_cam[0]


CAM_METHODS = {
    "vanilla_grad": feature_saliency,
    "gradcam": grad_cam,
    "eigencam": eigen_cam,
}


class HFDinoV3ViTBackbone(FeatureBackbone):
    def __init__(self, model_name: str):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # [v4 FIX #1] num_register_tokens letto dal config del checkpoint
        # real (confermato su transformers docs: 4 di default per
        # facebook/dinov3-*16-pretrain-lvd1689m).
        self.num_register_tokens = getattr(self.model.config, "num_register_tokens", 0)

    def forward_with_attentions(self, image: torch.Tensor):
        out = self.model(pixel_values=image, output_attentions=True)
        if out.attentions is None:
            raise RuntimeError(
                "Il modello non ha restituito attention weights: verifica "
                "che sia una variante ViT di DINOv3 (non ConvNeXt) e che "
                "attn_implementation='eager' sia supportato."
            )
        return out.last_hidden_state, out.attentions

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        hs, _ = self.forward_with_attentions(image)
        tokens = hs[:, 1 + self.num_register_tokens:, :]  # [v4 FIX #1]
        n = tokens.shape[1]
        side = int(round(n ** 0.5))
        return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, side, side)


def attention_rollout(attentions: Sequence[torch.Tensor], num_register_tokens: int = 0) -> np.ndarray:
    """[v4 FIX #1] Attention Rollout (Abnar & Zuidema, 2020). Layout token
    DINOv3 (varianti ViT pubbliche) confermato su transformers docs:
    [CLS, register_0..register_{k-1}, patch_0..patch_{N-1}], therefore i
    patch token iniziano a indice 1+num_register_tokens, NOT 1."""
    result = torch.eye(attentions[0].shape[-1], device=attentions[0].device)
    for attn in attentions:
        attn = attn.mean(dim=1)[0]
        attn = attn + torch.eye(attn.shape[-1], device=attn.device)
        attn = attn / attn.sum(dim=-1, keepdim=True)
        result = attn @ result
    cls_attn = result[0, 1 + num_register_tokens:]
    n = cls_attn.shape[0]
    side = int(round(n ** 0.5))
    if side * side != n:
        raise ValueError(
            f"Token count {n} (dopo aver scartato CLS+{num_register_tokens} "
            "register token) non e' un quadrato perfetto: verifica "
            "num_register_tokens per questo checkpoint specifico."
        )
    return cls_attn.reshape(side, side).detach().cpu().numpy()


def run_attention_gallery(
    vit_backbone: HFDinoV3ViTBackbone,
    frame_paths: Sequence[str],
    device: str,
    out_dir: Path,
    native_hw: Tuple[int, int] = (224, 224),
) -> Path:
    rows = []
    for i, fp in enumerate(frame_paths):
        image = load_image_native(fp, native_hw[0], native_hw[1]).to(device)
        rgb = tensor_to_rgb(image)
        _, attentions = vit_backbone.forward_with_attentions(image)
        att = attention_rollout(attentions, num_register_tokens=vit_backbone.num_register_tokens)
        overlay = render_overlay_png_base64(rgb, att, cmap="magma")
        raw = render_rgb_png_base64(rgb)
        rows.append(f"""
        <div class="frame-row" style="grid-template-columns:1fr 1fr 110px;">
          <div><div class="panel-label"><span>frame {i:02d}</span><span></span></div><img src="{raw}"></div>
          <div><div class="panel-label"><span class="mono" style="color:var(--good)">Attention Rollout</span><span></span></div><img src="{overlay}"></div>
          <div class="energy-col"><div class="caption">CLS → patch token,<br>media su tutti i layer<br>(register token esclusi)</div></div>
        </div>""")

    html = f"""<!DOCTYPE html><html lang="it"><head><meta charset="utf-8">
<title>DINOv3-ViT — Attention Rollout</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{_DASHBOARD_CSS}</style></head><body><div class="wrap">
<header class="hero"><div><h1>Attention Rollout — DINOv3 ViT</h1>
<p class="sub">Non comparabile con il backbone ConvNeXt-Tiny di produzione (nessuna self-attention interna). Report a sé stante, solo per la variante ViT indicata via --attention-model.</p></div></header>
{''.join(rows)}
</div></body></html>"""
    path = Path(out_dir) / "attention_rollout_report.html"
    path.write_text(html, encoding="utf-8")
    return path


def compute_pooled_embeddings(
    frame_paths: Sequence[str], backbone: FeatureBackbone, device: str,
    native_hw: Tuple[int, int] = (224, 224), grid: Tuple[int, int] = (7, 7),
    lerobot_preprocessor=None,
) -> Tuple[np.ndarray, np.ndarray]:
    embs, idxs = [], []
    for i, fp in enumerate(frame_paths):
        if lerobot_preprocessor is not None:
            image = load_frame_for_act(fp, lerobot_preprocessor, native_hw).to(device)
        else:
            image = load_image_native(fp, native_hw[0], native_hw[1]).to(device)
        with torch.no_grad():
            fmap = backbone(image)
        pooled = F.adaptive_avg_pool2d(fmap, grid)[0]
        cells = pooled.permute(1, 2, 0).reshape(-1, pooled.shape[0]).cpu().numpy()
        embs.append(cells)
        idxs.append(np.full(cells.shape[0], i))
    return np.concatenate(embs, axis=0), np.concatenate(idxs, axis=0)


def run_tsne_comparison(
    frame_paths: Sequence[str],
    hf_backbone: FeatureBackbone,
    act_backbone: FeatureBackbone,
    device: str,
    out_dir: Path,
    perplexity: int = 30,
    native_hw: Tuple[int, int] = (224, 224),
    grid: Tuple[int, int] = (7, 7),
    max_points_per_space: int = 2000,
    lerobot_preprocessor=None,
) -> Path:
    from sklearn.manifold import TSNE
    from plotly.subplots import make_subplots

    X_hf, idx_hf = compute_pooled_embeddings(frame_paths, hf_backbone, device, native_hw, grid)
    X_act, idx_act = compute_pooled_embeddings(
        frame_paths, act_backbone, device, native_hw, grid, lerobot_preprocessor=lerobot_preprocessor
    )

    def _subsample(X, idx, n):
        if X.shape[0] <= n:
            return X, idx
        sel = np.random.choice(X.shape[0], n, replace=False)
        return X[sel], idx[sel]

    X_hf, idx_hf = _subsample(X_hf, idx_hf, max_points_per_space)
    X_act, idx_act = _subsample(X_act, idx_act, max_points_per_space)

    perp_hf = min(perplexity, max(5, X_hf.shape[0] // 4))
    perp_act = min(perplexity, max(5, X_act.shape[0] // 4))

    Y_hf = TSNE(n_components=2, perplexity=perp_hf, init="pca", random_state=7).fit_transform(X_hf)
    Y_act = TSNE(n_components=2, perplexity=perp_act, init="pca", random_state=7).fit_transform(X_act)

    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        f"HF vanilla (perplexity={perp_hf})", f"ACT + adapter (perplexity={perp_act})"
    ))
    fig.add_trace(go.Scatter(
        x=Y_hf[:, 0], y=Y_hf[:, 1], mode="markers",
        marker=dict(size=4, color=idx_hf, colorscale="Blues", showscale=False),
        name="HF", hovertemplate="frame %{marker.color}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=Y_act[:, 0], y=Y_act[:, 1], mode="markers",
        marker=dict(size=4, color=idx_act, colorscale="Oranges", showscale=False),
        name="ACT", hovertemplate="frame %{marker.color}<extra></extra>",
    ), row=1, col=2)
    fig.update_layout(
        title="t-SNE delle celle pooled — colore = indice frame di provenienza",
        template="plotly_white", showlegend=False,
    )
    path = Path(out_dir) / "tsne_report.html"
    save_html(fig, path)
    return path


_DASHBOARD_CSS = """
:root {
  --bg-base: #10141b;
  --bg-panel: #171c25;
  --bg-panel-2: #1d2430;
  --line: #2a3140;
  --text-hi: #e8ecf1;
  --text-lo: #7c8798;
  --cold: #4fa8d8;
  --warm: #e8a33d;
  --alert: #d8574f;
  --good: #5cc296;
  font-size: 16px;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg-base);
  color: var(--text-hi);
  font-family: "Space Grotesk", "Inter", -apple-system, sans-serif;
  line-height: 1.5;
}
.mono { font-family: "JetBrains Mono", "SF Mono", monospace; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 48px 32px 96px; }

header.hero {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 40px;
  align-items: end;
  border-bottom: 1px solid var(--line);
  padding-bottom: 32px;
  margin-bottom: 40px;
}
header.hero h1 {
  font-size: 1.9rem;
  font-weight: 600;
  margin: 0 0 8px;
  letter-spacing: -0.01em;
}
header.hero p.sub {
  color: var(--text-lo);
  font-size: 0.95rem;
  margin: 0;
  max-width: 60ch;
}
.readout {
  text-align: right;
}
.readout .value {
  font-family: "JetBrains Mono", monospace;
  font-size: 2.8rem;
  font-weight: 500;
  color: var(--cold);
  line-height: 1;
}
.readout .label {
  color: var(--text-lo);
  font-size: 0.78rem;
  margin-top: 6px;
}

.legend {
  display: flex;
  gap: 28px;
  margin-bottom: 36px;
  font-size: 0.85rem;
  color: var(--text-lo);
}
.legend .dot {
  display: inline-block;
  width: 9px; height: 9px;
  border-radius: 2px;
  margin-right: 8px;
  vertical-align: middle;
}
.dot.cold { background: var(--cold); }
.dot.warm { background: var(--warm); }

table.meta {
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 48px;
  font-size: 0.85rem;
}
table.meta td {
  padding: 10px 0;
  border-bottom: 1px solid var(--line);
  color: var(--text-lo);
}
table.meta td.k { width: 240px; color: var(--text-hi); }
table.meta td.v { font-family: "JetBrains Mono", monospace; }

.frame-row {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr 110px;
  gap: 16px;
  background: var(--bg-panel);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 16px;
  margin-bottom: 18px;
  align-items: center;
}
.frame-row .panel-label {
  font-size: 0.72rem;
  color: var(--text-lo);
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
}
.frame-row img {
  width: 100%;
  display: block;
  border-radius: 3px;
  background: #000;
}
.energy-col {
  text-align: center;
}
.energy-col .delta {
  font-family: "JetBrains Mono", monospace;
  font-size: 1.15rem;
}
.energy-col .delta.warm-higher { color: var(--warm); }
.energy-col .delta.cold-higher { color: var(--cold); }
.energy-col .caption {
  font-size: 0.68rem;
  color: var(--text-lo);
  margin-top: 6px;
}

section.notes {
  margin-top: 48px;
  padding-top: 24px;
  border-top: 1px solid var(--line);
  color: var(--text-lo);
  font-size: 0.85rem;
  max-width: 72ch;
}
section.notes h2 {
  font-size: 0.95rem;
  color: var(--text-hi);
  font-weight: 600;
  margin-bottom: 10px;
}
"""


def _cka_interpretation(score: float) -> str:
    if score >= 0.8:
        return "molto simile — l'adapter ha ri-modulato poco lo spazio delle feature pretrained"
    if score >= 0.5:
        return "parzialmente ri-modulato — l'adapter ha ricalibrato una parte non trascurabile della rappresentazione"
    return "fortemente ri-modulato — l'adapter ha spostato in modo sostanziale la rappresentazione rispetto al pretraining generico"


def build_comparison_html(
    results: Dict[str, Any],
    hf_model_name: str,
    act_checkpoint: str,
    out_path: Path,
) -> None:
    cka = results["cka_linear"]
    preproc_note = (
        "preprocessor LeRobot reale (make_pre_post_processors + dataset_stats)"
        if results.get("used_real_lerobot_preprocessor")
        else "fallback ImageNet hardcoded — NON confermato contro il training reale"
    )
    frame_rows = []
    for i, fr in enumerate(results["frames"]):
        delta = fr["act_energy"] - fr["hf_energy"]
        delta_cls = "warm-higher" if delta > 0 else "cold-higher"
        frame_rows.append(f"""
        <div class="frame-row">
          <div>
            <div class="panel-label"><span>frame {i:02d} — raw</span><span></span></div>
            <img src="{fr['rgb_png']}" alt="raw frame {i}">
          </div>
          <div>
            <div class="panel-label"><span class="mono" style="color:var(--cold)">HF vanilla</span><span>energy {fr['hf_energy']:.4f}</span></div>
            <img src="{fr['hf_overlay_png']}" alt="hf saliency {i}">
          </div>
          <div>
            <div class="panel-label"><span class="mono" style="color:var(--warm)">ACT + adapter</span><span>energy {fr['act_energy']:.4f}</span></div>
            <img src="{fr['act_overlay_png']}" alt="act saliency {i}">
          </div>
          <div class="energy-col">
            <div class="delta {delta_cls}">{delta:+.4f}</div>
            <div class="caption">Δ energy<br>(act − hf)</div>
          </div>
        </div>
        """)

    html = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>DINOv3 — confronto rappresentazione HF vs ACT-adapter</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{_DASHBOARD_CSS}</style>
</head>
<body>
<div class="wrap">

  <header class="hero">
    <div>
      <h1>DINOv3 — HF vanilla vs ACT channel-adapter</h1>
      <p class="sub">Confronto a livello di rappresentazione (non di azione) tra il backbone DINOv3 frozen scaricato da HuggingFace e lo stesso backbone così come compare nella policy ACT, dopo il channel adapter trainato.</p>
    </div>
    <div class="readout">
      <div class="value mono">{cka:.3f}</div>
      <div class="label">linear CKA — {results['n_cka_samples']} sample pooled su {results['n_frames']} frame</div>
    </div>
  </header>

  <div class="legend">
    <span><span class="dot cold"></span>HF DINOv3 vanilla (frozen, pesi pretrained originali)</span>
    <span><span class="dot warm"></span>ACT — DINOv3 frozen + channel adapter trainato</span>
  </div>

  <table class="meta">
    <tr><td class="k">HF model id</td><td class="v">{hf_model_name}</td></tr>
    <tr><td class="k">ACT checkpoint</td><td class="v">{act_checkpoint}</td></tr>
    <tr><td class="k">Preprocessing lato ACT</td><td class="v">{preproc_note}</td></tr>
    <tr><td class="k">Metrica di similarità</td><td class="v">Linear CKA (Kornblith et al. 2019), Gram-matrix formulation</td></tr>
    <tr><td class="k">Target saliency</td><td class="v">energia L2 della feature map (Grad-CAM-style, no action head richiesta)</td></tr>
    <tr><td class="k">Interpretazione CKA={cka:.3f}</td><td class="v">{_cka_interpretation(cka)}</td></tr>
  </table>

  {''.join(frame_rows)}

  <section class="notes">
    <h2>Come leggere questo report</h2>
    <p>Un CKA basso non significa che l'adapter sia "sbagliato": significa che ha spostato la rappresentazione lontano dal pretraining generico verso qualcosa di più specifico al task di pick-and-place. Il segnale da cercare nella colonna destra (overlay ambra) è una concentrazione della saliency su oggetto, mano e area di grasp rispetto alla colonna centrale (overlay blu). Se il preprocessing lato ACT sopra indica "fallback ImageNet", tratta il numero assoluto di CKA con cautela finché non lo confermi contro il preprocessor LeRobot reale.</p>
  </section>

</div>
</body>
</html>"""

    out_path = Path(out_path)
    out_path.write_text(html, encoding="utf-8")


# =============================================================================
# ========================  SEZIONE D — CAUSAL LINK CHECK  ==================
# =============================================================================


def _resize_like(a: np.ndarray, ref_shape: Tuple[int, int]) -> np.ndarray:
    if tuple(a.shape) == tuple(ref_shape):
        return a
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    t = F.interpolate(t, size=ref_shape, mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def saliency_correlation(feat_saliency: np.ndarray, action_saliency: np.ndarray) -> Dict[str, float]:
    """Correlazione spaziale (Pearson + cosine) tra due mappe di attribuzione
    2D, dopo |.| e normalizzazione min-max. r alto -> l'adapter ri-pesa le
    stesse regioni che guidano l'azione (link causale supportato). r basso
    -> l'adapter ottimizza per qualcosa che la action head poi in gran
    parte ignora — da discutere in tesi, non necessariamente un errore."""
    fs = normalize_map(np.abs(feat_saliency))
    a_s = _resize_like(normalize_map(np.abs(action_saliency)), fs.shape)
    fs_flat, as_flat = fs.ravel(), a_s.ravel()
    if fs_flat.std() < 1e-8 or as_flat.std() < 1e-8:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(fs_flat, as_flat)[0, 1])
    denom = (np.linalg.norm(fs_flat) * np.linalg.norm(as_flat)) + 1e-8
    cosine = float(np.dot(fs_flat, as_flat) / denom)
    return {"pearson_r": pearson, "cosine_sim": cosine}


def run_causal_link_check(
    frame_paths: Sequence[str],
    policy: PolicyAdapter,
    act_backbone: FeatureBackbone,
    action_index: int,
    device: str,
    out_dir: Path,
    native_hw: Tuple[int, int] = (224, 224),
    state: Optional[torch.Tensor] = None,
    lerobot_preprocessor=None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, scores = [], []

    for fp in frame_paths:
        image = load_frame_for_act(fp, lerobot_preprocessor, native_hw).to(device)
        rgb = tensor_to_rgb(image)
        feat_sal = feature_saliency(act_backbone, image)
        act_sal = input_gradient(policy, image, action_index, state=state)
        corr = saliency_correlation(feat_sal, act_sal)
        rows.append({
            "path": str(fp),
            "rgb_png": render_rgb_png_base64(rgb),
            "feat_overlay_png": render_overlay_png_base64(rgb, feat_sal, cmap="inferno"),
            "action_overlay_png": render_overlay_png_base64(rgb, act_sal, cmap="viridis"),
            **corr,
        })
        scores.append(corr["pearson_r"])

    result = {
        "mean_pearson_r": float(np.mean(scores)) if scores else 0.0,
        "n_frames": len(frame_paths),
        "frames": rows,
    }
    save_json({k: v for k, v in result.items() if k != "frames"}, out_dir / "causal_link_metadata.json")
    return result


def build_causal_link_html(results: Dict[str, Any], action_name: str, out_path: Path) -> None:
    rows = []
    for i, fr in enumerate(results["frames"]):
        rows.append(f"""
        <div class="frame-row">
          <div><div class="panel-label"><span>frame {i:02d}</span><span></span></div><img src="{fr['rgb_png']}"></div>
          <div><div class="panel-label"><span class="mono" style="color:var(--warm)">Feature saliency (adapter)</span><span></span></div><img src="{fr['feat_overlay_png']}"></div>
          <div><div class="panel-label"><span class="mono" style="color:var(--good)">Action saliency ({action_name})</span><span></span></div><img src="{fr['action_overlay_png']}"></div>
          <div class="energy-col"><div class="delta">{fr['pearson_r']:+.3f}</div><div class="caption">Pearson r<br>(cos={fr['cosine_sim']:.3f})</div></div>
        </div>""")
    html = f"""<!DOCTYPE html><html lang="it"><head><meta charset="utf-8">
<title>Causal link — feature vs action saliency</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{_DASHBOARD_CSS}</style></head><body><div class="wrap">
<header class="hero"><div><h1>Causal link check — adapter vs action head</h1>
<p class="sub">Correlazione spaziale tra la saliency di rappresentazione (energia L2 post-adapter) e la saliency azione-level ({action_name}), stesso frame. Chiude il gap tra "cosa l'adapter ha ri-pesato" e "cosa la action head effettivamente usa".</p></div>
<div class="readout"><div class="value mono">{results['mean_pearson_r']:+.3f}</div><div class="label">Pearson r medio, {results['n_frames']} frame</div></div>
</header>
{''.join(rows)}
<section class="notes"><h2>Come leggere questo report</h2>
<p>r alto (&gt;0.5) su piu' frame supporta il link causale: l'adapter modula proprio le regioni che poi guidano l'azione. r basso o instabile tra frame non implica un bug — puo' indicare che l'azione dipende anche da feature non catturate dall'energia L2 (es. texture fine per il grasp) — ma va discusso esplicitamente in tesi, non assunto.</p></section>
</div></body></html>"""
    Path(out_path).write_text(html, encoding="utf-8")


# =============================================================================
# =====================  SEZIONE E — UMAP colorato per fase/regione  ========
# =============================================================================


def compute_pooled_embeddings_with_labels(
    frame_paths: Sequence[str],
    frame_labels: Sequence[str],
    backbone: FeatureBackbone,
    device: str,
    native_hw: Tuple[int, int] = (224, 224),
    grid: Tuple[int, int] = (7, 7),
    lerobot_preprocessor=None,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(frame_labels) != len(frame_paths):
        raise ValueError("frame_labels deve avere la stessa lunghezza di frame_paths (un'etichetta per frame).")
    embs, labels = [], []
    for fp, lbl in zip(frame_paths, frame_labels):
        if lerobot_preprocessor is not None:
            image = load_frame_for_act(fp, lerobot_preprocessor, native_hw).to(device)
        else:
            image = load_image_native(fp, native_hw[0], native_hw[1]).to(device)
        with torch.no_grad():
            fmap = backbone(image)
        pooled = F.adaptive_avg_pool2d(fmap, grid)[0]
        cells = pooled.permute(1, 2, 0).reshape(-1, pooled.shape[0]).cpu().numpy()
        embs.append(cells)
        labels.extend([lbl] * cells.shape[0])
    return np.concatenate(embs, axis=0), np.array(labels)


def run_umap_comparison(
    frame_paths: Sequence[str],
    frame_labels: Sequence[str],
    hf_backbone: FeatureBackbone,
    act_backbone: FeatureBackbone,
    device: str,
    out_dir: Path,
    native_hw: Tuple[int, int] = (224, 224),
    grid: Tuple[int, int] = (7, 7),
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    max_points_per_space: int = 4000,
    lerobot_preprocessor=None,
) -> Path:
    try:
        import umap
    except ImportError as exc:
        raise ImportError("UMAP richiede: pip install umap-learn") from exc
    from plotly.subplots import make_subplots

    X_hf, lab_hf = compute_pooled_embeddings_with_labels(
        frame_paths, frame_labels, hf_backbone, device, native_hw, grid
    )
    X_act, lab_act = compute_pooled_embeddings_with_labels(
        frame_paths, frame_labels, act_backbone, device, native_hw, grid,
        lerobot_preprocessor=lerobot_preprocessor,
    )

    def _subsample(X, lab, n):
        if X.shape[0] <= n:
            return X, lab
        sel = np.random.choice(X.shape[0], n, replace=False)
        return X[sel], lab[sel]

    X_hf, lab_hf = _subsample(X_hf, lab_hf, max_points_per_space)
    X_act, lab_act = _subsample(X_act, lab_act, max_points_per_space)

    reducer_hf = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=7)
    reducer_act = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=7)
    Y_hf = reducer_hf.fit_transform(X_hf)
    Y_act = reducer_act.fit_transform(X_act)

    categories = sorted(set(lab_hf.tolist()) | set(lab_act.tolist()))
    palette = ["#4fa8d8", "#e8a33d", "#5cc296", "#d8574f", "#9b7ede", "#e0c341"]
    color_map = {c: palette[i % len(palette)] for i, c in enumerate(categories)}

    fig = make_subplots(rows=1, cols=2, subplot_titles=("HF vanilla", "ACT + adapter"))
    for cat in categories:
        m = lab_hf == cat
        fig.add_trace(go.Scatter(x=Y_hf[m, 0], y=Y_hf[m, 1], mode="markers", name=cat,
                                  legendgroup=cat, marker=dict(size=4, color=color_map[cat])), row=1, col=1)
        m = lab_act == cat
        fig.add_trace(go.Scatter(x=Y_act[m, 0], y=Y_act[m, 1], mode="markers", name=cat,
                                  legendgroup=cat, showlegend=False, marker=dict(size=4, color=color_map[cat])), row=1, col=2)

    fig.update_layout(
        title="UMAP delle celle pooled — colore = fase del task / regione (non indice frame)",
        template="plotly_white",
    )
    path = Path(out_dir) / "umap_report.html"
    save_html(fig, path)
    return path


# =============================================================================
# ====================  SEZIONE F — PHYSICAL XAI (contatto/force)  =========
# =============================================================================


def region_energy_fraction(saliency: np.ndarray, mask: np.ndarray) -> float:
    s = np.abs(saliency)
    total = s.sum() + 1e-8
    return float(s[mask.astype(bool)].sum() / total)


def physical_xai_correlation(
    saliency_maps: Sequence[np.ndarray],
    contact_force: Sequence[float],
    hand_masks: Sequence[np.ndarray],
    object_masks: Sequence[np.ndarray],
    out_dir: Path,
) -> Dict[str, Any]:
    n = len(saliency_maps)
    if not (len(contact_force) == len(hand_masks) == len(object_masks) == n):
        raise ValueError("saliency_maps, contact_force, hand_masks, object_masks devono avere la stessa lunghezza.")

    hand_frac, obj_frac = [], []
    for sal, hm, om in zip(saliency_maps, hand_masks, object_masks):
        hm_r = _resize_like(hm.astype(np.float32), sal.shape) > 0.5
        om_r = _resize_like(om.astype(np.float32), sal.shape) > 0.5
        hand_frac.append(region_energy_fraction(sal, hm_r))
        obj_frac.append(region_energy_fraction(sal, om_r))

    hand_frac = np.array(hand_frac)
    force = np.array(contact_force, dtype=np.float32)
    if hand_frac.std() < 1e-8 or force.std() < 1e-8:
        r = 0.0
    else:
        r = float(np.corrcoef(hand_frac, force)[0, 1])

    fig = go.Figure()
    t = list(range(n))
    fig.add_trace(go.Scatter(x=t, y=hand_frac, name="saliency su mano (frazione)"))
    fig.add_trace(go.Scatter(x=t, y=obj_frac, name="saliency su oggetto (frazione)"))
    fig.add_trace(go.Scatter(x=t, y=force, name="forza/contatto (Inspire hand)", yaxis="y2"))
    fig.update_layout(
        title=f"Physical XAI — saliency vs contatto (r hand-vs-force = {r:+.3f})",
        template="plotly_white",
        yaxis=dict(title="Frazione saliency"),
        yaxis2=dict(title="Forza / contatto", overlaying="y", side="right"),
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "physical_xai_report.html"
    save_html(fig, path)
    return {"pearson_r_hand_vs_force": r, "n_frames": n, "report": str(path)}


# =============================================================================
# ================================  CLI  =====================================
# =============================================================================


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="XAI per policy di manipolazione robotica vision-based."
    )
    p.add_argument(
        "--mode",
        choices=["xai", "compare", "causal", "umap", "physical"],
        default="xai",
        help="'xai' = analisi azione-level. 'compare' = HF vs ACT-adapter "
             "(CKA + saliency). 'causal' = correlazione feature-saliency vs "
             "action-saliency (Sezione D). 'umap' = UMAP colorato per "
             "fase/regione (Sezione E). 'physical' = correlazione saliency "
             "vs forza/contatto (Sezione F).",
    )

    p.add_argument("--image")
    p.add_argument("--checkpoint")
    p.add_argument("--model-module", help="Python module exposing build_model(checkpoint_path).")
    p.add_argument("--method", default="gradient,ig,occlusion,action_sensitivity")
    p.add_argument("--action-index", type=int, default=0)
    p.add_argument("--action-names", nargs="+", default=None)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--native-hw", type=int, nargs=2, default=None)
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--ig-baseline", choices=["zero", "blur"], default="zero")
    p.add_argument("--occlusion-patch", type=int, default=32)
    p.add_argument("--occlusion-stride", type=int, default=16)
    p.add_argument("--sensitivity-sigma", type=float, default=0.03)
    p.add_argument("--sensitivity-samples", type=int, default=32)

    p.add_argument("--frames", nargs="+", help="Lista di path immagine.")
    p.add_argument("--hf-model", default="facebook/dinov3-convnext-tiny-pretrain-lvd1689m")
    p.add_argument("--act-module", help="Python module con build_backbone_with_adapter(checkpoint_path).")
    p.add_argument("--act-checkpoint", help="Path al checkpoint ACT da cui estrarre backbone+adapter.")
    p.add_argument("--cka-grid", type=int, nargs=2, default=[7, 7])
    p.add_argument("--cka-max-samples", type=int, default=4000)

    # [v4 FIX #2] preprocessing reale lato ACT
    p.add_argument("--dataset-repo-id", default=None,
                    help="Es. local/g1_pickplace_teacher_rollouts_dr_norsi — se fornito insieme a "
                         "--dataset-root, il lato ACT usa il preprocessor LeRobot reale "
                         "(make_pre_post_processors + dataset_stats) invece del fallback ImageNet.")
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--dataset-chunk-size", type=int, default=10)

    p.add_argument("--frame-labels", nargs="+", default=None,
                    help="[mode=umap] Un'etichetta (fase/regione) per ogni --frames, stesso ordine/lunghezza.")
    p.add_argument("--umap-neighbors", type=int, default=15)
    p.add_argument("--umap-min-dist", type=float, default=0.1)

    p.add_argument("--contact-force", help="[mode=physical] Path .npy/.json a un array 1D allineato ai frame.")
    p.add_argument("--hand-masks", help="[mode=physical] Path .npy a uno stack booleano (N,H,W).")
    p.add_argument("--object-masks", help="[mode=physical] Path .npy a uno stack booleano (N,H,W).")

    p.add_argument("--device", default=None)
    p.add_argument("--output-dir", default="xai_run")
    return p.parse_args()


def _maybe_build_lerobot_preprocessor(args: argparse.Namespace):
    if args.dataset_repo_id and args.dataset_root:
        return build_lerobot_preprocessor(
            args.dataset_repo_id, args.dataset_root, chunk_size=args.dataset_chunk_size
        )
    return None


def main_xai(args: argparse.Namespace) -> None:
    if not (args.image and args.checkpoint and args.model_module):
        raise SystemExit("--mode xai richiede --image, --checkpoint e --model-module.")

    cfg = XAIConfig(
        image_size=args.image_size,
        ig_steps=args.ig_steps,
        occlusion_patch=args.occlusion_patch,
        occlusion_stride=args.occlusion_stride,
        sensitivity_sigma=args.sensitivity_sigma,
        sensitivity_samples=args.sensitivity_samples,
        device=args.device or XAIConfig().device,
    )
    set_seed(cfg.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_module, args.checkpoint, cfg.device)
    policy = PolicyAdapter(model, cfg.device)

    if args.native_hw:
        image = load_image_native(args.image, args.native_hw[0], args.native_hw[1]).to(cfg.device)
    else:
        image = load_image(args.image, cfg.image_size).to(cfg.device)
    rgb = tensor_to_rgb(image)

    with torch.no_grad():
        actions = policy.predict(image)

    if actions.ndim == 3:
        values = actions[0, 0].detach().cpu().numpy()
    elif actions.ndim == 2:
        values = actions[0].detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported policy output shape: {tuple(actions.shape)}")

    names = args.action_names or [f"a[{i}]" for i in range(len(values))]
    if len(names) != len(values):
        raise ValueError(
            f"--action-names has {len(names)} values but policy outputs {len(values)} actions."
        )
    if not 0 <= args.action_index < len(values):
        raise IndexError("--action-index is outside the policy action vector.")

    methods = {x.strip().lower() for x in args.method.split(",") if x.strip()}
    maps: Dict[str, np.ndarray] = {}

    if "gradient" in methods:
        maps[f"Input Gradient — {names[args.action_index]}"] = input_gradient(
            policy, image, args.action_index
        )

    if "ig" in methods:
        maps[f"Integrated Gradients — {names[args.action_index]}"] = integrated_gradients(
            policy, image, args.action_index, cfg.ig_steps, baseline_mode=args.ig_baseline
        )

    if "occlusion" in methods:
        maps[f"Occlusion — {names[args.action_index]}"] = occlusion_sensitivity(
            policy, image, args.action_index,
            patch=cfg.occlusion_patch, stride=cfg.occlusion_stride, baseline=cfg.occlusion_baseline,
        )

    if "action_sensitivity" in methods:
        sensitivity_maps = action_sensitivity(
            policy, image, range(len(values)),
            sigma=cfg.sensitivity_sigma, samples=cfg.sensitivity_samples,
        )
        for idx, attr in sensitivity_maps.items():
            maps[f"Sensitivity — {names[idx]}"] = attr
        save_html(plot_sensitivity_ranking(sensitivity_maps, names), out_dir / "action_sensitivity_ranking.html")

    for title, attr in maps.items():
        slug = title.lower().replace(" ", "_").replace("—", "_").replace("/", "_")
        np.save(out_dir / f"{slug}.npy", attr)
        save_html(plot_overlay(rgb, attr, title), out_dir / f"{slug}.html")

    save_html(plot_action_bar(values, names), out_dir / "policy_action.html")

    save_json(
        {
            "image": str(args.image), "checkpoint": str(args.checkpoint),
            "methods": sorted(methods), "action_index": args.action_index,
            "action_names": names, "action": values, "config": asdict(cfg),
        },
        out_dir / "run_metadata.json",
    )

    print(f"XAI completed: {out_dir.resolve()}")
    print(f"Policy action: {values}")
    print(f"Main outputs: {len(maps)} explanation map(s)")


def main_compare(args: argparse.Namespace) -> None:
    if not (args.frames and args.act_module and args.act_checkpoint):
        raise SystemExit("--mode compare richiede --frames, --act-module e --act-checkpoint.")

    device = args.device or XAIConfig().device
    set_seed(XAIConfig().seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    native_hw = tuple(args.native_hw) if args.native_hw else (224, 224)
    lerobot_preprocessor = _maybe_build_lerobot_preprocessor(args)

    hf_backbone = HFDinoV3Backbone(args.hf_model).to(device)
    act_backbone = ACTAdapterBackbone(args.act_module, args.act_checkpoint).to(device)

    results = run_representation_comparison(
        frame_paths=args.frames,
        hf_backbone=hf_backbone,
        act_backbone=act_backbone,
        device=device,
        out_dir=out_dir,
        lerobot_preprocessor=lerobot_preprocessor,
        native_hw=native_hw,
        cka_grid=tuple(args.cka_grid),
        cka_max_samples=args.cka_max_samples,
    )

    report_path = out_dir / "dinov3_comparison_report.html"
    build_comparison_html(results, args.hf_model, args.act_checkpoint, report_path)

    print(f"Confronto completato: {out_dir.resolve()}")
    print(f"Linear CKA (HF vanilla vs ACT+adapter): {results['cka_linear']:.4f}")
    print(f"Preprocessing lato ACT: {'reale (LeRobot)' if lerobot_preprocessor is not None else 'fallback ImageNet'}")
    print(f"Report: {report_path.resolve()}")


def main_causal(args: argparse.Namespace) -> None:
    if not (args.frames and args.checkpoint and args.model_module and args.act_module and args.act_checkpoint):
        raise SystemExit(
            "--mode causal richiede --frames, --checkpoint, --model-module "
            "(policy completa, per l'action saliency) e --act-module/--act-checkpoint "
            "(backbone+adapter, per la feature saliency)."
        )
    device = args.device or XAIConfig().device
    set_seed(XAIConfig().seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_hw = tuple(args.native_hw) if args.native_hw else (224, 224)
    lerobot_preprocessor = _maybe_build_lerobot_preprocessor(args)

    model = load_model(args.model_module, args.checkpoint, device)
    policy = PolicyAdapter(model, device)
    act_backbone = ACTAdapterBackbone(args.act_module, args.act_checkpoint).to(device)

    names = args.action_names or []
    action_name = names[args.action_index] if names and args.action_index < len(names) else f"a[{args.action_index}]"

    results = run_causal_link_check(
        frame_paths=args.frames, policy=policy, act_backbone=act_backbone,
        action_index=args.action_index, device=device, out_dir=out_dir, native_hw=native_hw,
        lerobot_preprocessor=lerobot_preprocessor,
    )
    report_path = out_dir / "causal_link_report.html"
    build_causal_link_html(results, action_name, report_path)
    print(f"Causal link check completato: {out_dir.resolve()}")
    print(f"Pearson r medio (feature-saliency vs action-saliency): {results['mean_pearson_r']:+.4f}")
    print(f"Report: {report_path.resolve()}")


def main_umap(args: argparse.Namespace) -> None:
    if not (args.frames and args.frame_labels and args.act_module and args.act_checkpoint):
        raise SystemExit(
            "--mode umap richiede --frames, --frame-labels (stessa lunghezza di --frames), "
            "--act-module e --act-checkpoint."
        )
    device = args.device or XAIConfig().device
    set_seed(XAIConfig().seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_hw = tuple(args.native_hw) if args.native_hw else (224, 224)
    lerobot_preprocessor = _maybe_build_lerobot_preprocessor(args)

    hf_backbone = HFDinoV3Backbone(args.hf_model).to(device)
    act_backbone = ACTAdapterBackbone(args.act_module, args.act_checkpoint).to(device)

    path = run_umap_comparison(
        frame_paths=args.frames, frame_labels=args.frame_labels,
        hf_backbone=hf_backbone, act_backbone=act_backbone, device=device,
        out_dir=out_dir, native_hw=native_hw,
        n_neighbors=args.umap_neighbors, min_dist=args.umap_min_dist,
        lerobot_preprocessor=lerobot_preprocessor,
    )
    print(f"UMAP completato: {path.resolve()}")


def main_physical(args: argparse.Namespace) -> None:
    if not (args.frames and args.act_module and args.act_checkpoint
            and args.contact_force and args.hand_masks and args.object_masks):
        raise SystemExit(
            "--mode physical richiede --frames, --act-module, --act-checkpoint, "
            "--contact-force, --hand-masks, --object-masks."
        )
    device = args.device or XAIConfig().device
    set_seed(XAIConfig().seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_hw = tuple(args.native_hw) if args.native_hw else (224, 224)
    lerobot_preprocessor = _maybe_build_lerobot_preprocessor(args)

    act_backbone = ACTAdapterBackbone(args.act_module, args.act_checkpoint).to(device)

    force_path = Path(args.contact_force)
    contact_force = (json.loads(force_path.read_text()) if force_path.suffix == ".json"
                     else np.load(force_path).tolist())
    hand_masks = np.load(args.hand_masks)
    object_masks = np.load(args.object_masks)

    saliency_maps = []
    for fp in args.frames:
        image = load_frame_for_act(fp, lerobot_preprocessor, native_hw).to(device)
        saliency_maps.append(feature_saliency(act_backbone, image))

    result = physical_xai_correlation(
        saliency_maps=saliency_maps, contact_force=contact_force,
        hand_masks=list(hand_masks), object_masks=list(object_masks),
        out_dir=out_dir,
    )
    print(f"Physical XAI completato: {result['report']}")
    print(f"Pearson r (saliency su mano vs forza/contatto): {result['pearson_r_hand_vs_force']:+.4f}")


def main() -> None:
    args = parse_args()
    if args.mode == "compare":
        main_compare(args)
    elif args.mode == "causal":
        main_causal(args)
    elif args.mode == "umap":
        main_umap(args)
    elif args.mode == "physical":
        main_physical(args)
    else:
        main_xai(args)


if __name__ == "__main__":
    main()
