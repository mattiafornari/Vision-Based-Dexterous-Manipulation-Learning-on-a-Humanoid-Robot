"""
act_offline_metrics.py — estensioni specifiche per il training ACT offline
(train_act_resnet18_pipeline.py), oltre a quanto gia' riusato as-is da
metrics.py/backbone.py (regression_metrics, capture_preclip_norm,
backbone_health).

Quattro blocchi:
  A. Augmentation immagine, toggle on/off (bonus riga gia' in tabella)
  B. chunk_motion_quality — jerk/action-rate sui CHUNK indipendenti di ACT
     (stessa cosa gia' nello script pastato, spostata qui per riuso pulito)
  C. Logging W&B leggero: immagini campione + istogramma embedding
     (NON carica mai file/artifact — solo scalar/immagini/istogrammi via
     wandb.log, restano dentro la quota di storage run, non di artifact)
  D. Diagnostica violazione limiti giunto, riuso di ArmSafetyClamp —
     DISATTIVATA finche' non si conferma lo slice esatto di
     `observation.state` (36-dim) che contiene i 7 giunti braccio.
"""

from __future__ import annotations

import torch

# --------------------------------------------------------------------------- #
# A. Augmentation — toggle on/off, valori conservativi (NON i numeri esatti
#    VIRAL Tab.7 — non li ho a memoria precisi, dichiarato invece di indovinare)
# --------------------------------------------------------------------------- #
def build_image_augmentation(enabled: bool):
    """Ritorna una callable (img_batch: (N,C,H,W) float in [0,1]) -> stesso
    shape, oppure None se disabilitata (nessun overhead se enabled=False).

    Applicata DOPO il preprocessor di normalizzazione stats-based di LeRobot?
    NO — applicala PRIMA (sui pixel grezzi in [0,1], prima di
    `make_pre_post_processors`), altrimenti la normalizzazione calcolata sulle
    tue dataset_stats non e' piu' valida per l'immagine perturbata. Vedi punto
    d'uso in train_act_resnet18_pipeline.py.

    DA VERIFICARE: torchvision.transforms.v2 funziona su batch (N,C,H,W)
    direttamente nelle versioni recenti; se la tua e' vecchia, applica per-
    immagine in un loop (piu' lento ma sempre corretto).
    """
    if not enabled:
        return None

    from torchvision.transforms import v2

    # Valori conservativi (jitter moderato, non aggressivo — vedi nota in
    # student_baseline_preparativi.md su augmentation troppo forte che
    # "spegne" le feature di un backbone frozen; qui il backbone NON e'
    # frozen (FREEZE_BACKBONE=False per ResNet18), ma la cautela resta valida
    # per non destabilizzare la loss all'inizio del training).
    tf = v2.Compose([
        v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
        v2.GaussianNoise(sigma=0.02),   # DA VERIFICARE: nome esatto/presenza in v2 secondo la tua versione torchvision
    ])

    @torch.no_grad()
    def _apply(img_batch: torch.Tensor) -> torch.Tensor:
        return tf(img_batch).clamp(0.0, 1.0)

    return _apply


# --------------------------------------------------------------------------- #
# B. Motion quality sul chunk — jerk/action-rate per predizioni indipendenti
# --------------------------------------------------------------------------- #
@torch.no_grad()
def chunk_motion_quality(pred_chunk: torch.Tensor, prefix: str = "val/motion") -> dict[str, float]:
    """pred_chunk: (B, T, D) in unita' fisiche (gia' post-processate).

    Non riuso la classe MotionQuality di metrics.py: quella e' stateful,
    pensata per UN SOLO stream sequenziale di rollout live. Qui ogni riga di
    batch e' un chunk INDIPENDENTE — farli scorrere in un solo oggetto
    stateful mescolerebbe transizioni fra chunk non correlati (jerk fasulli
    ai bordi). Stessa formula (rate=diff, accel=diff seconda), applicata
    per-sample lungo l'asse temporale del chunk, poi mediata — analogo alle
    metriche jerk/motion-quality di AGILE (usate li' per regression test
    deployment-oriented, stesso spirito qui: canary di smoothness, non un
    termine di loss)."""
    if pred_chunk.shape[1] < 3:
        return {}
    rate = pred_chunk[:, 1:] - pred_chunk[:, :-1]
    accel = pred_chunk[:, 2:] - 2 * pred_chunk[:, 1:-1] + pred_chunk[:, :-2]
    return {
        f"{prefix}/action_rate_rms": float(rate.pow(2).sum(dim=-1).mean().sqrt()),
        f"{prefix}/action_accel_rms": float(accel.pow(2).sum(dim=-1).mean().sqrt()),
    }


# --------------------------------------------------------------------------- #
# C. Logging leggero — immagini campione + istogramma embedding
#    Solo nel retrain finale (chiamare con enabled=False nei trial Optuna).
# --------------------------------------------------------------------------- #
def log_sample_images(logger, img_batch: torch.Tensor, step: int, max_images: int = 4, key: str = "samples/rgb"):
    """img_batch: (N,C,H,W) in [0,1]. Logga al massimo `max_images` — costo
    trascurabile rispetto al budget storage (poche decine di KB/immagine
    JPEG-compresse da W&B), ma va comunque chiamato con parsimonia (intervallo
    largo), non ad ogni step."""
    wandb_run = getattr(logger, "wandb", None)
    if wandb_run is None:
        return
    import wandb
    imgs = img_batch[:max_images].detach().float().cpu().clamp(0, 1)
    wandb_run.log({key: [wandb.Image(im) for im in imgs]}, step=step)


def log_embedding_histogram(logger, pooled: torch.Tensor, step: int, key: str = "backbone/embedding_hist"):
    """pooled: (N, D) — un istogramma aggregato dei valori dell'embedding
    (non un embedding projector completo: costo/complessita' non giustificati
    ora — coerente con 'non overengineering'). Utile come canary visivo in
    aggiunta alle statistiche scalari gia' in backbone_health()."""
    wandb_run = getattr(logger, "wandb", None)
    if wandb_run is None:
        return
    import wandb
    wandb_run.log({key: wandb.Histogram(pooled.detach().float().cpu().flatten().numpy())}, step=step)


# --------------------------------------------------------------------------- #
# D. Diagnostica violazione limiti giunto — slice CONFERMATO, offset da compilare
# --------------------------------------------------------------------------- #
# Riuso diretto di ArmSafetyClamp/ARM_JOINT_ORDER da safety.py (stesso file
# gia' usato in training_hooks.py per il DAgger+BC). Qui NON si clampano le
# azioni (ACT offline non controlla nulla in tempo reale, e' regressione pura)
# — si usa SOLO come diagnostica: quante volte la policy PREDICE un target
# fuori dai limiti hard, sui 9 canali action gia' regressi.
#
# CONFERMATO da student_obs_cfg.py (STUDENT_OBS_SLICES): i 7 giunti braccio
# dentro `observation.state` (36-dim) sono nello slice(0, 7).
ARM_STATE_SLICE: slice | None = slice(0, 7)

# ATTENZIONE — lo slice da solo non basta: il termine e' generato da
# `base_mdp.joint_pos_rel`, cioe' e' RELATIVO al default pose dell'articolazione
# IsaacLab (q_rel = q_assoluto - q_default), NON l'angolo assoluto in radianti
# che ArmSafetyClamp confronta coi limiti hard. Va sommato l'offset di default
# PRIMA del clamp:  q_arm_assoluto = q_rel + ARM_JOINT_DEFAULT_OFFSET.
# Questa pipeline e' offline (nessun env IsaacLab live da cui leggerlo qui) —
# va recuperato UNA VOLTA da una sessione Isaac Lab viva:
#     names = env.scene["robot"].data.joint_names
#     ids = [names.index(n) for n in ARM_JOINT_ORDER]   # ARM_JOINT_ORDER da safety.py
#     env.scene["robot"].data.default_joint_pos[0, ids].tolist()
# e hardcodato qui sotto. Lasciato a None: il diagnostic resta disattivato
# (ritorna {}) finche' non lo confermi — sommare uno zero implicito darebbe
# violazioni false o mancate, silenziosamente. Non e' bloccante per il
# training: il resto della pipeline funziona identico con questo a None.
ARM_JOINT_DEFAULT_OFFSET: torch.Tensor | None = None  # <-- da compilare, shape (7,) rad


def joint_limit_diagnostic(pred_action_raw: torch.Tensor, state_raw: torch.Tensor) -> dict[str, float]:
    """pred_action_raw: (N, 9) azione predetta in unita' fisiche (post-process).
    state_raw: (N, 36) osservazione di stato in unita' fisiche (joint_pos_rel
    per il blocco braccio — vedi nota sopra sull'offset).

    Ritorna {} (no-op) se ARM_JOINT_DEFAULT_OFFSET non e' stato compilato —
    lo slice da solo non rende l'offset corretto."""
    if ARM_STATE_SLICE is None or ARM_JOINT_DEFAULT_OFFSET is None:
        return {}
    from safety import ArmSafetyClamp  # riuso diretto, stesso file del DAgger+BC

    clamp = ArmSafetyClamp(device=pred_action_raw.device)
    q_rel = state_raw[:, ARM_STATE_SLICE]
    q_arm = q_rel + ARM_JOINT_DEFAULT_OFFSET.to(q_rel.device)
    arm_action = pred_action_raw[:, :7]
    _ = clamp(arm_action, q_arm)  # popola clamp._below/_above per le stats
    return clamp.stats()


# --------------------------------------------------------------------------- #
# H. Fallback per dataset_to_policy_features — l'import ufficiale
#    (lerobot.datasets.feature_utils.dataset_to_policy_features) non esiste
#    in tutte le versioni/build di lerobot (si e' spostata/rinominata fra
#    release). Usato SOLO se l'import diretto fallisce — vedi il blocco
#    try/except in train_act_resnet18_pipeline.py e quick_check_env.py.
#    RICOSTRUZIONE, non copia del sorgente originale — DA VERIFICARE contro
#    il comportamento reale se la funzione ufficiale viene poi ritrovata
#    altrove nel pacchetto (preferisci sempre quella).
# --------------------------------------------------------------------------- #
def dataset_to_policy_features_fallback(features: dict) -> dict:
    """Mappa `dataset_metadata.features` (dict grezzo, chiavi tipo
    'observation.image'/'observation.state'/'action') nel formato
    {chiave: PolicyFeature(type=FeatureType.X, shape=...)} atteso da
    ACTConfig. Mappatura per NOME chiave (piu' affidabile del dtype, che
    puo' essere 'video' o 'image' a seconda della versione dataset):
      - 'action'                         -> FeatureType.ACTION
      - 'observation.image*' / dtype video/image -> FeatureType.VISUAL
      - tutto il resto (es. observation.state)    -> FeatureType.STATE
    """
    from lerobot.configs.types import FeatureType, PolicyFeature

    # Colonne di bookkeeping del dataset LeRobot — MAI feature del modello,
    # anche se compaiono in dataset_metadata.features. Il bug osservato:
    # senza questa esclusione finivano dentro input_features come se fossero
    # stato del robot (timestamp/indici trattati come dimensioni continue).
    _BOOKKEEPING_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index", "task"}

    out = {}
    for key, spec in features.items():
        if key in _BOOKKEEPING_KEYS:
            continue
        shape = tuple(spec["shape"])
        if key == "action":
            ftype = FeatureType.ACTION
        elif key.startswith("observation.image") or spec.get("dtype") in ("video", "image"):
            ftype = FeatureType.VISUAL
        else:
            ftype = FeatureType.STATE
        out[key] = PolicyFeature(type=ftype, shape=shape)
    return out


# --------------------------------------------------------------------------- #
# E. Plot curve Optuna — salvati su disco, chiamare UNA VOLTA a fine study
# --------------------------------------------------------------------------- #
def save_optuna_plots(study, out_dir) -> None:
    """Salva i plot tipici di Optuna come PNG (backend matplotlib — nessuna
    dipendenza plotly/kaleido aggiuntiva). Chiamare una sola volta dopo
    `study.optimize()`, non per trial.

    DA VERIFICARE: alcuni plot (param_importances, parallel_coordinate)
    richiedono piu' trial COMPLETE e piu' iperparametri variabili — con
    N_TRIALS=15 va bene, ma se molti trial finiscono PRUNED alcuni plot
    possono fallire: ogni chiamata e' avvolta in try/except per non bloccare
    la pipeline per un plot diagnostico opzionale."""
    from pathlib import Path as _Path

    out_dir = _Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import optuna.visualization.matplotlib as opt_mpl

    plots = {
        "optimization_history": opt_mpl.plot_optimization_history,
        "param_importances": opt_mpl.plot_param_importances,
        "parallel_coordinate": opt_mpl.plot_parallel_coordinate,
        "slice": opt_mpl.plot_slice,
    }
    for name, fn in plots.items():
        try:
            ax = fn(study)
            fig = ax.get_figure() if hasattr(ax, "get_figure") else ax.flatten()[0].get_figure()
            fig.tight_layout()
            fig.savefig(out_dir / f"optuna_{name}.png", dpi=150)
            print(f"[optuna_plots] salvato {name}.png")
        except Exception as e:  # noqa: BLE001 — plot diagnostico, non deve rompere la pipeline
            print(f"[optuna_plots][WARN] {name} fallito ({e}), continuo.")


# --------------------------------------------------------------------------- #
# F. Visualizzazione backbone — feature map ResNet18 + PCA embedding
#    Solo nel retrain finale, stesso intervallo delle immagini campione —
#    per capire DOVE/COME il backbone guarda l'input, non solo statistiche
#    scalari (backbone_health) o istogramma aggregato (log_embedding_histogram).
# --------------------------------------------------------------------------- #
def plot_backbone_feature_map(img_batch: torch.Tensor, raw_feat: torch.Tensor,
                               out_path, max_images: int = 4) -> None:
    """img_batch: (N,C,H,W) in [0,1]. raw_feat: (N,C',H',W') — output GREZZO
    del backbone PRIMA del pooling (BackboneFeatureHook.raw(), non .pooled()).

    Media sui canali -> heatmap spaziale, upsample a (H,W), overlay
    sull'input. Stesso spirito "Grad-CAM-lite" gia' usato per DINOv3
    (diario_ispezione_dinov3): qualitativo, non una metrica quantitativa —
    mostra DOVE il backbone attiva, non quanto bene lo fa."""
    import matplotlib.pyplot as plt
    import torch.nn.functional as F

    n = min(max_images, img_batch.shape[0], raw_feat.shape[0])
    heat = raw_feat[:n].mean(dim=1, keepdim=True)  # (n,1,H',W')
    heat = F.interpolate(heat, size=img_batch.shape[-2:], mode="bilinear", align_corners=False)
    heat = (heat - heat.amin(dim=(-2, -1), keepdim=True)) / (
        heat.amax(dim=(-2, -1), keepdim=True) - heat.amin(dim=(-2, -1), keepdim=True) + 1e-8
    )

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    for i in range(n):
        img = img_batch[i].permute(1, 2, 0).detach().float().cpu().clamp(0, 1).numpy()
        h = heat[i, 0].detach().float().cpu().numpy()
        axes[0, i].imshow(img); axes[0, i].set_title("input"); axes[0, i].axis("off")
        axes[1, i].imshow(img); axes[1, i].imshow(h, cmap="jet", alpha=0.5)
        axes[1, i].set_title("backbone attention"); axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_embedding_pca(pooled: torch.Tensor, out_path) -> None:
    """pooled: (N, D) embedding gia' pool-ati (stesso tensore di
    backbone_health/log_embedding_histogram). PCA a 2 componenti via SVD
    puro PyTorch (torch.pca_lowrank) — nessuna dipendenza sklearn aggiuntiva."""
    import matplotlib.pyplot as plt

    x = pooled.detach().float().cpu()
    x = x - x.mean(dim=0, keepdim=True)
    try:
        _, _, v = torch.pca_lowrank(x, q=2)
        proj = x @ v[:, :2]
    except Exception as e:  # noqa: BLE001 — plot diagnostico
        print(f"[plot_embedding_pca][WARN] PCA fallita ({e}), salto il plot.")
        return

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(proj[:, 0], proj[:, 1], s=8, alpha=0.6)
    ax.set_title("Embedding backbone — proiezione PCA (2D)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# G. Versioni Plotly (interattive) degli stessi plot — stessi dati, resa
#    piu' "accattivante"/esplorabile (zoom, hover). Salvate come .html, NON
#    richiedono kaleido (che serve solo per l'export PNG statico, qui non
#    attivato apposta — dipendenza pesante/fragile non necessaria: l'HTML
#    basta per esplorare i risultati offline o embeddarlo in wandb).
#    Richiede `pip install plotly` — import guardato: se assente, no-op con
#    warning, la pipeline prosegue con le sole versioni matplotlib.
# --------------------------------------------------------------------------- #
def save_optuna_plots_plotly(study, out_dir) -> None:
    """Stessi 4 plot di save_optuna_plots(), backend Optuna nativo Plotly
    (`optuna.visualization`, non `.matplotlib`) — stesse funzioni, stessi nomi,
    nessuna logica di plotting reimplementata a mano."""
    from pathlib import Path as _Path

    out_dir = _Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import optuna.visualization as opt_viz
    except Exception as e:  # noqa: BLE001
        print(f"[optuna_plots_plotly][WARN] plotly non disponibile ({e}) — "
              f"salto, restano valide le versioni matplotlib.")
        return

    plots = {
        "optimization_history": opt_viz.plot_optimization_history,
        "param_importances": opt_viz.plot_param_importances,
        "parallel_coordinate": opt_viz.plot_parallel_coordinate,
        "slice": opt_viz.plot_slice,
    }
    for name, fn in plots.items():
        try:
            fig = fn(study)
            fig.write_html(str(out_dir / f"optuna_{name}.html"))
            print(f"[optuna_plots_plotly] salvato {name}.html")
        except Exception as e:  # noqa: BLE001 — plot diagnostico, non deve rompere la pipeline
            print(f"[optuna_plots_plotly][WARN] {name} fallito ({e}), continuo.")


def plot_embedding_pca_plotly(pooled: torch.Tensor, out_path):
    """Stessa proiezione PCA 2D di plot_embedding_pca(), versione interattiva
    (hover/zoom). Ritorna la Figure (utile per loggarla anche su wandb via
    `wandb.Plotly(fig)`), oppure None se plotly non e' disponibile o la PCA
    fallisce — MAI un'eccezione che risale al training loop."""
    try:
        import plotly.express as px
    except Exception as e:  # noqa: BLE001
        print(f"[plot_embedding_pca_plotly][WARN] plotly non disponibile ({e}) — salto.")
        return None

    x = pooled.detach().float().cpu()
    x = x - x.mean(dim=0, keepdim=True)
    try:
        _, _, v = torch.pca_lowrank(x, q=2)
        proj = (x @ v[:, :2]).numpy()
    except Exception as e:  # noqa: BLE001
        print(f"[plot_embedding_pca_plotly][WARN] PCA fallita ({e}), salto.")
        return None

    try:
        fig = px.scatter(x=proj[:, 0], y=proj[:, 1],
                          title="Embedding backbone — proiezione PCA (2D, interattiva)")
        fig.update_traces(marker=dict(size=6, opacity=0.6))
        fig.write_html(str(out_path))
        return fig
    except Exception as e:  # noqa: BLE001
        print(f"[plot_embedding_pca_plotly][WARN] rendering/salvataggio fallito ({e}), salto.")
        return None