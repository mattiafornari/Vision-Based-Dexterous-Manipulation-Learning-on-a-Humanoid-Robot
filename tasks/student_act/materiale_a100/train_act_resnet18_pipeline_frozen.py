"""
train_act_resnet18_pipeline.py — ACT + ResNet18 (stock LeRobot) su dataset G1
pick&place. Estende train_act_resnet18_optuna.py con:

  - EMA (only in the retrain finale, NOT nei trial Optuna — vedi ema.py)
  - Augmentation image on/off (act_offline_metrics.build_image_augmentation)
  - AMP bf16 nativo A100 (autocast su forward+loss, niente GradScaler: bf16
    NOT ha bisogno di loss scaling come fp16 — range dinamico uguale a fp32)
  - Logging immagini + istogramma embedding (only in the retrain finale, per
    restare dentro il budget W&B 3.7/5GB — zero upload di checkpoint/artifact,
    unchanged rispetto allo script originale)
  - Early stopping spostato da val_loss grezza a val/reg/nrmse_mean (vedi
    motivazione in the messaggio che accompagna this file)
  - persistent_workers + prefetch_factor sui DataLoader
  - joint_limit_diagnostic available ma disattivato (ARM_STATE_SLICE da
    compilare in act_offline_metrics.py)
  - torch.compile: NOT abilitato di default (vedi flag COMPILE_FINAL_MODEL)

UN only ENTRYPOINT (`main()`): Optuna sweep -> retrain del best trial. Stessa
sequenza of the script originale, NOT un file separato per ciascuna fase —
coerente with the richiesta di un only file che lancia l'intera pipeline.

Esperimento STANDALONE (NOT Tier2 vincolato a Tier1 DINOv3) — Optuna pieno
sin da subito. Success rate here and only diagnostico, NOT and il confronto di
tesi con DAgger+BC (backbone diverso, regime diverso, no ablation).

FILE DA COPIARE IN /workspace previously DI LANCIARE (puro PyTorch, zero dip. Isaac):
    backbone.py               -> backbone_health() (already presente)
    metrics.py                -> regression_metrics, capture_preclip_norm (already presente)
    misc.py                   -> set_seed, make_logger (already presente)
    safety.py                 -> ArmSafetyClamp, ARM_JOINT_ORDER (already presente, ora riusato
                                  also here for the diagnostic optional)
    ema.py                    -> new, this pacchetto
    act_offline_metrics.py    -> new, this pacchetto

TO VERIFY previously BEFORE LAUNCH (una volta, a hand — inherited from the script
originale, unchanged):
  1. Import path esatti (`examples/tutorial/act/act_training_example.py`).
  2. `policy.forward(batch)` -> `(loss, loss_dict)`, stampa `loss_dict.keys()`.
  3. name del backbone stock: `policy.model.backbone` (per DINOv3 sara'
     `image_backbone` — vedi Note in the file DINOv3 when arriverai li').
  4. Normalizzazione MEAN_STD via `make_pre_post_processors`.

DA CONFERMARE on the TUO DATASET:
  - `dataset_metadata.total_episodes` == 500
  - shape/dtype: `observation.image`, `observation.state` (36), `action` (9).

TO COMPLETE previously to enable IL DIAGNOSTIC joint limits (optional):
  - `act_offline_metrics.ARM_STATE_SLICE` — slice dei 7 giunti arm dentro
    `observation.state` (36-dim). Lasciato a None: la metrica remains assente
    dai log finche' do not confermi, no numero silenziosamente sbagliato.

============================================================================
PATCH STABILITA' (this versione, rispetto a quella in produzione che ha
prodotto il kill a step ~6000 e ~5270 sullo stesso run "without RSI"):

  1. DATASET_ROOT/DATASET_REPO_ID/OUTPUT_DIR -> dataset dr_norsi (500 episodi,
     DR enabled, rsi_seed removed). The new OUTPUT_DIR directory is dedicated:
     with the stessa di previously, optuna.create_study(load_if_exists=True)
     avrebbe loaded uno study con trial valutati su dataset precedenti.

  2. MAX_GRAD_NORM: 10.0 -> 1.0. La soglia 10.0 NOT ha impedito l'esplosione
     (il coefficiente di clip min(1, 10/norma) diventa already minuscolo when
     la norma and 1e11+, ma il danno alla direzione del gradiente and
     probabilmente already fatto previously che la norma diventi cosi' estrema).
     Soglia more stretta, in linea con le ricette standard per transformer.

  3. optimizer_lr sweep range: [1e-5, 1e-3] -> [1e-5, 6e-4]. Causa more
     diretta e verificabile dell'incidente storico: il run che ha esploso a
     step ~5270/6000 aveva lr initial = 1e-3 esatto (back-calcolato from the
     scheduler coseno sui values di opt/lr in the log) — that is il old ceiling
     del search space, NOT trial#14. Con 6e-4 quel value and strutturalmente
     unreachable da un new sweep.

  4. KILL CRITERION missing, ora Added: previously di this patch il loop
     controllava only `math.isfinite(loss)` — ma la loss puo' restare finita
     per centinaia di step while il gradiente pre-clip diverge a inf (il
     clip stesso do not previene, arriva after che il calcolo and already esploso:
     scala per min(1, tau/inf)=0, azzera l'update ma NOT impedisce che sia
     already success). Added un explicit check su pre_clip_norm NOT-finite,
     con kill immediato + alert — sintomo tipico di instabilita' del ramo
     KLD/VAE (kl_weight alto + logvar che diverge, verified: modeling_act.py
     stock NOT clampa log_sigma_x2_hat) o LR troppo alta.

  5. Stampa terminale: removed il filtro "loss_components" (ora l1_loss/
     kld_loss visibili ad ogni print, NOT only su W&B) e slice allargata da
     [:8] a [:24] — coi campi extra di act_grad_norms() (ogni METRICS_INTERVAL)
     i primi 8 tagliavano via proprio le norme per-componente
     (decoder/vae_encoder/action_head) utili a isolare la fonte real di
     un'esplosione.

  6. main(): salta lo sweep se lo study ha already >= N_TRIALS completati
     (rilevante only in caso di resume after un'interruzione parziale).

  7. checkpoint_final: saved explicitly also preprocessor/postprocessor
     (pattern LeRobot ufficiale, NOT inclusi da policy.save_pretrained()) —
     serve al bridge di eval Isaac Lab (act_server.py) che li load from the
     stessa cartella del checkpoint.

  8. multiprocessing_context: 'forkserver' (provato per evitare il re-import
     ad ogni trial) -> tornato a 'spawn'. Il forkserver condiviso per l'intero
     processo ha causato un crash ("pickle data was truncated") al confine
     fra un trial and the successivo — persistent_workers=True tiene vivi i
     worker del trial N while il forkserver serve already le richieste di fork
     del trial N+1, race NOT risolta. 'spawn' paga il re-import per trial ma
     NOT condivide un server fra trial.

NOT toccato in this patch (fuori scope, only bug cosmetico NOT di
stabilita'): il logging immagini in IMAGE_LOG_INTERVAL usa il tensore
already preprocessato (normalizzato) instead del raw [0,1] — produce immagini
"lavate" su W&B ma NOT tocca training/loss/gradiente. Se vuoi lo risolviamo
a parte.
============================================================================
"""

from __future__ import annotations

import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import optuna
import torch
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    # not present in this versione/build di lerobot (moved or renamed
    # fra release) — fallback locale, vedi act_offline_metrics.py sezione H.
    # Stampa un avviso once so it is not overlooked.
    print("[import][WARN] lerobot.datasets.feature_utils.dataset_to_policy_features non trovata — "
          "uso il fallback locale act_offline_metrics.dataset_to_policy_features_fallback. "
          "Verifica comunque dove si trova nella tua versione (grep -rn 'def dataset_to_policy_features' "
          "/lerobot/src/lerobot/), il fallback e' una ricostruzione non una copia del sorgente ufficiale.")
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from misc import set_seed, make_logger
from metrics import regression_metrics, capture_preclip_norm, vae_posterior_diagnostics
from backbone import backbone_health
from ema import EMA
from act_offline_metrics import (
    build_image_augmentation,
    chunk_motion_quality,
    log_sample_images,
    log_embedding_histogram,
    joint_limit_diagnostic,
    save_optuna_plots,
    save_optuna_plots_plotly,
    plot_backbone_feature_map,
    plot_embedding_pca,
    plot_embedding_pca_plotly,
)

# ============================================================================
# CONFIG GENERALE
# ============================================================================
# Dataset "dr_norsi": 500 episodi, DR enabled, rsi_seed removed. Convertito da
# npz_to_lerobot_v3.py in /workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi
# (2 file video: file-000.mp4, file-001.mp4 — schema v3.0 file-based).
DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts_dr_norsi"
TASK_DESCRIPTION = "pick the object from the desk and place it in the container"

# NEW directory, dedicated to this dataset — intentional, not incidental:
# with the stessa OUTPUT_DIR di previously, optuna.create_study(load_if_exists=True)
# caricherebbe lo study con i trial already valutati sui dataset precedenti
# (con/senza DR, con RSI) — mescolando risultati non comparabili nello stesso
# study, o peggio NOT relaunching new trials se N_TRIALS appears already covered.
#OUTPUT_DIR = Path("/workspace/runs/act_resnet18_pipeline_dr_norsi")
#OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#OUTPUT_DIR = Path("/workspace/runs/act_resnet18_pipeline_dr_norsi_fixedlr")
#OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path("/workspace/runs/act_resnet18_pipeline_dr_norsi_frozen")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_CUT = 150
EPISODE_LEN = 400
CUT = EPISODE_LEN - N_CUT  # 250

#FREEZE_BACKBONE = False  # ResNet18 allenato end-to-end (standard ACT) — asimmetria
                          # attesa/dichiarata rispetto a DINOv3 frozen, NOT un bug
FREEZE_BACKBONE = True  # ResNet18 frozen (per confronto con DINOv3 frozen)

ACTION_NAMES = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_yaw", "wrist_roll", "wrist_pitch", "alpha_fingers", "alpha_thumb",
)

DIVERGENCE_THRESHOLD = 0.5
# Abbassato da 10.0: osservato NOT prevenire l'esplosione del gradiente in
# due run separati (kill a step ~6000 e ~5270) — con soglia 10.0 il
# coefficiente di clip (min(1, 10/norma)) diventa already minuscolo when la
# norma and nell'ordine of 1e11+, ma il danno alla direzione del gradiente and
# probabilmente already fatto un po' previously che la norma diventi cosi' estrema.
# Una soglia more stretta, in linea con le ricette standard per transformer
# (0.5-2.0, non 10), dovrebbe intervenire prima che l'esplosione si inneschi.
MAX_GRAD_NORM = 1.0
EARLY_STOP_PATIENCE_EVALS = 5

# 0.11 (NOT 0.10): matcha ESATTAMENTE launch_stockA.py — ceil(450*0.11)=50
# -> train=400/val=50/test=50 (80%/10%/10%), stessi ID episode di stockA.
VAL_EPISODE_FRACTION = 0.11
SEED = 42

# SWEEP_STEPS dimezzato (8000->4000): mantiene la STESSA esposizione a
# campioni per trial (8000*64 == 4000*128) ora che BATCH_SIZE raddoppia —
# altrimenti ogni trial would require 2x without motivo, per un segnale-proxy che
# NOT deve essere preciso quanto il retrain finale.
SWEEP_STEPS = 4_000
SWEEP_EVAL_EVERY = 500
# FINAL_STEPS unchanged a 40_000: con BATCH_SIZE=128 da' 40_000*128=5.12M
# campioni visti, IDENTICO a stockA (80_000*64=5.12M). previously (batch=64,
# stesso 40_000) era la META' dell'esposizione di stockA — gap real del tuo
# script originale, risolto come effetto collaterale di this bump di batch.
#FINAL_STEPS = 40_000
FINAL_STEPS = 15_000
FINAL_EVAL_EVERY = 1_000
METRICS_INTERVAL = 500
HIST_INTERVAL_MULT = 5
PRINT_INTERVAL = 100
CHECKPOINT_INTERVAL = 2000
IMAGE_LOG_INTERVAL = 5_000   # only in the retrain finale (vedi log_extras below)

BATCH_SIZE = 128   # da 64: A100 80GB con AMP bf16 regge comodamente. Sali a
                    # 256 only after aver verified memoria libera real (vedi
                    # Note sui 45GB "fantasma" — nvidia-smi sull'HOST, NOT in the
                    # container). A 256 servirebbe also dimezzare di new
                    # FINAL_STEPS (20_000) e SWEEP_STEPS (2_000) per restare
                    # alla stessa esposizione-campioni, stessa logica above.
GRAD_ACCUM_STEPS = 1
N_TRIALS = 15

# Dimezzato (500->250): "linear scaling rule" (Goyal et al. 2017) — il warmup
# si measures in CAMPIONI visti, NOT in step; raddoppiando il batch, dimezzare
# gli step di warmup mantiene lo stesso numero di campioni di warmup
# (500*64 == 250*128).
WARMUP_STEPS = 250
MIN_LR_RATIO = 0.05

NUM_WORKERS = 4   # da 8: 96 thread logici disponibili (2 socket x 24 core x
                    # 2 thread), margine ampio also con l'augmentation attiva.

# --- new flag rispetto allo script originale ------------------------------
USE_AMP = True                 # bf16 autocast, nativo su A100 — niente GradScaler
AMP_DTYPE = torch.bfloat16
USE_AUGMENTATION = True         # toggle "augmentation on/off" of the riga bonus
USE_EMA_FINAL_ONLY = True       # EMA only in the retrain finale, mai nei trial Optuna
EMA_DECAY = 0.999
EARLY_STOP_METRIC = "val/reg/nrmse_mean"   # instead of val_loss grezza — vedi Note in testa
COMPILE_FINAL_MODEL = False     # torch.compile SPENTO di default (vedi motivazione in testa)
PREFETCH_FACTOR = 4

# Per rilanciare without optuna se NOT serve more
#SKIP_SWEEP = True  # nuovo flag, in cima al file coi altri
SKIP_SWEEP = False

class KillCriteriaTriggered(Exception):
    pass


def _seed_worker(worker_id: int) -> None:
    """Da passare a `DataLoader(worker_init_fn=...)`. without this, ogni
    worker process (num_workers>0) ha un proprio stato random/numpy NOT
    derivato deterministicamente dal seed del processo principale — gap
    real di riproducibilita' (rilevante here because' l'augmentation
    torchvision usa random/numpy dentro i worker). `set_seed()` da only, in the
    processo principale, do not copre: i worker sono processi separati
    (fork/spawn) con stato RNG proprio."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def _make_generator(seed: int) -> torch.Generator:
    """Generator dedicato per lo shuffling del DataLoader — rende also
    l'ORDINE di shuffling riproducibile (torch.manual_seed globale da only
    NOT basta se il DataLoader usa un RNG interno NOT legato ad esso in all
    le versioni/config)."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def wandb_alert(wandb_run, title: str, text: str, level: str = "WARN") -> None:
    """level: 'INFO'|'WARN'|'ERROR' (wandb.AlertLevel). Richiede l'alert email
    abilitata in User Settings -> Alerts sul tuo account W&B.

    W&B applica un rate-limit interno (~1 alert/minuto per titolo identico):
    non aspettarti un'email per OGNI occorrenza se la condizione si ripete
    rapidamente — e' il comportamento nativo di W&B, non un bug qui."""
    if wandb_run is None:
        return
    import wandb
    level_map = {"INFO": wandb.AlertLevel.INFO, "WARN": wandb.AlertLevel.WARN, "ERROR": wandb.AlertLevel.ERROR}
    wandb_run.alert(title=title, text=text, level=level_map.get(level, wandb.AlertLevel.WARN))


def send_pipeline_alert(title: str, text: str, level: str = "WARN") -> None:
    """Crea un run W&B DEDICATO e a vita breve only per this alert, poi lo
    chiude subito — MAI un run tenuto aperto per tutta la durata of the sweep.

    Motivo (bug real osservato): wandb.init() and globale per processo. Un
    run "orchestratore" tenuto aperto per l'intero sweep entra in collisione
    con ogni wandb.init() dei logger per-trial (ognuno lo "riusa" instead of
    crearne uno new, comportamento di default con reinit='default') — and the
    finally: logger.close() del PRIMO trial chiude quel run condiviso,
    troncando l'orchestratore previously che possa ricevere qualunque alert
    successivo. reinit='create_new' here evita la collisione, a costo di un
    run W&B in more per ogni alert (trascurabile)."""
    try:
        import wandb
        #run = wandb.init(project="g1-act-resnet18-dr-norsi", name="pipeline_alert",
        #                  job_type="orchestrator", reinit="create_new")
        run = wandb.init(project="g1-act-resnet18-dr-norsi-frozen", name="pipeline_alert",
                  job_type="orchestrator", reinit="create_new")
        wandb_alert(run, title, text, level)
        run.finish()
    except Exception as e:  # noqa: BLE001 — un alert fallito NOT deve mai bloccare la pipeline
        print(f"[pipeline_alert][WARN] invio alert W&B fallito ({e}) — proseguo comunque.")


# ============================================================================
# Dataset — split episodi train/val + taglio N=150
# ============================================================================
def build_train_val_subsets(dataset: LeRobotDataset, seed: int = SEED):
    """train/val — STESSA procedura deterministica di launch_stockA.py (stesso
    seed=42, stessa sequenza: shuffle intero -> primi 50 = test -> shuffle del
    resto -> coda = val). I 50 episodi di test sono ESCLUSI here, NOT
    restituiti: sono IDENTICI a quelli mai visti da stockA, e this script
    do not deve toccare in alcun modo (niente training, niente validazione,
    niente early-stop) — il confronto finale ACT-ResNet18/DINOv3/DAgger+BC
    deve girare sullo STESSO test set per all, altrimenti i numeri NOT sono
    comparabili fra loro. Il test va valutato only in uno script di eval
    separato, mai here."""
    n_episodes = dataset.meta.total_episodes
    r = random.Random(seed)
    ids = list(range(n_episodes))
    r.shuffle(ids)
    test_ids = set(ids[:50])          # IDENTICI a launch_stockA.py — only esclusi
    train_val_ids = ids[50:]
    r.shuffle(train_val_ids)          # stessa seconda shuffle di launch_stockA.py

    n_val = math.ceil(len(train_val_ids) * VAL_EPISODE_FRACTION)  # ceil(450*0.11)=50, come stockA
    val_episodes = set(train_val_ids[-n_val:])   # "coda" — stesso criterio di eval_split lerobot-train
    train_episodes = set(train_val_ids[:-n_val])

    # Filtro CUT: instead of leggere dataset.hf_dataset["frame_index"] grezzo
    # (semantica NON verificata), uso dataset.meta.episodes["dataset_from_index"]
    # per calcolare la posizione LOCALE di ogni riga dentro il proprio episode.
    # Attributo CONFERMATO dal sorgente real di lerobot_train.py (that used
    # per costruire EpisodeAwareSampler in stockA) — NOT more un'assunzione,
    # corrected rispetto al attempt precedente (dataset.episode_data_index,
    # name mai verified).
    ep_from = dataset.meta.episodes["dataset_from_index"]
    ep_col = dataset.hf_dataset["episode_index"]

    train_idx, val_idx = [], []
    for i, ep in enumerate(ep_col):
        ep = int(ep)
        start = int(ep_from[ep])
        local_frame = i - start  # 0-based, posizione dentro l'episode
        if local_frame >= CUT:
            continue
        if ep in train_episodes:
            train_idx.append(i)
        elif ep in val_episodes:
            val_idx.append(i)
        # ep in test_ids -> scartato, mai used in this script

    print(f"[dataset] episodi train={len(train_episodes)} val={len(val_episodes)} "
          f"test(esclusi, non usati qui)={len(test_ids)} "
          f"| frame train={len(train_idx)} val={len(val_idx)} (CUT={CUT})")
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def make_delta_timestamps(delta_indices, fps: int):
    return [0] if delta_indices is None else [i / fps for i in delta_indices]


def _lr_mult_at(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    t = min(max((step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1), 0.0), 1.0)
    cos = 0.5 * (1 + math.cos(math.pi * t))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cos


# ============================================================================
# Policy + optimizer
# ============================================================================
def build_policy(trial_params: dict, input_features, output_features) -> ACTConfig:
    return ACTConfig(
        input_features=input_features,
        output_features=output_features,
        dropout=trial_params["dropout"],
        kl_weight=trial_params["kl_weight"],
        optimizer_lr=trial_params["optimizer_lr"],
        optimizer_weight_decay=trial_params["optimizer_weight_decay"],
        optimizer_lr_backbone=(0.0 if FREEZE_BACKBONE else trial_params["optimizer_lr_backbone"]),
    )


"""def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    if FREEZE_BACKBONE:
        for p in policy.model.backbone.parameters():
            p.requires_grad_(False)
        params = [p for p in policy.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)
    # 2 param group (main + backbone), differential LR nativo LeRobot.
    # Nessun layer-wise decay aggiuntivo: overengineering non giustificato su
    # ResNet18 (12M param) + decoder ACT piccolo.
    return torch.optim.AdamW(policy.get_optim_params())"""
def build_optimizer(policy: ACTPolicy, cfg: ACTConfig):
    if FREEZE_BACKBONE:
        for p in policy.model.backbone.parameters():
            p.requires_grad_(False)
        params = [p for p in policy.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=cfg.optimizer_lr,
                                 weight_decay=cfg.optimizer_weight_decay)
    # Costruzione ESPLICITA dei 2 gruppi — NOT get_optim_params() che usa
    # cfg.optimizer_lr (default ACT 1e-3) instead of trial_params passato via cfg.
    # Bug confermato: checkpoint final_best_retrain aveva initial_lr=0.001 in the
    # group main nonostante best_trial optimizer_lr=2.373e-4.
    backbone_ids = {id(p) for p in policy.model.backbone.parameters()}
    main_params = [p for p in policy.parameters()
                   if p.requires_grad and id(p) not in backbone_ids]
    backbone_params = [p for p in policy.model.backbone.parameters()
                       if p.requires_grad]
    return torch.optim.AdamW([
        {"params": main_params,     "lr": cfg.optimizer_lr,
         "weight_decay": cfg.optimizer_weight_decay},
        {"params": backbone_params, "lr": cfg.optimizer_lr_backbone,
         "weight_decay": cfg.optimizer_weight_decay},
    ])


def gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
                          device: torch.device, out_path) -> None:
    """Probe once, previously of the sweep Optuna (NOT ad ogni trial): costruisce
    una policy ACT real con BATCH_SIZE corrente, fa UN forward+backward+
    optimizer.step() su un batch VERO preso da train_ds (niente shape
    estimated), measures peak memory, then frees everything. Writes a
    report su disco + stdout. Mai deve bloccare il training real — qualunque
    eccezione here and catturata e loggata come warning."""
    if device.type != "cuda":
        print("[gpu_preflight] device non CUDA, salto.")
        return

    torch.cuda.reset_peak_memory_stats(device)
    free_before, total = torch.cuda.mem_get_info(device)

    ok, err = True, None
    peak = peak_reserved = weights_mem = None
    policy = optimizer = None
    try:
        probe_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        raw_batch = next(iter(probe_loader))
        raw_batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_batch.items()}

        cfg = build_policy(
            {"dropout": 0.1, "kl_weight": 10.0, "optimizer_lr": 1e-4,
             "optimizer_weight_decay": 1e-4, "optimizer_lr_backbone": 1e-5},
            input_features, output_features,
        )
        policy = ACTPolicy(cfg).to(device)
        optimizer = build_optimizer(policy, cfg)
        weights_mem = torch.cuda.memory_allocated(device)

        preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=dataset_stats)
        batch = preprocessor(raw_batch)

        amp_ctx = torch.autocast(device_type="cuda", dtype=AMP_DTYPE) if USE_AMP else nullcontext()
        with amp_ctx:
            loss, _ = policy(batch)
        loss.backward()
        optimizer.step()
        peak = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
    except Exception as e:  # noqa: BLE001 — probe diagnostico, NOT deve MAI bloccare il training vero
        ok, err = False, f"{type(e).__name__}: {e}"
    finally:
        del policy, optimizer
        torch.cuda.empty_cache()

    lines = [
        f"GPU: {torch.cuda.get_device_name(device)}",
        f"Memoria totale GPU: {total / 1e9:.1f} GB",
        f"Memoria libera PRIMA del probe: {free_before / 1e9:.1f} GB "
        f"(gia' occupato da altro: {(total - free_before) / 1e9:.1f} GB)",
        f"BATCH_SIZE testato: {BATCH_SIZE}, AMP={USE_AMP} ({AMP_DTYPE if USE_AMP else 'n/a'})",
    ]
    if ok:
        lines += [
            f"Memoria pesi+optimizer (statica, prima del batch): {weights_mem / 1e9:.2f} GB",
            f"Memoria di PICCO (1 iterazione forward+backward+step): "
            f"{peak / 1e9:.2f} GB allocata / {peak_reserved / 1e9:.2f} GB riservata",
            f"Margine stimato rispetto al libero attuale: {(free_before - peak) / 1e9:.2f} GB",
        ]
        if peak > free_before:
            lines.append(f"[ATTENZIONE] la memoria di picco SUPERA quella libera attuale — "
                          f"rischio OOM concreto a BATCH_SIZE={BATCH_SIZE}. Riduci BATCH_SIZE o "
                          f"alza GRAD_ACCUM_STEPS prima di lanciare lo sweep.")
    else:
        lines.append(f"[WARN] probe forward/backward fallito ({err}) — stima non disponibile qui, "
                      f"nessun blocco al training reale (puo' comunque fallire piu' avanti se la causa "
                      f"e' davvero memoria).")

    report = "\n".join(lines)
    print("\n[gpu_preflight]\n" + report + "\n")
    try:
        Path(out_path).write_text(report)
    except Exception as e:  # noqa: BLE001
        print(f"[gpu_preflight][WARN] scrittura report fallita ({e}), stampato solo a stdout.")


# ============================================================================
# Checkpoint / resume — only su disco, MAI wandb.save/log_artifact
# ============================================================================
def save_checkpoint(path: Path, policy: ACTPolicy, optimizer, step: int, best_val: float,
                     ema: EMA | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": policy.state_dict(), "optimizer": optimizer.state_dict(),
               "step": step, "best_val": best_val}
    if ema is not None:
        payload["ema"] = ema.state_dict()
    torch.save(payload, path)


def try_resume(path: Path, policy: ACTPolicy, optimizer, ema: EMA | None = None) -> tuple[int, float]:
    if not path.exists():
        return 0, math.inf
    device = next(policy.parameters()).device
    ckpt = torch.load(path, map_location=device)
    policy.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None and "ema" in ckpt:
        ema.load_state_dict(ckpt["ema"])
    print(f"[resume] {path.name}: ripreso da step {ckpt['step']} (best_val={ckpt['best_val']:.4f})")
    return ckpt["step"], ckpt["best_val"]


# ============================================================================
# Diagnostica per-componente (invariata rispetto allo script originale)
# ============================================================================
@torch.no_grad()
def act_grad_norms(policy: ACTPolicy, lr: float, prefix: str = "grad") -> dict[str, float]:
    components = [("backbone", policy.model.backbone),
                  ("encoder", policy.model.encoder),
                  ("decoder", policy.model.decoder),
                  ("action_head", policy.model.action_head)]
    if hasattr(policy.model, "vae_encoder"):
        components.append(("vae_encoder", policy.model.vae_encoder))

    out, total_sq, all_finite = {}, 0.0, True
    for name, module in components:
        sq = wsq = 0.0
        finite = True
        for p in module.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            finite &= bool(torch.isfinite(g).all())
            sq += g.pow(2).sum().item()
            wsq += p.detach().pow(2).sum().item()
        norm = sq ** 0.5
        out[f"{prefix}/norm/{name}"] = norm
        out[f"{prefix}/update_ratio/{name}"] = (lr * norm) / max(wsq ** 0.5, 1e-8)
        out[f"{prefix}/finite/{name}"] = float(finite)
        total_sq += sq
        all_finite &= finite
    out[f"{prefix}/norm/total"] = total_sq ** 0.5
    out[f"{prefix}/finite/all"] = float(all_finite)
    return out


class BackboneFeatureHook:
    def __init__(self, backbone_module: torch.nn.Module):
        self._feat = None
        backbone_module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        t = out[list(out.keys())[0]] if isinstance(out, dict) else out
        if isinstance(t, (list, tuple)):
            t = t[-1]
        self._feat = t.detach()

    def pooled(self) -> torch.Tensor | None:
        if self._feat is None:
            return None
        f = self._feat
        return f.mean(dim=(-2, -1)) if f.dim() == 4 else f.flatten(1)

    def raw(self) -> torch.Tensor | None:
        """Output grezzo del backbone previously del pooling — (N,C,H,W) se conv.
        used only for the plot 'backbone attention', NOT per le metriche
        scalari che restano on .pooled()."""
        return self._feat

class LatentStatsHook:
    """Cattura mu/logvar da vae_encoder_latent_output_proj — CONFERMATO su
    modeling_act.py real (github lerobot): output (N, 2*latent_dim),
    split [mu, logvar] in quest'ordine, no inversione. Attivo only
    durante training (use_vae and self.training)."""
    def __init__(self, module: torch.nn.Module):
        self._out = None
        module.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._out = out.detach()

    def split(self):
        if self._out is None:
            return None, None
        d = self._out.shape[-1] // 2
        return self._out[..., :d], self._out[..., d:]

def log_computational_graph(policy: ACTPolicy, sample_batch: dict, logger, out_dir: Path):
    try:
        from torchviz import make_dot
        loss, _ = policy(sample_batch)
        dot = make_dot(loss, params=dict(policy.named_parameters()))
        png_path = out_dir / "computational_graph"
        dot.render(str(png_path), format="png", cleanup=True)
        print(f"[graph] salvato in {png_path}.png")
        wandb_run = getattr(logger, "wandb", None)
        if wandb_run is not None:
            import wandb
            wandb_run.log({"graph/computational_graph": wandb.Image(str(png_path) + ".png")}, step=0)
    except Exception as e:  # noqa: BLE001
        print(f"[graph][WARN] logging grafo fallito ({e}), proseguo senza.")


# ============================================================================
# Training loop
# ============================================================================
def train_one_config(
    trial_params: dict,
    input_features, output_features, dataset_stats,
    train_ds, val_ds,
    n_steps: int, eval_every: int,
    run_name: str,
    optuna_trial: optuna.Trial | None,
    device: torch.device,
    resume: bool = False,
    is_final_run: bool = False,   # <-- new: abilita EMA + image logging only here
) -> float:
    # Determinismo pieno (cudnn.deterministic=True) only in the retrain finale:
    # and li' che serve il numero riproducibile for the tesi; nei trial Optuna
    # would require velocita' without beneficio (si esplora, NOT si riporta il
    # result). Stesso principio di EMA/image-logging: rigore massimo only
    # where il numero conta.
    set_seed(SEED, deterministic=is_final_run)
    if device.type == "cuda":
        # Esplicito come in lerobot_train.py ufficiale (NOT era here) — TF32
        # per i matmul su Ampere+ (A100), guadagno di velocita' without impatto
        # pratico on the qualita' per this tipo di training.
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = build_policy(trial_params, input_features, output_features)
    policy = ACTPolicy(cfg)
    if FREEZE_BACKBONE:
        for p in policy.model.backbone.parameters():
            p.requires_grad_(False)
    policy.train()
    policy.to(device)
    if device.type == "cuda":
        # channels_last aiuta le conv del backbone ResNet18 su Tensor Core —
        # no effetto on the resto of the rete (transformer/MLP NOT ne beneficiano
        # ma NOT ne soffrono).
        policy.model.backbone.to(memory_format=torch.channels_last)

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_stats)

    optimizer = build_optimizer(policy, cfg)
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
    backbone_hook = BackboneFeatureHook(policy.model.backbone)
    latent_hook = LatentStatsHook(policy.model.vae_encoder_latent_output_proj)
    ema = EMA(policy, decay=EMA_DECAY) if (is_final_run and USE_EMA_FINAL_ONLY) else None
    augment = build_image_augmentation(USE_AUGMENTATION)

    if COMPILE_FINAL_MODEL and is_final_run:
        # TO VERIFY: policy.forward(batch: dict) con torch.compile — input
        # a dict + branch VAE stocastico possono rompere il tracing. Provare
        # separatamente previously di fidarsi in una run lunga.
        policy = torch.compile(policy)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
        persistent_workers=(NUM_WORKERS > 0), prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        worker_init_fn=_seed_worker, generator=_make_generator(SEED),
        # 'spawn', NOT il default 'fork' su Linux: forkare after policy.to(device)
        # (CUDA gia' inizializzato nel padre) + un decoder video (torchcodec/
        # ffmpeg) NOT fork-safe and the cause more probabile del "decodeAVFrame:
        # Invalid data" osservato — root cause, NOT only il retry/skip above
        # (che resta come rete di sicurezza per altri transitori, es. I/O).
        # Note: 'forkserver' era stato provato al posto of 'spawn' per evitare
        # il re-import completo (torch/lerobot/optuna) ad ogni DataLoader
        # creato (15 trial + retrain) — ma ha causato un crash del processo
        # forkserver condiviso ("pickle data was truncated") esattamente al
        # confine fra un trial and the successivo, con persistent_workers=True
        # che tiene vivi i worker del trial precedente while il forkserver
        # (UNICO per l'intero processo Python, non uno per DataLoader) prova
        # a servire le nuove richieste di fork del trial successivo — race
        # NOT risolta, NOT vale il rischio su uno sweep di ore. 'spawn' paga
        # il re-import ma and maturo e NOT condivide un server fra trial.
        multiprocessing_context="spawn" if NUM_WORKERS > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=max(2, NUM_WORKERS // 2), pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0), prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        worker_init_fn=_seed_worker,
        multiprocessing_context="spawn" if NUM_WORKERS > 0 else None,
    )

    run_dir = OUTPUT_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stop_sentinel = run_dir / "STOP_EARLY"
    last_ckpt_path = run_dir / "checkpoint_last.pt"
    best_ckpt_path = run_dir / "checkpoint_best.pt"

    logger = make_logger("wandb", log_dir=str(run_dir), project="g1-act-resnet18-dr-norsi-frozen",#"g1-act-resnet18-dr-norsi_lr_fix",
                          run_name=run_name,
                          config={**trial_params, "freeze_backbone": FREEZE_BACKBONE,
                                  "n_cut": N_CUT, "steps": n_steps, "grad_accum": GRAD_ACCUM_STEPS,
                                  "use_amp": USE_AMP, "use_augmentation": USE_AUGMENTATION,
                                  "use_ema": ema is not None, "early_stop_metric": EARLY_STOP_METRIC})
    wandb_run = getattr(logger, "wandb", None)

    def alert(title: str, text: str, level: str = "WARN"):
        wandb_alert(wandb_run, title, text, level)

    step, best_val = try_resume(last_ckpt_path, policy, optimizer, ema) if resume else (0, math.inf)
    evals_without_improvement = 0
    train_iter = iter(train_loader)
    graph_logged = step > 0

    amp_ctx = torch.autocast(device_type=device.type, dtype=AMP_DTYPE) if (USE_AMP and device.type == "cuda") else nullcontext()

    def _raw_train_step(micro_batches: list[dict]) -> tuple[float, dict]:
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        last_loss_dict: dict = {}
        for mb in micro_batches:
            with amp_ctx:
                loss, loss_dict = policy(mb)
            (loss / len(micro_batches)).backward()
            total_loss += float(loss.item()) / len(micro_batches)
            last_loss_dict = loss_dict
        torch.nn.utils.clip_grad_norm_(policy.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        if ema is not None:
            ema.update(policy)
        return total_loss, last_loss_dict

    def _next_preprocessed_batch(max_retries: int = 5) -> dict:
        nonlocal train_iter
        b = None
        for attempt in range(max_retries):
            try:
                b = next(train_iter)
                break
            except StopIteration:
                train_iter = iter(train_loader)
                continue
            except RuntimeError as e:
                # Frame/video corrotto (es. torchcodec "Invalid data found
                # when processing input") — difetto in the dataset, NOT in the
                # training. NOT deve far fallire l'intero trial: si scarta
                # il batch e si riprova with the successivo (quasi certamente
                # un indice diverso, dato lo shuffle). Se il problema and
                # sistematico (stesso file sempre), scan_corrupted_videos.py
                # trova l'episode colpevole instead of continuare a
                # "inciampare" alla cieca ad ogni run.
                print(f"[dataloader][WARN] decode fallito (tentativo {attempt + 1}/{max_retries}): "
                      f"{e} — salto il batch, provo il successivo.")
                continue
        if b is None:
            raise RuntimeError(f"[dataloader] {max_retries} decode falliti di fila — "
                                f"probabile problema sistematico (non un frame isolato), non riprovo oltre.")
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        if augment is not None and "observation.image" in b:
            # Applicata previously del preprocessor (pixel grezzi in [0,1]) — vedi
            # Note in act_offline_metrics.build_image_augmentation.
            b["observation.image"] = augment(b["observation.image"])
        return preprocessor(b)

    try:
        while step < n_steps:
            micro_batches = [_next_preprocessed_batch() for _ in range(GRAD_ACCUM_STEPS)]

            mult = _lr_mult_at(step, n_steps)
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * mult
            lr = optimizer.param_groups[0]["lr"]

            (loss, loss_dict), captured = capture_preclip_norm(
                lambda: _raw_train_step(micro_batches), MAX_GRAD_NORM
            )()
            step += 1

            if not math.isfinite(loss):
                alert("Loss non finita — ACT+ResNet18",
                      f"[{run_name}] step {step}: loss={loss} — run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"loss non finita a step {step}: {loss}")

            # --- KILL CRITERION Added: gradiente pre-clip NOT-finite -----
            # Gap trovato in produzione: la loss puo' restare finita per
            # centinaia di step while il gradiente (pre-clip) diverge a inf
            # — il clip_grad_norm_ arriva after che il calcolo and already esploso
            # (scala per min(1, tau/inf)=0, azzera l'update ma non impedisce
            # che sia already success). Sintomo tipico di instabilita' del ramo
            # KLD/VAE (kl_weight alto + logvar che diverge — confermato on the
            # sorgente stock che NOT clampa log_sigma_x2_hat) o LR troppo alta
            # per this config, emersa only sull'orizzonte lungo del retrain
            # finale (il proxy SWEEP_STEPS more corto potrebbe NOT avere
            # tempo di rivelarlo sullo stesso trial). without this check il
            # run precedente ha proseguito indisturbato ben oltre il punto in
            # cui pre_clip_norm era already astronomico, finche' NOT and arrivato
            # a inf vero e proprio.
            pre_clip_norm = captured.get("pre_clip", 0.0)
            if not math.isfinite(pre_clip_norm):
                alert("Gradiente non finito — ACT+ResNet18",
                      f"[{run_name}] step {step}: pre_clip_norm={pre_clip_norm} (loss={loss:.4f} ancora "
                      f"finita) — possibile instabilita' KLD/LR, run interrotto.", level="ERROR")
                raise KillCriteriaTriggered(f"gradiente non finito a step {step}: pre_clip_norm={pre_clip_norm}")

            if not graph_logged:
                log_computational_graph(policy, micro_batches[0], logger, run_dir)
                graph_logged = True

            logs = {"train/loss": loss, "opt/lr": lr,
                    "grad/pre_clip_norm_total": captured.get("pre_clip", float("nan")),
                    "grad/clip_active": float(captured.get("pre_clip", 0.0) > MAX_GRAD_NORM)}
            for k, v in loss_dict.items():
                logs[f"train/loss_components/{k}"] = float(v.item()) if torch.is_tensor(v) else float(v)

            if step % METRICS_INTERVAL == 0:
                logs.update(act_grad_norms(policy, lr))
                mu, logvar = latent_hook.split()
                if mu is not None:
                    logs.update(vae_posterior_diagnostics(mu, logvar))
                pooled = backbone_hook.pooled()
                if pooled is not None:
                    logs.update(backbone_health(pooled))
                    if is_final_run:
                        log_embedding_histogram(logger, pooled, step)
                if step % (METRICS_INTERVAL * HIST_INTERVAL_MULT) == 0:
                    last_linear = [m for m in policy.model.action_head.modules()
                                    if isinstance(m, torch.nn.Linear)]
                    if last_linear and last_linear[-1].weight.grad is not None:
                        tb = getattr(logger, "tb", logger if hasattr(logger, "w") else None)
                        if tb is not None and hasattr(tb, "w"):
                            tb.w.add_histogram("grad/hist/action_head_last_layer",
                                                last_linear[-1].weight.grad.detach().cpu(), step)

            if is_final_run and step % IMAGE_LOG_INTERVAL == 0 and "observation.image" in micro_batches[0]:
                log_sample_images(logger, micro_batches[0]["observation.image"], step)

                # Backbone attention (feature map ResNet18) + PCA embedding —
                # saved SEMPRE su disco (run_dir/plots), loggati su wandb
                # only come wandb.Image (poche PNG per intervallo, dentro budget).
                plots_dir = run_dir / "plots"
                plots_dir.mkdir(parents=True, exist_ok=True)
                raw_feat = backbone_hook.raw()
                if raw_feat is not None and raw_feat.dim() == 4:
                    fmap_path = plots_dir / f"backbone_attention_step{step}.png"
                    plot_backbone_feature_map(micro_batches[0]["observation.image"], raw_feat, fmap_path)
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"backbone/attention_map": wandb.Image(str(fmap_path))}, step=step)
                pooled_now = backbone_hook.pooled()
                if pooled_now is not None and pooled_now.shape[0] >= 4:
                    pca_path = plots_dir / f"backbone_pca_step{step}.png"
                    plot_embedding_pca(pooled_now, pca_path)
                    if wandb_run is not None:
                        import wandb
                        wandb_run.log({"backbone/embedding_pca": wandb.Image(str(pca_path))}, step=step)

                    # Versione interattiva (Plotly) of the stessa PCA — hover/zoom.
                    # Note: la heatmap attention NOT ha una versione Plotly here:
                    # comporre image+heatmap semi-trasparente in Plotly and
                    # more fragile/rischioso of the versione matplotlib already
                    # solida above — scelta deliberata per NOT introdurre bug.
                    try:
                        pca_html_path = plots_dir / f"backbone_pca_step{step}.html"
                        fig_plotly = plot_embedding_pca_plotly(pooled_now, pca_html_path)
                        if fig_plotly is not None and wandb_run is not None:
                            import wandb
                            wandb_run.log({"backbone/embedding_pca_interactive": wandb.Plotly(fig_plotly)}, step=step)
                    except Exception as e:  # noqa: BLE001 — mai propagare al training loop
                        print(f"[plotly][WARN] logging PCA interattiva fallito ({e}), proseguo senza.")

            if step % 50 == 0 or step % METRICS_INTERVAL == 0:
                logger.log(logs, step)

            if step % PRINT_INTERVAL == 0 or step == n_steps:
                # Filtro "loss_components" removed: kld_loss/l1_loss ora
                # visibili a terminale ad ogni print, NOT only su W&B.
                # Slice allargata da [:8] a [:24]: coi campi extra di
                # act_grad_norms() (agli step multipli di METRICS_INTERVAL)
                # i primi 8 tagliavano via proprio le norme per-componente
                # (decoder/vae_encoder/action_head) che avrebbero potuto
                # indicare subito la fonte di un'esplosione del gradiente.
                main = {k: v for k, v in logs.items() if "/hist" not in k}
                print(f"[{run_name}] it {step:6d} | " + " ".join(
                    f"{k}={v:.4g}" for k, v in list(main.items())[:24]))

            if step % CHECKPOINT_INTERVAL == 0:
                save_checkpoint(last_ckpt_path, policy, optimizer, step, best_val, ema)

            # ---- eval periodica ----
            if step % eval_every == 0 or step == n_steps:
                eval_model = policy
                # Se EMA attiva, valuta also i weights EMA e usa QUELLI for the
                # decisione di early-stop/best (more stabili, less rumorosi).
                val_loss, val_metrics = evaluate(policy, val_loader, preprocessor, postprocessor, device)
                ema_val_loss, ema_val_metrics = (None, None)
                if ema is not None:
                    ema_val_loss, ema_val_metrics = evaluate(ema.shadow, val_loader, preprocessor, postprocessor, device)

                train_loss_now = loss
                log_payload = {"val/loss": val_loss, **val_metrics}
                if ema is not None:
                    log_payload.update({"val_ema/loss": ema_val_loss,
                                         **{f"ema_{k}": v for k, v in ema_val_metrics.items()}})
                logger.log(log_payload, step)
                print(f"[{run_name}] it {step:6d} | VAL loss={val_loss:.4f} "
                      f"(train={train_loss_now:.4f}, delta={val_loss - train_loss_now:+.4f})")

                if (val_loss - train_loss_now) > DIVERGENCE_THRESHOLD:
                    alert("Divergenza train/val ACT+ResNet18",
                          f"[{run_name}] step {step}: val={val_loss:.4f} train={train_loss_now:.4f} "
                          f"delta={val_loss - train_loss_now:.4f} > soglia {DIVERGENCE_THRESHOLD}")

                # --- criterio di best/early-stop: EARLY_STOP_METRIC, NOT val_loss grezza ---
                monitor_metrics = ema_val_metrics if ema is not None else val_metrics
                current_monitor = monitor_metrics.get(EARLY_STOP_METRIC, val_loss)  # fallback difensivo
                if current_monitor < best_val:
                    best_val, evals_without_improvement = current_monitor, 0
                    save_checkpoint(best_ckpt_path, policy, optimizer, step, best_val, ema)
                else:
                    evals_without_improvement += 1

                if optuna_trial is not None:
                    optuna_trial.report(current_monitor, step)
                    if optuna_trial.should_prune():
                        logger.close()
                        raise optuna.TrialPruned()

                if optuna_trial is None and evals_without_improvement >= EARLY_STOP_PATIENCE_EVALS:
                    alert("Early stop ACT+ResNet18",
                          f"[{run_name}] fermato a step {step}: {EARLY_STOP_PATIENCE_EVALS} eval "
                          f"senza miglioramento su {EARLY_STOP_METRIC}, best={best_val:.4f}", level="INFO")
                    raise KillCriteriaTriggered(
                        f"{EARLY_STOP_METRIC} fermo a {best_val:.4f} per {EARLY_STOP_PATIENCE_EVALS} eval "
                        f"consecutive @ step {step}."
                    )

                if stop_sentinel.exists():
                    reason = stop_sentinel.read_text().strip()
                    raise KillCriteriaTriggered(f"sentinel manuale @ step {step}: {reason}")

        if optuna_trial is None:
            ckpt_dir = run_dir / "checkpoint_final"
            policy.save_pretrained(ckpt_dir)
            # Preprocessor/postprocessor sono ESTERNI alla policy (pattern
            # ufficiale LeRobot) — NOT vengono saved da policy.save_pretrained().
            # Il bridge di eval Isaac Lab (act_server.py) load proprio da here
            # policy_preprocessor.json/policy_postprocessor.json — li salviamo
            # explicitly, stessa convenzione, cosi' act_server.py works
            # without changes sui checkpoint di this pipeline. TO VERIFY:
            # name esatto del metodo — assunto save_pretrained() per coerenza
            # con lo stile HF del resto di LeRobot, NOT confermato on the
            # sorgente esatto di this versione.
            try:
                preprocessor.save_pretrained(ckpt_dir)
                postprocessor.save_pretrained(ckpt_dir)
            except Exception as e:  # noqa: BLE001
                print(f"[checkpoint][WARN] salvataggio preprocessor/postprocessor fallito ({e}) — "
                      f"il checkpoint potrebbe non essere caricabile da act_server.py senza intervento manuale.")
            print(f"[{run_name}] checkpoint finale (raw, deploy) salvato in {ckpt_dir}")

            if ema is not None:
                # STESSA convenzione HF-style di lerobot-train (pretrained_model_ema),
                # NOT un torch.save() grezzo — cosi' act_server.py load also
                # this with ACTPolicy.from_pretrained(), NONE script di
                # eval diverso da scrivere for the variante EMA.
                ema_dir = run_dir / "checkpoint_final_ema"
                policy_ema = ACTPolicy(cfg)
                policy_ema.load_state_dict(ema.state_dict())
                policy_ema.save_pretrained(ema_dir)
                try:
                    preprocessor.save_pretrained(ema_dir)
                    postprocessor.save_pretrained(ema_dir)
                except Exception as e:  # noqa: BLE001
                    print(f"[checkpoint][WARN] preprocessor/postprocessor EMA falliti ({e}).")
                print(f"[{run_name}] checkpoint EMA (HF-style, convenzione pretrained_model_ema) "
                      f"salvato in {ema_dir}")

    except KillCriteriaTriggered as e:
        print(f"[{run_name}][KILL] {e}")
        save_checkpoint(run_dir / f"checkpoint_killed_step{step}.pt", policy, optimizer, step, best_val, ema)
        if optuna_trial is not None:
            raise
    finally:
        logger.close()

    return best_val


@torch.no_grad()
def evaluate(policy: ACTPolicy, val_loader: DataLoader, preprocessor, postprocessor, device: torch.device):
    policy.eval()
    losses = []
    all_pred, all_target, motion_logs = [], [], []

    val_iter = iter(val_loader)
    n_skipped = 0
    while True:
        try:
            raw_batch = next(val_iter)
        except StopIteration:
            break
        except RuntimeError as e:
            n_skipped += 1
            print(f"[eval][WARN] batch scartato per errore di decodifica ({e}).")
            continue

        raw_batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in raw_batch.items()}
        target_raw = raw_batch.get("action")

        batch = preprocessor(raw_batch)
        loss, _ = policy(batch)
        losses.append(float(loss.item()))

        pred_chunk = policy.predict_action_chunk(batch) if hasattr(policy, "predict_action_chunk") else None
        if pred_chunk is not None and target_raw is not None:
            pred_raw = postprocessor(pred_chunk)
            all_pred.append(pred_raw.reshape(-1, pred_raw.shape[-1]).cpu())
            all_target.append(target_raw.reshape(-1, target_raw.shape[-1]).cpu())
            motion_logs.append(chunk_motion_quality(pred_raw))
            # joint_limit_diagnostic: no-op finche' ARM_STATE_SLICE NOT and compilato
            # (vedi act_offline_metrics.py). Decommenta quando pronto:
            # state_raw = raw_batch.get("observation.state")
            # if state_raw is not None:
            #     motion_logs[-1].update(joint_limit_diagnostic(pred_raw.reshape(-1, pred_raw.shape[-1]),
            #                                                    state_raw.reshape(-1, state_raw.shape[-1])))

    policy.train()
    if n_skipped:
        print(f"[eval][WARN] totale batch scartati per decode error in questa eval: {n_skipped}")
    metrics = {}
    if all_pred:
        pred_cat, target_cat = torch.cat(all_pred), torch.cat(all_target)
        metrics.update(regression_metrics(pred_cat, target_cat, prefix="val/reg"))
        if motion_logs:
            keys = motion_logs[0].keys()
            metrics.update({k: sum(m[k] for m in motion_logs) / len(motion_logs) for k in keys})
    return sum(losses) / max(len(losses), 1), metrics


# ============================================================================
# Optuna objective + main
# ============================================================================
def objective(trial: optuna.Trial, input_features, output_features, dataset_stats, train_ds, val_ds, device):
    trial_params = {
        # RIVISTO verso il basso (1e-3 -> 6e-4): i trial migliori of the sweep
        # precedente (rank 0-3) avevano optimizer_lr fra 3.3e-4 e 8.1e-4,
        # concentrated around 5e-4 — NONE approached al ceiling
        # allargato a 1e-3. Il run che ha esploso a step ~5270/6000 aveva lr
        # iniziale = 1e-3 esatto (back-calcolato dallo scheduler): quel tetto
        # and the most direct and verifiable cause of the incident. 6e-4 leaves
        # margine above il cluster buono without riaprire la zona rischiosa.
        "optimizer_lr": trial.suggest_float("optimizer_lr", 1e-5, 6e-4, log=True),
        # weight_decay/dropout/kl_weight INVARIATI: no regola di scaling
        # with the batch size consolidata quanto quella of the LR — non
        # invento un fattore without letteratura solida alle spalle.
        "optimizer_weight_decay": trial.suggest_float("optimizer_weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "kl_weight": trial.suggest_float("kl_weight", 1.0, 20.0, log=True),
    }
    if not FREEZE_BACKBONE:
        trial_params["optimizer_lr_backbone"] = trial.suggest_float("optimizer_lr_backbone", 1e-6, 2e-4, log=True)

    try:
        return train_one_config(
            trial_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=SWEEP_STEPS, eval_every=SWEEP_EVAL_EVERY,
            run_name=f"sweep_trial{trial.number:03d}",
            optuna_trial=trial, device=device, resume=False,
            is_final_run=False,   # niente EMA/image-logging nei trial — only in the retrain
        )
    except KillCriteriaTriggered as e:
        print(f"[objective] trial {trial.number} interrotto da kill criteria: {e}")
        raise optuna.TrialPruned()
    except Exception as e:  # noqa: BLE001 — un trial rotto NOT deve fermare l'intero sweep
        print(f"[objective][WARN] trial {trial.number} fallito con errore inatteso "
              f"({type(e).__name__}: {e}) — pruned, lo sweep prosegue con gli altri trial.")
        raise optuna.TrialPruned()


def main():
    # Innocuo: costruiamo ACTConfig(...) without `device` esplicito in more
    # punti (probe delta_timestamps, preflight, ogni trial) — LeRobot lo
    # risolve da only a 'cuda', che poi usiamo comunque via .to(device).
    # Stesso pattern di silenziamento used in the main() ufficiale di
    # lerobot_train.py per this identico warning.
    import logging
    logging.getLogger("lerobot.configs.policies").setLevel(logging.ERROR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[main] device={device} freeze_backbone={FREEZE_BACKBONE} amp={USE_AMP} "
          f"augmentation={USE_AUGMENTATION} early_stop_metric={EARLY_STOP_METRIC}")

    try:
        dataset_metadata = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
        print(f"[main] dataset: {dataset_metadata.total_episodes} episodi, fps={dataset_metadata.fps}")

        features = dataset_to_policy_features(dataset_metadata.features)
        output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
        input_features = {k: ft for k, ft in features.items() if k not in output_features}
        print(f"[main] input_features={list(input_features)} output_features={list(output_features)}")

        dataset_stats = dataset_metadata.stats
        print(f"[main] dataset_stats keys={list(dataset_stats.keys())}")

        probe_cfg = ACTConfig(input_features=input_features, output_features=output_features)
        delta_timestamps = {"action": make_delta_timestamps(probe_cfg.action_delta_indices, dataset_metadata.fps)}
        delta_timestamps |= {k: make_delta_timestamps(probe_cfg.observation_delta_indices, dataset_metadata.fps)
                              for k in probe_cfg.image_features}

        dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
        train_ds, val_ds = build_train_val_subsets(dataset)

        # Preflight memoria GPU — once, previously of the sweep. Report su
        # OUTPUT_DIR/gpu_memory_report.txt, mai blocca il training se fallisce.
        gpu_memory_preflight(train_ds, input_features, output_features, dataset_stats,
                              device, OUTPUT_DIR / "gpu_memory_report.txt")

        study = optuna.create_study(
            #study_name="act_resnet18_g1_pickplace_pipeline_lr_fix",
            study_name="act_resnet18_g1_pickplace_pipeline_frozen",
            direction="minimize",
            sampler=TPESampler(seed=SEED),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
            storage=f"sqlite:///{OUTPUT_DIR / 'optuna_study.db'}",
            load_if_exists=True,
        )
        # Salta lo sweep se, per un resume after interruzione parziale, lo
        # study ha already N_TRIALS completati — evita di rilanciare trial already
        # fatti e di sprecare budget GPU.
        if SKIP_SWEEP:
            print(f"[main] SKIP_SWEEP=True — uso il best trial già in study.db, nessun nuovo trial.")
        else:
            n_complete = len([t for t in study.trials if t.state.name == "COMPLETE"])
            if n_complete >= N_TRIALS:
                print(f"[main] study gia' ha {n_complete} trial completati (>= N_TRIALS={N_TRIALS}) — "
                      f"salto lo sweep, uso il best gia' trovato per il retrain.")
            else:
                study.optimize(
                    lambda t: objective(t, input_features, output_features, dataset_stats, train_ds, val_ds, device),
                    n_trials=N_TRIALS - n_complete,
                )

        print(f"[main] best trial: {study.best_trial.number} {EARLY_STOP_METRIC}={study.best_value:.4f}")
        print(f"[main] best params: {study.best_params}")

        # Plot curve Optuna su disco — once, a fine sweep.
        save_optuna_plots(study, OUTPUT_DIR / "optuna_plots")
        save_optuna_plots_plotly(study, OUTPUT_DIR / "optuna_plots")  # versione interattiva, stessi data

        best_params = dict(study.best_params)
        if FREEZE_BACKBONE and "optimizer_lr_backbone" not in best_params:
            best_params["optimizer_lr_backbone"] = 0.0

        train_one_config(
            best_params, input_features, output_features, dataset_stats, train_ds, val_ds,
            n_steps=FINAL_STEPS, eval_every=FINAL_EVAL_EVERY,
            #run_name="final_best_retrain_15k", #run_name="final_best_retrain",
            run_name="final_best_retrain_frozen",
            optuna_trial=None, device=device,
            resume=True,
            is_final_run=True,   # EMA + image/backbone logging attivi only here
        )

        send_pipeline_alert("Pipeline ACT+ResNet18 completata",
                             f"Best trial {study.best_trial.number} ({EARLY_STOP_METRIC}={study.best_value:.4f}); "
                             f"retrain finale terminato regolarmente.", level="INFO")

    except Exception as e:  # noqa: BLE001 — crash-alert di pipeline, poi ri-solleva
        send_pipeline_alert("Pipeline ACT+ResNet18 CRASHATA",
                             f"{type(e).__name__}: {e}", level="ERROR")
        raise


if __name__ == "__main__":
    main()