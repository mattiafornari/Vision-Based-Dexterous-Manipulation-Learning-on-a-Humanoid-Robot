#!/usr/bin/env python3
"""quick_check_env.py — verifica in un colpo solo i punti "DA VERIFICARE" 1-4
di train_act_resnet18_pipeline.py, PRIMA di lanciare lo sweep Optuna.

Uso: python3 quick_check_env.py
Non lancia training, non tocca Optuna/W&B — solo probe locale, pochi secondi.
"""
from __future__ import annotations

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.utils.feature_utils import dataset_to_policy_features
except ImportError:
    print("[import][WARN] dataset_to_policy_features non trovata nel path confermato — "
          "uso il fallback locale (act_offline_metrics.py).")
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_TEST"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts"

print("=== 1. import path ===")
print("OK — se questo script e' arrivato fin qui, gli import sono corretti.")

meta = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
print("\n=== 4a. dataset_metadata ===")
print(f"total_episodes={meta.total_episodes} (atteso 500)")
print(f"fps={meta.fps}")

print("\n=== 4b. dataset_stats (normalizzazione, punto 4) ===")
stats = meta.stats
print(f"keys: {list(stats.keys())}")
# Solo le feature REALMENTE normalizzate dal modello: observation.image,
# observation.state, action. Le altre chiavi (frame_index, timestamp,
# task_index, index, episode_index) sono bookkeeping — std=0 li' e' normale
# (es. task_index costante se hai un solo task) e NON indica un problema.
RELEVANT_STATS_KEYS = {"observation.image", "observation.state", "action"}
warned = False
for k, v in stats.items():
    if k not in RELEVANT_STATS_KEYS:
        continue
    std = v.get("std") if isinstance(v, dict) else None
    if std is not None:
        import numpy as np
        std_arr = np.asarray(std)
        if (std_arr == 0).any():
            print(f"  [ATTENZIONE] {k}: std=0 su almeno un canale -> normalizzazione instabile, indagare prima di lanciare")
            warned = True
if not warned:
    print("(nessun canale a std=0 sulle feature rilevanti -> stats non degeneri)")

features = dataset_to_policy_features(meta.features)
output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
input_features = {k: f for k, f in features.items() if k not in output_features}

cfg = ACTConfig(input_features=input_features, output_features=output_features)
policy = ACTPolicy(cfg)
if torch.cuda.is_available():
    policy = policy.to("cuda")

any_warning = False
print("\n=== 3. nome backbone stock ===")
children = [n for n, _ in policy.model.named_children()]
print(f"policy.model.named_children(): {children}")
print(f"hasattr(policy.model, 'backbone'): {hasattr(policy.model, 'backbone')}")
if not hasattr(policy.model, "backbone"):
    print("  [ATTENZIONE] l'attributo si chiama diversamente — aggiorna act_grad_norms()/"
          "BackboneFeatureHook nel file principale col nome vero.")
    any_warning = True
any_warning = any_warning or warned  # eredita l'esito del check 4b sopra

delta_timestamps = {"action": [0] if cfg.action_delta_indices is None
                     else [i / meta.fps for i in cfg.action_delta_indices]}
delta_timestamps |= {k: ([0] if cfg.observation_delta_indices is None
                          else [i / meta.fps for i in cfg.observation_delta_indices])
                     for k in cfg.image_features}

dataset = LeRobotDataset(DATASET_REPO_ID, root=DATASET_ROOT, delta_timestamps=delta_timestamps)
sample = dataset[0]
print("\n=== 4c. shape/dtype batch (punto 4) ===")
for k in ("observation.image", "observation.state", "action"):
    if k in sample:
        v = sample[k]
        print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    else:
        print(f"  [ATTENZIONE] chiave '{k}' non trovata nel sample — controlla il nome esatto in dataset[0].keys()")
        any_warning = True
print(f"  chiavi disponibili nel sample: {list(sample.keys())}")

batch = {k: (v.unsqueeze(0).to(next(policy.parameters()).device) if torch.is_tensor(v) else v)
         for k, v in sample.items()}
preprocessor, _ = make_pre_post_processors(cfg, dataset_stats=meta.stats)
batch = preprocessor(batch)

print("\n=== 2. loss_dict.keys() ===")
loss, loss_dict = policy(batch)
print(f"loss={float(loss.item()):.4f}  (alto e normale qui: pesi random non addestrati, "
      f"KLD non ancora collassato)")
print(f"loss_dict.keys(): {list(loss_dict.keys())}")

print("\n=== RIEPILOGO ===")
if any_warning:
    print("Sono comparsi [ATTENZIONE] sopra — controllali prima di lanciare train_act_resnet18_pipeline.py.")
else:
    print("Nessun [ATTENZIONE] — punti 1-4 verificati, puoi lanciare train_act_resnet18_pipeline.py.")