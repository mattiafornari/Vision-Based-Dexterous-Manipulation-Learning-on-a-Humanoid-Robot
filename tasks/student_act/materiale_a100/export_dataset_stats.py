"""
export_dataset_stats.py — lanciare UNA VOLTA sulla macchina di TRAINING
(dove il dataset LeRobot esiste fisicamente), non sulla macchina di eval.
 
Il server di eval (act_server_dinov3.py) ha bisogno di due cose che prima
venivano ricostruite da LeRobotDatasetMetadata(..., root=DATASET_ROOT) — e
quindi richiedevano il dataset fisicamente presente sulla macchina di eval:
  1. input_features/output_features (shape/type attesi da ACTConfig)
  2. dataset_stats (mean/std usate dal preprocessor/postprocessor per
     normalizzare/denormalizzare — SONO NUMERI REALI del dataset, non
     ricostruibili a mano)
 
Questo script le esporta in un solo file .pt portabile — copialo poi sulla
macchina di eval e passalo con --dataset_meta_path.
 
Uso (sulla macchina di training):
    python3 export_dataset_stats.py --out dataset_meta_act_dinov3.pt
"""
from __future__ import annotations
 
import argparse
 
import torch
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.configs.types import FeatureType
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
 
# STESSI valori del training script — aggiorna se differiscono sulla tua macchina.
DATASET_ROOT = "/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi"
DATASET_REPO_ID = "local/g1_pickplace_teacher_rollouts_dr_norsi"
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="dataset_meta_act_dinov3.pt")
    ap.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    ap.add_argument("--dataset_repo_id", type=str, default=DATASET_REPO_ID)
    args = ap.parse_args()
 
    dataset_metadata = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    features = dataset_to_policy_features(dataset_metadata.features)
    output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items() if k not in output_features}
    torch.save({
        "input_features": input_features,
        "output_features": output_features,
        "dataset_stats": dataset_metadata.stats,
    }, args.out)
    print(f"[export_dataset_stats] salvato in {args.out}")
    print(f"[export_dataset_stats] input_features: {list(input_features)}")
    print(f"[export_dataset_stats] output_features: {list(output_features)}")
    print(f"[export_dataset_stats] dataset_stats:")
    for key, stat in dataset_metadata.stats.items():
        print(f"  {key}:")
        for moment, tensor in stat.items():
            print(f"    {moment}: {tensor}")
 
 
if __name__ == "__main__":
    main()
