# a100_xai_adapter.py — adapter for xai_robot_manipulation_v4.py --act-module.
# Loads a raw .pt checkpoint rather than a Hugging Face directory and reuses
# the construction path from error_analysis_act_dinov3.py.
import torch
from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
try:
    from lerobot.datasets.feature_utils import dataset_to_policy_features
except ImportError:
    from act_offline_metrics import dataset_to_policy_features_fallback as dataset_to_policy_features
from lerobot.policies.act.modeling_act import ACTPolicy

from train_act_dinov3_frozen_bs128_chunk10_refine import (
    build_policy, swap_in_dinov3_backbone, DATASET_ROOT, DATASET_REPO_ID,
)

_FIXED_HPARAMS = {  # used only to construct ACTConfig; not used at inference
    "dropout": 0.02930163420191516,
    "optimizer_lr": 0.0002738121752025257,
    "optimizer_weight_decay": 0.00001653693718282442,
    "kl_weight": 0.0101,
}

class _UnwrapDict(torch.nn.Module):
    """Unwrap ``feature_map`` dictionaries for consumers expecting a tensor."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
    def forward(self, x):
        out = self.inner(x)
        return out["feature_map"] if isinstance(out, dict) else out

import types

def _dino_forward_with_grad(self, x: torch.Tensor) -> torch.Tensor:
    if self.dino.channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    out = self.dino.model(pixel_values=x)   # Keep gradients connected to pixels.
    return out.last_hidden_state.float()

def build_backbone_with_adapter(checkpoint_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = LeRobotDatasetMetadata(DATASET_REPO_ID, root=DATASET_ROOT)
    features = dataset_to_policy_features(meta.features)
    output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    input_features = {k: f for k, f in features.items() if k not in output_features}
    cfg = build_policy(_FIXED_HPARAMS, input_features, output_features)
    policy = ACTPolicy(cfg)
    swap_in_dinov3_backbone(policy, device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["ema"] if isinstance(ckpt, dict) and "ema" in ckpt else ckpt.get("model", ckpt)
    policy.load_state_dict(state_dict)
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    backbone = policy.model.backbone
    # [FIX] Remove the internal no_grad() wrapper so Captum pixel saliency can
    # propagate gradients back to the input image.
    backbone._dino_forward_no_grad = types.MethodType(_dino_forward_with_grad, backbone)

    return _UnwrapDict(backbone)
