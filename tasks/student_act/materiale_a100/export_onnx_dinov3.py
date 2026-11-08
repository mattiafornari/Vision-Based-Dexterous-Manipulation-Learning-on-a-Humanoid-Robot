import sys
import torch

sys.path.insert(0, "/workspace")  # <-- check sia il path corrected of the script di training

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.configs.types import FeatureType
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

# Import diretto from the script di training — sicuro: everything the code pesante
# (optuna, training loop) e' dentro `if __name__ == "__main__": main()`.
from train_act_dinov3_frozen_bs128_chunk10_refine import (
    DinoV3BackboneAdapter,      # noqa: F401  (serve only per side-effect import/registrazione)
    swap_in_dinov3_backbone,
    CHUNK_SIZE,
    N_ACTION_STEPS,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert DEVICE.type == "cuda", "atteso cuda per coerenza col training — verifica torch.cuda.is_available()"
# ============================================================
# Pre-flight
# ============================================================
# huggingface-cli whoami   # <- check accesso al repo gated DINOv3 previously di lanciare
print("CHUNK_SIZE:", CHUNK_SIZE, "N_ACTION_STEPS:", N_ACTION_STEPS)

# ============================================================
# 1. Ricostruzione config
# ============================================================
dataset_metadata = LeRobotDatasetMetadata(
    "local/g1_pickplace_teacher_rollouts_dr_norsi",
    root="/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_dr_norsi",
)
features = dataset_to_policy_features(dataset_metadata.features)
output_features = {k: ft for k, ft in features.items() if ft.type is FeatureType.ACTION}
input_features = {k: ft for k, ft in features.items() if k not in output_features}

cfg = ACTConfig(
    input_features=input_features,
    output_features=output_features,
    chunk_size=CHUNK_SIZE,          # =10, from the stessa fonte used in training (no hardcode duplicato)
    n_action_steps=N_ACTION_STEPS,  # =10, idem
    # n_heads, dim_feedforward, n_encoder_layers, n_decoder_layers, dim_model:
    # NOT passati -> default ActConfig (8, 3200, 4, 1, 512), confermato NOT
    # overriddati in this run (args=None in wandb-metadata, no kwarg
    # esplicito in build_config_for_trial/ACTConfig(...) oltre a quelli above).
)
# ============================================================
# 2. Istanziazione + SWAP backbone previously del load weights
# ============================================================
# Ordine critico: ACTPolicy(cfg) istanzia di default il backbone ResNet18.
# Se carichi i weights previously of the swap, le chiavi del checkpoint relative al
# DINOv3 (dino.model.*, channel_adapter.*) finiscono silenziosamente in
# `unexpected`/`missing` instead of dare un error di shape esplicito.
policy = ACTPolicy(cfg).to(DEVICE)
swap_in_dinov3_backbone(policy, DEVICE)
policy = policy.to(DEVICE)  # ri-applica: lo swap costruisce moduli new

# ============================================================
# 3. Loading weights
# ============================================================
ckpt = torch.load(
    "/workspace/runs/act_dinov3_frozen_bs128_chunk10_refine_final/"
    "final_best_retrain_frozen_refine_imagenetnorm/checkpoint_best.pt",
    map_location=DEVICE,
)
# ============================================================
# Note NORMALIZZAZIONE (no fix di codice here, only promemoria):
# this export NOT include normalizzazione in the grafo (only resize,
# see above) — the loaded checkpoint and the retrained one con
# statistiche ImageNet (suffisso "imagenetnorm"). Chi consuma
# act_dinov3_convnext_corrected.onnx at runtime DEVE normalizzare
# l'image con mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225]
# previously di passarla al model, altrimenti mismatch silenzioso
# train/deploy (stesso bug already risolto in act_server_dinov3.py).
# ============================================================
missing, unexpected = policy.load_state_dict(ckpt["ema"], strict=False)
print("missing:", missing)
print("unexpected:", unexpected)
assert not missing and not unexpected, (
    f"mismatch dopo lo swap — NON procedere con l'export.\n"
    f"missing={missing}\nunexpected={unexpected}"
)
policy.eval()
# 4. Wrapper forward-only — unchanged in the struttura
# ============================================================
class ACTExportWrapper(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.model = policy.model

    def forward(self, image, state):
        batch = {
            OBS_STATE: state,
            OBS_IMAGES: [image],
        }
        return self.model(batch)[0]

#wrapper = ACTExportWrapper(policy).to(DEVICE).eval()
# Input 240x424 NATIVO del dataset — il resize a 224x224 richiesto da DINOv3
# avviene DENTRO DinoV3BackboneAdapter.forward() (F.interpolate), therefore fa
# parte del grafo esportato. NOT serve pre-ridimensionare here.
#dummy_image = torch.randn(1, 3, 240, 424, device=DEVICE)
#dummy_state = torch.randn(1, 36, device=DEVICE)
# ============================================================
# 4bis. Sposta su CPU only per l'export — workaround noto del
# legacy TorchScript exporter con constant folding su CUDA.
# Weight loading above remains su CUDA, unchanged.
# ============================================================
wrapper = ACTExportWrapper(policy).to(DEVICE).eval()
dummy_image = torch.randn(1, 3, 240, 424, device=DEVICE)
dummy_state = torch.randn(1, 36, device=DEVICE)

wrapper = wrapper.to("cpu").eval()
dummy_image = dummy_image.cpu()
dummy_state = dummy_state.cpu()

# ricalcola il riferimento here, on the stessa device/wrapper che verrà
# esportata — altrimenti il parity check confronta contro un forward
# pass diverso (GPU) da that effettivamente tracciato nell'ONNX
with torch.no_grad():
    out_ref = wrapper(dummy_image, dummy_state)
assert tuple(out_ref.shape) == (1, CHUNK_SIZE, 9), f"shape inattesa: {tuple(out_ref.shape)}"

torch.onnx.export(
    wrapper, (dummy_image, dummy_state), "act_dinov3_convnext_corretto.onnx",
    input_names=["image", "state"], output_names=["actions"],
    opset_version=16, dynamo=False,
)

"""
# ============================================================
# 5. Diagnostica — non proseguire se lo shape non e' quello atteso
# ============================================================
with torch.no_grad():
    out_ref = wrapper(dummy_image, dummy_state)

print(type(out_ref), getattr(out_ref, "shape", None))
assert tuple(out_ref.shape) == (1, CHUNK_SIZE, 9), f"shape inattesa: {tuple(out_ref.shape)}"

# ============================================================
# 6. Export ONNX — opset 16 legacy, stesso motivo di sempre (TRT 8.5.2 + LayerNorm)
# ============================================================
torch.onnx.export(
    wrapper, (dummy_image, dummy_state), "act_dinov3_convnext.onnx",
    input_names=["image", "state"], output_names=["actions"],
    opset_version=16, dynamo=False,
)
"""
# ============================================================
# 7. Parity check — CPU va bene, no fp16 in the grafo (dtype=float32 ovunque)
# ============================================================
import onnxruntime as ort
import numpy as np
#sess = ort.InferenceSession("act_dinov3_convnext.onnx", providers=["CPUExecutionProvider"])
sess = ort.InferenceSession("act_dinov3_convnext_corretto.onnx", providers=["CPUExecutionProvider"])
out_onnx = sess.run(
    None,
    {
        "image": dummy_image.detach().cpu().numpy(),
        "state": dummy_state.detach().cpu().numpy(),
    },
)[0]

out_torch = out_ref.detach().cpu().numpy()
max_abs_diff = np.abs(out_onnx - out_torch).max()
print("ONNX output shape:", out_onnx.shape)
print("max abs diff PyTorch vs ONNX:", max_abs_diff)

print("export ok")
