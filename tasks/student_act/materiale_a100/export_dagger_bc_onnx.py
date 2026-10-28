"""
export_dagger_bc_onnx.py — A100 Portainer, autonomo (no student_policy.py).

Checkpoint: salvataggio nativo RSL-RL (runner.save()), NON il formato custom
di post_hoc_eval.py — chiavi sotto ck["model_state_dict"], sottomoduli
trainabili con prefisso "student.", obs_norm a livello root senza prefisso.
Verificato via dump reale del checkpoint (21 chiavi), non assunto.

history_len derivato dalla shape di student.head.0.weight (1792/896=2),
non da un io_descriptor che in questo checkpoint non esiste.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from student_obs_constants import (
    STUDENT_OBS_SLICES, STUDENT_OBS_DIM, STUDENT_NORM_EXCLUDE,
    CROP_SIZE, BACKBONE_INPUT, IMAGENET_MEAN, IMAGENET_STD,
)
from backbone import DinoV3ConvNextBackbone
from normalizer import RunningNormalizer, build_exclude_mask
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert DEVICE.type == "cuda"
CKPT_PATH = "/workspace/Student_ACT_Portainer/model_3600.pt"
RENDER_H, RENDER_W = 240, 424  # da camera_cfg.py — verifica se presente su questo server

# ============================================================ 1. VisualPipeline (inline da augment.py)
def to_float_chw(rgb_uint8: torch.Tensor) -> torch.Tensor:
    x = rgb_uint8.float().div_(255.0) if rgb_uint8.dtype == torch.uint8 else rgb_uint8.float()
    if x.shape[-1] in (3, 4):
        x = x[..., :3].permute(0, 3, 1, 2)
    return x.contiguous()

def center_crop_resize(x, crop=CROP_SIZE, out=BACKBONE_INPUT):
    _, _, h, w = x.shape
    c = min(crop, h, w)
    top, left = (h - c) // 2, (w - c) // 2
    x = x[:, :, top: top + c, left: left + c]
    if c != out:
        x = F.interpolate(x, size=(out, out), mode="bilinear", align_corners=False, antialias=False) #True)
    return x
class VisualPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @torch.no_grad()
    def preprocess_eval(self, rgb_uint8):  # percorso deploy esplicito, no augment
        x = center_crop_resize(to_float_chw(rgb_uint8))
        return (x - self.mean) / self.std

# ============================================================ 2. Sotto-moduli (architettura da student_policy.py)
def _mlp(dims, dropout=0.0, final_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_act:
            layers.append(nn.ELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)

backbone = DinoV3ConvNextBackbone(device=DEVICE)  # frozen, fp16 interno, output pooled sempre .float()
vis_dim = backbone.embed_dim  # 768
proprio_hidden = 128
fused_dim = vis_dim + proprio_hidden  # 896

vision = VisualPipeline().to(DEVICE)
obs_norm = RunningNormalizer(
    STUDENT_OBS_DIM,
    exclude_mask=build_exclude_mask(STUDENT_OBS_DIM, STUDENT_OBS_SLICES, STUDENT_NORM_EXCLUDE),
).to(DEVICE)
proprio_enc = _mlp([STUDENT_OBS_DIM, proprio_hidden, proprio_hidden], final_act=True).to(DEVICE)
fuse_norm = nn.LayerNorm(fused_dim).to(DEVICE)

# head dims verificati dal dump reale: Linear(x,512) -> ELU -> Dropout -> Linear(512,256)
# -> ELU -> Dropout -> Linear(256,9). Indici 0,3,6 nel Sequential -> costruito
# con _mlp([in, 512, 256, 9], dropout=0.1), coerente col dump (head.0/.3/.6).
head = _mlp([fused_dim * 2, 512, 256, 9], dropout=0.1).to(DEVICE)  # *2 aggiornato sotto se history_len != 2

# ============================================================ 3. Checkpoint — formato RSL-RL nativo
ck = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
sd = ck["model_state_dict"]

first_head_in = sd["student.head.0.weight"].shape[1]
history_len = first_head_in // fused_dim
assert first_head_in % fused_dim == 0, f"in_features={first_head_in} non multiplo di {fused_dim}"
print("history_len (da head.0.weight):", history_len)

if history_len != 2:
    # ricostruisci head con la in_features corretta se diversa dal default assunto sopra
    head = _mlp([fused_dim * history_len, 512, 256, 9], dropout=0.1).to(DEVICE)

def _sub(prefix: str) -> dict:
    """Estrae e ri-mappa le chiavi di un sottomodulo, spogliando il prefisso."""
    n = len(prefix) + 1
    return {k[n:]: v for k, v in sd.items() if k.startswith(prefix + ".")}

obs_norm.load_state_dict(_sub("obs_norm"))
proprio_enc.load_state_dict(_sub("student.proprio_enc"))
fuse_norm.load_state_dict(_sub("student.fuse_norm"))
head.load_state_dict(_sub("student.head"))

# vision.mean/std dal checkpoint, per coerenza stretta invece delle sole costanti locali
vision.mean.copy_(sd["vision.mean"])
vision.std.copy_(sd["vision.std"])

assert float(obs_norm.count) >= 1.0, "obs_norm.count < 1 — normalizzazione no-op, NON esportare."
print("obs_norm.count:", float(obs_norm.count), "| iter checkpoint:", ck.get("iter"))

for m in (vision, obs_norm, proprio_enc, fuse_norm, head):
    m.eval()

# ============================================================ 4. Wrapper con history esplicita
class StudentExportWrapper(nn.Module):
    def __init__(self, history_len):
        super().__init__()
        self.vision, self.backbone = vision, backbone
        self.obs_norm, self.proprio_enc = obs_norm, proprio_enc
        self.fuse_norm, self.head = fuse_norm, head
        self.history_len = history_len

    def forward(self, rgb_uint8, proprio, hist_in):
        img = self.vision.preprocess_eval(rgb_uint8)
        with torch.no_grad():
            vis = self.backbone(img)  # gia' float32 in output (backbone.py: pooled.flatten(1).float())
        p = self.obs_norm(proprio)
        pe = self.proprio_enc(p)
        z = self.fuse_norm(torch.cat([vis, pe], dim=-1))
        if self.history_len > 1:
            stacked = torch.cat([hist_in.flatten(1), z], dim=-1)
            hist_out = torch.cat([hist_in[:, 1:], z.unsqueeze(1)], dim=1)
        else:
            stacked, hist_out = z, hist_in
        return self.head(stacked), hist_out

wrapper = StudentExportWrapper(history_len).to(DEVICE).eval()

dummy_rgb = torch.randint(0, 255, (1, RENDER_H, RENDER_W, 3), dtype=torch.uint8, device=DEVICE)
dummy_proprio = torch.randn(1, STUDENT_OBS_DIM, device=DEVICE)
dummy_hist = torch.zeros(1, max(history_len - 1, 0), fused_dim, device=DEVICE)

with torch.no_grad():
    action_ref, hist_ref = wrapper(dummy_rgb, dummy_proprio, dummy_hist)
assert tuple(action_ref.shape) == (1, 9), f"shape inattesa: {tuple(action_ref.shape)}"
print("forward reference ok, action shape:", tuple(action_ref.shape), "hist shape:", tuple(hist_ref.shape))

# ============================================================ 5. Export — stesso recipe CPU dello script ACT
wrapper_cpu = wrapper.to("cpu").eval()
dummy_rgb_cpu, dummy_proprio_cpu, dummy_hist_cpu = dummy_rgb.cpu(), dummy_proprio.cpu(), dummy_hist.cpu()
with torch.no_grad():
    action_ref, hist_ref = wrapper_cpu(dummy_rgb_cpu, dummy_proprio_cpu, dummy_hist_cpu)

torch.onnx.export(
    wrapper_cpu, (dummy_rgb_cpu, dummy_proprio_cpu, dummy_hist_cpu),
    "student_dagger_bc_dinov3.onnx",
    input_names=["rgb", "proprio", "hist_in"], output_names=["action", "hist_out"],
    opset_version=16, dynamo=False,
)

# ============================================================ 6. Parity check
import onnxruntime as ort
import numpy as np
sess = ort.InferenceSession("student_dagger_bc_dinov3.onnx", providers=["CPUExecutionProvider"])
out_action, out_hist = sess.run(None, {
    "rgb": dummy_rgb_cpu.numpy(), "proprio": dummy_proprio_cpu.numpy(), "hist_in": dummy_hist_cpu.numpy(),
})
print("max abs diff action:", np.abs(out_action - action_ref.numpy()).max())
print("max abs diff hist:  ", np.abs(out_hist - hist_ref.numpy()).max())
print("export ok")
# --- da aggiungere in coda a export_dagger_bc_onnx.py, dopo print("export ok") ---
from PIL import Image
import numpy as np

#img = Image.open("/workspace/frame.png").convert("RGB")
img = Image.open("/workspace/frame.png").convert("RGB")
img = img.resize((RENDER_W, RENDER_H))  # PIL vuole (width, height)
#real_rgb = torch.from_numpy(np.array(img)).unsqueeze(0).to(DEVICE)  # (1,240,424,3) uint8
real_rgb = torch.from_numpy(np.array(img)).unsqueeze(0).to(vision.mean.device)
assert real_rgb.shape[1:3] == (RENDER_H, RENDER_W)
#real_rgb = torch.from_numpy(np.array(img)).unsqueeze(0).to(DEVICE)  # (1,H,W,3) uint8
#assert real_rgb.shape[1:3] == (RENDER_H, RENDER_W), \
#    f"frame.png ha shape {tuple(real_rgb.shape[1:3])}, attesa ({RENDER_H},{RENDER_W}) — resize/verifica il sorgente"

def preprocess_with_antialias(rgb_uint8):
    x = to_float_chw(rgb_uint8)
    _, _, h, w = x.shape
    c = min(CROP_SIZE, h, w)
    top, left = (h - c) // 2, (w - c) // 2
    x = x[:, :, top:top+c, left:left+c]
    x = F.interpolate(x, size=(BACKBONE_INPUT, BACKBONE_INPUT), mode="bilinear",
                       align_corners=False, antialias=True)  # training-faithful
    return (x - vision.mean) / vision.std

with torch.no_grad():
    img_aa = preprocess_with_antialias(real_rgb)
    img_no_aa = vision.preprocess_eval(real_rgb)
    vis_aa = backbone(img_aa)
    vis_no_aa = backbone(img_no_aa)

diff = (vis_aa - vis_no_aa).abs()
print("max abs diff embedding (antialias on/off):", diff.max().item())
print("scala tipica embedding (mean abs, antialias on):", vis_aa.abs().mean().item())
print("diff relativo:", (diff.max() / vis_aa.abs().mean()).item())
dummy_proprio = dummy_proprio.to(obs_norm.mean.device)
dummy_hist = dummy_hist.to(obs_norm.mean.device)
# --- verdetto finale: gap end-to-end sull'azione, non solo sull'embedding ---
with torch.no_grad():
    pe = proprio_enc(obs_norm(dummy_proprio))
    z_aa = fuse_norm(torch.cat([vis_aa, pe], dim=-1))
    z_no_aa = fuse_norm(torch.cat([vis_no_aa, pe], dim=-1))
    stacked_aa = torch.cat([dummy_hist.flatten(1), z_aa], dim=-1)
    stacked_no_aa = torch.cat([dummy_hist.flatten(1), z_no_aa], dim=-1)
    action_aa = head(stacked_aa)
    action_no_aa = head(stacked_no_aa)

diff_action = (action_aa - action_no_aa).abs()
print("max abs diff AZIONE (antialias on/off):", diff_action.max().item())
print("scala tipica azione:", action_aa.abs().mean().item())
print("diff relativo azione:", (diff_action.max() / action_aa.abs().mean()).item())
