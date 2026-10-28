# --- da aggiungere in coda a export_dagger_bc_onnx.py, dopo print("export ok") ---
from PIL import Image
import numpy as np

img = Image.open("/workspace/frame.png").convert("RGB")
real_rgb = torch.from_numpy(np.array(img)).unsqueeze(0).to(DEVICE)  # (1,H,W,3) uint8
assert real_rgb.shape[1:3] == (RENDER_H, RENDER_W), \
    f"frame.png ha shape {tuple(real_rgb.shape[1:3])}, attesa ({RENDER_H},{RENDER_W}) — resize/verifica il sorgente"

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
