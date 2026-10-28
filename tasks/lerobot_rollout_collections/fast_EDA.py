import numpy as np, json
from pathlib import Path
import matplotlib.pyplot as plt

out = Path("/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/lerobot_rollout_collections/lerobot_dataset_teacher_rollouts_TEST")
eda_dir = out / "eda"
eda_dir.mkdir(exist_ok=True)

meta = json.loads((out / "metadata.json").read_text())
print(f"num_episodes={meta['num_episodes']}")
print(meta["features"])

# --- controllo su un campione di episodi, non solo il primo ---
n_check = min(5, meta["num_episodes"])
ep_files = sorted(out.glob("episode_*.npz"))
sample = ep_files[:: max(1, len(ep_files) // n_check)][:n_check]

for f in sample:
    ep = np.load(f)
    img, state, act = ep["observation.image"], ep["observation.state"], ep["action"]
    print(f"{f.name}: img{img.shape} state{state.shape} act{act.shape} "
          f"| img[{img.min()}-{img.max()}] "
          f"| state[{state.min():.3f},{state.max():.3f}] "
          f"| act[{act.min():.3f},{act.max():.3f}]")

    # camera congelata? differenza media tra primo e ultimo frame
    diff = np.abs(img[0].astype(float) - img[-1].astype(float)).mean()
    if diff < 1.0:
        print(f"  [WARN] {f.name}: primo e ultimo frame quasi identici (diff={diff:.2f}) — camera ferma?")

# --- griglia visiva sull'episodio più lungo del campione (più margine per vedere il movimento) ---
ep = np.load(max(sample, key=lambda f: np.load(f)["action"].shape[0]))
img = ep["observation.image"]
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, t in zip(axs, np.linspace(0, len(img) - 1, 4).astype(int)):
    ax.imshow(img[t]); ax.set_title(f"t={t}"); ax.axis("off")
save_path = eda_dir / "frames_check.png"
plt.savefig(save_path)
print(f"salvato: {save_path}")

fig, ax = plt.subplots(figsize=(8,8))
h, w = img.shape[1:3]
crop = img[280, int(h*0.15):int(h*0.95), int(w*0.45):int(w*0.98)]  # regione destra/scatola
ax.imshow(crop, interpolation="nearest")
ax.set_title("t=280 (zoom scatola)")
ax.axis("off")
plt.savefig(eda_dir / "zoom_check.png", dpi=150)

state = ep["observation.state"]
force = state[:, 13:18].sum(axis=1)     # forza totale sulle 5 dita
alpha = state[:, 18:20]                  # [alpha_fingers, alpha_thumb], 0=aperta 1=chiusa

fig, axs = plt.subplots(2, 1, figsize=(10,5), sharex=True)
axs[0].plot(force); axs[0].set_ylabel("forza dita (N)"); axs[0].axhline(0.25, color="r", ls="--", lw=0.5)
axs[1].plot(alpha[:,0], label="fingers"); axs[1].plot(alpha[:,1], label="thumb")
axs[1].set_ylabel("hand_alpha"); axs[1].legend(); axs[1].set_xlabel("step")
plt.savefig(eda_dir / "grasp_release_timeline.png", dpi=150)