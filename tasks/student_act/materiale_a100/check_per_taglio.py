import pandas as pd
import glob

files = sorted(glob.glob("/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_TEST/data/chunk-000/*.parquet"))
df = pd.concat(pd.read_parquet(f) for f in files)

import numpy as np
cutoffs = []
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    action = np.stack(g["action"].values)
    delta = np.linalg.norm(np.diff(action, axis=0), axis=1)  # variazione azione frame-to-frame
    # ultimo indice in cui l'azione varia ancora sopra soglia
    moving = np.where(delta > 1e-3)[0]
    last_move = moving[-1] + 1 if len(moving) else 0
    cutoffs.append(last_move)

cutoffs = np.array(cutoffs)
print("mediana:", np.median(cutoffs), "| p90:", np.percentile(cutoffs, 90), "| max:", cutoffs.max())

all_deltas = []
for ep, g in df.groupby("episode_index"):
    g = g.sort_values("frame_index")
    action = np.stack(g["action"].values)
    delta = np.linalg.norm(np.diff(action, axis=0), axis=1)
    all_deltas.append(delta)
all_deltas = np.concatenate(all_deltas)
print("percentili delta:", np.percentile(all_deltas, [10, 25, 50, 75, 90]))

ep0 = df[df.episode_index == 0].sort_values("frame_index")
action = np.stack(ep0["action"].values)
delta = np.linalg.norm(np.diff(action, axis=0), axis=1)
for i in range(0, 400, 20):
    print(f"frame {i:3d}: delta={delta[i] if i < len(delta) else 'N/A'}")
