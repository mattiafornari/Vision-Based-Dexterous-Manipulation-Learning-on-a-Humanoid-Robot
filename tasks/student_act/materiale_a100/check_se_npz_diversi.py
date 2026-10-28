import numpy as np, glob
files = sorted(glob.glob("/workspace/npz_rollouts/lerobot_dataset_teacher_rollouts_TEST/episode_*.npz"))
idxs = [0, 50, 100, 250, 499]
for i in idxs:
    d = np.load(files[i])
    print(files[i], "action[0][:3]:", d["action"][0][:3], "| action mean:", d["action"].mean(axis=0)[:3])
