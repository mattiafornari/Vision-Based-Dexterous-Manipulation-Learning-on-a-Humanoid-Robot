import random
import math
from lerobot.datasets.lerobot_dataset import LeRobotDataset

r = random.Random(42)
ids = list(range(500))
r.shuffle(ids)
test_ids = sorted(ids[:50])
train_val_ids = ids[50:]
r.shuffle(train_val_ids)  # stessa procedura usata per generare la lista che hai gia'

full = LeRobotDataset(
    'local/g1_pickplace_teacher_rollouts',
    root='/workspace/lerobot_v3/g1_pickplace_teacher_rollouts_TEST',
    episodes=train_val_ids,
)

episode_tasks = full.meta.episodes['tasks']
task_to_eps = {}
for ep in full.episodes:
    k = episode_tasks[ep][0] if episode_tasks[ep] else ''
    task_to_eps.setdefault(k, []).append(ep)

for eps in task_to_eps.values():
    n_eval = math.ceil(len(eps) * 0.11)
    print('eval episodes:', sorted(eps[len(eps) - n_eval:]))
