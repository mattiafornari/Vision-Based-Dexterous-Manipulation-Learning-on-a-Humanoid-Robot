# check_rsi_force.py — headless, nessuna GUI
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new_v31 import (
    PickPlaceG1InspireEnvCfg,
)
from Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import rewards_viral as R
import torch

cfg = PickPlaceG1InspireEnvCfg()
cfg.scene.num_envs = 256          # tanti env, un solo reset, statistica subito
env = ManagerBasedRLEnv(cfg=cfg)

obs, _ = env.reset()              # forza rsi_seed su tutti gli env seminati
zero_action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)

for step in range(5):             # pochi step: guarda la finestra 0-5, non regime
    obs, rew, term, trunc, info = env.step(zero_action)
    grip_val = R.grip(env)
    seeded = R.rsi_mode(env) == 1
    if seeded.any():
        print(f"step {step}: grip mean(seeded)={grip_val[seeded].mean():.3f} "
              f"  >0.2: {(grip_val[seeded] > 0.2).float().mean()*100:.1f}%")

env.close()
simulation_app.close()