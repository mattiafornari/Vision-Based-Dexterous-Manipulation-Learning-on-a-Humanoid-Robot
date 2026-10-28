"""verify_grasp_v17.py — verifica statica: nessun training, ~100 step,
sinergia comandata a chiusura piena, stampa SDF e conteggio contatti
per dito. Lancia da /home del progetto IsaacLab.
"""
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import torch
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace.pickplace_g1_inspireftp_flat_env_cfg_new_v31 import PickPlaceG1InspireEnvCfg_DEBUG
from source.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo.tasks.pickplace import rewards_viral_v20 as R
from isaaclab.envs import ManagerBasedRLEnv
cfg = PickPlaceG1InspireEnvCfg_DEBUG()
env = ManagerBasedRLEnv(cfg=cfg)
obs, _ = env.reset()

_HAND_JOINTS = [
    "L_index_proximal_joint", "L_middle_proximal_joint",
    "L_pinky_proximal_joint", "L_ring_proximal_joint",
    "L_thumb_proximal_yaw_joint",        # <-- rientra
    "L_thumb_proximal_pitch_joint",
]



#HAND_OPEN_POSE = [0.0, 0.0, 0.0, 0.0, -0.038, 0.025]
#HAND_OPEN_POSE = [0.0, 0.0, 0.0, 0.0, 0.025]
HAND_OPEN_POSE    = [0.0, 0.0, 0.0, 0.0, 0.0,   0.025]

# CONTATTO (misurato in viewer sul cubo 95mm):
#   [0.274, 0.306, 0.349, 0.306, 1.238, 0.318]
# SOVRA-CHIUSURA = contatto + ~0.35 rad. Questo e' cio' che va nel target PD.
# Con Kp=0.67 Nm/rad e 0.35 rad di errore -> ~0.23 Nm -> ~6.5N alla falange.
#HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 1.238, 0.318]
#HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 0.318]
HAND_CONTACT_POSE = [0.274, 0.306, 0.349, 0.306, 0.400, 0.318]
#_SQUEEZE_MARGIN = [0.35, 0.35, 0.35, 0.35, 0.00, 0.15]
#                    index  middle pinky  ring   yaw    pitch
#_SQUEEZE_MARGIN   = [0.55,  0.55,  0.55,  0.55,  0.00,  0.15]  # era 0.35
#_SQUEEZE_MARGIN   = [0.55,  0.55,  0.55,  0.55,  0.15]
#_SQUEEZE_MARGIN   = [0.35,  0.35,  0.35,  0.35,  0.15]
_SQUEEZE_MARGIN   = [0.35, 0.35, 0.35, 0.35,     0.00,  0.15]
#                                              yaw   pitch
# thumb_yaw:   contatto 1.238, limite 1.300 -> margine max 0.062
# thumb_pitch: contatto 0.318, limite 0.500 -> margine max 0.182
#HAND_CLOSE_POSE = [c + m for c, m in zip(HAND_CONTACT_POSE, _SQUEEZE_MARGIN)]
HAND_CLOSE_POSE   = [c + m for c, m in zip(HAND_CONTACT_POSE, _SQUEEZE_MARGIN)]



robot = env.scene["robot"]
obj = env.scene["object"]
hand_idx = torch.tensor(
    [robot.data.joint_names.index(n) for n in _HAND_JOINTS], device=env.device
)
target = torch.tensor(HAND_CLOSE_POSE, device=env.device)

action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
action[:, -1] = 1.0  # hand synergy piena chiusura

for step in range(100):
    obs, rew, terminated, truncated, info = env.step(action)
    if step % 10 == 0 or step == 99:
        sdf = R.tip_sdf(env, robot, obj)
        cc = R.contact_count(env)
        cur = robot.data.joint_pos[0, hand_idx]          # angoli reali giunti mano, env0
        err = (target - cur).abs()                        # quanto manca al target comandato
        grasp_c = R.grasp_center(env, robot)[0]           # centro presa, env0
        obj_p = obj.data.root_pos_w[0]
        dist = (grasp_c - obj_p).norm()
        print(f"step {step:3d} | sdf_min {sdf.min().item():+.4f} | contact {cc[0].item():.0f} "
              f"| joint_err_max {err.max().item():.3f} rad | grasp_center-obj_dist {dist.item():.4f} m")
        # posizione dei 5 fingertip vs oggetto — distingue orientamento da chiusura
        #from .rewards_viral import fingertip_ids, OBJ_HALF
        import torch
        tips = robot.data.body_pos_w[0, R.fingertip_ids(env, robot)]   # (5,3)
        obj_p = obj.data.root_pos_w[0]                                # (3,)
        rel = tips - obj_p                                            # (5,3) offset dal CENTRO oggetto
        half = torch.tensor(R.OBJ_HALF, device=env.device)
        if step == 99:
            names = ["index ", "middle", "ring  ", "pinky ", "thumb "]
            print("  --- fingertip vs centro oggetto (m) ---")
            for i, n in enumerate(names):
                dx, dy, dz = rel[i].tolist()
                # 'fuori' se |coord| > semi-estensione su quell'asse
                ox = "OUT" if abs(dx) > half[0] else "in "
                oy = "OUT" if abs(dy) > half[1] else "in "
                oz = "OUT" if abs(dz) > half[2] else "in "
                print(f"    {n}: dx {dx:+.3f}[{ox}] dy {dy:+.3f}[{oy}] dz {dz:+.3f}[{oz}]")
            print(f"    OBJ_HALF = {R.OBJ_HALF}")
env.close()
simulation_app.close()