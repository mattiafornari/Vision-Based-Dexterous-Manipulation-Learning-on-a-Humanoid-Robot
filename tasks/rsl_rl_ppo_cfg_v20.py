"""
rsl_rl_ppo_cfg.py — v21 — PPO teacher, 9 DoF, reward denso a pesi fissi.

Con reward denso fisso, default = pregrasp e RSI sintetica, i primi risultati
si vedono a iter 100-300. Il resto e' raffinamento. Kill criteria in fondo.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from agile.rl_env.rsl_rl import (
    RslRlL2C2Cfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRewardNormalizationCfg,
)


@configclass
class PickPlaceTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 48 step * 4096 env = 197k transizioni/iterazione.
    # 48 (era 32) da' un GAE migliore su episodi da 400 step.
    num_steps_per_env = 48
    max_iterations = 20000
    save_interval = 100
    experiment_name = "g1_pickplace_teacher_v21"
    seed = 42
    empirical_normalization = True

    # Critic asimmetrico: la policy vede lo stato rumoroso (clonabile dallo
    # student), il critic vede lo stato pulito. Riduce la varianza del value
    # senza toccare la clonabilita'.
    # Se il fork AGILE solleva su due gruppi distinti, ripiegare su
    # {"policy": ["policy"], "critic": ["policy"]}.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}

    enable_entropy_coef_annealing = False
    logger = "tensorboard"          # W&B incompatibile: conflitto protobuf
    wandb_project = None

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        noise_std_type="log",       # evita crescita illimitata dello std
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 1e-4 (v19/v20) e' 50x sotto il default AGILE: da solo spiega la
        # determinizzazione della policy intorno a iter 1000.
        entropy_coef=5.0e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",        # NON sovrapporre un cosine
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,            # 0.005 inchioda l'LR adattivo a ~1e-5
        max_grad_norm=1.0,
        l2c2_cfg=RslRlL2C2Cfg(lambda_actor=1.0, lambda_critic=0.1),
        reward_normalization_cfg=RslRlRewardNormalizationCfg(
            decay=0.999, epsilon=1e-2, return_scale_decay=0.999
        ),
    )


@configclass
class PickPlaceTeacherPPORunnerCfg_DEBUG(PickPlaceTeacherPPORunnerCfg):
    max_iterations = 300
    save_interval = 100
    experiment_name = "g1_pickplace_debug_v21"


# ===========================================================================
# DIAGNOSTICA — cosa guardare in TensorBoard
# ===========================================================================
# ENTROPIA. 9 dimensioni gaussiane: H = 9 * 0.5 * ln(2*pi*e*sigma^2).
#   sigma=0.5 -> ~6.5 nats all'inizio
#   sigma=0.3 -> ~2.9 nats a convergenza
# Se sale sopra ~9 nats c'e' un bug di wiring nello spazio d'azione, non
# esplorazione sana. E' l'indicatore piu' affidabile che l'action space sia
# cablato correttamente.
#
# KILL CRITERIA
#   iter  100 : m_place > 0.05        se no -> segmento terminale rotto:
#                                     Z_IN, radius, released, settled
#   iter  300 : m_touch > 0.15 e      se no -> il range yaw 0.675->1.29 non
#               m_thumb > 0.10        basta o il polso e' orientato male:
#                                     ricalibrare wrist_roll / wrist_pitch
#   iter  800 : m_ht > 0.30           se no -> presa instabile: guardare
#                                     m_thumb_grasp; se alto ma m_ht basso
#                                     mancano le altre dita -> sweep di
#                                     shoulder_roll / elbow
#   iter 2500 : m_place > 0.40        se no -> rallentare l'annealing RSI
#                                     (RSI_ANNEAL_STEPS x2)
#   iter 5000 : m_place_scratch > 0.30  se no -> il curriculum non trasferisce:
#                                     alzare jitter_arm, tenere p_over >= 0.15
#
# Le metriche hanno weight=1e-3 quindi Episode_Reward/m_X = valore * 1e-3 * 400.
# Loggare anche Episode_Termination/* per il tasso di caduta.
#
# Se m_near sale ma m_touch resta a zero il problema e' la fisica della mano,
# non l'RL: fermare e rieseguire phase0_check.py. E' esattamente il caso in cui
# alzare entropy_coef o cambiare LR fa perdere giorni.