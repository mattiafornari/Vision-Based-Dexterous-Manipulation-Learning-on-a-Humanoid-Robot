"""
rsl_rl_ppo_cfg.py — v31 semplice — PPO teacher, 9 DoF, reward denso a pesi fissi.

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
    experiment_name = "g1_pickplace_teacher_v31" # anche per v29 # INVARIATO — deve puntare alla cartella che contiene il checkpoint
    seed = 0 #42
    empirical_normalization = True
    # gate: parte quando la policy ha raggiunto un success rate minimo O una
    # frazione di training minima (quale delle due matura prima) — non da iter 0.
    
    #entropy_coef_annealing_start_progress = 0.15      # loro: 0.1, tu hai reward più sparso (success/60) -> margine extra
    #enable_entropy_coef_annealing_success_rate = 0.30 # coerente col tuo kill criterion iter 2500 (m_place>0.40)
    #entropy_annealing_decay_rate = 0.9998

    # Critic asimmetrico: la policy vede lo stato rumoroso (clonabile dallo
    # student), il critic vede lo stato pulito. Riduce la varianza del value
    # senza toccare la clonabilita'.
    # Se il fork AGILE solleva su due gruppi distinti, ripiegare su
    # {"policy": ["policy"], "critic": ["policy"]}.
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}

    enable_entropy_coef_annealing = False
    logger = "tensorboard"          # W&B incompatibile: conflitto protobuf
    wandb_project = None
    
    # Per resume per v29
    #resume = True
    #load_run = "2026-08-11_23-46-16_place25_warmstart" # con ".*" prende automaticamente l'ultimo run in quella cartella
    #load_checkpoint = "model_14300.pt" # cambiare decidere quale o l'ultimi salvato 
    #run_name = ""   # cartella diventa {timestamp}_place25_warmstart
    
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
        entropy_coef=2.0e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        #learning_rate=1e-3, from scrathc
        learning_rate=1e-3,# 1e-3 come v28 con rew_vir_26 #5.77e-4,# v30 uso l'ultimo learning rate letto da tensorboard #2e-4 v29,   # per resume invece di 1e-3 — via di mezzo tra "troppo morta" e "troppo aggressiva"
        schedule="adaptive",        # NON sovrapporre un cosine
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,            # 0.005 inchioda l'LR adattivo a ~1e-5
        max_grad_norm=1.0,
        l2c2_cfg=RslRlL2C2Cfg(lambda_actor=1.0, lambda_critic=0.1),
        reward_normalization_cfg=RslRlRewardNormalizationCfg(
            decay=0.999, epsilon=1e-2, return_scale_decay=0.99 #0.999 causa NaN a 17400
        ),
    )


@configclass
class PickPlaceTeacherPPORunnerCfg_DEBUG(PickPlaceTeacherPPORunnerCfg):
    max_iterations = 300
    save_interval = 100
    experiment_name = "g1_pickplace_debug_v31"


