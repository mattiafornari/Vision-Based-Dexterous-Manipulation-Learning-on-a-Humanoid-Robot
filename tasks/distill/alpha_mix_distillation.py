"""alpha_mix_distillation.py — patch su Distillation.act (firma reale confermata)."""
from __future__ import annotations
import torch
from ..utils.safety import ARM_JOINT_ORDER, ArmSafetyClamp, clamp_action


def patch_alpha_mix(alg, env, alpha: float = 0.5):
    """env: serve per leggere joint_pos del braccio e clampare l'azione ESEGUITA
    nel rollout — nel design precedente il clamp girava solo dentro l'eval
    periodica di training_hooks.py, non nel rollout di training vero. Gap
    reale: senza questo, durante il training la mano/braccio potevano ricevere
    comandi fuori dai limiti hard prima che qualcuno se ne accorgesse."""
    device = alg.device
    clamp = ArmSafetyClamp(device=device)
    names = env.scene["robot"].data.joint_names
    arm_ids = torch.tensor([names.index(n) for n in ARM_JOINT_ORDER], device=device)
    state = {"mask": None, "n": None}

    def _mask(n):
        if state["n"] != n:
            state["n"] = n
            state["mask"] = torch.rand(n, device=device) < alpha
        return state["mask"]

    def act(obs, teacher_obs):
        student_a = alg.policy.act(obs).detach()
        teacher_a = alg.policy.evaluate(teacher_obs).detach()
        alg.transition.actions = student_a
        alg.transition.privileged_actions = teacher_a
        alg.transition.observations = obs
        alg.transition.privileged_observations = teacher_obs
        m = _mask(student_a.shape[0])
        exec_a = torch.where(m.unsqueeze(-1), teacher_a, student_a)
        q_arm = env.scene["robot"].data.joint_pos[:, arm_ids]
        return clamp_action(exec_a, q_arm, clamp)

    orig_step = alg.process_env_step

    def process_env_step(rewards, dones, infos):
        out = orig_step(rewards, dones, infos)
        ids = dones.view(-1).nonzero(as_tuple=False).flatten()
        if state["mask"] is not None and len(ids):
            state["mask"][ids] = torch.rand(len(ids), device=device) < alpha
        return out

    alg.act = act
    alg.process_env_step = process_env_step
    alg._safety_clamp = clamp   # esposto per training_hooks (stats di violazione limiti)
    alg._alpha_state = state   # <-- aggiungi: esposto per training_hooks (success_*_driven, bc/dagger proxy)
    print(f"[alpha_mix] alpha={alpha}, safety clamp attivo sul rollout")
    return alg