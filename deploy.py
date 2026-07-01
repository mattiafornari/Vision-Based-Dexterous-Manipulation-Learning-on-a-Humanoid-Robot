# deploy.py (sketch)
from safety_filter import SafetyFilter, build_lowcmd

sf = SafetyFilter(verbose=True)

def control_loop(policy, current_state):
    # 1. Inference policy (TorchScript)
    obs = build_obs(current_state)          # il tuo obs builder
    raw_action = policy(obs).numpy()        # [7] braccio sx

    # 2. Safety filter
    safe_targets = sf.filter(raw_action, current_state)

    # 3. Build LowCmd e invia
    cmd = build_lowcmd(safe_targets, current_state, kp=60.0, kd=5.0)
    publisher.Write(cmd)

    # 4. Log violations per debug
    if sf.violation_count % 10 == 0:
        print(f"[Deploy] Total violations: {sf.violation_count}")