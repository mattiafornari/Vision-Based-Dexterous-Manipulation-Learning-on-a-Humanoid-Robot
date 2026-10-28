import json
from eval_plots import plot_sr_per_phase_bar

with open("/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/brief_eval_student_act/act_final_rollout/rollout_metrics.json") as f:
    summary = json.load(f)

PHASES = ("reach", "touch", "grasp", "lift", "release", "place", "success")
sr_for_plot = {f"sr/{p}": summary[f"sr/{p}_mean"] for p in PHASES}

vals = [sr_for_plot[f"sr/{p}"] for p in PHASES]
drops = [vals[i] - vals[i + 1] for i in range(len(vals) - 1)]
k = max(range(len(drops)), key=lambda i: drops[i])
sr_for_plot["sr/bottleneck_stage_idx"] = k + 1  # +1: colora la fase DOPO il drop

plot_sr_per_phase_bar(sr_for_plot, "sr_per_phase.png",
                       title="ACT — Success rate per fase (media multi-seed)")
