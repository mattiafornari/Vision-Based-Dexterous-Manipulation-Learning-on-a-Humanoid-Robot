#CKPT=/home/nome2/IsaacLab/logs/rsl_rl/g1_pickplace_teacher_v28/2026-08-12_17-39-17_rsi_offset_fix_v30/model_17400.pt
CKPT=/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/checkpoints_teacher/teacher_v30/model_17400.pt

# --- A: cold-start, seed 1-4 (seed 0 già fatto) ---
for seed in 1 2 3 4; do
  ~/IsaacLab/isaaclab.sh -p /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/eval_teacher_pickplace.py --task Isaac-PickPlace-G1-InspireFTP-Teacher-Flat-v0 --checkpoint $CKPT --num_envs 16 --eval_config /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/pickplace_eval_coldstart.yaml --eval_seed $seed --num_steps 20000 --run_evaluation --pickplace_metrics_out /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/logs/eval_v30/coldstart_seed${seed}/pickplace_metrics_seed${seed}.json --headless
done

# --- C: stocastico, 5 seed ---
for seed in 0 1 2 3 4; do
  ~/IsaacLab/isaaclab.sh -p /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/eval_teacher_pickplace.py --task Isaac-PickPlace-G1-InspireFTP-Teacher-Flat-v0 --checkpoint $CKPT --num_envs 16 --eval_config /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/pickplace_eval_stochastic.yaml --eval_seed $seed --num_steps 20000 --run_evaluation --pickplace_metrics_out /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/logs/eval_v30/stochastic_seed${seed}/pickplace_metrics_seed${seed}.json --headless
done

# --- B: jitter, 5 seed (se resta tempo) ---
for seed in 0 1 2 3 4; do
  ~/IsaacLab/isaaclab.sh -p /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/eval_teacher_pickplace.py --task Isaac-PickPlace-G1-InspireFTP-Teacher-Flat-v0 --checkpoint $CKPT --num_envs 16 --eval_config /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/pickplace_eval_jitter.yaml --eval_seed $seed --num_steps 20000 --run_evaluation --pickplace_metrics_out /home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/teacher_eval/logs/eval_v30/jitter_seed${seed}/pickplace_metrics_seed${seed}.json --headless
done

# --- Aggregazione (dopo ogni scenario completato) ---
python scripts/eval_teacher/aggregate_pickplace_eval.py --glob "logs/eval_v30/coldstart_seed*/pickplace_metrics_seed*.json"  --out logs/eval_v30/coldstart_multiseed_report.json
python scripts/eval_teacher/aggregate_pickplace_eval.py --glob "logs/eval_v30/stochastic_seed*/pickplace_metrics_seed*.json" --out logs/eval_v30/stochastic_multiseed_report.json
python scripts/eval_teacher/aggregate_pickplace_eval.py --glob "logs/eval_v30/jitter_seed*/pickplace_metrics_seed*.json"     --out logs/eval_v30/jitter_multiseed_report.json

# --- Report HTML (una volta sola, es. su C seed0, dopo che C è fatta) ---
~/IsaacLab/isaaclab.sh -p scripts/eval_teacher/eval_teacher_pickplace.py \
  --task Isaac-PickPlace-G1-InspireFTP-Teacher-Flat-v0 --checkpoint $CKPT \
  --num_envs 16 --eval_config configs/eval/pickplace_eval_stochastic.yaml \
  --eval_seed 0 --num_steps 20000 --run_evaluation --save_trajectories --generate_report \
  --pickplace_metrics_out logs/eval_v30/stochastic_seed0_report/pickplace_metrics_seed0.json \
  --headless