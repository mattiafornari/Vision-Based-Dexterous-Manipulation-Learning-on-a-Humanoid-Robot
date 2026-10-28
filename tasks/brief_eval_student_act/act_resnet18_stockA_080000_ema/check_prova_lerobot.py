from safetensors.torch import load_file
stats = load_file("/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/brief_eval_student_act/act_resnet18_stockA_080000_ema/policy_postprocessor_step_0_unnormalizer_processor.safetensors")
for k, v in stats.items():
    print(k, v.shape, v.tolist())