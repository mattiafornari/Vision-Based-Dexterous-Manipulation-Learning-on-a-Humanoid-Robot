# student_obs_constants.py — nessuna dipendenza isaaclab, va nel venv mujoco
STUDENT_OBS_SLICES = {
    "arm_joint_pos": slice(0, 7), "hand_dof": slice(7, 13),
    "fingertip_forces": slice(13, 18), "hand_alpha": slice(18, 20),
    "actions": slice(20, 29), "eef_pos": slice(29, 32), "eef_quat": slice(32, 36),
}
STUDENT_OBS_DIM = 36
STUDENT_NORM_EXCLUDE = ("hand_dof", "hand_alpha")

CROP_SIZE: int = 240          # center-crop quadrato
BACKBONE_INPUT: int = 224     # input DINOv3

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
