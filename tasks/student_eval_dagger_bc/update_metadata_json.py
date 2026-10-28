import json, glob

JOINT_GROUPS = {
    "arm": {
        "indices": [11, 15, 19, 21, 23, 25, 27],
        "joint_names": [
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "left_wrist_roll_joint", "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ],
    },
    "hand": {
        "indices": [29, 30, 31, 32, 33, 43],
        "joint_names": [
            "L_index_proximal_joint", "L_middle_proximal_joint",
            "L_pinky_proximal_joint", "L_ring_proximal_joint",
            "L_thumb_proximal_yaw_joint", "L_thumb_proximal_pitch_joint",
        ],
    },
    "default": {
        "indices": [0,1,2,3,4,5,6,7,8,9,10,12,13,14,16,17,18,20,22,24,26,28,
                     34,35,36,37,38,39,40,41,42,44,45,46,47,48,49,50,51,52],
        "joint_names": [  # copia esatta dal teacher metadata sopra
            "left_hip_pitch_joint","right_hip_pitch_joint","waist_yaw_joint",
            "left_hip_roll_joint","right_hip_roll_joint","waist_roll_joint",
            "left_hip_yaw_joint","right_hip_yaw_joint","waist_pitch_joint",
            "left_knee_joint","right_knee_joint","right_shoulder_pitch_joint",
            "left_ankle_pitch_joint","right_ankle_pitch_joint","right_shoulder_roll_joint",
            "left_ankle_roll_joint","right_ankle_roll_joint","right_shoulder_yaw_joint",
            "right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint",
            "right_wrist_yaw_joint","R_index_proximal_joint","R_middle_proximal_joint",
            "R_pinky_proximal_joint","R_ring_proximal_joint","R_thumb_proximal_yaw_joint",
            "L_index_intermediate_joint","L_middle_intermediate_joint","L_pinky_intermediate_joint",
            "L_ring_intermediate_joint","R_index_intermediate_joint","R_middle_intermediate_joint",
            "R_pinky_intermediate_joint","R_ring_intermediate_joint","R_thumb_proximal_pitch_joint",
            "L_thumb_intermediate_joint","R_thumb_intermediate_joint","L_thumb_distal_joint",
            "R_thumb_distal_joint",
        ],
    },
}

base = "/home/alberto/IsaacLab/logs/evaluation"
print("ciao")
for meta_path in glob.glob(f"{base}/Isaac-PickPlace-G1-InspireFTP-Student-v0_*/trajectories/metadata.json"):
    with open(meta_path) as f:
        meta = json.load(f)
    meta["joint_groups"] = JOINT_GROUPS
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("patched", meta_path)