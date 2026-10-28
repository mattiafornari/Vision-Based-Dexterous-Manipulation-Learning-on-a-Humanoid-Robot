"""
action_builder.py

Convert DexPilot retargeting output into IsaacLab action tensor.

DexPilot:
    12 hand joints

Inspire RH56DFTP:
    actuated joints only

Mimic joints are handled by USD articulation.
"""

import torch
import numpy as np

"""class ActionBuilder:
    def __init__(self, device, num_actions, hand_slice,
                 hand_joint_names, retargeter):
        self.device = device
        self.num_actions = num_actions
        self.hand_slice = hand_slice

        # Build name-based mapping (come fa NVIDIA)
        dex_left_names = retargeter.get_left_joint_names()
        self.left_indexes = []
        for name in dex_left_names:
            if name in hand_joint_names:
                self.left_indexes.append(hand_joint_names.index(name))
            else:
                print(f"[WARN] DexPilot joint '{name}' not in env hand joints!")
                self.left_indexes.append(-1)

        self.num_hand_joints = len(hand_joint_names)
        print(f"[INFO] DexPilot->env mapping: {list(zip(dex_left_names, self.left_indexes))}")

    def empty(self):
        return torch.zeros((1, self.num_actions), device=self.device)

    def build(self, left_q):
        action = self.empty()
        if isinstance(left_q, np.ndarray):
            left_q = torch.from_numpy(left_q)
        left_q = left_q.to(device=self.device, dtype=torch.float32)

        hand_vals = torch.zeros(self.num_hand_joints,
                                device=self.device, dtype=torch.float32)
        for i, idx in enumerate(self.left_indexes):
            if idx >= 0:
                hand_vals[idx] = left_q[i]

        action[0, self.hand_slice] = hand_vals
        return action"""

class ActionBuilder:
    # DexPilot output order (from _LEFT_HAND_JOINT_NAMES in g1_dex_retargeting_utils.py)
    _DEX_LEFT_NAMES = [
        "L_thumb_proximal_yaw_joint",
        "L_thumb_proximal_pitch_joint",
        "L_thumb_intermediate_joint",
        "L_thumb_distal_joint",
        "L_index_proximal_joint",
        "L_index_intermediate_joint",
        "L_middle_proximal_joint",
        "L_middle_intermediate_joint",
        "L_ring_proximal_joint",
        "L_ring_intermediate_joint",
        "L_pinky_proximal_joint",
        "L_pinky_intermediate_joint",
    ]

    def __init__(self, device, num_actions, hand_slice, hand_joint_names):
        self.device = device
        self.num_actions = num_actions
        self.hand_slice = hand_slice

        # Build mapping by name (same approach as NVIDIA g1_upper_body_retargeter.py)
        self.left_map = []
        for dex_name in self._DEX_LEFT_NAMES:
            idx = hand_joint_names.index(dex_name)
            self.left_map.append(idx)
        print(f"[ActionBuilder] dex→env mapping: {list(zip(self._DEX_LEFT_NAMES, self.left_map))}")

    def empty(self):
        return torch.zeros((1, self.num_actions), device=self.device)

    def build(self, left_q):
        action = self.empty()
        if isinstance(left_q, np.ndarray):
            left_q = torch.from_numpy(left_q)
        left_q = left_q.to(device=self.device, dtype=torch.float32)

        for i, env_idx in enumerate(self.left_map):
            action[0, self.hand_slice.start + env_idx] = left_q[i]
        return action