"""
calibration.py

Neutral pose calibration for OpenXR-like hand landmarks.

Pipeline

MediaPipe
    ↓
MediaPipeOpenXRAdapter
    ↓
NeutralPoseCalibration
    ↓
UnitreeG1DexRetargeting.compute_left()

Author: ChatGPT
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


class NeutralPoseCalibration:
    """
    Neutral pose calibration.

    Workflow
    --------

    calib.begin()

    acquire N frames

    calib.add_sample(hand)

    ...

    calib.finish()

    Every incoming frame can then be normalized using

    calib.normalize(hand)
    """

    def __init__(self, num_samples: int = 30):
        self.target_samples = num_samples

        self._samples = []

        self.reference = None
        self.reference_wrist = None
        self.reference_rotation = None

    @property
    def calibrated(self) -> bool:
        return self.reference is not None
    
    @property
    def num_samples(self):
        return len(self._samples)

    def begin(self):
        """
        Starts a new calibration.
        """
        self._samples.clear()

        self.reference = None
        self.reference_wrist = None
        self.reference_rotation = None

    def add_sample(self, hand_pose: OrderedDict):
        """
        Adds one hand sample.

        Parameters
        ----------
        hand_pose:
            OrderedDict produced by MediaPipeOpenXRAdapter
        """
        self._samples.append(deepcopy(hand_pose))

    def finish(self):
        """
        Computes average reference pose.
        """

        if len(self._samples) == 0:
            raise RuntimeError("No calibration samples.")

        keys = list(self._samples[0].keys())

        reference = OrderedDict()

        for key in keys:

            xyz = np.stack(
                [sample[key][:3] for sample in self._samples],
                axis=0,
            )

            quat = np.stack(
                [sample[key][3:] for sample in self._samples],
                axis=0,
            )

            mean_xyz = xyz.mean(axis=0)

            mean_quat = quat.mean(axis=0)
            mean_quat /= np.linalg.norm(mean_quat) + 1e-8

            reference[key] = np.concatenate(
                [
                    mean_xyz.astype(np.float32),
                    mean_quat.astype(np.float32),
                ]
            )

        self.reference = reference

        self.reference_wrist = reference["wrist"][:3].copy()

        q = reference["wrist"][3:]

        self.reference_rotation = Rotation.from_quat(
            [
                q[1],
                q[2],
                q[3],
                q[0],
            ]
        )

    def normalize(
        self,
        hand_pose: OrderedDict,
    ) -> OrderedDict:
        """
        Normalize current hand pose into the calibrated frame.

        Returns
        -------
        OrderedDict
            Same format as input.
        """

        if not self.calibrated:
            return deepcopy(hand_pose)

        wrist_xyz = hand_pose["wrist"][:3]

        wrist_q = hand_pose["wrist"][3:]

        current_rotation = Rotation.from_quat(
            [
                wrist_q[1],
                wrist_q[2],
                wrist_q[3],
                wrist_q[0],
            ]
        )

        relative_rotation = (
            self.reference_rotation.inv()
            * current_rotation
        )

        R_ref = self.reference_rotation.as_matrix()

        normalized = OrderedDict()

        for name, value in hand_pose.items():

            pos = value[:3]
            quat = value[3:]

            local = pos - wrist_xyz

            local = R_ref.T @ local

            world = self.reference_wrist + local

            q = Rotation.from_quat(
                [
                    quat[1],
                    quat[2],
                    quat[3],
                    quat[0],
                ]
            )

            q_rel = self.reference_rotation.inv() * q

            quat_xyzw = q_rel.as_quat()

            quat_wxyz = np.array(
                [
                    quat_xyzw[3],
                    quat_xyzw[0],
                    quat_xyzw[1],
                    quat_xyzw[2],
                ],
                dtype=np.float32,
            )

            normalized[name] = np.concatenate(
                [
                    world.astype(np.float32),
                    quat_wxyz,
                ]
            )

        normalized["wrist"][:3] = self.reference_wrist.copy()

        quat_xyzw = relative_rotation.as_quat()

        normalized["wrist"][3:] = np.array(
            [
                quat_xyzw[3],
                quat_xyzw[0],
                quat_xyzw[1],
                quat_xyzw[2],
            ],
            dtype=np.float32,
        )

        return normalized