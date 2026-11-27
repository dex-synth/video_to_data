# SPDX-License-Identifier: Apache-2.0
"""The native Sharpa frame-task IK over the task's own wrist joints; imported in the IK environment only."""

import numpy as np
import pinocchio as pin
from pink.limits import ConfigurationLimit, VelocityLimit
from pink.tasks import PostureTask
from robotic_grounding.retarget.hand_kinematics import SharpaHandKinematics

WRIST_JOINTS = 6  # three slides, then three hinges, ahead of the fingers
WRIST_HINGES = slice(3, WRIST_JOINTS)


class WristChainSharpaKinematics(SharpaHandKinematics):
    """Native frame tasks, weights and solve loop on a fixed-base hand that keeps its wrist joint chain.

    The native solver moves a free-flying palm, and its orientation has to be converted to the robot's
    wrist hinges afterwards. Here the wrist joints are coordinates of the QP, and a posture task damps
    every joint toward the configuration each solve starts from, so the joint path is continuous.

    The wrist hinges are solved without their limits: a hinge reaches every angle, so its range only
    bounds how far the path may wind, and a hinge held at a limit could no longer follow the palm. The
    caller shifts the solved path by whole turns into the range (ik.py).
    """

    def __init__(self, *args, joint_damping, **kwargs):
        super().__init__(*args, **kwargs)
        names = list(self.robot.model.names)[1:]  # without the universe
        if self.robot.model.nq != len(names) or self.robot.model.nv != len(names):
            raise ValueError("The wrist-chain IK needs one-DoF joints only")
        self.wrist_joint_names = names[:WRIST_JOINTS]
        # The base class counts the fingers after a free flyer.
        self.robot_finger_joint_names = dict(enumerate(names[WRIST_JOINTS:]))
        model = self.robot.model
        self.joint_ranges = np.column_stack((model.lowerPositionLimit, model.upperPositionLimit))  # as loaded
        lower, upper = self.joint_ranges.T.copy()
        lower[WRIST_HINGES], upper[WRIST_HINGES] = -np.inf, np.inf
        model.lowerPositionLimit, model.upperPositionLimit = lower, upper
        self.configuration_limits = [ConfigurationLimit(model), VelocityLimit(model)]
        # Cost per rad (or m) of joint motion; its square weighs ||q - q_start||^2 against the frame tasks.
        self.posture_task = PostureTask(cost=joint_damping)

    def load_robot_model(self):
        return pin.RobotWrapper.BuildFromMJCF(filename=self.robot_asset_path)

    def compute(self, source_joints, source_joints_wxyz, source_to_robot_scale, qpos):
        """Solve one frame from ``qpos`` (the previous frame's solution), damped toward it."""
        self.posture_task.set_target(qpos)
        return super().compute(source_joints, source_joints_wxyz, source_to_robot_scale=source_to_robot_scale,
                               qpos=qpos, extra_tasks=[self.posture_task])
