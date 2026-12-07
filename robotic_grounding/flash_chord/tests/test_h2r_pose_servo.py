# SPDX-License-Identifier: Apache-2.0
"""The method's pose servo kernel against an independent NumPy statement of the robot's servo law."""

import numpy as np
import warp as wp
from h2r_servo import pose_servo_wrench as expected_wrench
from scipy.spatial.transform import Rotation

from flash_chord.h2r.action import pose_servo_wrench


def test_pose_servo_matches_the_robot_servo_law():
    """Newton state (COM twist, world angular velocity, xyzw) and task targets (wxyz) give the same wrench.

    Covers a task hand driven by `processed_target`, an idle hand held at its own pose, a COM offset, and
    targets on either side of the quaternion double cover, including near half turns.
    """
    rng = np.random.default_rng(3)
    worlds, hands, bodies, processed_dim = 64, 2, 3, 9
    body_ids = np.array([2, 0], dtype=np.int32)  # hand 1 is idle
    starts = np.array([1, -1], dtype=np.int32)
    gains = np.array([[300.0, 62.4, 20.0, 4.07], [250.0, 50.0, 15.0, 3.0]])
    com = rng.normal(scale=0.03, size=(bodies, 3))
    idle = np.r_[0.0, 0.0, 3.0, Rotation.random(random_state=rng).as_quat(scalar_first=True)]
    position = rng.normal(size=(worlds, bodies, 3))
    rotation = Rotation.random(worlds * bodies, random_state=rng)
    angular_w = rng.normal(scale=3, size=(worlds, bodies, 3))
    origin_velocity = rng.normal(size=(worlds, bodies, 3))
    com_w = rotation.apply(np.tile(com, (worlds, 1))).reshape(worlds, bodies, 3)
    com_velocity = origin_velocity + np.cross(angular_w, com_w)  # Newton's body_qd is COM-referenced
    processed = rng.normal(size=(worlds, processed_dim))
    targets = Rotation.random(worlds, random_state=rng).as_quat(scalar_first=True)
    targets[: worlds // 2] *= -1  # the other hemisphere names the same rotation
    current = Rotation.from_quat(rotation.as_quat().reshape(worlds, bodies, 4)[4:8, body_ids[0]])
    targets[4:8] = (current * Rotation.from_rotvec([0, 0, np.pi - 1e-3])).as_quat(scalar_first=True)
    processed[:, 4:8] = targets
    quat_xyzw = rotation.as_quat().reshape(worlds, bodies, 4)
    body_q = np.concatenate((position, quat_xyzw), axis=-1).reshape(-1, 7)
    body_qd = np.concatenate((com_velocity, angular_w), axis=-1).reshape(-1, 6)
    body_f = wp.zeros(worlds * bodies, dtype=wp.spatial_vector, device="cpu")
    wp.launch(pose_servo_wrench, dim=(worlds, hands), device="cpu", inputs=[
        wp.array(body_q, dtype=wp.transform, device="cpu"), wp.array(body_qd, dtype=wp.spatial_vector, device="cpu"),
        wp.array(com, dtype=wp.vec3, device="cpu"), wp.array(processed.ravel(), dtype=wp.float32, device="cpu"),
        wp.array(body_ids, dtype=wp.int32, device="cpu"), wp.array(starts, dtype=wp.int32, device="cpu"),
        wp.array(np.r_[np.zeros(7), idle], dtype=wp.float32, device="cpu"),
        wp.array(gains, dtype=wp.vec4, device="cpu"), bodies, processed_dim], outputs=[body_f])
    actual = body_f.numpy().reshape(worlds, bodies, 6)
    for world in range(worlds):
        for hand, body in enumerate(body_ids):
            target = processed[world, 1:8] if starts[hand] >= 0 else idle
            r = Rotation.from_quat(quat_xyzw[world, body])
            force, torque = expected_wrench(
                position[world, body], r.as_quat(scalar_first=True), origin_velocity[world, body],
                r.inv().apply(angular_w[world, body]), com[body], target, gains[hand])
            scale = 1 + np.abs(np.r_[force, torque]).max()
            np.testing.assert_allclose(actual[world, body], np.r_[force, torque], atol=2e-5 * scale, rtol=0)
    np.testing.assert_array_equal(actual[:, 1], 0)  # bodies without a servo get no force
