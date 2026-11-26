# SPDX-License-Identifier: Apache-2.0
"""Check wrist conventions independently using SciPy's rotation composition."""

import numpy as np
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from flash_chord.h2r.action import decode_wrist
from flash_chord.h2r.wrist import MAX_WRIST_SPEED, continuous_xyz_trajectory, wrist_coordinates

CONTROL_FPS = 20.0
MAX_STEP = MAX_WRIST_SPEED / CONTROL_FPS


def poses():
    rng = np.random.default_rng(42)
    angles = np.concatenate(
        (
            rng.uniform(-6.2, 6.2, (120, 3)),
            [
                [0.7, np.pi / 2, -1.2],
                [-0.8, -np.pi / 2, 1.3],
                [0.7, np.pi / 2 - 1e-7, -1.2],
                [-0.8, -np.pi / 2 + 1e-7, 1.3],
                [np.pi - 1e-5, 0.3, 0.4],
                [-np.pi + 1e-5, 0.3, 0.4],
            ],
        )
    )
    rotation = Rotation.from_euler("XYZ", angles)
    return rng, angles, rotation


def test_cpu_wrist_recovers_intrinsic_xyz_pose_and_translation():
    rng, angles, rotation = poses()
    for euler, quat, matrix in zip(angles, rotation.as_quat(), rotation.as_matrix()):
        position = rng.uniform(-1, 1, 3)
        base = np.array([0, -0.15, 0])
        q = wrist_coordinates(position, quat[[3, 0, 1, 2]], base, previous=euler)
        np.testing.assert_allclose(q[:3] + base, position, atol=1e-12)
        np.testing.assert_allclose(Rotation.from_euler("XYZ", q[3:]).as_matrix(), matrix, atol=2e-7)
        assert np.max(np.abs(q[3:])) <= 6.2


def test_wrist_is_continuous_across_pi():
    previous = np.array([3.0, 0.4, -0.2])
    for roll in np.linspace(3.0, 3.4, 50):
        quat = Rotation.from_euler("XYZ", [roll, 0.4, -0.2]).as_quat()
        q = wrist_coordinates([0, 0, 0], quat[[3, 0, 1, 2]], [0, 0, 0], previous)
        assert np.max(np.abs(q[3:] - previous)) < 0.01
        previous = q[3:]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_warp_wrist_target_matches_processed_world_pose(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    rng, angles, rotation = poses()
    count = len(angles)
    position = rng.uniform(-1, 1, (count, 3))
    base = np.array([0, 0.15, 0])
    processed = np.concatenate((position, rotation.as_quat()[:, [3, 0, 1, 2]]), axis=1)
    q = np.concatenate((position - base, angles), axis=1)
    with wp.ScopedDevice(device):
        target = wp.zeros(count * 6, dtype=wp.float32)
        wp.launch(
            decode_wrist,
            dim=(count, 1),
            inputs=[
                wp.array(processed.reshape(-1), dtype=wp.float32),
                wp.array(q.reshape(-1), dtype=wp.float32),
                wp.array([0], dtype=wp.int32),
                wp.array(range(6), dtype=wp.int32),
                wp.array([0, 1, 2], dtype=wp.int32),
                wp.array([3, 4, 5], dtype=wp.int32),
                wp.array([base], dtype=wp.vec3),
                7,
                6,
                6,
                MAX_STEP,
                0.1,
            ],
            outputs=[target],
        )
        decoded = target.numpy().reshape(count, 6)
    np.testing.assert_allclose(decoded[:, :3] + base, position, atol=1e-7)
    np.testing.assert_allclose(Rotation.from_euler("XYZ", decoded[:, 3:]).as_matrix(), rotation.as_matrix(), atol=2e-5)
    assert np.max(np.abs(decoded[:, 3:])) <= 6.2


def decode_one(quat_wxyz, q, device):
    with wp.ScopedDevice(device):
        target = wp.zeros(6, dtype=wp.float32)
        wp.launch(
            decode_wrist,
            dim=(1, 1),
            inputs=[
                wp.array(np.r_[0.0, 0.0, 0.0, quat_wxyz], dtype=wp.float32),
                wp.array(q, dtype=wp.float32),
                wp.array([0], dtype=wp.int32),
                wp.array(range(6), dtype=wp.int32),
                wp.array([0, 1, 2], dtype=wp.int32),
                wp.array([3, 4, 5], dtype=wp.int32),
                wp.array([np.zeros(3)], dtype=wp.vec3),
                7,
                6,
                6,
                MAX_STEP,
                0.1,
            ],
            outputs=[target],
        )
        return target.numpy()[3:].astype(float)


def near_lock_palm(fps):
    # Turning 1 rad/s about world z, the palm passes 0.02 rad from pitch = pi/2,
    # where the exact roll and yaw swing about pi within a few frames.
    t = np.arange(0, 2, 1 / fps)
    return t, Rotation.from_euler("z", (t - 1)[:, None]) * Rotation.from_euler("y", np.pi / 2 - 0.02)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_warp_wrist_target_steps_are_bounded_through_gimbal_lock(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    _, rotation = near_lock_palm(CONTROL_FPS)
    # Then hold the last pose so the bounded steps can catch up.
    quats = np.concatenate((rotation.as_quat(), np.repeat(rotation.as_quat()[-1:], 20, axis=0)))[:, [3, 0, 1, 2]]
    q = np.zeros(6)
    q[3:] = Rotation.from_quat(quats[0, [1, 2, 3, 0]]).as_euler("XYZ")
    steps, exact = [], 0
    for quat in quats:
        angles = decode_one(quat, q, device)
        steps.append(np.abs(angles - q[3:]).max())
        deviation = (Rotation.from_euler("XYZ", angles).inv() * Rotation.from_quat(quat[[1, 2, 3, 0]])).magnitude()
        exact = exact + 1 if deviation < 1e-5 else 0
        q[3:] = angles  # ideal tracking of the joint target
    assert max(steps) <= MAX_STEP + 1e-5
    assert exact >= 10  # back on the exact solution once away from the singularity


def test_offline_near_gimbal_lock_is_refined_within_speed_and_deviation():
    t, rotation = near_lock_palm(30.0)
    angles, refined, report = continuous_xyz_trajectory(rotation.as_quat()[:, [3, 0, 1, 2]], t)
    assert report["exact_fast_steps"] > 0 and refined.any()
    assert (np.abs(np.diff(angles, axis=0)).max(axis=1) / np.diff(t)).max() <= 1.05 * MAX_WRIST_SPEED
    deviation = np.rad2deg((Rotation.from_euler("XYZ", angles).inv() * rotation).magnitude())
    assert deviation.max() <= 15
    np.testing.assert_allclose(deviation[~refined], 0, atol=1e-9)
    # The refined path is itself followable: converting its FK keeps it exactly.
    again, refined_again, _ = continuous_xyz_trajectory(
        Rotation.from_euler("XYZ", angles).as_quat()[:, [3, 0, 1, 2]], t)
    assert not refined_again.any()
    np.testing.assert_allclose(again, angles, atol=1e-9)


def test_offline_avoidable_limit_switch_uses_the_global_turn():
    t = np.arange(0, 1, 1 / 30)
    euler = np.column_stack((np.full_like(t, 0.1), np.full_like(t, 0.2), 3 + 6 * t))
    quats = Rotation.from_euler("XYZ", euler).as_quat()[:, [3, 0, 1, 2]]
    angles, refined, _ = continuous_xyz_trajectory(quats, t)
    assert not refined.any()
    np.testing.assert_allclose(angles, euler - [0, 0, 2 * np.pi], atol=1e-9)


def test_offline_unavoidable_excursion_is_rejected_with_frame_and_time():
    t = np.arange(0, 2, 1 / 30)
    euler = np.column_stack((np.full_like(t, 0.1), np.full_like(t, 0.2), 7 * t))
    with pytest.raises(ValueError, match=r"at frame \d+ \(t=\d+\.\d+ s\)"):
        continuous_xyz_trajectory(Rotation.from_euler("XYZ", euler).as_quat()[:, [3, 0, 1, 2]], t)


def test_offline_slow_trajectory_is_exact_and_anchored():
    t = np.arange(0, 3, 1 / 30)
    euler = np.column_stack((0.5 + 0.5 * np.sin(t), 0.6 * np.cos(2 * t), -1 + 0.5 * t))
    quats = Rotation.from_euler("XYZ", euler).as_quat()[:, [3, 0, 1, 2]]
    angles, refined, _ = continuous_xyz_trajectory(quats, t)
    assert not refined.any()
    np.testing.assert_allclose(angles, euler, atol=1e-9)
    # An anchor on the other in-range branch keeps the trajectory there.
    other = euler + [np.pi, 0, np.pi]
    other[:, 1] = np.pi - euler[:, 1]
    anchored, _, _ = continuous_xyz_trajectory(quats, t, previous=other[0])
    np.testing.assert_allclose(anchored, other, atol=1e-9)
