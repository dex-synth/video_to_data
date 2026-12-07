# SPDX-License-Identifier: Apache-2.0
"""An independent NumPy statement of the robot's pose servo, for tests."""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_servo_wrench(position, quat_wxyz, linear_velocity, angular_velocity_b, com_b, target, gains):
    """UniSim's floating-root servo (unisim.floating_root_servo.FloatingRootServo.evaluate) on one body.

    MuJoCo free-joint state: origin position, wxyz orientation, world linear velocity of the origin and
    body-frame angular velocity. ``target`` is [x, y, z, qw, qx, qy, qz]; ``gains`` are kp_t, kd_t, kp_r,
    kd_r. Force at the origin kp_t (p* - p) - kd_t v; torque in the body frame kp_r axis_angle(q^-1 q*) on
    the shortest arc - kd_r w. Returns the equivalent world wrench at the COM (force, torque), as
    MuJoCo's xfrc_applied takes it.
    """
    kp_t, kd_t, kp_r, kd_r = gains
    rotation = Rotation.from_quat(np.asarray(quat_wxyz) / np.linalg.norm(quat_wxyz), scalar_first=True)
    target = np.asarray(target, dtype=np.float64)
    force = kp_t * (target[:3] - position) - kd_t * np.asarray(linear_velocity)
    relative = (rotation.inv() * Rotation.from_quat(target[3:], scalar_first=True)).as_rotvec()
    torque = kp_r * relative - kd_r * np.asarray(angular_velocity_b)
    return force, rotation.apply(torque) + np.cross(-rotation.apply(com_b), force)


def task_model_xfrc(model, qpos, qvel, servos, targets):
    """xfrc_applied of the task model for every servo {joint: semantics pose_servos entry}."""
    xfrc = np.zeros((model.nbody, 6))
    for name, servo in servos.items():
        joint = model.joint(name)
        q, d = joint.qposadr[0], joint.dofadr[0]
        body = model.body(servo["body"]).id
        gains = (servo["kp_translation"], servo["kd_translation"], servo["kp_rotation"], servo["kd_rotation"])
        force, torque = pose_servo_wrench(qpos[q:q + 3], qpos[q + 3:q + 7], qvel[d:d + 3], qvel[d + 3:d + 6],
                                          model.body_ipos[body], targets[name], gains)
        xfrc[body] = np.r_[force, torque]
    return xfrc
