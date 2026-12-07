# SPDX-License-Identifier: Apache-2.0
"""Keep native hand-pose residuals; drive each free wrist toward its world pose with the robot's pose servo."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from flash_chord.runtime.actions.hand_pose import ActionBuffers, ActionConfig, ResidualHandPoseAction

from .inputs import IDLE_WRIST_POSE


@wp.func
def quat_wxyz_to_xyzw(w: float, x: float, y: float, z: float):
    return wp.quat(x, y, z, w)


@wp.func
def rotation_vector(q: wp.quat):
    """Axis times angle of a unit xyzw quaternion with w >= 0 (unisim.utils.math.np_quat_to_axis_angle)."""
    xyz = wp.vec3(q[0], q[1], q[2])
    angle = 2.0 * wp.atan2(wp.length(xyz), q[3])
    scale = 0.5 - angle * angle / 48.0  # sin(angle / 2) / angle near zero
    if wp.abs(angle) >= 1.0e-6:
        scale = wp.sin(0.5 * angle) / angle
    return xyz / scale


@wp.kernel
def pose_servo_wrench(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    processed: wp.array(dtype=wp.float32),
    body_ids: wp.array(dtype=wp.int32),
    processed_starts: wp.array(dtype=wp.int32),
    idle_pose: wp.array(dtype=wp.float32),
    gains: wp.array(dtype=wp.vec4),
    bodies_per_world: int,
    processed_dim: int,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """UniSim's floating-root servo (unisim.floating_root_servo.FloatingRootServo.evaluate), one substep.

    Force at the body origin, world frame: kp_t (p* - p) - kd_t v_origin. Torque in the body frame:
    kp_r axis_angle(q^-1 q*) on the shortest arc - kd_r w_body. Applied as the equivalent world wrench at
    the COM, which Newton passes to MuJoCo's xfrc_applied. No force or torque limit.
    """
    world, hand = wp.tid()
    body = world * bodies_per_world + body_ids[hand]
    start = processed_starts[hand]
    if start >= 0:
        p = world * processed_dim + start
        target_p = wp.vec3(processed[p], processed[p + 1], processed[p + 2])
        target_q = quat_wxyz_to_xyzw(processed[p + 3], processed[p + 4], processed[p + 5], processed[p + 6])
    else:
        target_p = wp.vec3(idle_pose[7 * hand], idle_pose[7 * hand + 1], idle_pose[7 * hand + 2])
        target_q = quat_wxyz_to_xyzw(idle_pose[7 * hand + 3], idle_pose[7 * hand + 4], idle_pose[7 * hand + 5],
                                     idle_pose[7 * hand + 6])
    target_q = wp.normalize(target_q)
    pose = body_q[body]
    position = wp.transform_get_translation(pose)
    rotation = wp.normalize(wp.transform_get_rotation(pose))
    com_offset_w = wp.quat_rotate(rotation, body_com[body_ids[hand]])
    twist = body_qd[body]  # COM linear velocity and angular velocity, both in the world frame
    angular_w = wp.spatial_bottom(twist)
    origin_velocity = wp.spatial_top(twist) - wp.cross(angular_w, com_offset_w)
    angular_b = wp.quat_rotate_inv(rotation, angular_w)
    k = gains[hand]
    force = k[0] * (target_p - position) - k[1] * origin_velocity
    relative = wp.mul(wp.quat_inverse(rotation), target_q)
    if relative[3] < 0.0:
        relative = wp.quat(-relative[0], -relative[1], -relative[2], -relative[3])
    torque_b = k[2] * rotation_vector(relative) - k[3] * angular_b
    torque_w = wp.quat_rotate(rotation, torque_b) + wp.cross(-com_offset_w, force)
    body_f[body] = wp.spatial_vector(force, torque_w)


@wp.kernel
def write_finger_targets(
    joint_target: wp.array(dtype=wp.float32),
    dof_ids: wp.array(dtype=wp.int32),
    q_ids: wp.array(dtype=wp.int32),
    idle_q_ids: wp.array(dtype=wp.int32),
    idle_targets: wp.array(dtype=wp.float32),
    dofs_per_world: int,
    coords_per_world: int,
    control_target_q: wp.array(dtype=wp.float32),
):
    """Finger position targets in Newton's coordinate layout: the policy's (by DOF) for the task's hands,
    the fixed ones for an idle hand."""
    world, joint = wp.tid()
    if joint < dof_ids.shape[0]:
        control_target_q[world * coords_per_world + q_ids[joint]] = joint_target[world * dofs_per_world + dof_ids[joint]]
    else:
        idle = joint - dof_ids.shape[0]
        control_target_q[world * coords_per_world + idle_q_ids[idle]] = idle_targets[idle]


@dataclass(frozen=True)
class H2rActionConfig(ActionConfig):
    def build(self, scene, device=None):
        return H2rHandPoseAction.build(scene, self, device)


@dataclass
class H2rHandPoseAction(ResidualHandPoseAction):
    """The native residual on each task hand's world wrist pose and fingers.

    `processed_target` holds, per task hand, the target wrist pose (xyz, wxyz) and finger positions. The
    wrist is driven by the robot's pose servo at every substep; the fingers by their position servos.
    """

    servo_body_ids: wp.array | None = None
    servo_processed_starts: wp.array | None = None
    servo_idle_pose: wp.array | None = None
    servo_gains: wp.array | None = None
    finger_dof_ids: wp.array | None = None
    finger_q_ids: wp.array | None = None
    idle_finger_q_ids: wp.array | None = None
    idle_finger_targets: wp.array | None = None
    idle_finger_count: int = 0
    bodies_per_world: int = 0
    coords_per_world: int = 0
    body_com: wp.array | None = None

    @classmethod
    def build(cls, scene, config=None, device=None):
        config = config or H2rActionConfig()
        if config.delay.max_steps > 0:
            raise ValueError("The H2R controller has no action delay")
        servos = getattr(scene.model, "h2r_wrist_servos", None)
        if not servos:
            raise ValueError("The H2R action needs the robot's wrist servos (flash_chord.h2r.scene)")
        sides = tuple(side for side in ("right", "left") if side in scene.layout.sides)  # native order
        world_count = scene.world_count
        dofs = scene.model.joint_dof_count // world_count
        buffers = ActionBuffers.build(
            scene.layout, scene.robot_reference, world_count, config, sides=sides, num_joint_dof=dofs,
            device=device)
        starts = dict(zip(sides, buffers.layout.hand_processed_starts, strict=True))
        # The task's finger targets come from the policy (`joint_target`, by DOF); an idle hand's fingers
        # stay at their reference, which preparation holds constant.
        finger_dofs = [d for side in sides for d in scene.layout.hand(side).finger_dof_ids]
        finger_qs = [q for side in sides for q in scene.layout.hand(side).finger_q_ids]
        scalar = scene.layout.scalar_joints
        idle = [q for q in scalar.q_ids if q not in set(finger_qs)]
        reference_q = scene.robot_reference.joint_q[0]
        idle_pose = np.tile(np.asarray(IDLE_WRIST_POSE, dtype=np.float32), (len(servos), 1))
        for index, servo in enumerate(servos):
            if servo.idle:
                q = reference_q[list(servo.q_ids)]
                np.testing.assert_allclose(q, np.asarray(IDLE_WRIST_POSE)[[0, 1, 2, 4, 5, 6, 3]], atol=1e-6)
        i32 = lambda values: wp.array(values, dtype=wp.int32, device=device)
        bodies_per_world = scene.model.body_count // world_count
        action = cls(
            buffers=buffers,
            wrist=None,
            servo_body_ids=i32([servo.body_id for servo in servos]),
            servo_processed_starts=i32([-1 if servo.idle else starts[servo.side] for servo in servos]),
            servo_idle_pose=wp.array(idle_pose.reshape(-1), dtype=wp.float32, device=device),
            servo_gains=wp.array([(s.kp_translation, s.kd_translation, s.kp_rotation, s.kd_rotation)
                                  for s in servos], dtype=wp.vec4, device=device),
            finger_dof_ids=i32(finger_dofs),
            finger_q_ids=i32(finger_qs),
            idle_finger_q_ids=i32(idle or [0]),
            idle_finger_targets=wp.array([float(reference_q[q]) for q in idle] or [0.0], dtype=wp.float32,
                                         device=device),
            idle_finger_count=len(idle),
            bodies_per_world=bodies_per_world,
            coords_per_world=scene.model.joint_coord_count // world_count,
            body_com=wp.array(scene.model.body_com.numpy()[:bodies_per_world], dtype=wp.vec3, device=device),
        )
        return action

    def process(self, action, timestep, state=None):
        self.buffers.process(action, timestep, state)

    def prepare_control(self, control):
        layout = self.buffers.layout
        wp.launch(
            write_finger_targets,
            dim=(self.buffers.world_count, len(self.finger_dof_ids) + self.idle_finger_count),
            inputs=[self.joint_target, self.finger_dof_ids, self.finger_q_ids, self.idle_finger_q_ids,
                    self.idle_finger_targets, layout.num_joint_dof, self.coords_per_world],
            outputs=[control.joint_target_q],
            device=self.joint_target.device,
        )

    def apply_control(self, state, control):
        layout = self.buffers.layout
        wp.launch(
            pose_servo_wrench,
            dim=(self.buffers.world_count, len(self.servo_body_ids)),
            inputs=[state.body_q, state.body_qd, self.body_com, self.processed_target, self.servo_body_ids,
                    self.servo_processed_starts, self.servo_idle_pose, self.servo_gains, self.bodies_per_world,
                    layout.processed_dim],
            outputs=[state.body_f],
            device=self.joint_target.device,
        )

    def reset(self, reset_mask):
        self.buffers.reset(reset_mask)
