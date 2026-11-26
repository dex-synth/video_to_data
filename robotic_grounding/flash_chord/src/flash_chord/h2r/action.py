# SPDX-License-Identifier: Apache-2.0
"""Keep native hand-pose residuals, then decode speed-bounded common serial wrist targets."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from flash_chord.runtime.actions.hand_pose import ActionBuffers, ActionConfig, ResidualHandPoseAction
from flash_chord.runtime.delay import TargetDelayBuffer


@wp.func
def near_angle(angle: float, previous: float):
    result = angle + 2.0 * wp.pi * wp.round((previous - angle) / (2.0 * wp.pi))
    if result > 6.2:
        result -= 2.0 * wp.pi
    if result < -6.2:
        result += 2.0 * wp.pi
    return result


@wp.kernel
def decode_wrist(
    processed: wp.array(dtype=wp.float32),
    q: wp.array(dtype=wp.float32),
    processed_starts: wp.array(dtype=wp.int32),
    q_ids: wp.array(dtype=wp.int32),
    pos_ids: wp.array(dtype=wp.int32),
    ori_ids: wp.array(dtype=wp.int32),
    base_pos: wp.array(dtype=wp.vec3),
    processed_dim: int,
    q_per_world: int,
    dofs_per_world: int,
    max_step: float,
    damping: float,
    target: wp.array(dtype=wp.float32),
):
    world, hand = wp.tid()
    p = world * processed_dim + processed_starts[hand]
    quat = wp.normalize(wp.quat(processed[p + 4], processed[p + 5], processed[p + 6], processed[p + 3]))
    r = wp.quat_to_matrix(quat)
    previous = wp.vec3(
        q[world * q_per_world + q_ids[hand * 6 + 3]],
        q[world * q_per_world + q_ids[hand * 6 + 4]],
        q[world * q_per_world + q_ids[hand * 6 + 5]],
    )
    b = wp.atan2(r[0, 2], wp.sqrt(r[0, 0] * r[0, 0] + r[0, 1] * r[0, 1]))
    a = wp.atan2(-r[1, 2], r[2, 2])
    c = wp.atan2(-r[0, 1], r[0, 0])
    if wp.sqrt(r[0, 0] * r[0, 0] + r[0, 1] * r[0, 1]) < 1.0e-6:
        a = previous[0]
        c = wp.atan2(r[1, 0], r[1, 1]) - wp.sign(b) * a
    first = wp.vec3(near_angle(a, previous[0]), near_angle(b, previous[1]), near_angle(c, previous[2]))
    second = wp.vec3(
        near_angle(a + wp.pi, previous[0]), near_angle(wp.pi - b, previous[1]), near_angle(c + wp.pi, previous[2])
    )
    cost1 = wp.length_sq(first - previous)
    cost2 = wp.length_sq(second - previous)
    for axis in range(3):
        if wp.abs(first[axis]) > 6.2:
            cost1 += 1.0e6
        if wp.abs(second[axis]) > 6.2:
            cost2 += 1.0e6
    angles = first
    if cost2 < cost1:
        angles = second
    step = angles - previous
    if wp.max(wp.abs(step)) > max_step:
        # Near gimbal lock or a range-forced branch switch the exact solution is far from the
        # current joints. Take a bounded damped least-squares step toward the palm orientation.
        qa = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), previous[0])
        qab = qa * wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), previous[1])
        current = qab * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), previous[2])
        error = quat * wp.quat_inverse(current)
        if error[3] < 0.0:
            error = -error
        v = wp.vec3(error[0], error[1], error[2])
        s = wp.length(v)
        e = 2.0 * v
        if s > 1.0e-9:
            e = v * (2.0 * wp.atan2(s, error[3]) / s)
        x = wp.vec3(1.0, 0.0, 0.0)
        y = wp.quat_rotate(qa, wp.vec3(0.0, 1.0, 0.0))
        z = wp.quat_rotate(qab, wp.vec3(0.0, 0.0, 1.0))
        jt = wp.mat33(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2])  # rows are the world axes
        j = wp.transpose(jt)
        step = jt @ (wp.inverse(j @ jt + damping * damping * wp.identity(n=3, dtype=wp.float32)) @ e)
        largest = wp.max(wp.abs(step))
        if largest > max_step:
            step = step * (max_step / largest)
        angles = previous + step
        angles = wp.vec3(wp.clamp(angles[0], -6.2, 6.2), wp.clamp(angles[1], -6.2, 6.2), wp.clamp(angles[2], -6.2, 6.2))
    for axis in range(3):
        target[world * dofs_per_world + pos_ids[hand * 3 + axis]] = processed[p + axis] - base_pos[hand][axis]
        target[world * dofs_per_world + ori_ids[hand * 3 + axis]] = angles[axis]


class PositionController:
    """Position targets only: the solver provides the common servo at each substep."""

    def write_position_targets(self, control, targets):
        wp.copy(control.joint_target_q, targets)

    def apply_wrist_effort(self, state, control, targets):
        pass


@dataclass(frozen=True)
class H2rActionConfig(ActionConfig):
    # Wrist joint target speed bound; one control step moves at most max_wrist_speed / control fps.
    max_wrist_speed: float = 10.0
    wrist_damping: float = 0.1

    def build(self, scene, device=None):
        return H2rHandPoseAction.build(scene, self, device)


@dataclass
class H2rHandPoseAction(ResidualHandPoseAction):
    wrist_q_ids: wp.array | None = None
    base_pos: wp.array | None = None
    q_per_world: int = 0
    max_wrist_step: float = 0.0
    wrist_damping: float = 0.0

    @classmethod
    def build(cls, scene, config=None, device=None):
        config = config or H2rActionConfig()
        sides = tuple(side for side in ("right", "left") if side in scene.layout.sides)  # native order
        dofs = scene.model.joint_dof_count // scene.world_count
        mappings = {s: scene.layout.hand(s).arm_dof_ids for s in sides}
        buffers = ActionBuffers.build(
            scene.layout,
            scene.robot_reference,
            scene.world_count,
            config,
            sides=sides,
            num_joint_dof=dofs,
            device=device,
            wrist_dof_ids=mappings,
        )
        delay = None
        if config.delay.max_steps > 0:
            delay = TargetDelayBuffer.build(
                world_count=scene.world_count,
                num_joint_dof=dofs,
                delayed_dof_ids=tuple(scene.layout.scalar_joints.dof_ids),
                config=config.delay,
                device=device,
            )
        # The analytic decoding assumes world-aligned XYZ slides followed by intrinsic XYZ hinges;
        # preparation checks that chain against FK at random poses, here its zero pose is checked.
        import newton

        state = scene.model.state()
        zero_values = scene.model.joint_q.numpy().reshape(scene.world_count, -1)
        zero_values[:, : scene.layout.num_joint_q] = 0
        zero = wp.array(zero_values.reshape(-1), dtype=wp.float32, device=device)
        newton.eval_fk(scene.model, zero, scene.model.joint_qd, state)
        body_q = state.body_q.numpy()
        bases = []
        for side in sides:
            frame = scene.layout.hand(side).palm_frame
            transform = wp.transform_multiply(
                wp.transform(*body_q[frame.body_id]),
                wp.transform(wp.vec3(*frame.body_to_frame_pos), wp.quat(*frame.body_to_frame_quat_xyzw)),
            )
            bases.append(list(transform.p))
            np.testing.assert_allclose(transform.q, [0, 0, 0, 1], atol=1e-6)
        return cls(
            buffers=buffers,
            wrist=PositionController(),
            delay=delay,
            wrist_q_ids=wp.array(
                [i for s in sides for i in scene.layout.hand(s).arm_q_ids], dtype=wp.int32, device=device
            ),
            base_pos=wp.array(bases, dtype=wp.vec3, device=device),
            q_per_world=scene.model.joint_coord_count // scene.world_count,
            max_wrist_step=config.max_wrist_speed / scene.robot_reference.fps,
            wrist_damping=config.wrist_damping,
        )

    def process(self, action, timestep, state=None):
        if state is None:
            raise ValueError("Common wrist decoding needs current coordinates to select a continuous branch")
        self.buffers.process(action, timestep, state)
        layout = self.buffers.layout
        wp.launch(
            decode_wrist,
            dim=(self.buffers.world_count, layout.num_hands),
            inputs=[
                self.processed_target,
                state.joint_q,
                self.buffers.hand_processed_starts,
                self.wrist_q_ids,
                self.buffers.wrist_pos_dof_ids,
                self.buffers.wrist_ori_dof_ids,
                self.base_pos,
                layout.processed_dim,
                self.q_per_world,
                layout.num_joint_dof,
                self.max_wrist_step,
                self.wrist_damping,
            ],
            outputs=[self.joint_target],
        )
