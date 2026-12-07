# SPDX-License-Identifier: Apache-2.0
"""The task's robot: Sharpa hands on free wrists, each commanded through the robot's pose servo."""

from dataclasses import dataclass
from pathlib import Path

import newton
import numpy as np

from flash_chord.embodiments.base import BodyFrame, EmbodimentLayout, HandLayout, ScalarJointLayout
from flash_chord.embodiments.binding import build_robot_reference_binding
from flash_chord.embodiments.frames import capture_body_ids
from flash_chord.embodiments.sharpa_collision import capture_sharpa_link_geometry, sharpa_object_contact_links

from .inputs import frame_names, hand_joints, load_prepared
from .reference import H2rReference


def joint_ids(builder):
    return {
        label.rsplit("/", 1)[-1]: j
        for j, label in enumerate(builder.joint_label)
        if builder.joint_type[j] != newton.JointType.FIXED
    }


@dataclass(frozen=True)
class WristServo:
    """One hand's free wrist and its pose servo in one world's Newton layout.

    ``q_ids`` hold the joint's world pose (xyz, xyzw quaternion) of ``body_id``; ``dof_ids`` its six DOFs.
    Gains are those of the robot's `pose_servos`, as UniSim's floating-root servo applies them in the
    evaluation. An idle hand (not used by the task) holds ``idle_pose_wxyz``.
    """

    side: str
    joint: str
    body_id: int
    q_ids: tuple[int, ...]
    dof_ids: tuple[int, ...]
    kp_translation: float
    kd_translation: float
    kp_rotation: float
    kd_rotation: float
    idle: bool


def wrist_servos(builder, semantics, sides):
    """Every robot hand's wrist servo; hands outside ``sides`` (the task's hands) are idle."""
    joints = joint_ids(builder)
    servos = []
    for side in semantics["hands"]:
        name = hand_joints(semantics, side)[0]
        servo = semantics["pose_servos"][name]
        joint = joints[name]
        if builder.joint_type[joint] != newton.JointType.FREE or builder.joint_parent[joint] != -1:
            raise ValueError(f"{name} must import as a free joint from the world")
        body = capture_body_ids(builder, (servo["body"],))[servo["body"]]
        if builder.joint_child[joint] != body:
            raise ValueError(f"{name} does not carry its servo body {servo['body']}")
        q, d = builder.joint_q_start[joint], builder.joint_qd_start[joint]
        servos.append(WristServo(side, name, body, tuple(range(q, q + 7)), tuple(range(d, d + 6)),
                                 servo["kp_translation"], servo["kd_translation"], servo["kp_rotation"],
                                 servo["kd_rotation"], side not in sides))
    return tuple(servos)


class H2rSharpaHands:
    name = "h2r_sharpa_hands"

    def __init__(self, binding_path):
        self.binding_path = Path(binding_path).resolve()
        task = load_prepared(self.binding_path)[1]
        robot = task.robot
        # The robot always carries both hands; the policy, observations and rewards cover the task's hands.
        self.semantics, self.sides = robot.semantics, tuple(task.hand_sides)
        self.servos = ()

    def build(self, builder):
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.balance_inertia = False
        builder.add_mjcf(
            str(self.binding_path.parent / "assets" / "robot.xml"),
            collapse_fixed_joints=False,
            parse_mujoco_options=False,
            mesh_maxhullvert=64,
        )
        names = [name for side in self.sides for name in frame_names(side)]
        bodies = capture_body_ids(builder, names)
        geometry = capture_sharpa_link_geometry(
            builder,
            palm_body_ids={s: bodies[frame_names(s)[0]] for s in self.sides},
            sides=self.sides,
            object_contact_links=sharpa_object_contact_links(),
        )
        # Preserve imported collision exclusions. Do not apply the native hand's extra filters.
        frames = {name: BodyFrame(name=name, body_id=body) for name, body in bodies.items()}
        joints = joint_ids(builder)
        if set(joints) != set(self.semantics["joint_names"]):
            raise ValueError("Newton changed the common joint set")
        self.servos = wrist_servos(builder, self.semantics, self.sides)
        servos = {servo.side: servo for servo in self.servos}
        hands = []
        for side in self.sides:
            if self.semantics["hands"][side]["wrist_body"] != frame_names(side)[0]:
                raise ValueError("The robot's wrist body is not the palm frame of the native IK")
            fingers = hand_joints(self.semantics, side)[1]
            servo = servos[side]
            hands.append(
                HandLayout(
                    side=side,
                    palm_frame=frames[frame_names(side)[0]],
                    dp_frames=tuple(frames[n] for n in frame_names(side)[1:6]),
                    fingertip_frames=tuple(frames[n] for n in frame_names(side)[6:]),
                    # The free wrist as the native floating wrist: position coordinates and DOFs, then
                    # the xyzw quaternion and the angular DOFs.
                    wrist_pos_q_ids=servo.q_ids[:3],
                    wrist_orient_q_id=servo.q_ids[3],
                    wrist_pos_dof_ids=servo.dof_ids[:3],
                    wrist_orient_dof_ids=servo.dof_ids[3:],
                    finger_q_ids=tuple(builder.joint_q_start[joints[n]] for n in fingers),
                    finger_dof_ids=tuple(builder.joint_qd_start[joints[n]] for n in fingers),
                    finger_joint_names=tuple(fingers),
                    link_geometry=geometry[side],
                )
            )
        # Every scalar (finger) joint of the robot, the idle hand's included, in coordinate order.
        scalar = sorted((n for n in joints if builder.joint_type[joints[n]] != newton.JointType.FREE),
                        key=lambda n: builder.joint_q_start[joints[n]])
        return EmbodimentLayout(
            len(builder.joint_q),
            builder.joint_dof_count,
            tuple(hands),
            ScalarJointLayout(
                tuple(builder.joint_q_start[joints[n]] for n in scalar),
                tuple(builder.joint_qd_start[joints[n]] for n in scalar),
                tuple(scalar),
            ),
        )

    def newton_q(self, builder, prepared_q):
        """Prepared robot coordinates (T, robot q layout, wxyz) in Newton's coordinates (T, joint_q, xyzw)."""
        from h2r_io import joint_layout

        joints = joint_ids(builder)
        q = np.zeros((len(prepared_q), builder.joint_coord_count), dtype=np.float64)
        for name, (columns, _) in joint_layout(self.semantics).items():
            start = builder.joint_q_start[joints[name]]
            values = prepared_q[:, columns]
            if values.shape[1] == 7:
                values = values[:, [0, 1, 2, 4, 5, 6, 3]]
            q[:, start:start + values.shape[1]] = values
        return q

    def bind_reference(self, builder, layout, reference):
        if not isinstance(reference, H2rReference) or reference.binding_path != self.binding_path:
            raise ValueError("H2R robot and reference must use the same binding")
        with np.load(self.binding_path.parent / "robot_reference.npz", allow_pickle=False) as data:
            if list(data["joint_names"]) != self.semantics["joint_names"]:
                raise ValueError("The prepared robot reference does not follow the robot's joint order")
            prepared = data["joint_q"]
        q = self.newton_q(builder, prepared)
        if reference.metadata.is_resampled:
            # The idle hand is constant; the task's hands follow the resampled wrist poses and fingers.
            q = np.repeat(q[:1], reference.num_frames, axis=0)
            for hand in layout.hands:
                q[:, list(hand.wrist_pos_q_ids)] = reference.wrist_pos_w(hand.side)
                quat = reference.wrist_quat_w(hand.side)[:, [1, 2, 3, 0]]
                q[:, hand.wrist_orient_q_id:hand.wrist_orient_q_id + 4] = quat
                columns = [reference.finger_joint_names(hand.side).index(n) for n in hand.finger_joint_names]
                q[:, list(hand.finger_q_ids)] = reference.finger_joint_pos(hand.side)[:, columns]
        q = q.astype(np.float32)
        if q.shape != (reference.num_frames, layout.num_joint_q):
            raise ValueError("Common robot reference must have every robot coordinate at every frame")
        target = np.zeros((reference.num_frames, layout.num_joint_dof), dtype=np.float32)
        scalar = layout.scalar_joints
        target[:, list(scalar.dof_ids)] = q[:, list(scalar.q_ids)]
        binding = build_robot_reference_binding(builder, layout, q, target, reference.fps)
        for hand in layout.hands:
            bound = binding.hand(hand.side)
            np.testing.assert_allclose(bound.wrist_pos_w, reference.wrist_pos_w(hand.side), atol=2e-6, rtol=0)
            alignment = np.abs(np.sum(bound.wrist_quat_w * reference.wrist_quat_w(hand.side), axis=-1))
            np.testing.assert_allclose(alignment, 1.0, atol=2e-6, rtol=0)
            if reference.frame_names(hand.side) != frame_names(hand.side):
                raise ValueError("Common robot frame order changed")
            frames = reference.frame_pos_w(hand.side)
            # At source instants FK must still match the sealed IK. Between
            # samples, use FK of interpolated wrist/fingers, as native Sharpa
            # binding does; linearly interpolated link positions are not FK.
            source_frames = reference.sample_times_s * reference.metadata.source_fps
            exact = np.isclose(source_frames, np.round(source_frames), atol=1e-9, rtol=0)
            np.testing.assert_allclose(bound.dp_pos_w[exact], frames[exact, 1:6], atol=2e-6, rtol=0)
            np.testing.assert_allclose(bound.fingertip_pos_w[exact], frames[exact, 6:], atol=2e-6, rtol=0)
        return binding
