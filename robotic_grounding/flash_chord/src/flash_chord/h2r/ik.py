# SPDX-License-Identifier: Apache-2.0
"""Sharpa IK of one prepared task: the native frame tasks, solved over a wrist joint chain, read as wrist poses."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io import joint_layout

from .assets import wrist_chain_names
from .inputs import DIGITS, IDLE_WRIST_POSE, frame_names, hand_joints, idle_sides, load_input, write_json

# The frame tasks, their weights and the three solve budgets are the native ones. The wrist
# parameterization and the joint damping are this adaptation's (ik_solver.py): the native solver moves a
# free-flying palm and has no temporal term. The robot's wrist is free; the chain only parameterizes the IK.
SOLVER = {
    "ik_max_iter": 100,
    "ik_frequency": 200.0,
    "ik_convergence_threshold": 1e-6,
    "ik_wrist": "serial_xyz_rpy_chain",
    "ik_joint_damping": 0.03,
}
# The default `--mano_to_robot_scale` of the upstream Sharpa retargeting entries
# (robotic_grounding/scripts/retarget/<dataset>_to_sharpa.py).
MANO_TO_ROBOT_SCALE = {
    "arctic": 1.0,
    "oakink2": 1.2,
    "hot3d": 1.2,
    "taco": 1.2,
    # No upstream entry. The value most upstream Sharpa entries share: seven of the nine (H2O, TACO, GRAB,
    # HOT3D, OakInk2, EgoRecon, DexYCB) scale by 1.2.
    "dexterhand": 1.2,
}


def ik_settings(dataset):
    """The IK recipe of one dataset, as sealed in the binding; there is no default dataset recipe."""
    if dataset not in MANO_TO_ROBOT_SCALE:
        raise ValueError(f"No Sharpa IK recipe for dataset {dataset!r}; known: {sorted(MANO_TO_ROBOT_SCALE)}")
    return {**SOLVER, "mano_to_robot_scale": MANO_TO_ROBOT_SCALE[dataset]}


def check_ik_model(solver, xml, model, state, side, joints, carriage, wrist_joint, fingers):
    """Compare the IK's Pinocchio FK with MuJoCo FK of the IK model and of the task robot at nonzero poses.

    ``joints`` names the IK model's joints in the solver's coordinate order: the wrist chain, then the
    fingers. The task robot takes the chain's carriage pose on its free wrist joint and the same fingers.
    """
    import mujoco

    chain_model = mujoco.MjModel.from_xml_path(str(xml))
    chain_state = mujoco.MjData(chain_model)
    rng = np.random.default_rng(17)
    ids = [chain_model.joint(name).qposadr[0] for name in joints]
    ranges = np.array([chain_model.joint(name).range for name in joints])
    np.testing.assert_allclose(solver.joint_ranges, ranges, atol=1e-8)
    free = model.joint(wrist_joint).qposadr[0]
    finger_ids = [model.joint(name).qposadr[0] for name in fingers]
    original_q = solver.configuration.q.copy()
    max_error = 0.0
    for _ in range(5):
        q = rng.uniform(ranges[:, 0], ranges[:, 1])
        q[:3] = rng.uniform(-0.3, 0.3, 3)
        q[3:6] = rng.uniform(-2, 2, 3)
        solver.configuration.update(q)
        chain_state.qpos[:] = 0
        chain_state.qpos[ids] = q
        mujoco.mj_kinematics(chain_model, chain_state)
        state.qpos[free:free + 7] = np.r_[chain_state.body(carriage).xpos, chain_state.body(carriage).xquat]
        state.qpos[finger_ids] = q[6:]
        mujoco.mj_kinematics(model, state)
        for name in frame_names(side)[:6]:
            pose = solver.configuration.get_transform_frame_to_world(name)
            for common in (chain_state.body(name), state.body(name)):
                max_error = max(max_error, float(np.max(np.abs(pose.translation - common.xpos))))
                np.testing.assert_allclose(pose.translation, common.xpos, atol=2e-6, rtol=0)
                np.testing.assert_allclose(pose.rotation, common.xmat.reshape(3, 3), atol=2e-6, rtol=0)
        # The chain is R = Rx(roll) Ry(pitch) Rz(yaw) after the slides from the carriage's model position.
        expected = Rotation.from_euler("XYZ", q[3:6]).as_matrix()
        np.testing.assert_allclose(chain_state.body(carriage).xmat.reshape(3, 3), expected, atol=2e-6, rtol=0)
        for digit in DIGITS:
            pose = solver.configuration.get_transform_frame_to_world(f"{side}_{digit}_tip_site")
            np.testing.assert_allclose(
                pose.translation, state.body(f"{side}_{digit}_fingertip").xpos, atol=2e-6, rtol=0
            )
            # Native task-site orientation is a half turn around distal Z.
            expected = state.body(f"{side}_{digit}_DP").xmat.reshape(3, 3) @ np.diag([-1, -1, 1])
            np.testing.assert_allclose(pose.rotation, expected, atol=2e-6, rtol=0)
    solver.configuration.update(original_q)
    state.qpos[:] = model.qpos0
    return max_error


def first_configuration(solver, palm, base_pos):
    """Where the first frame starts: the palm task's own target as wrist joints, with half-flexed fingers.

    From straight fingers a curled target can push a finger onto its extension limits and drag the palm
    away. ``base_pos`` is the palm's world position with every joint at zero.
    """
    target = solver.frame_tasks[palm].transform_target_to_world
    q = solver.joint_ranges.mean(axis=1)
    q[:3] = target.translation - base_pos
    # The hinges are roll, pitch and yaw in series, R = Rx Ry Rz; this is the branch with |pitch| <= pi/2.
    q[3:6] = Rotation.from_matrix(target.rotation).as_euler("XYZ")
    solver.configuration.update(q)
    start = solver.configuration.get_transform_frame_to_world(palm)
    np.testing.assert_allclose(start.translation, target.translation, atol=2e-6, rtol=0)
    np.testing.assert_allclose(start.rotation, target.rotation, atol=2e-6, rtol=0)
    return q


def solve_hand(xml, model, semantics, side, joints, joints_wxyz, settings):
    """One hand's IK at every frame, read back by FK of the task robot.

    ``joints`` (T, 21, 3) and ``joints_wxyz`` (T, 21, 4) are the native MANO targets in the world. Returns
    the wrist pose joint's world poses (T, 7: xyz + wxyz), the finger positions in the robot's finger order,
    the native reference columns and the report.
    """
    import mujoco

    from .ik_solver import WristChainSharpaKinematics

    hand = semantics["hands"][side]
    wrist_joint, robot_fingers = hand_joints(semantics, side)
    carriage = semantics["pose_servos"][wrist_joint]["body"]
    solver = WristChainSharpaKinematics(
        side=side,
        robot_asset_path=str(xml),
        source_model="mano",
        use_relative_frames=False,
        max_iter=settings["ik_max_iter"],
        frequency=settings["ik_frequency"],
        frame_tasks_converged_threshold=settings["ik_convergence_threshold"],
        joint_damping=settings["ik_joint_damping"],
    )
    fingers = list(solver.robot_finger_joint_names.values())
    if solver.wrist_joint_names != wrist_chain_names(side):
        raise ValueError(f"The {side} IK wrist chain {solver.wrist_joint_names} differs from the IK model's")
    if set(fingers) != set(robot_fingers):
        raise ValueError(f"The {side} IK joints differ from the robot's finger joints")
    names = frame_names(side)
    palm = names[0]
    if palm != hand["wrist_body"]:
        raise ValueError(f"{palm} is not the robot's {side} wrist body")
    order = [*solver.wrist_joint_names, *fingers]  # the solver's coordinates
    state = mujoco.MjData(model)
    fk_error = check_ik_model(solver, xml, model, state, side, order, carriage, wrist_joint, fingers)
    mujoco.mj_kinematics(model, state)
    # The chain's slides start at the carriage's model position; the palm lies on the carriage frame.
    base_pos = state.body(carriage).xpos.copy()
    np.testing.assert_allclose(state.body(palm).xpos, base_pos, atol=1e-9, rtol=0)
    np.testing.assert_allclose(state.body(palm).xquat, state.body(carriage).xquat, atol=1e-9, rtol=0)
    scale = settings["mano_to_robot_scale"]
    q = None
    solved, palms, errors, iterations = [], [], [], []
    for t in range(len(joints)):
        if q is None:
            solver.set_frame_tasks_target(joints[t], joints_wxyz[t], source_to_robot_scale=scale)
            q = first_configuration(solver, palm, base_pos)
        try:
            result = solver.compute(joints[t], joints_wxyz[t], source_to_robot_scale=scale, qpos=q)
        except Exception as error:
            raise RuntimeError(f"IK failed for {side}, frame {t}") from error
        q = result["q"]
        solved.append(q)
        palms.append(solver.configuration.get_transform_frame_to_world(palm).homogeneous)
        errors.append(result["frame_task_errors"])
        iterations.append(result["num_optimization_iterations"])
        if t % 100 == 0:
            print(f"IK {side}: {t + 1}/{len(joints)} frames", flush=True)
    solved = np.asarray(solved)
    finger_q = solved[:, len(solver.wrist_joint_names):][:, [fingers.index(n) for n in robot_fingers]]
    free = model.joint(wrist_joint).qposadr[0]
    finger_ids = [model.joint(name).qposadr[0] for name in robot_fingers]
    wrists, quats, frames, poses = [], [], [], []
    previous = None
    for fingers_t, pose in zip(finger_q, palms, strict=True):
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        if previous is not None and np.dot(quat, previous) < 0:
            quat = -quat  # a continuous quaternion path; both signs are the same orientation
        previous = quat
        state.qpos[free:free + 7] = np.r_[pose[:3, 3], quat]
        state.qpos[finger_ids] = fingers_t
        mujoco.mj_kinematics(model, state)
        body = state.body(palm)
        np.testing.assert_allclose(body.xpos, pose[:3, 3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(body.xmat.reshape(3, 3), pose[:3, :3], atol=2e-6, rtol=0)
        poses.append(state.qpos[free:free + 7].copy())
        wrists.append(body.xpos.copy())
        quats.append(body.xquat.copy())
        frames.append([np.r_[state.body(n).xpos, state.body(n).xquat].tolist() for n in names])
    cells = {
        f"robot_{side}_wrist_position": np.asarray(wrists).tolist(),
        f"robot_{side}_wrist_wxyz": np.asarray(quats).tolist(),
        f"robot_{side}_finger_joints": solved[:, len(solver.wrist_joint_names):].tolist(),
        f"robot_{side}_frames": frames,
        f"{side}_robot_finger_joint_names": fingers,
        f"{side}_robot_frame_names": names,
    }
    report = {
        "fk_max_error_m": fk_error,
        "frame_task_names": list(solver.frame_tasks),
        "frame_task_errors_m": errors,
        "iterations": iterations,
    }
    return np.asarray(poses), finger_q, cells, report


def idle_hand(model, semantics, side, count):
    """A hand the task does not use, held still: its wrist at IDLE_WRIST_POSE, its fingers at zero."""
    fingers = hand_joints(semantics, side)[1]
    ranges = np.array([model.joint(name).range for name in fingers])
    finger_q = np.clip(0.0, ranges[:, 0], ranges[:, 1])
    return np.tile(IDLE_WRIST_POSE, (count, 1)), np.tile(finger_q, (count, 1))


def ik(output):
    """Sharpa IK of every participating hand, written as the native reference table."""
    import mujoco
    import pyarrow as pa
    import pyarrow.parquet as pq
    import trimesh

    output = Path(output)
    task = load_input(output / "task")
    demo, semantics = task.demo, task.robot.semantics
    settings = ik_settings(task.dataset)
    with np.load(output / "features.npz", allow_pickle=False) as data:
        features = dict(data)
    model = mujoco.MjModel.from_xml_path(str(output / "assets" / "robot.xml"))
    parts = list(demo.part_order)
    joints = [joint for obj in demo.objects.values() for joint in obj.joints]
    cells = {
        "fps": demo.reference_hz,
        "sequence_id": f"{task.dataset}/{task.profile}",
        "robot_name": task.robot.name,
        "source_dataset": task.dataset,
        "object_name": "+".join(demo.objects),
        "object_body_names": parts,
        "object_body_position": demo.arrays["part_pos_m"].tolist(),
        "object_body_wxyz": demo.arrays["part_quat_wxyz"].tolist(),
        # One column per object joint, in the order of the scene's interaction objects.
        "object_articulation": np.stack([joint.position_rad for joint in joints], axis=1).tolist() if joints else [],
        "object_urdf_paths": [],
        "object_mesh_paths": [str(Path("task/demo") / demo.scene["resources"][p]["visual"]) for p in parts],
    }
    cells["object_mesh_radius"] = [
        float(np.max(np.linalg.norm(trimesh.load(output / p, force="mesh").vertices, axis=-1)))
        for p in cells["object_mesh_paths"]
    ]
    # The robot's q layout (h2r_io.joint_layout): a wrist pose joint takes seven columns, xyz and wxyz.
    layout = joint_layout(semantics)
    joint_q = np.full((len(demo.time_s), max(q.stop for q, _ in layout.values())), np.nan)
    report = {}

    def write_hand(side, wrist, fingers):
        wrist_joint, finger_names = hand_joints(semantics, side)
        joint_q[:, layout[wrist_joint][0]] = wrist
        for column, name in enumerate(finger_names):
            joint_q[:, layout[name][0].start] = fingers[:, column]

    for side in idle_sides(task):
        write_hand(side, *idle_hand(model, semantics, side, len(demo.time_s)))
    for side in task.hand_sides:
        wrist, fingers, hand_cells, hand_report = solve_hand(
            output / "assets" / f"ik_{side}.xml", model, semantics, side,
            features[f"{side}_joints"], features[f"{side}_joints_wxyz"], settings)
        write_hand(side, wrist, fingers)
        cells.update(hand_cells)
        for key, source in (("positions", "pos"), ("normals", "normal"), ("part_ids", "id")):
            cells[f"mano_{side}_object_contact_{key}"] = features[f"{side}_contact_{source}"].tolist()
        report[side] = {**settings, **hand_report}
    for name, (q, _) in layout.items():
        values = joint_q[:, q]
        invalid = ~np.isfinite(values).all(axis=1)
        if q.stop - q.start == 1:
            lower, upper = model.joint(name).range
            invalid |= (values[:, 0] < lower - 1e-5) | (values[:, 0] > upper + 1e-5)
        else:
            invalid |= ~np.isclose(np.linalg.norm(values[:, 3:], axis=1), 1, rtol=0, atol=1e-6)
        if invalid.any():
            frame = int(np.argmax(invalid))
            raise ValueError(f"Invalid IK at time {demo.time_s[frame]}, {name}={values[frame].tolist()}")
    pq.write_table(pa.Table.from_pylist([cells]), output / "processed.parquet")
    np.savez_compressed(
        output / "robot_reference.npz", joint_q=joint_q, joint_names=semantics["joint_names"], time_s=demo.time_s
    )
    write_json(output / "checks" / "ik.json", report)
