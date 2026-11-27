# SPDX-License-Identifier: Apache-2.0
"""Sharpa IK of one prepared task: the native frame tasks, solved over the task's wrist joints."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .inputs import DIGITS, frame_names, load_input, write_json

# The frame tasks, their weights and the three solve budgets are the native ones. The wrist
# parameterization and the joint damping are this adaptation's (ik_solver.py): the native solver moves a
# free-flying palm and has no temporal term.
SOLVER = {
    "ik_max_iter": 100,
    "ik_frequency": 200.0,
    "ik_convergence_threshold": 1e-6,
    "ik_wrist": "task_joint_chain",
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


def check_ik_model(solver, model, state, side, joints):
    """Compare the derived Pinocchio FK to the task robot's MuJoCo FK at nonzero poses.

    ``joints`` names the task joints in the solver's coordinate order: the wrist chain, then the fingers.
    """
    import mujoco

    rng = np.random.default_rng(17)
    ids = [model.joint(name).qposadr[0] for name in joints]
    ranges = np.array([model.joint(name).range for name in joints])
    np.testing.assert_allclose(solver.joint_ranges, ranges, atol=1e-8)
    original_q = solver.configuration.q.copy()
    max_error = 0.0
    for _ in range(5):
        q = rng.uniform(ranges[:, 0], ranges[:, 1])
        q[:3] = rng.uniform(-0.3, 0.3, 3)
        q[3:6] = rng.uniform(-2, 2, 3)
        solver.configuration.update(q)
        state.qpos[:] = 0
        state.qpos[ids] = q
        mujoco.mj_kinematics(model, state)
        for name in frame_names(side)[:6]:
            pose = solver.configuration.get_transform_frame_to_world(name)
            common = state.body(name)
            max_error = max(max_error, float(np.max(np.abs(pose.translation - common.xpos))))
            np.testing.assert_allclose(pose.translation, common.xpos, atol=2e-6, rtol=0)
            np.testing.assert_allclose(pose.rotation, common.xmat.reshape(3, 3), atol=2e-6, rtol=0)
        for digit in DIGITS:
            pose = solver.configuration.get_transform_frame_to_world(f"{side}_{digit}_tip_site")
            np.testing.assert_allclose(
                pose.translation, state.body(f"{side}_{digit}_fingertip").xpos, atol=2e-6, rtol=0
            )
            # Native task-site orientation is a half turn around distal Z.
            expected = state.body(f"{side}_{digit}_DP").xmat.reshape(3, 3) @ np.diag([-1, -1, 1])
            np.testing.assert_allclose(pose.rotation, expected, atol=2e-6, rtol=0)
    solver.configuration.update(original_q)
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


def fit_wrist_turns(angles, ranges, side):
    """Shift each wrist hinge path (T, 3) by the fewest whole turns that put all of it inside its range."""
    turn = 2 * np.pi
    first = np.ceil((ranges[:, 0] - angles.min(axis=0)) / turn)
    last = np.floor((ranges[:, 1] - angles.max(axis=0)) / turn)
    if np.any(first > last):
        raise ValueError(f"The {side} wrist winds through {np.ptp(angles, axis=0)} rad, beyond its joint ranges")
    return angles + turn * np.clip(0.0, first, last)


def solve_hand(xml, model, hand, side, joints, joints_wxyz, settings):
    """One hand's IK at every frame, read back by FK of the task robot.

    ``joints`` (T, 21, 3) and ``joints_wxyz`` (T, 21, 4) are the native MANO targets in the world. Returns
    the solved joint positions with their qpos addresses, the native reference columns and the report.
    """
    import mujoco

    from .ik_solver import WRIST_HINGES, WristChainSharpaKinematics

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
    if solver.wrist_joint_names != hand["wrist_translation_joints"] + hand["wrist_rotation_joints"]:
        raise ValueError(f"The {side} IK wrist chain {solver.wrist_joint_names} differs from the robot's wrist joints")
    if set(fingers) != set(hand["finger_joints"]):
        raise ValueError(f"The {side} IK joints differ from the robot's finger joints")
    names = frame_names(side)
    palm = names[0]
    if palm != hand["wrist_body"]:
        raise ValueError(f"{palm} is not the robot's {side} wrist body")
    order = [*solver.wrist_joint_names, *fingers]  # the solver's coordinates
    qpos_ids = [model.joint(name).qposadr[0] for name in order]
    state = mujoco.MjData(model)
    fk_error = check_ik_model(solver, model, state, side, order)
    state.qpos[:] = 0
    mujoco.mj_kinematics(model, state)
    base_pos = state.body(palm).xpos.copy()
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
    solved[:, WRIST_HINGES] = fit_wrist_turns(solved[:, WRIST_HINGES], solver.joint_ranges[WRIST_HINGES], side)
    wrists, quats, frames = [], [], []
    for q, pose in zip(solved, palms, strict=True):
        state.qpos[qpos_ids] = q
        mujoco.mj_kinematics(model, state)
        body = state.body(palm)
        np.testing.assert_allclose(body.xpos, pose[:3, 3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(body.xmat.reshape(3, 3), pose[:3, :3], atol=2e-6, rtol=0)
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
    return qpos_ids, solved, cells, report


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
    joint_q = np.zeros((len(demo.time_s), len(semantics["joint_names"])))
    report = {}
    for side in task.hand_sides:
        qpos_ids, solved, hand_cells, hand_report = solve_hand(
            output / "assets" / f"ik_{side}.xml", model, semantics["hands"][side], side,
            features[f"{side}_joints"], features[f"{side}_joints_wxyz"], settings)
        joint_q[:, qpos_ids] = solved
        cells.update(hand_cells)
        for key, source in (("positions", "pos"), ("normals", "normal"), ("part_ids", "id")):
            cells[f"mano_{side}_object_contact_{key}"] = features[f"{side}_contact_{source}"].tolist()
        report[side] = {**settings, **hand_report}
    lower, upper = model.jnt_range.T
    invalid = ~np.isfinite(joint_q) | (joint_q < lower - 1e-5) | (joint_q > upper + 1e-5)
    if invalid.any():
        frame, joint = np.argwhere(invalid)[0]
        raise ValueError(
            f"Invalid IK at time {demo.time_s[frame]}, {semantics['joint_names'][joint]}={joint_q[frame, joint]}"
        )
    pq.write_table(pa.Table.from_pylist([cells]), output / "processed.parquet")
    np.savez_compressed(
        output / "robot_reference.npz", joint_q=joint_q, joint_names=semantics["joint_names"], time_s=demo.time_s
    )
    write_json(output / "checks" / "ik.json", report)
