# SPDX-License-Identifier: Apache-2.0
"""The sealed task and this method's preparation, readable in each of the method's Python environments."""

from pathlib import Path

from h2r_io import joint_layout, load_task
from h2r_io.files import file_hashes, read_json, sha256, verify_files, write_json
import numpy as np

__all__ = ["BINDING", "DIGITS", "FORMAT", "IDLE_WRIST_POSE", "TIMING", "TRAINING_CLOCKS", "frame_names",
           "hand_joints", "idle_sides", "load_input", "load_prepared", "read_json", "reference_pose",
           "seal_prepared", "sha256", "write_json"]

# v1 bound the former human/robot bundles; v3 and v4 held the `sharpa_wave` robot of h2r-robot-v1, whose
# wrists were six position-controlled joints. v5: the robot `vw_free_sharpa_wave` (h2r-robot-v2), packaged
# with both hands, each on a free wrist joint commanded by its world pose. The IK still solves over a
# serial wrist chain (assets.py, ik.py), and the reference holds the resulting wrist pose.
FORMAT = "flashchord-h2r-v5"
READABLE_FORMATS = (FORMAT,)
BINDING = "h2r_binding.json"
# Wall-clock record of the preparation stages; a diagnostic outside the sealed method files.
TIMING = "preparation_timing.jsonl"
ROBOT = "vw_free_sharpa_wave"  # the native IK, link geometry and contact links exist for this hand only
POSE_UNIT = "pose_wxyz"  # a free wrist joint: world position and wxyz orientation of its body
# A hand the task does not use stays still, out of the way: its wrist at this world pose [x, y, z, qw, qx,
# qy, qz], its fingers at zero (inside their ranges). A choice of this method, sealed in the binding.
IDLE_WRIST_POSE = (0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0)
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
# (control Hz, physics substeps): default 20/5 (100 Hz); 20/6 and 30/4 (120 Hz) are explicit alternatives.
TRAINING_CLOCKS = ((20, 5), (20, 6), (30, 4))


def hand_joints(semantics, side):
    """One hand's wrist pose joint and its finger joints, by name."""
    hand = semantics["hands"][side]
    return hand["arm"]["joints"][0], list(hand["fingers"]["joints"])


def idle_sides(task):
    """The robot's hands that the task does not use, in the robot's order."""
    return [side for side in task.robot.hands if side not in task.hand_sides]


def reference_pose(prepared, frame=0):
    """One frame of the prepared robot reference by joint name: a list of 7 for a pose joint, else a float."""
    with np.load(Path(prepared) / "robot_reference.npz", allow_pickle=False) as data:
        names, row = data["joint_names"].tolist(), data["joint_q"][frame]
    semantics = read_json(Path(prepared) / "task/robot/semantics.json")
    if names != semantics["joint_names"]:
        raise ValueError("The prepared robot reference does not follow the robot's joint order")
    return {name: (row[q].tolist() if q.stop - q.start > 1 else float(row[q.start]))
            for name, (q, _) in joint_layout(semantics).items()}


def load_input(path):
    """Load a task directory and reject what the native method cannot represent."""
    if not (Path(path) / "task.json").is_file():
        raise ValueError(f"{path} is not an h2r-bench task directory (no task.json); "
                         f"the former human/robot bundles are not read")
    task = load_task(path)
    robot = task.robot
    if robot.name != ROBOT:
        raise ValueError(f"FlashCHORD's Sharpa IK and hand model do not cover robot {robot.name!r}")
    semantics = robot.semantics
    if semantics["joint_groups"]:
        raise ValueError("FlashCHORD drives the hands only; this robot has base or body joints")
    units = dict(zip(semantics["joint_names"], semantics["joint_units"], strict=True))
    for side in robot.hands:
        hand = semantics["hands"][side]
        if (len(hand["arm"]["joints"]) != 1 or hand["arm"]["control"] != "pose"
                or units[hand["arm"]["joints"][0]] != POSE_UNIT or hand["fingers"]["control"] != "position"):
            raise ValueError(f"FlashCHORD needs a free {side} wrist commanded by its pose and position-"
                             f"controlled fingers")
        if hand["wrist_frame_in_body"] != [0, 0, 0, 1, 0, 0, 0]:
            raise ValueError(f"The {side} wrist frame must be the wrist body frame")
    for obj in task.demo.objects.values():
        if not obj.root_joint:
            raise ValueError(f"FlashCHORD's object reset and virtual object control need a free root; "
                             f"interaction object {obj.name!r} has a fixed root")
    return task


def load_prepared(binding_path):
    """The binding of a prepared directory and its sealed task; other formats and changed files are rejected."""
    path = Path(binding_path).resolve()
    binding = read_json(path)
    if binding.get("format") not in READABLE_FORMATS:
        raise ValueError(f"Unsupported FlashCHORD preparation {binding.get('format')!r} (expected one of "
                         f"{', '.join(READABLE_FORMATS)}): prepare again from a task directory")
    verify_files(path.parent, binding["files"])
    task = load_input(path.parent / "task")
    if task.task_id != binding["task_id"]:
        raise ValueError("Prepared files belong to a different task")
    return binding, task


def seal_prepared(output, method):
    """Write the binding over a finished preparation; the task copy is sealed by its own task_id."""
    output = Path(output).resolve()
    task = load_input(output / "task")
    files = {name: digest for name, digest in file_hashes(output, exclude=(BINDING, TIMING)).items()
             if not name.startswith("task/")}
    write_json(output / BINDING, {
        "format": FORMAT, "task_id": task.task_id, "demo_id": task.demo.demo_id, "robot_id": task.robot.robot_id,
        "dataset": task.dataset, "profile": task.profile, "hand_sides": list(task.hand_sides),
        "idle_sides": idle_sides(task), "duration_s": task.duration_s, "method": method, "files": files})
    return output / BINDING


def frame_names(side):
    """Sharpa frames tracked by the native IK and reference: palm, distal links, fingertips."""
    return [f"{side}_hand_C_MC", *[f"{side}_{d}_DP" for d in DIGITS], *[f"{side}_{d}_fingertip" for d in DIGITS]]
