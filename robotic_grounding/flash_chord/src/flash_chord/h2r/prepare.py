# SPDX-License-Identifier: Apache-2.0
"""Prepare native Sharpa references from one sealed H2R task in isolated environments."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import subprocess
import tempfile
import time
from pathlib import Path

from h2r_io import export_task
import numpy as np
from scipy.spatial.transform import Rotation

from .ik import ik, ik_settings
from .inputs import IDLE_WRIST_POSE, TIMING, load_input, read_json, seal_prepared, sha256, write_json

# The method's own feature settings; the sealed binding records them with the IK recipe (ik.py).
METHOD = {
    "contact_threshold_m": 0.01,
    "requested_surface_samples_per_part": 4096,
    "idle_wrist_pose": list(IDLE_WRIST_POSE),
}
# Bench's MANO16 + five tips -> the native wrist/finger-chain order.
NATIVE_JOINT_ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
NATIVE_TIP_SLOTS = [4, 8, 12, 16, 20]


@contextmanager
def timed_stage(output, stage, *, creates_output=False):
    """Append the stage's wall time to the preparation's timing record, also when it fails.

    Nothing is written without an output directory (a rejected input), nor into one that a stage
    creating its output found already there: that directory belongs to another preparation.
    """
    output = Path(output)
    foreign = creates_output and output.exists()
    started_at, begin, status = datetime.now().astimezone().isoformat(), time.perf_counter(), "failed"
    try:
        yield
        status = "completed"
    finally:
        if output.is_dir() and not foreign:
            record = {"format": "flashchord-preparation-timing-v1", "stage": stage, "status": status,
                      "started_at": started_at, "wall_s": time.perf_counter() - begin}
            with (output / TIMING).open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")


def native_mano(mano_root, assets, device):
    """The method's MANO layer (manotorch); licensed models stay outside output artifacts."""
    import torch
    from v2d.task_library_loader.lib.read_mano import MANO

    # manotorch expects <root>/models.
    with tempfile.TemporaryDirectory() as temporary:
        models = Path(temporary) / "models"
        models.mkdir()
        for asset in assets:
            source = Path(mano_root) / asset["name"]
            if sha256(source) != asset["sha256"]:
                raise ValueError(f"MANO asset differs from common input: {source}")
            (models / source.name).symlink_to(source.resolve())
        # h2r-mano-v1: absolute rotations over the flat mean hand, translation of the wrist joint.
        return MANO(temporary, device=torch.device(device), flat_hand_mean=True, center_idx=0)


def features(output, mano_root, device):
    """Native joint frames and hand-object contact labels of every participating hand."""
    import torch
    import trimesh
    from robotic_grounding.retarget.params import NUM_MANO_LINKS
    from v2d.task_library_loader.lib.contact_utils import (
        approximate_contact_with_id,
        compute_hand_link_contact_positions,
        find_object_contact_positions,
    )

    if torch.device(device).type == "cpu":
        # Each frame is a few small tensor ops. Torch's default of one thread per core spends far
        # more time scheduling than computing, and parallel preparations then oversubscribe the CPU.
        torch.set_num_threads(1)
    output = Path(output)
    demo = load_input(output / "task").demo
    convention = demo.reference["mano"]
    mano = native_mano(mano_root, convention["assets"], device)
    if convention["left_shapedirs_x_mirrored"]:
        mano.left_mano_layer.th_shapedirs[:, 0, :] *= -1  # the same left shape basis as the common decoding
    count = len(demo.time_s)
    sampled = []
    for i, part in enumerate(demo.part_order):
        mesh = trimesh.load(demo.path / demo.scene["resources"][part]["visual"], force="mesh", process=False)
        points, faces = trimesh.sample.sample_surface_even(mesh, METHOD["requested_surface_samples_per_part"],
                                                           seed=1 + i)
        sampled.append((points, -mesh.face_normals[faces]))
    result = {}
    checks = {"surface_samples_per_part": [len(points) for points, _ in sampled],
              "surface_seeds": list(range(1, len(sampled) + 1))}

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    for side, hand in demo.hands.items():
        pose = Rotation.from_quat(hand.mano_quat.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_rotvec().reshape(count, 48)
        with torch.no_grad():
            decoded = mano.forward(side, tensor(hand.mano_shape), tensor(pose[:, :3]),
                                   tensor(hand.mano_trans), tensor(pose[:, 3:]))
        # The native layer supplies its anatomical joint frames and closed faces. The geometry is
        # the demo's; decoding it again only proves that both read the same MANO parameters.
        differences = np.linalg.norm(decoded["joints"].cpu().numpy() - hand.joints_m[:, NATIVE_JOINT_ORDER], axis=-1)
        error = float(np.max(np.delete(differences, NATIVE_TIP_SLOTS, axis=1)))
        vertices_error = float(np.max(np.linalg.norm(decoded["vertices"].cpu().numpy() - hand.vertices_m, axis=-1)))
        if max(error, vertices_error) > 1e-4:
            raise ValueError(f"{side} MANO geometry differs: joints={error}m, surface={vertices_error}m")
        # manotorch and the common format select different surface vertices as fingertips.
        # Keep the method's native feature, taken from the SAME human surface.
        native_tips = [745, 317, 444 if side == "right" else 445, 556, 673]
        joints = hand.joints_m[:, NATIVE_JOINT_ORDER].copy()
        joints[:, NATIVE_TIP_SLOTS] = hand.vertices_m[:, native_tips]
        checks[side] = {
            "shared_joint_max_error_m": error,
            "vertex_max_error_m": vertices_error,
            "native_tip_vertex_ids": native_tips,
            "native_vs_bench_tip_max_distance_m": float(differences[:, NATIVE_TIP_SLOTS].max()),
        }
        result[f"{side}_joints"] = joints
        result[f"{side}_joints_wxyz"] = decoded["joints_wxyz"].cpu().numpy()
        faces = decoded["faces"].cpu().numpy()
        positions, normals, ids = [], [], []
        for t in range(count):
            points_w, normals_w, part_ids = [], [], []
            for index, (part, (points, normal)) in enumerate(zip(demo.part_order, sampled)):
                position, quaternion = demo.part_pose(part)
                rotation = Rotation.from_quat(quaternion[t][[1, 2, 3, 0]])
                points_w.append(rotation.apply(points) + position[t])
                normals_w.append(rotation.apply(normal))
                part_ids.extend([index + 1] * len(points))
            points_w, normals_w, part_ids = (
                tensor(np.concatenate(points_w)),
                tensor(np.concatenate(normals_w)),
                tensor(part_ids),
            )
            vertices = tensor(hand.vertices_m[t])
            mesh = trimesh.Trimesh(hand.vertices_m[t], faces, process=False)
            contact = approximate_contact_with_id(
                points_w,
                normals_w,
                part_ids,
                vertices,
                tensor(np.array(mesh.vertex_normals)),
                threshold=METHOD["contact_threshold_m"],
            )
            pos, normal = tensor(np.zeros((NUM_MANO_LINKS, 3))), tensor(np.zeros((NUM_MANO_LINKS, 3)))
            pid = tensor(np.zeros(NUM_MANO_LINKS))
            if len(contact[-1]):
                hand_pos, _, pid = compute_hand_link_contact_positions(tensor(joints[t]), *contact[2:])
                pos, normal = find_object_contact_positions(hand_pos, points_w, normals_w)
                # A failed projection is an inactive slot, never an active zero normal.
                valid = (torch.linalg.vector_norm(normal, dim=-1) > 1e-6) & (pid > 0)
                pid = torch.where(valid, pid, 0)
                normal = torch.where(valid[:, None], torch.nn.functional.normalize(normal, dim=-1), 0)
                pos = torch.where(valid[:, None], pos, 0)
            positions.append(pos.cpu().numpy())
            normals.append(normal.cpu().numpy())
            ids.append(pid.cpu().numpy())
        result[f"{side}_contact_pos"] = np.asarray(positions)
        result[f"{side}_contact_normal"] = np.asarray(normals)
        result[f"{side}_contact_id"] = np.asarray(ids, dtype=np.int32)
    np.savez_compressed(output / "features.npz", **result)
    write_json(output / "checks" / "mano.json", checks)


def prepare(args):
    from .assets import prepare_assets

    task = load_input(args.task)
    ik_settings(task.dataset)  # fail before any work on a dataset without a recipe
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "checks").mkdir()
    # The preparation keeps its own sealed copy of the task: checkpoints refer to this directory.
    with timed_stage(output, "assets"):
        export_task(task, output / "task")
        prepare_assets(load_input(output / "task"), output / "assets")
    # Each stage process appends its own timing, so these include only the work, not interpreter startup.
    stage = ["-m", "flash_chord.h2r.prepare"]
    subprocess.run([args.loader_python, *stage, "features", "--output", str(output),
                    "--mano-root", args.mano_root, "--device", args.device], check=True)
    subprocess.run([args.ik_python, *stage, "ik", "--output", str(output)], check=True)
    with timed_stage(output, "seal"):
        seal(output)


def seal(output):
    output = Path(output).resolve()
    task = load_input(output / "task")
    for name in ("processed.parquet", "robot_reference.npz", "checks/mano.json", "checks/ik.json"):
        if not (output / name).is_file():
            raise ValueError(f"Incomplete preparation: {name}")
    settings = ik_settings(task.dataset)
    ik_report = read_json(output / "checks/ik.json")
    if any(ik_report[side].get(key) != value for side in task.hand_sides for key, value in settings.items()):
        raise ValueError("IK settings differ from the current recipe of this dataset; rerun IK before sealing")
    print(seal_prepared(output, {**METHOD, **settings}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "features", "ik", "seal"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", help="sealed h2r-bench task directory (standalone or inside a suite)")
    parser.add_argument("--mano-root")
    parser.add_argument("--loader-python")
    parser.add_argument("--ik-python")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "prepare":
        for name in ("task", "mano_root", "loader_python", "ik_python"):
            if not getattr(args, name):
                parser.error(f"--{name.replace('_', '-')} is required for prepare")
        with timed_stage(args.output, "prepare", creates_output=True):
            prepare(args)
    elif args.stage == "features":
        with timed_stage(args.output, "features"):
            features(args.output, args.mano_root, args.device)
    elif args.stage == "ik":
        with timed_stage(args.output, "ik"):
            ik(args.output)
    else:
        with timed_stage(args.output, "seal"):
            seal(args.output)


if __name__ == "__main__":
    main()
