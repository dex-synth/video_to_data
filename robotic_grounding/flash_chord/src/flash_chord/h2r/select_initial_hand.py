"""Select the checkpoint's frame-zero deployment hand using native unassisted rollouts."""
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile
import time

import jax.numpy as jnp
import mujoco
import numpy as np
import warp as wp

from . import method_rollout as native
from .controller import finger_joints, initial_robot
from .inputs import BINDING, sha256

WORLDS = 64
CANDIDATES = 256
FINALISTS = 8


@dataclass
class Candidate:
    scale: float
    penetration_m: float
    successes: int
    repeats: int
    error: float | None

    def rank(self, limit):
        # Feasibility first; when none pass the limit, minimize penetration.
        excess = max(0., self.penetration_m - limit)
        return (excess, -self.successes / self.repeats,
                self.error if self.error is not None else np.inf, self.scale)


def run_trials(env, reference, criteria, actor, policy, key, scales):
    observation = env.reset(frame_id=0, finger_scale=wp.array(scales, dtype=wp.float32, device=env.device))
    if env.state_0.joint_qd.numpy().any() or env.reset_policy.applied_voc_scale.numpy().any():
        raise RuntimeError("Selection requires an unassisted, stationary frame-zero start")
    layout = env.scene.layout.scalar_joints
    pose = env.state_0.joint_q.numpy().reshape(WORLDS, -1)[:, list(layout.q_ids)].copy()
    stopped = np.zeros(WORLDS, dtype=bool)

    def act(actor, observation, key):
        stopped[:] |= env.done.numpy() != 0
        return policy(actor, observation, key)

    rollout = native.record_object_pose_rollout(
        env, native.WarpRLEnv(env), act, actor, key, jnp.asarray(observation.numpy().reshape(WORLDS, -1)),
        reference=reference, step_count=reference.num_frames, progress_interval=0)
    stopped |= env.done.numpy() != 0
    success = [not stopped[i] and native.native_outcome(rollout, criteria, i, reference.num_frames).success_rate == 1
               for i in range(WORLDS)]
    # Dimensionless maximum tracking error over active controls and native thresholded channels.
    worst = np.zeros(WORLDS)
    for i, (start, threshold) in enumerate(zip(criteria.active_after_step, criteria.thresholds, strict=True)):
        active = rollout.tracking_error[max(0, start + 1):, :, i]
        if threshold is None or not len(active):
            continue
        peak = active.max(axis=0)
        ratio = peak / threshold if threshold else np.where(peak == 0, 0., np.inf)
        worst = np.maximum(worst, ratio)
    worst[~np.isfinite(worst)] = np.inf
    worst[list(rollout.non_finite_worlds)] = np.inf
    return pose, np.asarray(success), worst


def penetration_check(task, start, joint_names):
    """The deepest robot contact of the task scene at frame zero, with `start` (named, a wrist as its world
    pose) and the given finger positions."""
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    data = mujoco.MjData(model)
    for name, pose in task.initial_object_state["object_roots"].items():
        offset = model.joint(task.object_binding["roots"][name]["joint"]).qposadr[0]
        data.qpos[offset:offset + 7] = pose
    for name, value in task.initial_object_state["object_joints"].items():
        data.qpos[model.joint(task.object_binding["joints"][name]).qposadr[0]] = value
    for name, value in start.items():
        offset = model.joint(name).qposadr[0]
        data.qpos[offset:offset + np.size(value)] = value
    indices = [int(model.joint(name).qposadr[0]) for name in joint_names]
    carriages = {model.body(servo["body"]).id for servo in task.robot.semantics["pose_servos"].values()}
    robot = np.isin(model.body_rootid[model.geom_bodyid], list(carriages))

    def depth(pose):
        data.qpos[indices] = pose
        mujoco.mj_forward(model, data)
        dists = [float(c.dist) for c in data.contact[:data.ncon] if robot[c.geom1] or robot[c.geom2]]
        return max(0., -min(dists, default=0.))

    return depth


def select(checkpoint, prepared, max_penetration_m, seed):
    started = time.monotonic()
    if not np.isfinite(max_penetration_m) or max_penetration_m < 0:
        raise ValueError("max_penetration_m must be finite and nonnegative")
    checkpoint_hash = sha256(checkpoint)
    binding_hash = sha256(prepared / BINDING)
    env, reference, training, criteria = native.build_environment(checkpoint, prepared, WORLDS)
    actor, policy, key, _ = native.load_policy_for_inference(
        str(checkpoint), training, jnp.zeros((WORLDS, env.observation_dim), dtype=jnp.float32),
        env.action.action_dim, deterministic=True)
    env.reset()
    env.capture_step()
    names = env.scene.layout.scalar_joints.names
    depth = penetration_check(reference.task, initial_robot(prepared), names)
    upper = env.reset_policy.config.reset_finger_openness
    # Equal-width grid on the training interval [0, upper), including its midpoint.
    scales = np.arange(CANDIDATES, dtype=np.float32) * (upper / CANDIDATES)
    screened = []
    for batch in np.split(scales, CANDIDATES // WORLDS):
        poses, successes, errors = run_trials(env, reference, criteria, actor, policy, key, batch)
        for scale, pose, success, error in zip(batch, poses, successes, errors, strict=True):
            screened.append(Candidate(float(scale), depth(pose), int(success), 1,
                                      float(error) if np.isfinite(error) else None))
    shortlist = sorted(screened, key=lambda c: c.rank(max_penetration_m))[:FINALISTS]
    assignment = np.random.default_rng(seed).permutation(np.arange(WORLDS) % FINALISTS)
    validation_scales = np.array([shortlist[j].scale for j in assignment], dtype=np.float32)
    poses, successes, errors = run_trials(env, reference, criteria, actor, policy, key, validation_scales)
    validated = []
    for i, candidate in enumerate(shortlist):
        mask = assignment == i
        mean_error = float(np.mean(errors[mask]))
        validated.append(Candidate(candidate.scale, candidate.penetration_m, int(successes[mask].sum()),
                                   int(mask.sum()), mean_error if np.isfinite(mean_error) else None))
    best = min(validated, key=lambda c: c.rank(max_penetration_m))
    index = np.flatnonzero(validation_scales == best.scale)[0]
    status = "verified" if best.successes else "best_effort"
    if best.penetration_m > max_penetration_m:
        status = "least_penetration"
    # Preserve the original (double precision) wrist pose in the independent client.
    proposed = initial_robot(prepared)
    fingers = finger_joints(reference.task.robot.semantics)
    proposed.update({name: float(q) for name, q in zip(names, poses[index], strict=True) if name in fingers})
    if sha256(checkpoint) != checkpoint_hash or sha256(prepared / BINDING) != binding_hash:
        raise RuntimeError("Checkpoint or preparation changed during selection")
    return dict(format="flashchord-initial-hand-v2", checkpoint=checkpoint.name,
                checkpoint_sha256=checkpoint_hash, binding_sha256=binding_hash,
                task_id=reference.task.task_id, frame=0, initial_velocity="zero", assistance="none",
                criterion="native full-reference tracking", status=status, scale=best.scale, initial_robot=proposed,
                penetration_limit_m=max_penetration_m, max_penetration_m=best.penetration_m,
                n_candidates=CANDIDATES, n_screen_success=sum(c.successes for c in screened),
                validation_seed=seed, validation_success=best.successes, validation_worlds=best.repeats,
                finalists=[asdict(c) for c in validated], selection_wall_s=time.monotonic() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--max-penetration-m", type=float, default=.02)
    parser.add_argument("--seed", type=int, default=42, help="Validation world assignment seed")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    result = select(checkpoint, args.prepared.resolve(), args.max_penetration_m, args.seed)
    output = checkpoint.with_suffix(".initial_hand.json")
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.chmod(checkpoint.stat().st_mode & 0o666)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{output}: {result['status']} ({result['validation_success']}/{result['validation_worlds']})")


if __name__ == "__main__":
    main()
