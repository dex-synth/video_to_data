"""H2R deployment parity against method environment states and measured contacts."""

import hashlib
import json
import os
from pathlib import Path

import jax
import numpy as np
from omegaconf import OmegaConf
import pytest
import warp as wp
from scipy.spatial.transform import Rotation

from flash_chord.configuration import instantiate_typed
from flash_chord.envs.rl import RLEnv, RLEnvConfig
from flash_chord.h2r.controller import Controller, body_state
from flash_chord.h2r.robot import H2rSharpaHands
from flash_chord.h2r.scene import build_h2r_scene
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference


def test_body_state_keeps_model_order_and_com_velocity():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(70, 13)).astype(np.float32)
    rows[:, 3:7] /= np.linalg.norm(rows[:, 3:7], axis=1, keepdims=True)
    com = rng.normal(size=(len(rows), 3)).astype(np.float32)
    names = [str(i) for i in range(len(rows))]
    bodies = dict(reversed(list(zip(names, rows.tolist()))))
    poses, velocities = body_state(bodies, names, com)
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(poses[i], row[[0, 1, 2, 4, 5, 6, 3]])
        u, w = row[4:7], row[3]
        offset = com[i] + 2.0 * np.cross(u, np.cross(u, com[i]) + w * com[i])
        expected = row[7:].copy()
        expected[:3] += np.cross(row[10:], offset)
        np.testing.assert_array_equal(velocities[i], expected)

    bodies["5"][3:7] = [0.] * 4
    with pytest.raises(ValueError, match="Non-unit quaternion for 5"):
        body_state(bodies, names, com)
    bodies["5"][3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        body_state(bodies, names, com)


@pytest.fixture(scope="module")
def controller():
    keys = ("FLASHCHORD_H2R_CHECKPOINT", "FLASHCHORD_H2R_BINDING", "FLASHCHORD_H2R_HELLO")
    if not all(os.environ.get(key) for key in keys):
        pytest.skip("set checkpoint, binding and hello paths for deployment parity")
    checkpoint, binding, hello = (Path(os.environ[key]) for key in keys)
    message = json.loads(hello.read_text())
    message = message.get("hello", message)  # a hello message, or the client's controller.json
    message["episodes"] = message["episodes"][:1]  # the parity loop below drives one environment
    # Deliberately differ from model/actuator order; the wire is name based.
    message["joint_names"].reverse()
    message["joint_units"].reverse()
    return Controller(checkpoint, binding.parent, message)


def native_frame(controller, env, tick):
    """Serialize actual Newton state and contacts using the physical wire contract."""
    c = controller
    state = env.state_0
    body = state.body_q.numpy()
    velocity = state.body_qd.numpy()
    # Independent inverse of the deployment conversion: the wire carries
    # body-origin velocity whereas Newton stores COM-referenced velocity.
    offset = Rotation.from_quat(body[:, 3:]).apply(c.model.body_com.numpy())
    velocity[:, :3] -= np.cross(velocity[:, 3:], offset)
    names = c.hello["joint_names"]
    joint_q, joint_qd = state.joint_q.numpy(), state.joint_qd.numpy()
    q = {name: [float(joint_q[i])] for name, i in zip(c.names, c.q_ids)}
    dq = {name: [float(joint_qd[i])] for name, i in zip(c.names, c.dof_ids)}
    for servo in c.servos:
        # A free wrist on the wire: [x, y, z, qw, qx, qy, qz], and MuJoCo's free-joint velocity (world velocity
        # of the origin, body-frame angular velocity) instead of Newton's COM and world angular velocity.
        pose = joint_q[list(servo.q_ids)]
        rotation = Rotation.from_quat(pose[3:])
        linear, angular = joint_qd[list(servo.dof_ids)][:3], joint_qd[list(servo.dof_ids)][3:]
        q[servo.joint] = pose[[0, 1, 2, 6, 3, 4, 5]].tolist()
        origin = linear - np.cross(angular, rotation.apply(c.model.body_com.numpy()[servo.body_id]))
        dq[servo.joint] = np.r_[origin, rotation.inv().apply(angular)].tolist()
    records = []
    if tick:
        count = int(env.contacts.rigid_contact_count.numpy()[0])
        shape0, shape1 = (getattr(env.contacts, f"rigid_contact_shape{i}").numpy()[:count] for i in (0, 1))
        point0, point1 = (getattr(env.contacts, f"rigid_contact_point{i}").numpy()[:count] for i in (0, 1))
        forces = env.contacts.force.numpy()[:count, :3]
        shape_bodies = c.model.shape_body.numpy()
        object_ids = set(c.command.layout.body_ids)
        for s0, s1, p0, p1, f0 in zip(shape0, shape1, point0, point1, forces):
            b0, b1 = shape_bodies[s0], shape_bodies[s1]
            if (b0 in object_ids) == (b1 in object_ids) or min(b0, b1) < 0:
                continue
            # Exclude support/object contacts, just as the bench task does.
            if c.scene.support.body_id in (b0, b1):
                continue
            records.append({"body1": c.body_names[b0], "body2": c.body_names[b1],
                            "point1_local": p0.tolist(), "point2_local": p1.tolist(),
                            "force_on_body2_world": (-f0).tolist()})
        # Both contact orders must produce identical method features.
        for record in records[::2]:
            record["body1"], record["body2"] = record["body2"], record["body1"]
            record["point1_local"], record["point2_local"] = record["point2_local"], record["point1_local"]
            record["force_on_body2_world"] = (-np.asarray(record["force_on_body2_world"])).tolist()
    return {"episode_id": c.ids[0], "done": False, "tick": tick, "time_s": tick * c.hello["dt_s"],
            "robot_q": [x for n in names for x in q[n]], "robot_dq": [x for n in names for x in dq[n]],
            "bodies": {name: np.r_[body[i, [0, 1, 2, 6, 3, 4, 5]], velocity[i]].tolist()
                       for i, name in c.observed_bodies.items()},
            "contacts": {"solve_tick": tick - 1 if tick else None, "records": records}}


@pytest.mark.gpu
def test_h2r_state_observation_actor_and_control_parity(controller):
    c = controller
    assert c.count == 1
    cfg = OmegaConf.create(c.saved_config["env"])
    cfg.auto_reset = False
    # Deployment runs to the benchmark endpoint even after a tracking failure.
    for name in ("wrist_position", "wrist_orientation", "object_position", "object_orientation"):
        cfg.termination[name].enabled = False
    # Nor does a joint pushed past its limit: the reference's frame 0 may start in penetration.
    cfg.state_validity.joint_position_limit_mode = "ignore"
    cfg.voc_scale = 0
    cfg.voc.max_force = cfg.voc.max_torque = 0
    cfg.reset.voc_decay_steps = 0
    cfg.sim.njmax = 1024
    with wp.ScopedDevice("cuda:0"):
        scene = build_h2r_scene(c.reference, H2rSharpaHands(c.reference.binding_path), 1,
                               CollisionPolicy(ground=False))
        env = RLEnv(scene, c.reference, instantiate_typed(cfg, RLEnvConfig))
        gpu = jax.devices("gpu")[0]
        gpu_actor, gpu_policy, gpu_key, _ = load_policy_for_inference(
            os.environ["FLASHCHORD_H2R_CHECKPOINT"],
            instantiate_typed(OmegaConf.create(c.saved_config["training"]), TrainingConfig),
            jax.device_put(np.zeros((1, c.observation.observation_dim), dtype=np.float32), gpu),
            c.action.action_dim, deterministic=True, device=gpu)
        env.reset(frame_id=0)
        max_difference = {"observation": 0., "action": 0., "target": 0.}
        contacts_seen = 0
        # Run past the first reference contact so that measured contacts enter the features.
        active = np.max([c.reference.contact_active(side) for side in c.reference.sides], axis=0)
        steps = min(int(np.argmax(active)) + 24, c.reference.num_frames - 2)
        for step in range(steps):
            frame = native_frame(c, env, step * c.control_ticks)
            contacts_seen += len(frame["contacts"]["records"])
            if step:
                # Bench environment geometry (e.g. its world-attached table) has no
                # method body; such contacts must be ignored without changing features.
                frame["contacts"]["records"].append({
                    "body1": next(name for name in c.body_names if name.endswith("_middle_DP")),
                    "body2": "world", "point1_local": [0., 0., 0.],
                    "point2_local": [0., 0., 0.], "force_on_body2_world": [0., 0., 1.]})
            native_obs = env.observation_strategy.compute(env.state_0).numpy().reshape(1, -1)
            native_action, _ = gpu_policy(gpu_actor, jax.device_put(native_obs, gpu), gpu_key)
            _, actual = c.step([frame])
            for name, got, expected in (("observation", actual["observation"], native_obs),
                                        ("action", actual["raw_action"], native_action)):
                np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-4)
                max_difference[name] = max(max_difference[name], float(np.max(np.abs(np.asarray(got) - expected))))
            env.step(wp.array(np.asarray(native_action).ravel(), dtype=wp.float32, device=env.device))
            np.testing.assert_allclose(c.action.joint_target.numpy(), env.action.joint_target.numpy(), atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(c.action.processed_target.numpy(), env.action.processed_target.numpy(), atol=1e-5, rtol=1e-4)
            max_difference["target"] = max(max_difference["target"], float(np.max(np.abs(
                c.action.joint_target.numpy() - env.action.joint_target.numpy()))))
            assert int(env.timestep.numpy()[0]) == step + 1
        assert contacts_seen > 0
        with pytest.raises(ValueError, match="tick"):
            c.step([frame])
        frame["done"] = True
        result, _ = c.step([frame])
        assert result["commands"] == {}
        print("deployment parity", max_difference, "raw contacts", contacts_seen)


@pytest.mark.parametrize("field,value,message", [
    ("protocol", "h2r-evaluation-v1", "Unsupported evaluation protocol 'h2r-evaluation-v1'"),
    ("task_id", "0" * 64, "different task"),
    ("dt_s", 0.03, "not a whole number"),  # 20 Hz control is not a multiple of a 30 ms physics step
])
def test_controller_rejects_other_protocols_tasks_and_clocks(controller, field, value, message):
    hello = {**controller.hello, field: value}
    with pytest.raises(ValueError, match=message):
        Controller(os.environ["FLASHCHORD_H2R_CHECKPOINT"], controller.reference.binding_path.parent, hello)


@pytest.mark.parametrize("physics_hz", [100, 300, 600])
def test_deployment_physics_clock_is_independent_of_training(controller, physics_hz):
    hello = {**controller.hello, "dt_s": 1 / physics_hz,
             "end_tick": round(controller.binding["duration_s"] * physics_hz)}
    deployed = Controller(os.environ["FLASHCHORD_H2R_CHECKPOINT"],
                          controller.reference.binding_path.parent, hello)
    # The declared period is the trained one; only the number of evaluation ticks per period changes.
    assert deployed.control_dt == controller.control_dt == 1 / 20
    assert deployed.control_ticks == physics_hz // 20
    start = deployed.start()
    assert start["requirements"] == {"bodies": list(deployed.observed_bodies.values()), "contacts": True,
                                     "control_dt_s": controller.control_dt}
    assert start["binding"]["method"] == "flashchord" and start["task_id"] == controller.binding["task_id"]
    checkpoint = Path(os.environ["FLASHCHORD_H2R_CHECKPOINT"])
    expected = {"name": "flash_chord.h2r.evaluation", "checkpoint": str(checkpoint),
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    sidecar = checkpoint.with_suffix(".initial_hand.json")
    if sidecar.exists():
        expected["initial_hand_sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert start["binding"]["controller"] == expected
    assert deployed.saved_config["env"]["sim"] == controller.saved_config["env"]["sim"]
