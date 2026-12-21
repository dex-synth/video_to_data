"""FlashCHORD control over externally supplied physical state; no physics solver."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import os

# Set before JAX initializes a backend. Fixed compilation choices matter in a
# contact feedback loop, where even one ULP can grow into a different rollout.
_flags = os.environ.get("XLA_FLAGS", "").split()
for _flag in ("--xla_gpu_deterministic_ops=true", "--xla_gpu_autotune_level=0"):
    _prefix = _flag.split("=", 1)[0] + "="
    if any(value.startswith(_prefix) and value != _flag for value in _flags):
        raise ValueError(f"H2R evaluation requires {_flag}")
    if _flag not in _flags:
        _flags.append(_flag)
os.environ["XLA_FLAGS"] = " ".join(_flags)

from h2r_io import client, joint_layout
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import warp as wp

from flash_chord.configuration import instantiate_typed
from flash_chord.envs.observation import PolicyObservationConfig
from flash_chord.runtime.command import CommandBuffers
from flash_chord.runtime.contact import ContactTracker, ContactTrackerConfig
from flash_chord.scene.collision import CollisionPolicy
from flash_chord.training.checkpoint import read_checkpoint_metadata
from flash_chord.training.checkpoint_metadata import (
    checkpoint_config, checkpoint_policy_schema, policy_schema,
    validate_policy_schema, validate_reference_config,
)
from flash_chord.training.flash_sac.config import TrainingConfig
from flash_chord.training.flash_sac.evaluation import load_policy_for_inference
from flash_chord.utils.quat import quat_rotate_xyzw

from .action import H2rActionConfig
from .inputs import BINDING, IDLE_WRIST_POSE, TRAINING_CLOCKS, load_prepared, reference_pose, sha256
from .reference import load_h2r
from .robot import H2rSharpaHands
from .scene import build_h2r_scene

METHOD = "flashchord"  # the method identity reported in the evaluation binding


def controller_information(checkpoint):
    """The deployed artifact as reported to the benchmark, by the evaluation client and by the method rollout."""
    # `checkpoint` and `sha256` are the field names the bench reads as the checkpoint identity.
    checkpoint = Path(checkpoint).resolve()
    return {"name": "flash_chord.h2r.evaluation", "checkpoint": str(checkpoint), "sha256": sha256(checkpoint)}


def initial_robot(prepared):
    """The robot pose proposed for the start of every episode: the first frame of the prepared reference, by
    joint name (a wrist pose joint as [x, y, z, qw, qx, qy, qz]; an idle hand at its parked pose)."""
    return reference_pose(prepared, 0)


def finger_joints(semantics):
    return {name for hand in semantics["hands"].values() for name in hand["fingers"]["joints"]}


def deployment_start(checkpoint, prepared, initial_hand="selected"):
    """Resolve the checkpoint's saved frame-zero hand and identify it in both evaluation modes."""
    checkpoint, prepared = Path(checkpoint).resolve(), Path(prepared)
    pose = initial_robot(prepared)
    info = controller_information(checkpoint)
    sidecar = checkpoint.with_suffix(".initial_hand.json")
    if initial_hand == "reference" or (initial_hand == "auto" and not sidecar.exists()):
        return pose, info
    if initial_hand not in ("selected", "auto"):
        raise ValueError(f"Unknown initial hand mode: {initial_hand}")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Missing {sidecar}. Run flash_chord.h2r.select_initial_hand "
                                "or use --initial-hand reference for the original IK.")
    payload = sidecar.read_bytes()
    saved = json.loads(payload)
    binding = prepared / BINDING
    if (saved.get("format") not in ("flashchord-initial-hand-v1", "flashchord-initial-hand-v2")
            or saved.get("checkpoint_sha256") != info["sha256"]
            or saved.get("binding_sha256") != sha256(binding)
            or saved.get("task_id") != json.loads(binding.read_bytes())["task_id"]):
        raise ValueError(f"Saved initial hand does not match checkpoint and preparation: {sidecar}")
    statuses = (("verified", "best_effort", "least_penetration") if saved["format"] == "flashchord-initial-hand-v2"
                else ("verified", "screen_success_only"))
    if saved.get("status") not in statuses:
        raise ValueError(f"No verified initial hand in {sidecar}. Use --initial-hand reference for the IK start.")
    if saved["status"] == "screen_success_only" and saved.get("n_screen_success", 0) <= 0:
        raise ValueError(f"Saved initial hand lacks a successful screening rollout: {sidecar}")
    proposed = saved["initial_robot"]
    semantics = json.loads((prepared / "task/robot/semantics.json").read_bytes())
    fingers = finger_joints(semantics)
    if (not isinstance(proposed, dict) or proposed.keys() != pose.keys()
            or any(type(proposed[name]) not in (int, float) or not np.isfinite(proposed[name]) for name in fingers)):
        raise ValueError(f"Invalid saved initial joint positions in {sidecar}")
    if any(not np.allclose(proposed[name], pose[name], rtol=0, atol=1e-6) for name in pose.keys() - fingers):
        raise ValueError(f"Saved initial hand changes the wrist pose in {sidecar}")
    pose.update({name: proposed[name] for name in fingers})
    return pose, {**info, "initial_hand_sha256": hashlib.sha256(payload).hexdigest()}


def finite_array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}: expected finite {shape}, got {value.shape}")
    return value


def body_state(bodies, names, com_b):
    """Convert named wxyz poses and origin velocities to Newton xyzw poses and COM velocities."""
    values = finite_array([bodies[name] for name in names], (len(names), 13), "bodies")
    unit = np.isclose(np.linalg.norm(values[:, 3:7], axis=1), 1, atol=1e-5)
    if not unit.all():
        raise ValueError(f"Non-unit quaternion for {names[np.flatnonzero(~unit)[0]]}")
    poses = values[:, [0, 1, 2, 4, 5, 6, 3]]
    velocities = values[:, 7:13]
    offset_w = quat_rotate_xyzw(poses[:, 3:7], com_b)
    velocities[:, :3] += np.cross(velocities[:, 3:], offset_w)
    return poses, velocities


class Controller:
    """Reuse native observations, contact aggregation, actor and pose actions."""

    def __init__(self, checkpoint, prepared, hello, *, device="cuda:0", initial_hand="selected", method=METHOD,
                 controller_name=None):
        self.method = method
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("H2R deployment preserves native CUDA observation/action arithmetic")
        self.hello = hello
        self.ids = [entry["episode_id"] for entry in hello["episodes"]]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Episode IDs must be nonempty and unique")
        self.count = len(self.ids)
        binding_path = Path(prepared).resolve() / BINDING
        self.binding, _ = load_prepared(binding_path)
        if hello.get("protocol") != client.PROTOCOL:
            raise ValueError(f"Unsupported evaluation protocol {hello.get('protocol')!r}: "
                             f"this controller speaks {client.PROTOCOL}")
        if hello["task_id"] != self.binding["task_id"]:
            raise ValueError("The evaluation runs a different task than the one this preparation was made for")
        obs = hello["observation"]
        if (obs.get("contacts") is not True or obs.get("contact_schema") != "h2r-body-contacts-v1"
                or obs["quaternion"] != "wxyz" or obs["body_velocity"] != "world_at_body_origin"):
            raise ValueError("Unsupported physical observation contract")
        self.checkpoint = Path(checkpoint).resolve()
        metadata = read_checkpoint_metadata(checkpoint)
        self.saved_config = checkpoint_config(metadata)
        cfg = OmegaConf.create(self.saved_config)
        self.initial, self.controller_info = deployment_start(self.checkpoint, binding_path.parent, initial_hand)
        if controller_name is not None:
            self.controller_info["name"] = controller_name
        # The checkpoint names the preparation it was trained on by its path at training time. Where that path
        # is not available (a deployment image), the verified initial-hand record ties this checkpoint's hash to
        # the deployed binding's hash instead.
        trained_binding = Path(cfg.embodiment.binding_path)
        if trained_binding.is_file():
            if load_prepared(trained_binding)[0] != self.binding:
                raise ValueError("Checkpoint preparation differs from deployment input")
        elif "initial_hand_sha256" not in self.controller_info:
            raise FileNotFoundError(f"The training preparation {trained_binding} is not available and no verified "
                                    "initial-hand record ties this checkpoint to the deployed preparation")
        env = cfg.env
        if (env.arm_position_integral.gain_s_inv2 != 0 or env.enforce_joint_velocity_limits
                or env.action.delay.min_steps != 0 or env.action.delay.max_steps != 0
                or (env.sim.fps, env.sim.substeps) not in TRAINING_CLOCKS):
            raise ValueError("Deployment requires the trained 20/30 Hz, zero-delay position controller")
        # The policy keeps its trained control period. The evaluation owns the physics step:
        # only its announced step tells how many ticks one period spans.
        self.control_dt = 1 / env.sim.fps
        self.control_ticks = client.control_ticks(hello, self.control_dt)
        self.reference = load_h2r(binding_path, control_fps=env.sim.fps)
        validate_reference_config(self.saved_config, self.reference)
        with wp.ScopedDevice(self.device):
            self.scene = build_h2r_scene(self.reference, H2rSharpaHands(binding_path), self.count,
                                         CollisionPolicy(ground=False))
            self.model = self.scene.model
            self.state = self.model.state()
            self.action = instantiate_typed(env.action, H2rActionConfig).build(self.scene, device=self.device)
            self.command = CommandBuffers.build(self.scene, self.reference, device=self.device)
            self.contact = ContactTracker.build(
                self.scene.layout, self.command.layout.body_ids, self.count,
                self.model.body_count // self.count, self.scene.collision_layout.shape_count,
                config=instantiate_typed(env.contact, ContactTrackerConfig), device=self.device)
            self.timestep = wp.zeros(self.count, dtype=wp.int32, device=self.device)
            self.episode_step = wp.zeros(self.count, dtype=wp.int32, device=self.device)
            self.observation = instantiate_typed(env.observation, PolicyObservationConfig).build(
                self.scene, self.action, self.command, self.contact, self.timestep, self.episode_step,
                wp.zeros(self.model.joint_coord_count, device=self.device), device=self.device)
            self.action.reset(wp.ones(self.count, dtype=wp.int32, device=self.device))
        validate_policy_schema(checkpoint_policy_schema(metadata), policy_schema(self.action, self.observation))
        training = instantiate_typed(cfg.training, TrainingConfig)
        # Keep the same GEMM shape regardless of the number of evaluation slots.
        self.policy_device = jax.devices("gpu")[self.device.ordinal]
        with jax.default_device(self.policy_device):
            self.actor, self.policy, self.key, _ = load_policy_for_inference(
                str(checkpoint), training, jnp.zeros((1, self.observation.observation_dim)),
                self.action.action_dim, deterministic=True, device=self.policy_device)
        # The evaluation's q and v layouts: a pose joint takes 7 q columns (xyz, wxyz) and 6 v columns
        # (MuJoCo's free-joint velocity: world linear velocity of its origin, body-frame angular velocity).
        self.layout = joint_layout({"joint_names": hello["joint_names"], "joint_units": hello["joint_units"]})
        scalar = self.scene.layout.scalar_joints
        self.servos = self.model.h2r_wrist_servos
        self.names = list(scalar.names)
        if (set(self.names) | {servo.joint for servo in self.servos} != set(hello["joint_names"])
                or any(hello["joint_units"][hello["joint_names"].index(s.joint)] != "pose_wxyz" for s in self.servos)):
            raise ValueError("Robot joint names differ")
        self.q_ids, self.dof_ids = list(scalar.q_ids), list(scalar.dof_ids)
        self.columns = [self.layout[name][0].start for name in self.names]
        self.velocity_columns = [self.layout[name][1].start for name in self.names]
        # The task's fingers follow the policy; an idle hand's fingers and wrist hold their parked reference.
        task_fingers = {d for side in self.scene.layout.sides for d in self.scene.layout.hand(side).finger_dof_ids}
        parked = self.scene.robot_reference.joint_q[0]
        self.idle_fingers = {name: float(parked[q]) for name, q, d in zip(self.names, self.q_ids, self.dof_ids)
                             if d not in task_fingers}
        self.processed_starts = dict(zip(self.action.sides, self.action.buffers.layout.hand_processed_starts))
        self.bodies_per_world = self.model.body_count // self.count
        self.body_names = [label.rsplit("/", 1)[-1]
                           for label in self.model.body_label[:self.bodies_per_world]]
        # The method's fixed support is geometry only; it is never used as feedback.
        self.observed_bodies = {i: name for i, name in enumerate(self.body_names)
                                if i != self.scene.support.body_id}
        required = set(self.observed_bodies.values())
        if len(set(self.body_names)) != len(self.body_names) or not required <= set(obs["bodies"]):
            raise ValueError(f"Evaluation is missing model bodies: {required - set(obs['bodies'])}")
        self.body_com = self.model.body_com.numpy()[:self.bodies_per_world]
        self.observed_ids = np.asarray(list(self.observed_bodies))
        self.observed_names = list(self.observed_bodies.values())
        self.observed_com = self.body_com[self.observed_ids]
        # Only update() writes these state arrays. Keep their host copies across frames so
        # inactive worlds and the fixed support retain their values without a device readback.
        self.host_q = self.state.joint_q.numpy().reshape(self.count, -1)
        self.host_dq = self.state.joint_qd.numpy().reshape(self.count, -1)
        self.host_body_q = self.state.body_q.numpy().reshape(self.count, -1, 7)
        self.host_body_dq = self.state.body_qd.numpy().reshape(self.count, -1, 6)
        self.host_phase = self.timestep.numpy()
        self.shape_by_body = {}
        shape_bodies = self.model.shape_body.numpy()[:self.contact.shapes_per_world]
        roles = list(zip(self.contact.layout.shape_hand_ids, self.contact.layout.shape_link_ids))
        for shape, body in enumerate(shape_bodies):
            if body < 0:
                continue
            name = self.body_names[body]
            previous = self.shape_by_body.setdefault(name, shape)
            if roles[shape] != roles[previous]:
                raise ValueError(f"Body-level contacts cannot represent different shape roles: {name}")
        self.last_tick = {identity: -self.control_ticks for identity in self.ids}
        self.finished = set()
        # Compile during setup, before the first observation, without advancing controller state.
        wp.load_module(module=ContactTracker.__module__, device=self.device)
        wp.load_module(module=PolicyObservationConfig.__module__, device=self.device)

    def start(self):
        """Every episode starts at the reference's first frame (or the selected hand); an idle hand parked."""
        return client.start_request(
            self.hello, method=self.method, controller=self.controller_info,
            control_dt_s=self.control_dt,
            initial_robot={identity: self.initial for identity in self.ids},
            bodies=list(self.observed_bodies.values()), contacts=True)

    def update(self, frames):
        """Populate native state and contacts exclusively from evaluation observations."""
        by_id = {frame["episode_id"]: frame for frame in frames}
        if len(by_id) != len(frames) or set(by_id) != set(self.ids):
            raise ValueError("Frame episode IDs differ")
        q, dq = self.host_q, self.host_dq
        body_q, body_dq = self.host_body_q, self.host_body_dq
        phase = self.host_phase
        shape_pairs, contact_rows = [], []
        active = []
        for world, identity in enumerate(self.ids):
            frame = by_id[identity]
            if frame["done"]:
                self.finished.add(identity)
                continue
            tick = frame["tick"]
            if (identity in self.finished or type(tick) is not int
                    or tick != self.last_tick[identity] + self.control_ticks or tick >= self.hello["end_tick"]):
                raise ValueError("Stale, terminal or out-of-order control tick")
            if not np.isclose(frame["time_s"], tick * self.hello["dt_s"], rtol=0, atol=1e-12):
                raise ValueError("Frame time differs from tick")
            self.last_tick[identity] = tick
            phase[world] = tick // self.control_ticks
            robot_q = finite_array(frame["robot_q"], (max(c.stop for c, _ in self.layout.values()),), "robot_q")
            robot_dq = finite_array(frame["robot_dq"], (max(v.stop for _, v in self.layout.values()),), "robot_dq")
            q[world, self.q_ids] = robot_q[self.columns]
            dq[world, self.dof_ids] = robot_dq[self.velocity_columns]
            for servo in self.servos:
                columns, velocities = self.layout[servo.joint]
                pose, twist = robot_q[columns], robot_dq[velocities]
                if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5):
                    raise ValueError(f"Non-unit quaternion for {servo.joint}")
                q[world, list(servo.q_ids)] = pose[[0, 1, 2, 4, 5, 6, 3]]
                # Newton's free-joint velocity: COM linear velocity and angular velocity, both in the world.
                angular_w = quat_rotate_xyzw(pose[[4, 5, 6, 3]], twist[3:])
                offset = quat_rotate_xyzw(pose[[4, 5, 6, 3]], self.body_com[servo.body_id])
                dq[world, list(servo.dof_ids)] = np.r_[twist[:3] + np.cross(angular_w, offset), angular_w]
            poses, velocities = body_state(frame["bodies"], self.observed_names, self.observed_com)
            body_q[world, self.observed_ids] = poses
            body_dq[world, self.observed_ids] = velocities
            contacts = frame["contacts"]
            if not isinstance(contacts, dict) or contacts["solve_tick"] != (tick - 1 if tick else None):
                raise ValueError("Missing or mistimed real contact observation")
            shape_offset = world * self.contact.shapes_per_world
            for contact in contacts["records"]:
                a, b = contact["body1"], contact["body2"]
                if a not in self.shape_by_body or b not in self.shape_by_body:
                    # Bodies absent from the method model (e.g. bench `world`
                    # geometry) cannot be a hand link or an object body, so
                    # feature aggregation would discard the pair anyway.
                    continue
                shape_pairs.append((self.shape_by_body[a] + shape_offset, self.shape_by_body[b] + shape_offset))
                contact_rows.append((contact["point1_local"], contact["point2_local"], contact["force_on_body2_world"]))
            active.append((world, identity, tick))
        self.state.joint_q.assign(q.ravel())
        self.state.joint_qd.assign(dq.ravel())
        self.state.body_q.assign(body_q.reshape(-1, 7))
        self.state.body_qd.assign(body_dq.reshape(-1, 6))
        self.timestep.assign(phase)
        self.episode_step.assign(phase)
        n = len(contact_rows)
        shapes = np.asarray(shape_pairs or [(0, 0)], dtype=np.int32)
        forces = np.zeros((max(1, n), 6), dtype=np.float32)
        if n:
            rows = finite_array(contact_rows, (n, 3, 3), "contacts")
            points = rows[:, :2]
            forces[:, :3] = -rows[:, 2]
        else:
            points = np.zeros((1, 2, 3), dtype=np.float32)

        def array(values, dtype):
            return wp.array(values, dtype=dtype, device=self.device)
        contacts = SimpleNamespace(
            rigid_contact_count=array([n], wp.int32), rigid_contact_max=max(1, n),
            rigid_contact_shape0=array(shapes[:, 0], wp.int32),
            rigid_contact_shape1=array(shapes[:, 1], wp.int32),
            rigid_contact_point0=array(points[:, 0], wp.vec3),
            rigid_contact_point1=array(points[:, 1], wp.vec3), force=array(forces, wp.spatial_vector))
        with wp.ScopedDevice(self.device):
            self.contact.update(self.model, self.state, contacts)
        return active

    def step(self, frames):
        active = self.update(frames)
        if not active:
            return {"type": "step", "commands": {}}, {}
        with wp.ScopedDevice(self.device):
            observation = self.observation.compute(self.state).numpy().reshape(self.count, -1)
            raw = self.infer(observation)
            self.action.process(wp.array(raw.ravel(), dtype=wp.float32, device=self.device),
                                self.timestep, self.state)
        targets = self.action.joint_target.numpy().reshape(self.count, -1)[:, self.dof_ids]
        processed = self.action.processed_target.numpy().reshape(self.count, -1)
        if not np.isfinite(observation).all() or not np.isfinite(targets).all() or not np.isfinite(processed).all():
            raise ValueError("Non-finite policy observation or target")
        commands = {}
        for world, identity, tick in active:
            joint_targets = dict(zip(self.names, targets[world].tolist()))
            joint_targets.update(self.idle_fingers)
            for servo in self.servos:
                if servo.idle:
                    joint_targets[servo.joint] = list(IDLE_WRIST_POSE)
                else:  # the task hand's target wrist pose, xyz and wxyz
                    start = self.processed_starts[servo.side]
                    joint_targets[servo.joint] = processed[world, start:start + 7].tolist()
            commands[identity] = {"tick": tick, "joint_targets": joint_targets}
        diagnostics = {"observation": observation.tolist(), "raw_action": raw.tolist(),
                       "processed_action": processed.tolist()}
        return {"type": "step", "commands": commands}, diagnostics

    def infer(self, observation):
        result = []
        for row in observation:
            value = jax.device_put(np.asarray(row, dtype=np.float32)[None], self.policy_device)
            action, _ = self.policy(self.actor, value, self.key)
            result.append(np.asarray(action)[0])
        return np.asarray(result)
