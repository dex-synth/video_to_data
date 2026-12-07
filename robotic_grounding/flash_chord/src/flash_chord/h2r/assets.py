# SPDX-License-Identifier: Apache-2.0
"""Prepare narrowly scoped MJCFs, retaining compiled H2R physical quantities."""

import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .inputs import DIGITS

SUPPORT_BODY = "support"  # the one world-fixed body that carries the static environment


def numbers(values):
    return " ".join(format(float(x), ".17g") for x in np.asarray(values).reshape(-1))


def vector(node, name, default):
    return np.array(node.get(name, default).split(), dtype=float)


def portable_xml(source, destination):
    """Resolve mesh paths before moving an XML; leave the source package untouched."""
    root = ET.parse(source).getroot()
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    if compiler is not None:
        compiler.set("meshdir", "")
    for mesh in root.findall("asset/mesh"):
        resolved = (Path(source).parent / meshdir / mesh.attrib["file"]).resolve()
        if not resolved.is_relative_to(Path(source).parent.resolve()):
            raise ValueError(f"Mesh escapes its common package: {resolved}")
        # Assets and the copied task live below the same preparation root.
        mesh.set("file", os.path.relpath(resolved, Path(destination).parent))
    return root


def robot_xml(robot, destination):
    """The task's robot with the compiled position-servo gains written out."""
    root = portable_xml(robot.mjcf, destination)
    # Materialize compiled gains instead of relying on importer dampratio handling.
    # dampratio itself is not a damping coefficient.
    for actuator in root.findall("actuator/*"):
        joint = robot.compiled["joints"][actuator.attrib["joint"]]
        actuator.attrib.pop("dampratio", None)
        actuator.attrib.pop("inheritrange", None)
        actuator.set("kv", numbers([joint["kv"]]))
        actuator.set("kp", numbers([joint["kp"]]))
        actuator.set("ctrllimited", str(joint["ctrl_limited"]).lower())
        actuator.set("ctrlrange", numbers(joint["ctrlrange"]))
        actuator.set("forcelimited", str(joint["force_limited"]).lower())
        actuator.set("forcerange", numbers(joint["forcerange"]))
    ET.ElementTree(root).write(destination)
    return root


# The IK's serial wrist chain in place of a free wrist joint: three slides along the world axes from the
# wrist body's position in the model, then hinges about X, Y and Z, so that R = Rx Ry Rz.
WRIST_CHAIN = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"),
               ("roll", "hinge", "1 0 0"), ("pitch", "hinge", "0 1 0"), ("yaw", "hinge", "0 0 1"))
WRIST_CHAIN_RANGE = {"slide": "-5 5", "hinge": "-6.2 6.2"}  # IK coordinates only; ik_solver frees the hinges


def wrist_chain_names(side):
    return [f"{side}_{axis}_joint" for axis, _, _ in WRIST_CHAIN]


def ik_xml(robot, side, carriage, wrist_joint, wrist_body, state, destination):
    """One hand for the IK: the task robot without its other hand, its free wrist replaced by a joint chain.

    The chain only parameterizes the IK (ik.py converts its solution to the wrist pose); it is not part
    of the robot that is simulated.
    """
    from robotic_grounding.retarget import SHARPA_WAVE_XMLS_DIR

    ik = copy.deepcopy(robot)
    world = ik.find("worldbody")
    parents = {child: node for node in world.iter() for child in node}
    # Keep the bodies from the world down to the palm, and everything below the palm.
    node = ik.find(f".//body[@name='{wrist_body}']")
    while node is not world:
        parent = parents[node]
        for sibling in list(parent):
            if sibling is not node and (parent is world or sibling.tag == "body"):
                parent.remove(sibling)
        node = parent
    for tag in ("contact", "actuator", "keyframe"):
        for node in ik.findall(tag):
            ik.remove(node)
    body = world.find(f"body[@name='{carriage}']")
    if body is None:
        raise ValueError(f"The {side} wrist carriage {carriage} must be a world body")
    joint = body.find(f"joint[@name='{wrist_joint}']")
    if joint is None or joint.get("type") != "free":
        raise ValueError(f"{wrist_joint} is not the free joint of {carriage}")
    if not np.allclose(vector(body, "quat", "1 0 0 0"), [1, 0, 0, 0]):
        raise ValueError(f"The {side} wrist carriage must start world-aligned")
    body.remove(joint)
    outer = chain = ET.Element("body", name=f"{side}_wrist_chain_1", pos=body.get("pos", "0 0 0"))
    for index, (name, (axis, kind, direction)) in enumerate(zip(wrist_chain_names(side), WRIST_CHAIN)):
        if index:
            inner = ET.SubElement(chain, "body", name=f"{side}_wrist_chain_{index + 1}")
            chain = inner
        ET.SubElement(chain, "inertial", pos="0 0 0", mass="1e-06", diaginertia="2e-12 2e-12 2e-12")
        ET.SubElement(chain, "joint", name=name, type=kind, axis=direction, limited="true",
                      range=WRIST_CHAIN_RANGE[kind])
    body.set("pos", "0 0 0")
    world.remove(body)
    chain.append(body)
    world.insert(0, outer)
    # Pinocchio reads defaults in document order. MuJoCo accepts either order.
    defaults = ik.find("default")
    if defaults is not None:
        ik.remove(defaults)
        ik.insert(1, defaults)
    # These sites define the native IK objectives, not physical bodies. Keep
    # their native orientations; place tips on the COMMON fingertip markers.
    template = SHARPA_WAVE_XMLS_DIR / f"{side}_sharpawave.xml"
    for template_body in ET.parse(template).findall(".//body"):
        target = ik.find(f".//body[@name='{template_body.attrib['name']}']")
        for site in template_body.findall("site"):
            target.append(copy.deepcopy(site))
    for digit in DIGITS:
        distal = state.body(f"{side}_{digit}_DP")
        tip = state.body(f"{side}_{digit}_fingertip")
        local = distal.xmat.reshape(3, 3).T @ (tip.xpos - distal.xpos)
        ik.find(f".//site[@name='{side}_{digit}_tip_site']").set("pos", numbers(local))
    ET.ElementTree(ik).write(destination)


def scene_xml(demo, destination):
    """The demo scene with its whole static environment on one world-fixed body, placed last.

    Interaction objects keep their bodies, joints and inertias. The table, extra box supports and
    fixed meshes keep their world placement; one body holds them because the native scene binds
    exactly one support component. A plane (the floor) stays a world geom, after that body: Newton
    attaches planes only to the world. The support component owns both (scene.bind_support).
    """
    scene = portable_xml(demo.scene_xml, destination)
    world = scene.find("worldbody")
    roots = {obj.root_body for obj in demo.objects.values()}
    support = ET.Element("body", name=SUPPORT_BODY)
    planes = []
    for node in list(world):
        if node.tag == "body" and node.get("name") in roots:
            continue
        world.remove(node)
        if node.tag == "geom" and node.get("type") == "plane":
            planes.append(node)
        elif node.tag == "geom":
            support.append(node)
        elif node.tag == "body" and all(child.tag == "geom" for child in node):
            # A fixed body: express its geoms in the world frame.
            position = vector(node, "pos", "0 0 0")
            rotation = Rotation.from_quat(vector(node, "quat", "1 0 0 0"), scalar_first=True)
            for geom in node:
                local = Rotation.from_quat(vector(geom, "quat", "1 0 0 0"), scalar_first=True)
                geom.set("pos", numbers(position + rotation.apply(vector(geom, "pos", "0 0 0"))))
                geom.set("quat", numbers((rotation * local).as_quat(scalar_first=True)))
                support.append(geom)
        else:
            raise ValueError(f"Unsupported static scene element: {node.tag} {node.get('name')}")
    world.append(support)
    world.extend(planes)
    static = {geom.get("name") for geom in [*support, *planes]}
    declared = {name for entry in demo.environment.values() for name in entry["collision_geoms"]}
    if not declared <= static:
        raise ValueError(f"Environment geometry is missing from the scene: {sorted(declared - static)}")
    bodies = {body.get("name") for body in world.iter("body")}
    for exclude in scene.findall("contact/exclude"):
        if not {exclude.get("body1"), exclude.get("body2")} <= bodies:
            raise ValueError("A collision exclusion names a fixed body that was merged into the support")
    for node in scene.findall("keyframe"):
        scene.remove(node)
    ET.ElementTree(scene).write(destination)


def prepare_assets(task, output):
    """Derive only the XML boundaries needed by the native loader and IK."""
    output = Path(output)
    output.mkdir()
    robot = robot_xml(task.robot, output / "robot.xml")
    state = mujoco.MjData(model := mujoco.MjModel.from_xml_path(str(output / "robot.xml")))
    mujoco.mj_forward(model, state)
    # IK solves each hand over a serial wrist chain, on the exact common hand subtree.
    for side in task.hand_sides:
        hand = task.robot.semantics["hands"][side]
        wrist_joint = hand["arm"]["joints"][0]
        carriage = task.robot.semantics["pose_servos"][wrist_joint]["body"]
        ik_xml(robot, side, carriage, wrist_joint, hand["wrist_body"], state, output / f"ik_{side}.xml")
    scene_xml(task.demo, output / "scene.xml")
