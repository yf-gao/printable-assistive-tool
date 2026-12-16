"""The seated, joint-driven upper body as MuJoCo bodies, joints, geoms and sites.

World frame: x forward, y to the person's left, z up, origin on the floor
under the midpoint of the hips. The eating arm is the right arm, on the −y
side (a left arm is handled by mirroring elsewhere).

Each hinge axis below is in its body's own frame, and a body's joints apply
in the order listed, each about the frame the previous one left (MuJoCo's
order). All angles zero is: sitting upright, head level, the right arm
hanging, elbow straight, thumb forward and palm facing the body, wrist
straight.

- ``trunk`` at hip height on the midline (its three capsules reach up to,
  not past, the shoulder line): ``trunk_lean_forward`` about +y,
  ``trunk_lean_side`` about +x (toward the eating arm), ``trunk_twist`` about
  +z (the chest turns away from the eating arm).
- ``head`` at the shoulder line on the midline: ``neck_bend`` about +y (chin down).
- ``upper_arm`` at the right shoulder: ``shoulder_plane`` about +z (0 out to
  the side, 90° straight ahead), ``shoulder_lift`` about −x (the arm rises),
  ``shoulder_rotation`` about +z, the hanging arm's long axis (inward).
- ``forearm`` at the elbow: ``elbow_bend`` about −y (forearm comes forward),
  ``forearm_rotation`` about +z, the forearm's long axis (palm turns down).
- ``hand`` at the wrist, its axes those of the palm frame (x toward the
  fingers, y out of the palm, z toward the thumb): ``wrist_bend`` about +z
  (fingers toward the palm side), ``wrist_side`` about +y (toward the little
  finger).

Geoms are named ``"<group>/<part>"``; the group is what ``SimModel.distances``
takes. Every segment's mass sits at its centre of mass from ``BodyDims``.
Inertias are rough solid shapes: nothing here simulates dynamics, so they
never reach a result.
"""

from __future__ import annotations

import mujoco
import numpy as np

from easybite.condition import Settings
from easybite.hand import HandShape, palm_mesh
from easybite.person import BodyDims

SKIN = (0.87, 0.71, 0.60, 1.0)
CLOTHES = (0.35, 0.45, 0.60, 1.0)

_HINGE = mujoco.mjtJoint.mjJNT_HINGE
_CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
_SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
_MESH = mujoco.mjtGeom.mjGEOM_MESH


def _cylinder_inertia(mass: float, radius: float, length: float) -> list[float]:
    """Solid cylinder along z."""
    across = mass * (3 * radius**2 + length**2) / 12
    return [across, across, mass * radius**2 / 2]


def _box_inertia(mass: float, size: np.ndarray) -> list[float]:
    a, b, c = size
    return [mass * (b**2 + c**2) / 12, mass * (a**2 + c**2) / 12, mass * (a**2 + b**2) / 12]


def set_inertial(body: mujoco.MjsBody, mass: float, com, inertia) -> None:
    body.explicitinertial = True
    body.mass = mass
    body.ipos = list(map(float, com))
    body.inertia = list(map(float, inertia))


def _joint(body: mujoco.MjsBody, name: str, axis, settings: Settings) -> None:
    s = settings.joints[name]
    joint = body.add_joint(name=name, type=_HINGE, axis=axis, range=[s.lo, s.hi])
    # MuJoCo refuses a limited joint whose range has zero width. A locked
    # joint keeps its range here and is held at it by SimModel.lo == hi.
    joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE if s.lo < s.hi else mujoco.mjtLimited.mjLIMITED_FALSE


def _capsule(body: mujoco.MjsBody, name: str, p0, p1, radius: float, rgba) -> None:
    body.add_geom(name=name, type=_CAPSULE, fromto=[*map(float, p0), *map(float, p1)],
                  size=[radius, 0, 0], rgba=rgba)


def add_body(spec: mujoco.MjSpec, dims: BodyDims, settings: Settings, hand: HandShape,
             seat_height_m: float) -> None:
    """Add the trunk, head, right arm and hand to ``spec``'s world body.

    Sets ``spec``'s compiler to read angles in radians, the unit of ``settings``.
    """
    spec.compiler.degree = False
    TL, UA, FA = dims.trunk_length, dims.upper_arm, dims.forearm

    trunk = spec.worldbody.add_body(name="trunk", pos=[0, 0, seat_height_m + dims.hip_above_seat])
    half_width = dims.trunk_side_offset + dims.trunk_half_depth
    set_inertial(trunk, dims.trunk_mass, [0, 0, TL / 2],
                 _box_inertia(dims.trunk_mass, np.array([2 * dims.trunk_half_depth, 2 * half_width, TL])))
    _joint(trunk, "trunk_lean_forward", [0, 1, 0], settings)
    _joint(trunk, "trunk_lean_side", [1, 0, 0], settings)
    _joint(trunk, "trunk_twist", [0, 0, 1], settings)
    for part, y in (("middle", 0.0), ("left", dims.trunk_side_offset), ("right", -dims.trunk_side_offset)):
        # The segment stops one radius short of the shoulder line, so the
        # capsule's dome tops out at the shoulder line and clears the head.
        _capsule(trunk, f"trunk/{part}", [0, y, 0], [0, y, TL - dims.trunk_half_depth],
                 dims.trunk_half_depth, CLOTHES)

    # The head comes before the arm so the joints are numbered in JOINTS order.
    head = trunk.add_body(name="head", pos=[0, 0, TL])
    centre = [dims.head_centre_forward, 0, dims.head_centre_up]
    set_inertial(head, dims.head_mass, centre, [0.4 * dims.head_mass * dims.head_radius**2] * 3)
    _joint(head, "neck_bend", [0, 1, 0], settings)
    head.add_geom(name="head/head", type=_SPHERE, pos=centre, size=[dims.head_radius, 0, 0], rgba=SKIN)
    head.add_site(name="mouth", pos=[dims.mouth_forward, 0, dims.mouth_up])

    upper = trunk.add_body(name="upper_arm", pos=[0, -dims.shoulder_half_width, TL])
    set_inertial(upper, dims.upper_arm_mass, [0, 0, -dims.upper_arm_com * UA],
                 _cylinder_inertia(dims.upper_arm_mass, dims.upper_arm_radius, UA))
    _joint(upper, "shoulder_plane", [0, 0, 1], settings)
    _joint(upper, "shoulder_lift", [-1, 0, 0], settings)
    _joint(upper, "shoulder_rotation", [0, 0, 1], settings)
    _capsule(upper, "upper_arm/upper_arm", [0, 0, 0], [0, 0, -UA], dims.upper_arm_radius, CLOTHES)
    upper.add_site(name="shoulder")

    forearm = upper.add_body(name="forearm", pos=[0, 0, -UA])
    set_inertial(forearm, dims.forearm_mass, [0, 0, -dims.forearm_com * FA],
                 _cylinder_inertia(dims.forearm_mass, dims.forearm_radius, FA))
    _joint(forearm, "elbow_bend", [0, -1, 0], settings)
    _joint(forearm, "forearm_rotation", [0, 0, 1], settings)
    # The capsule's rounded end reaches the wrist centre and no further, so
    # the forearm does not swell over the heel of the palm.
    _capsule(forearm, "forearm/forearm", [0, 0, 0], [0, 0, -(FA - dims.forearm_radius)],
             dims.forearm_radius, SKIN)
    forearm.add_site(name="elbow")

    # Hand frame = palm frame axes, origin at the wrist. Columns in the
    # forearm frame: fingers along the forearm (−z), out of the palm +y, thumb +x.
    to_hand = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]]).astype(float)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, to_hand.flatten())
    hand_body = forearm.add_body(name="hand", pos=[0, 0, -FA], quat=quat)
    palm_origin = -np.asarray(hand.wrist_in_palm)       # palm frame origin in the hand frame
    extent = np.ptp(hand.palm_spheres, axis=0) + 2 * hand.palm_sphere_radius
    set_inertial(hand_body, dims.hand_mass, hand.com_in_palm + palm_origin, _box_inertia(dims.hand_mass, extent))
    _joint(hand_body, "wrist_bend", [0, 0, 1], settings)
    _joint(hand_body, "wrist_side", [0, 1, 0], settings)
    palm = palm_mesh(hand)
    spec.add_mesh(name="palm", uservert=palm.vertices.flatten().tolist(), userface=palm.faces.flatten().tolist())
    hand_body.add_geom(name="hand/palm", type=_MESH, meshname="palm", pos=palm_origin, rgba=SKIN)
    for c in hand.capsules:
        _capsule(hand_body, f"hand/{c.name}", c.p0 + palm_origin, c.p1 + palm_origin, c.radius, SKIN)
    hand_body.add_site(name="wrist")
    hand_body.add_site(name="palm", pos=palm_origin)
