"""The hand as a rounded palm slab and capsules, in a fixed finger posture.

Everything is in the **palm frame** (see ``pose.py``), in metres: origin at
the centre of the palm on the skin; x toward the fingers; y out of the palm;
z toward the thumb.

**Palm.** A slab from x = −palm_length/2 to +palm_length/2, z = ±palm_breadth/2
and y from −palm_thickness to 0, so the palm skin is the plane y = 0. Its
edges are rounded with the finger radius: it is the convex hull of eight
spheres set in from the slab's corners. The wrist joint centre is at
``(−palm_length/2, −palm_thickness/2, 0)``.

**Fingers.** Each finger is three capsules (proximal, middle, distal) along
its axis, starting at the far edge of the palm at mid-thickness. The four
fingers are ``finger_spacing`` apart about z = 0, the index on the +z side.
MCP, PIP and DIP angles bend each segment further toward +y (out of the palm).

**Thumb.** Three capsules (metacarpal, proximal, distal) starting on the +z
edge of the palm, ``thumb_base_distal`` from the wrist end, at mid-thickness.
At zero angles the thumb points along +x, alongside the index finger.
Abduction swings it toward +z (away from the fingers, in the palm's plane);
flexion, then the MCP and IP angles, bend it toward +y (across the palm).

**Centre of mass.** ``body.hand_com`` of the hand length from the wrist, along
x, at mid-thickness; it does not change with the posture.

A posture is a name from ``[hand.postures]`` in the defaults, or a mapping
in one of two forms. The shared form has ``fingers`` (MCP, PIP, DIP in
degrees, the same for all four fingers) and ``thumb`` (abduction, flexion,
MCP, IP in degrees). The per-finger form has ``index``, ``middle``, ``ring``
and ``little`` (each MCP, PIP, DIP in degrees, from −45 to 135) and
``thumb``. Each entry is a list of numbers or a ``Sourced`` holding a tuple.
A table with four equal fingers gives the same hand as the shared form.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import trimesh

from easybite.values import ConfigError, Sourced, number

FINGERS: tuple[str, ...] = ("index", "middle", "ring", "little")
FINGER_SEGMENTS: tuple[str, ...] = ("proximal", "middle", "distal")
THUMB_SEGMENTS: tuple[str, ...] = ("metacarpal", "proximal", "distal")
_POSTURE_LENGTHS = {"fingers": 3, "thumb": 4, **{finger: 3 for finger in FINGERS}}
# The range of each finger angle in the per-finger form, in degrees; the shared form and the thumb have none.
FINGER_ANGLE_RANGE_DEG = (-45.0, 135.0)

# Mesh resolution: points around a sphere's equator (a multiple of 4 so the
# hull reaches the slab's faces exactly) and capsule sections.
_SPHERE_SEGMENTS = 24
_SPHERE_RINGS = 12
_CAPSULE_COUNT = [24, 24]


@dataclass(frozen=True)
class HandCapsule:
    name: str
    p0: np.ndarray        # (3,) palm frame, metres; the end nearer the palm
    p1: np.ndarray        # (3,) the far end
    radius: float


@dataclass(frozen=True)
class HandShape:
    palm_spheres: np.ndarray       # (8, 3) centres whose rounded hull is the palm slab
    palm_sphere_radius: float
    capsules: list[HandCapsule]    # 4 fingers x 3 segments, thumb x 3
    wrist_in_palm: np.ndarray      # (3,) wrist joint centre in the palm frame
    com_in_palm: np.ndarray        # (3,) hand centre of mass in the palm frame


def _readonly(a) -> np.ndarray:
    a = np.array(a, dtype=float)
    a.setflags(write=False)
    return a


def _angles(raw: object, key: str) -> tuple[float, ...]:
    where = f"hand_posture.{key}"
    if isinstance(raw, Sourced):
        raw = raw.value
    if not isinstance(raw, (list, tuple)):
        raise ConfigError(f"{where}: must be a list of {_POSTURE_LENGTHS[key]} angles in degrees, got {raw!r}")
    if len(raw) != _POSTURE_LENGTHS[key]:
        raise ConfigError(f"{where}: expected {_POSTURE_LENGTHS[key]} angles in degrees, got {len(raw)}: {raw!r}")
    out = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x):
            raise ConfigError(f"{where}: each angle must be a finite number, got {x!r}")
        out.append(float(x))
    return tuple(out)


def is_per_finger(table: Mapping) -> bool:
    """Whether a posture table names the fingers one by one (any of ``FINGERS`` as a key)."""
    return any(finger in table for finger in FINGERS)


def _finger_angles(raw: object, finger: str) -> tuple[float, float, float]:
    angles = _angles(raw, finger)
    lo, hi = FINGER_ANGLE_RANGE_DEG
    for x in angles:
        if not lo <= x <= hi:
            raise ConfigError(f"hand_posture.{finger}: each angle must be from {lo:g} to {hi:g} degrees, got {x:g}")
    return angles


def _posture(posture: object, defaults: Mapping) -> tuple[dict[str, tuple[float, float, float]],
                                                          tuple[float, float, float, float]]:
    """({finger: (MCP, PIP, DIP)} over ``FINGERS``; thumb abduction, flexion, MCP, IP), in degrees."""
    if isinstance(posture, str):
        named = defaults["hand"]["postures"]
        if posture not in named:
            raise ConfigError(f"hand_posture: unknown posture {posture!r}; postures are {', '.join(named)}")
        table = named[posture]
    elif isinstance(posture, Mapping):
        table = posture
    else:
        raise ConfigError(f"hand_posture: must be a posture name or a table, got {posture!r}")
    if not is_per_finger(table):
        extra = set(table) - {"fingers", "thumb"}
        if extra:
            raise ConfigError(f"hand_posture: unknown keys {sorted(extra)}; expected fingers and thumb, "
                              f"or {', '.join(FINGERS)} and thumb")
        for key in ("fingers", "thumb"):
            if key not in table:
                raise ConfigError(f"hand_posture: missing {key}")
        shared = _angles(table["fingers"], "fingers")
        return {finger: shared for finger in FINGERS}, _angles(table["thumb"], "thumb")
    if "fingers" in table:
        raise ConfigError("hand_posture: give either fingers or the four fingers by name, not both")
    extra = set(table) - {*FINGERS, "thumb"}
    if extra:
        raise ConfigError(f"hand_posture: unknown keys {sorted(extra)}; expected {', '.join(FINGERS)} and thumb")
    for key in (*FINGERS, "thumb"):
        if key not in table:
            raise ConfigError(f"hand_posture.{key}: missing")
    return {finger: _finger_angles(table[finger], finger) for finger in FINGERS}, _angles(table["thumb"], "thumb")


def _chain(prefix: str, names, start: np.ndarray, axis: np.ndarray, lengths, bends, radius: float):
    """Capsules along ``axis`` from ``start``, each bent by its cumulative angle toward +y."""
    y = np.array([0.0, 1.0, 0.0])
    capsules = []
    p0 = start
    bend = 0.0
    for name, length, angle in zip(names, lengths, bends):
        bend += math.radians(angle)
        p1 = p0 + length * (math.cos(bend) * axis + math.sin(bend) * y)
        capsules.append(HandCapsule(f"{prefix}_{name}", _readonly(p0), _readonly(p1), radius))
        p0 = p1
    return capsules


def _segment_fractions(hand_table: Mapping, key: str, expected: int) -> tuple[float, ...]:
    entry = hand_table.get(key)
    if not isinstance(entry, Sourced) or not isinstance(entry.value, tuple) or len(entry.value) != expected:
        raise ConfigError(f"hand.{key}: expected {expected} positive numbers")
    out = []
    for raw in entry.value:
        if isinstance(raw, bool) or not isinstance(raw, numbers.Real) or not math.isfinite(raw) or raw <= 0:
            raise ConfigError(f"hand.{key}: segment fractions must be positive finite numbers, got {entry.value!r}")
        out.append(float(raw))
    return tuple(out)


def hand_shape(hand_length_m: float, posture: str | Mapping, defaults: dict) -> HandShape:
    """The hand of a person with this hand length, in the given finger posture."""
    if (isinstance(hand_length_m, bool) or not isinstance(hand_length_m, numbers.Real)
            or not math.isfinite(hand_length_m) or hand_length_m <= 0):
        raise ConfigError(f"hand length must be a positive number of metres, got {hand_length_m!r}")
    per_finger, thumb = _posture(posture, defaults)
    h = defaults.get("hand")
    if not isinstance(h, Mapping):
        raise ConfigError("hand: missing section")
    HL = float(hand_length_m)
    length = number(defaults, "hand", "palm_length", least="positive") * HL
    breadth = number(defaults, "hand", "palm_breadth", least="positive") * HL
    thickness = number(defaults, "hand", "palm_thickness", least="positive") * HL
    radius = number(defaults, "hand", "finger_radius", least="positive") * HL
    spacing = number(defaults, "hand", "finger_spacing", least="positive") * HL
    thumb_distal = number(defaults, "hand", "thumb_base_distal", least="zero") * HL
    hand_com = number(defaults, "body", "hand_com", least="zero")
    if hand_com > 1.0:
        raise ConfigError(f"body.hand_com must be at most 1, got {hand_com:g}")
    if length <= 2 * radius:
        raise ConfigError("hand.palm_length must be greater than twice hand.finger_radius")
    if breadth <= 2 * radius:
        raise ConfigError("hand.palm_breadth must be greater than twice hand.finger_radius")
    if thickness <= 2 * radius:
        raise ConfigError("hand.palm_thickness must be greater than twice hand.finger_radius")

    sx, sz = length / 2 - radius, breadth / 2 - radius
    spheres = [(x, y, z) for x in (-sx, sx) for y in (-thickness + radius, -radius) for z in (-sz, sz)]

    mid = -thickness / 2
    x_axis = np.array([1.0, 0.0, 0.0])
    capsules: list[HandCapsule] = []
    for i, finger in enumerate(FINGERS):
        base = np.array([length / 2, mid, (1.5 - i) * spacing])
        lengths = [f * HL for f in _segment_fractions(h, finger, len(FINGER_SEGMENTS))]
        capsules += _chain(finger, FINGER_SEGMENTS, base, x_axis, lengths, per_finger[finger], radius)

    abduction, flexion, mcp, ip = thumb
    a = math.radians(abduction)
    thumb_axis = np.array([math.cos(a), 0.0, math.sin(a)])
    thumb_base = np.array([-length / 2 + thumb_distal, mid, breadth / 2])
    thumb_lengths = [f * HL for f in _segment_fractions(h, "thumb", len(THUMB_SEGMENTS))]
    capsules += _chain("thumb", THUMB_SEGMENTS, thumb_base, thumb_axis, thumb_lengths, (flexion, mcp, ip), radius)

    wrist = np.array([-length / 2, mid, 0.0])
    com = wrist + np.array([hand_com * HL, 0.0, 0.0])
    return HandShape(palm_spheres=_readonly(spheres), palm_sphere_radius=radius, capsules=capsules,
                     wrist_in_palm=_readonly(wrist), com_in_palm=_readonly(com))


def _sphere_points(radius: float) -> np.ndarray:
    """Points on a sphere about the origin, poles on ±y, including the six axis extremes."""
    pts = [(0.0, radius, 0.0), (0.0, -radius, 0.0)]
    for i in range(1, _SPHERE_RINGS):
        polar = math.pi * i / _SPHERE_RINGS
        ring_y, ring_r = radius * math.cos(polar), radius * math.sin(polar)
        for j in range(_SPHERE_SEGMENTS):
            t = 2 * math.pi * j / _SPHERE_SEGMENTS
            pts.append((ring_r * math.cos(t), ring_y, ring_r * math.sin(t)))
    return np.array(pts)


def palm_mesh(shape: HandShape) -> trimesh.Trimesh:
    """The rounded palm slab as one closed convex mesh, palm frame, metres."""
    ball = _sphere_points(shape.palm_sphere_radius)
    points = np.concatenate([c + ball for c in shape.palm_spheres])
    return trimesh.convex.convex_hull(points)


def _capsule_mesh(c: HandCapsule) -> trimesh.Trimesh:
    axis = c.p1 - c.p0
    height = float(np.linalg.norm(axis))
    T = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis / height)
    T[:3, 3] = (c.p0 + c.p1) / 2
    return trimesh.creation.capsule(height=height, radius=c.radius, count=_CAPSULE_COUNT, transform=T)


def hand_mesh(shape: HandShape) -> trimesh.Trimesh:
    """The palm and every capsule joined into one closed mesh, palm frame, metres."""
    parts = [palm_mesh(shape)] + [_capsule_mesh(c) for c in shape.capsules]
    return trimesh.boolean.union(parts, engine="manifold")
