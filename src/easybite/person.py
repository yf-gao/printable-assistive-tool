"""The person and their body dimensions, computed from height and weight.

Lengths are the ``[body]`` fractions of ``defaults.toml`` times stature;
masses are the ``[body]`` mass fractions times body weight. Internal units
are metres and kilograms; the person is described in centimetres and
kilograms, as the field names say.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from easybite.values import ConfigError, Sourced

HEIGHT_RANGE_CM = (100.0, 220.0)
WEIGHT_RANGE_KG = (20.0, 200.0)
ARMS = ("right", "left")

# [body] fractions multiplied by stature (metres).
_LENGTHS = (
    "hip_above_seat", "trunk_length", "shoulder_half_width",
    "upper_arm", "forearm", "hand_length", "trunk_half_depth", "trunk_side_offset",
    "head_radius", "head_centre_up", "head_centre_forward",
    "mouth_up", "mouth_forward", "upper_arm_radius", "forearm_radius",
)
# [body] fractions multiplied by body weight (kilograms).
_MASSES = ("trunk_mass", "head_mass", "upper_arm_mass", "forearm_mass", "hand_mass")
# [body] fractions of segment length, copied unchanged.
_COMS = ("upper_arm_com", "forearm_com", "hand_com")


@dataclass(frozen=True)
class Person:
    height_cm: float = 170.0
    weight_kg: float = 65.0
    arm: Literal["right", "left"] = "right"


@dataclass(frozen=True)
class BodyDims:
    # lengths in metres, each the [body] fraction times stature
    hip_above_seat: float
    trunk_length: float
    shoulder_half_width: float
    upper_arm: float
    forearm: float
    hand_length: float
    trunk_half_depth: float
    trunk_side_offset: float  # sideways offset of the trunk's two side capsules
    head_radius: float
    head_centre_up: float
    head_centre_forward: float
    mouth_up: float
    mouth_forward: float
    upper_arm_radius: float
    forearm_radius: float
    # masses in kilograms, each the [body] fraction times body weight
    trunk_mass: float
    head_mass: float
    upper_arm_mass: float
    forearm_mass: float
    hand_mass: float
    # centre of mass as a fraction of segment length from the near end, copied unchanged
    upper_arm_com: float
    forearm_com: float
    hand_com: float


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check(person: Person) -> None:
    h, w = person.height_cm, person.weight_kg
    lo, hi = HEIGHT_RANGE_CM
    if not _is_number(h) or not lo <= h <= hi:
        msg = f"height_cm must be between {lo:g} and {hi:g}, got {h!r}"
        if _is_number(h) and 0 < h < 3:
            msg += f"; give the height in centimetres ({h * 100:g}, not {h:g})"
        raise ConfigError(msg)
    lo, hi = WEIGHT_RANGE_KG
    if not _is_number(w) or not lo <= w <= hi:
        raise ConfigError(f"weight_kg must be between {lo:g} and {hi:g}, got {w!r}")
    if person.arm not in ARMS:
        raise ConfigError(f"arm must be 'right' or 'left', got {person.arm!r}")


def _fraction(body: dict, key: str) -> float:
    entry = body.get(key)
    if not isinstance(entry, Sourced) or isinstance(entry.value, tuple):
        raise ConfigError(f"body.{key}: missing or not a single number")
    return entry.value


def body_dims(person: Person, defaults: dict) -> BodyDims:
    """Segment lengths, masses and centres of mass for ``person``.

    Raises ``ConfigError`` if height, weight or arm is out of range.
    """
    _check(person)
    body = defaults.get("body")
    if not isinstance(body, dict):
        raise ConfigError("body: missing section")
    stature_m = person.height_cm / 100.0
    values = {k: _fraction(body, k) * stature_m for k in _LENGTHS}
    values |= {k: _fraction(body, k) * person.weight_kg for k in _MASSES}
    values |= {k: _fraction(body, k) for k in _COMS}
    return BodyDims(**values)
