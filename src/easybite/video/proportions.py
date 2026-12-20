"""The person's body proportions, and their trunk and head frames, from the tracker's landmarks.

``body_fractions`` turns the tracked skeleton into ``[body]`` fractions of
stature (spec 5.4): each the median over detected frames of a length from
the landmarks, divided by ``RawTrack.stature_m``, so the typed height sets
the size and the clip sets the shape. The eating arm is the right one (a
left arm is mirrored elsewhere):

- ``upper_arm``: shoulder to elbow; ``forearm``: elbow to wrist;
- ``shoulder_half_width``: half the distance between the shoulders;
- ``hand_length``: wrist to the middle finger's ``mcp`` plus its three
  segments, divided by ``[hand] palm_length`` plus the sum of
  ``[hand] middle``, the same path in ``hand.py``;
- ``mouth_forward``, ``mouth_up``: the x and z of the mouth from the
  shoulders' midpoint, in the head's frame.

A segment length (``upper_arm``, ``forearm``, ``shoulder_half_width``,
``hand_length``) farther than ``[video] proportion_max_change`` (relative)
from its ``[body]`` default falls back to it and is named. The mouth's
position (``mouth_up``, ``mouth_forward``) is a small offset whose default
is itself an estimate, and the clip's value is the one consistent with the
head's nod the fit uses: it falls back only when it is farther than
``[video] mouth_max_shift`` of stature from the default. A value the clip
does not give (not finite) always falls back. A typed fraction replaces the
clip's last and is never a fallback.

``head_follows_mouth`` adds the head's centre (``head_centre_forward``,
``head_centre_up``): each its default moved by as much as the final mouth
fraction differs from its own default, so the head's sphere keeps the mouth
just outside it, as in level 1's default model. These two are derived, not
measured: they cannot be typed and are never fallbacks.

``trunk_frames`` and ``head_frames`` are in the world frame (x forward, y
to the person's left, z up), through the rotation ``R`` of
``camera.world_rotation``: each a (T, 3, 3) array whose columns are the
frame's x, y and z axes, NaN on frames without a person.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

import numpy as np

from easybite.values import ConfigError, number
from easybite.video.types import RawTrack

BODY_KEYS: tuple[str, ...] = ("upper_arm", "forearm", "shoulder_half_width", "hand_length", "mouth_up",
                              "mouth_forward")
# The keys of the mouth's position, held to an absolute limit; the others are segment lengths, held to a relative one.
_MOUTH_KEYS: tuple[str, ...] = ("mouth_up", "mouth_forward")
# The head's centre, which follows the mouth: level 1 puts the mouth just outside the head's sphere, and a mouth
# taken from the clip with the sphere left at its default would lie inside it, so that anything at the mouth
# would hit the head. Derived from the mouth, never measured, typed or a fallback.
HEAD_KEYS: tuple[str, ...] = ("head_centre_forward", "head_centre_up")
_HEAD_FOLLOWS = dict(zip(HEAD_KEYS, ("mouth_forward", "mouth_up")))
# The landmarks along the hand's length: the wrist, then the middle finger from its knuckle to its tip.
_HAND_PATH = ("wrist_right", "middle_mcp_right", "middle_pip_right", "middle_dip_right", "middle_tip_right")


def _world(raw: RawTrack, R: np.ndarray, name: str) -> np.ndarray:
    """A landmark (T, 3) turned into the world's axes (still the tracker's scale and origin), NaN where not detected."""
    points = np.asarray(raw.joints[name], dtype=float) @ np.asarray(R, dtype=float).T
    return np.where(np.asarray(raw.detected, dtype=bool)[:, None], points, np.nan)


def _unit(v: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _frames(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Frames with the unit ``y`` and ``z`` made perpendicular to it, x = y × z: (T, 3, 3), columns x, y, z."""
    z = _unit(z - np.sum(z * y, axis=-1, keepdims=True) * y)
    return np.stack([np.cross(y, z), y, z], axis=-1)


def trunk_frames(raw: RawTrack, R: np.ndarray) -> np.ndarray:
    """The trunk's frame at each frame: z up the spine, y the right shoulder to the left made perpendicular to z."""
    z = _unit(_world(raw, R, "spine_top") - _world(raw, R, "spine_base"))
    across = _world(raw, R, "shoulder_left") - _world(raw, R, "shoulder_right")
    y = _unit(across - np.sum(across * z, axis=-1, keepdims=True) * z)
    return np.stack([np.cross(y, z), y, z], axis=-1)


def head_frames(raw: RawTrack, R: np.ndarray) -> np.ndarray:
    """The head's frame at each frame: y the trunk's, z along the neck to the head made perpendicular to y."""
    y = trunk_frames(raw, R)[:, :, 1]
    return _frames(y, _world(raw, R, "head") - _world(raw, R, "neck"))


def _median(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else math.nan


def _distance(raw: RawTrack, a: str, b: str) -> np.ndarray:
    points = np.where(np.asarray(raw.detected, dtype=bool)[:, None], raw.joints[b] - raw.joints[a], np.nan)
    return np.linalg.norm(points, axis=1)


def _measured(raw: RawTrack, R: np.ndarray, defaults: dict) -> dict[str, float]:
    """Each ``BODY_KEYS`` fraction as the clip gives it; NaN where no frame gives it."""
    stature = float(raw.stature_m)
    hand = defaults["hand"]
    path = number(defaults, "hand", "palm_length", least="positive") + float(np.sum(hand["middle"].value))
    hand_length = sum(_distance(raw, a, b) for a, b in zip(_HAND_PATH, _HAND_PATH[1:])) / path
    mid = (_world(raw, R, "shoulder_right") + _world(raw, R, "shoulder_left")) / 2
    mouth = np.einsum("tji,tj->ti", head_frames(raw, R), _world(raw, R, "mouth") - mid)
    return {"upper_arm": _median(_distance(raw, "shoulder_right", "elbow_right")) / stature,
            "forearm": _median(_distance(raw, "elbow_right", "wrist_right")) / stature,
            "shoulder_half_width": _median(_distance(raw, "shoulder_right", "shoulder_left")) / 2 / stature,
            "hand_length": _median(hand_length) / stature,
            "mouth_up": _median(mouth[:, 2]) / stature,
            "mouth_forward": _median(mouth[:, 0]) / stature}


def _check_typed(typed: Mapping[str, float]) -> None:
    for key, value in typed.items():
        if key not in BODY_KEYS:
            raise ConfigError(f"body.{key} is not measured from the clip; the measured fractions are "
                              f"{', '.join(BODY_KEYS)}.")
        if (isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value)
                or not value > 0):
            raise ConfigError(f"body.{key} must be a positive fraction of stature, got {value!r}.")


def body_fractions(raw: RawTrack, R: np.ndarray, defaults: dict,
                   typed: Mapping[str, float] = {}) -> tuple[dict[str, float], tuple[str, ...]]:
    """The ``[body]`` fractions of ``BODY_KEYS`` from the clip, and the keys whose clip value fell back to the default.

    ``typed`` fractions replace the clip's; a typed key outside ``BODY_KEYS``
    or a value that is not a positive number is a ``ConfigError``.
    """
    _check_typed(typed)
    largest = number(defaults, "video", "proportion_max_change", least="zero")
    mouth_shift = number(defaults, "video", "mouth_max_shift", least="zero")
    fractions: dict[str, float] = {}
    fell_back: list[str] = []
    for key, value in _measured(raw, R, defaults).items():
        default = number(defaults, "body", key, least="positive")
        close = (abs(value - default) <= mouth_shift if key in _MOUTH_KEYS
                 else abs(value / default - 1.0) <= largest)
        if key in typed:
            fractions[key] = float(typed[key])
        elif math.isfinite(value) and close:
            fractions[key] = value
        else:
            fractions[key] = default
            fell_back.append(key)
    return fractions, tuple(fell_back)


def head_follows_mouth(fractions: Mapping[str, float], defaults: dict) -> dict[str, float]:
    """``fractions`` (from ``body_fractions``) with the head's centre moved as the mouth moved from its default.

    Each of ``HEAD_KEYS`` is its ``[body]`` default plus the final mouth
    fraction minus that fraction's default: a mouth that fell back leaves the
    head at its default; a typed mouth moves it.
    """
    out = {key: float(value) for key, value in fractions.items()}
    for head, mouth in _HEAD_FOLLOWS.items():
        moved = out[mouth] - number(defaults, "body", mouth, least="positive")
        out[head] = number(defaults, "body", head, least="positive") + moved
    return out
