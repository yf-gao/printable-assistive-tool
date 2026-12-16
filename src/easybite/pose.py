"""The six pose numbers that place the utensil relative to the palm.

**Palm frame:** origin at the centre of the palm on the skin; x toward the
fingers; y out of the palm; z toward the thumb (right-handed for a right hand).

**Utensil frame:** origin at the handle seat; x along the handle toward the
working end; z the utensil's up side; y = z × x (see ``utensil.py``).

A pose gives the utensil frame in the palm frame. At the zero pose the
handle points toward the thumb and the utensil's up side faces the back of
the hand: ``R0`` has columns ``(0, 0, 1)``, ``(−1, 0, 0)``, ``(0, −1, 0)``.
Then ``R = R0 · Rz(−swing) · Ry(−tilt_up) · Rx(roll)``, each a right-handed
rotation about the utensil's own axis, and the translation is
``(toward_fingers, out_of_palm, toward_thumb)``. Offsets are in millimetres
and angles in degrees, as the field names say; ``pose_matrix`` returns metres.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, fields, replace

import numpy as np

from easybite.values import ConfigError

_R0 = np.array([[0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0]])
# Below this cos(tilt), the swing and roll axes line up and roll is set to zero.
_GIMBAL_EPS = 1e-9


@dataclass(frozen=True)
class Pose:
    toward_fingers_mm: float
    out_of_palm_mm: float
    toward_thumb_mm: float
    swing_toward_fingers_deg: float
    tilt_up_deg: float
    roll_deg: float

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
                raise ConfigError(f"pose {f.name}: must be a finite number, got {value!r}")


POSE_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(Pose))


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose_matrix(pose: Pose) -> np.ndarray:
    """4x4 transform of the utensil frame expressed in the palm frame, in metres."""
    T = np.eye(4)
    T[:3, :3] = (_R0
                 @ _rz(-math.radians(pose.swing_toward_fingers_deg))
                 @ _ry(-math.radians(pose.tilt_up_deg))
                 @ _rx(math.radians(pose.roll_deg)))
    T[:3, 3] = np.array([pose.toward_fingers_mm, pose.out_of_palm_mm, pose.toward_thumb_mm]) / 1000.0
    return T


def pose_from_matrix(T: np.ndarray) -> Pose:
    """The pose whose ``pose_matrix`` is ``T``.

    Tilt is returned within ±90°. At exactly ±90° tilt, swing and roll turn
    about the same axis; roll is then reported as zero.
    """
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ConfigError(f"pose matrix must be 4x4, got shape {T.shape}")
    M = _R0.T @ T[:3, :3]   # = Rz(a) · Ry(b) · Rx(c), a = −swing, b = −tilt_up, c = roll
    b = math.asin(max(-1.0, min(1.0, -M[2, 0])))
    if math.cos(b) > _GIMBAL_EPS:
        a = math.atan2(M[1, 0], M[0, 0])
        c = math.atan2(M[2, 1], M[2, 2])
    else:
        a = math.atan2(-M[0, 1], M[1, 1])
        c = 0.0
    x, y, z = (float(v) * 1000.0 for v in T[:3, 3])
    return Pose(x, y, z, math.degrees(-a), math.degrees(-b), math.degrees(c))


def shifted(pose: Pose, field: str, delta: float) -> Pose:
    """``pose`` with ``delta`` added to one field (millimetres or degrees, as it is named)."""
    if field not in POSE_FIELDS:
        raise ConfigError(f"unknown pose field {field!r}; expected one of {', '.join(POSE_FIELDS)}")
    return replace(pose, **{field: getattr(pose, field) + delta})
