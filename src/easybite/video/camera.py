"""Which way is up: the rotation from the camera's frame to the world frame, from a phone held upright.

The camera's frame is x right, y down, z away from the camera; the world
frame is x forward, y to the person's left, z up. ``world_rotation`` finds
one rotation ``R`` per clip, with ``p_world = R @ p_camera`` (spec 5.5):

1. The phone is held upright, so the camera's x axis is horizontal.
2. Take the quarter of detected frames whose spine (``spine_base`` to
   ``spine_top``) is closest to the camera's up, ``(0, −1, 0)``. Their
   median spine direction, with its camera-x part removed, is world z. A
   typed pitch (positive when the camera points down) replaces this step:
   world z is then ``(0, −cos θ, −sin θ)`` in the camera's frame.
3. World y is the median line from the right shoulder to the left of the
   same frames, made perpendicular to z; x completes the frame.

The person's eating arm is taken to be the right one (a left arm is
mirrored elsewhere). A lean to the side, as the camera sees it, is kept; a
lean toward or away from the camera is measured from the person's most
upright moment. Directions only: the tracker's scale does not matter.
"""

from __future__ import annotations

import math

import numpy as np

from easybite.values import ConfigError
from easybite.video.types import RawTrack

# Spec 5.5's definition: world z comes from this share of the detected frames, those whose spine is most upright.
UPRIGHT_SHARE = 0.25
_CAMERA_UP = np.array([0.0, -1.0, 0.0])


def _unit_rows(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _detected(raw: RawTrack) -> np.ndarray:
    detected = np.asarray(raw.detected, dtype=bool)
    names = ("spine_base", "spine_top", "shoulder_right", "shoulder_left")
    detected &= np.all([np.all(np.isfinite(raw.joints[name]), axis=1) for name in names], axis=0)
    if not detected.any():
        raise ConfigError("The clip has no frame where the person's spine and shoulders were found.")
    return detected


def world_rotation(raw: RawTrack, camera_pitch_deg: float | None = None) -> tuple[np.ndarray, float]:
    """The rotation ``R`` (3, 3) with ``p_world = R @ p_camera``, and the camera's pitch down from level in degrees.

    ``camera_pitch_deg`` given replaces the pitch measured from the person
    and is returned as given.
    """
    detected = _detected(raw)
    spine = _unit_rows(raw.joints["spine_top"][detected] - raw.joints["spine_base"][detected])
    count = max(1, math.ceil(UPRIGHT_SHARE * len(spine)))
    upright = np.argsort(-(spine @ _CAMERA_UP), kind="stable")[:count]
    if camera_pitch_deg is None:
        z = np.median(spine[upright], axis=0)
        z[0] = 0.0
        if not np.linalg.norm(z) > 0:
            raise ConfigError("The person's spine points straight at the camera, so which way is up cannot be found.")
        z /= np.linalg.norm(z)
        pitch = math.degrees(math.atan2(-z[2], -z[1]))
    else:
        pitch = float(camera_pitch_deg)
        if not math.isfinite(pitch) or not -90.0 < pitch < 90.0:
            raise ConfigError(f"The camera pitch must be between -90 and 90 degrees, got {camera_pitch_deg!r}.")
        t = math.radians(pitch)
        z = np.array([0.0, -math.cos(t), -math.sin(t)])
    across = raw.joints["shoulder_left"][detected] - raw.joints["shoulder_right"][detected]
    y = np.median(across[upright], axis=0)
    y = y - (y @ z) * z
    if not np.linalg.norm(y) > 0:
        raise ConfigError("The person's shoulders line up with their spine, so which way they face cannot be found.")
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.array([x, y, z]), pitch
