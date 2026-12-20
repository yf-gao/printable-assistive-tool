"""What tracking a clip gives: the tracker's landmarks, the retargeted movement, the bite, and the track.

A ``RawTrack`` is the tracker's output on the clip's frames: named landmark
positions in the camera's frame and at the tracker's scale (metres of its
fitted body), NaN on frames without a person. A ``Retarget`` is the movement
as easybite's 11 joint angles (radians) on an even time grid. A ``Bite`` is
what the movement says about the bite: its two instants and their windows,
the food point, the scoop point and the table plane (metres), and the
clip's finger posture (degrees). A ``Track`` is all of it, as one track
file holds it (``io.py``). Times are seconds from the clip's start.

These are plain data: no tracker, PyTorch or OpenCV is imported here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from easybite.hand import FINGERS

SIDES: tuple[str, ...] = ("right", "left")
# The points along each finger, from the knuckle to the tip, and along the thumb, from its base to its tip.
FINGER_POINTS: tuple[str, ...] = ("mcp", "pip", "dip", "tip")
THUMB_POINTS: tuple[str, ...] = ("cmc", "mcp", "ip", "tip")
# Landmarks on the body's midline and the two shoulders.
BODY_LANDMARKS: tuple[str, ...] = ("spine_base", "spine_top", "neck", "head", "mouth", "shoulder_right",
                                   "shoulder_left")
# Landmarks of one arm and hand; each is named with its side, as "wrist_right" or "thumb_tip_left".
ARM_LANDMARKS: tuple[str, ...] = ("elbow", "wrist", *[f"{f}_{p}" for f in FINGERS for p in FINGER_POINTS],
                                  *[f"thumb_{p}" for p in THUMB_POINTS])
# Every landmark: 7 on the body and 22 on each arm.
LANDMARKS: tuple[str, ...] = BODY_LANDMARKS + tuple(f"{name}_{side}" for side in SIDES for name in ARM_LANDMARKS)


@dataclass(frozen=True, eq=False)
class RawTrack:
    times_s: np.ndarray            # (T,) seconds from the clip's start
    detected: np.ndarray           # (T,) bool
    joints: dict[str, np.ndarray]  # LANDMARKS -> (T, 3), camera frame, tracker's scale; NaN where not detected
    stature_m: float               # the standing height of the tracker's fitted body
    camera_drift_deg: dict[str, float] | None      # {"roll", "tilt", "pan"}; None when not measured
    metadata: dict                 # backend, backbone, revision, source_fps, duration_s, sample_fps, coverage, device, filename


@dataclass(frozen=True, eq=False)
class Retarget:
    times_s: np.ndarray            # (N,) even grid at [video] retarget_fps, from the first to the last detected frame
    Q: np.ndarray                  # (N, 11) radians, smoothed
    finger_deg: dict[str, np.ndarray]   # on the raw frames: FINGERS -> (T, 3), "thumb" -> (T, 4); NaN where not detected
    error_series: dict[str, np.ndarray] # (N,) each: "palm_orientation_deg", "wrist_to_mouth_mm", "trunk_deg", "upper_arm_deg", "forearm_deg"
    observed_range_deg: dict[str, tuple[float, float]]   # JOINTS -> (min, max)
    trimmed_s: tuple[float, float] # time dropped before the first and after the last detected frame
    jump_frames: int               # frames left out because the hand jumped between them (a tracking fault)


@dataclass(frozen=True, eq=False)
class Bite:
    mouth_time_s: float            # the instant the wrist comes closest to the mouth
    load_time_s: float             # the instant the food point is lowest before the mouth window
    mouth_window_s: tuple[float, float]   # (start, end) around the mouth instant
    load_window_s: tuple[float, float]    # (start, end) around the load instant
    phases: tuple[str, ...]        # (N,): "load" up to the end of the load window, then "carry", "mouth", "return"
    food_point_palm_m: np.ndarray  # (3,) palm frame
    scoop_point_m: np.ndarray      # (3,) world
    table_height_m: float          # world z of the table plane: just under the lowest the food, palm or forearm went
    edge_distance_m: float         # the table edge's distance in front of the trunk: level 1's default
    hand_posture: dict[str, list[float]]     # per-finger table from the carry, degrees
    posture_spread_deg: dict[str, list[float]]   # the spread of each of those angles over the carry
    warnings: tuple[str, ...]      # sentences for the user about the clip and the bite


@dataclass(frozen=True, eq=False)
class Track:
    height_cm: float               # the person's height, as the user gave it
    arm: str                       # the eating arm: one of SIDES
    camera_pitch_deg: float        # the camera's tilt down from level
    camera_pitch_from: Literal["person", "typed"]   # measured from the person in the clip, or typed by the user
    raw: RawTrack
    body: dict[str, float]         # the [body] fractions the model is built with, beyond the defaults
    body_fell_back: tuple[str, ...]   # [body] keys whose clip value was refused for the height-based one
    body_typed: tuple[str, ...]    # keys the user set with `track --set`
    retarget: Retarget
    bite: Bite
