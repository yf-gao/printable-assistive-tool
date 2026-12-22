"""Retargeting: the tracked landmarks turned into the model's 11 joint angles over time, and each finger's angles.

Spec 5.6. The eating arm is the right one: a left-arm clip is first
``mirrored`` (camera x negated, the sides swapped). Landmarks are in the
camera's frame (x right, y down, z away from the camera) at the tracker's
scale; through ``R`` of ``camera.world_rotation`` they are turned into the
world frame (x forward, y to the person's left, z up), and positions are
scaled to the person by typed height over ``RawTrack.stature_m``. Postures
are radians in ``JOINTS`` order; finger angles are degrees.

The palm frame (x toward the fingers, y out of the palm, z toward the thumb)
is built from the wrist and the knuckles; the model's own knuckles are not
centred on its palm's x axis, so the same construction on the model's hand
gives a constant rotation ``C`` and the model's palm frame is
``landmark_frame @ C.T``.

Before the fit, a tracking fault is left out: between consecutive usable
frames, a speed of the wrist relative to the mouth (at the person's scale)
above ``[video] max_hand_speed_m_s`` is a jump, the jumps cut the usable
frames into runs, and every run shorter than ``[video] min_run_s`` is
treated as not detected. When there is a jump and no run is that long, the
clip is refused (``JUMPS_THROUGHOUT``): the rule cannot tell the hand from
the faults. Those frames are then
trimmed at the clip's ends or are a gap inside it, count against the
coverage, and have no finger angles.

Each detected frame is fitted by bounded least squares from the previous
frame's answer, to the palm's orientation, the wrist's position relative to
the mouth, the trunk's orientation and the head's nod, the upper arm's and
the forearm's directions, and a pull toward the previous frame, with the
``[video.fit]`` weights. The bounds are the healthy ranges widened by
``RANGE_ALLOWANCE_DEG``. The fitted frames are put on an even grid at
``[video] retarget_fps`` by a cubic spline and smoothed with a
Savitzky–Golay filter; errors and ranges are measured after smoothing.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from easybite.condition import ANGLE_LIMIT_DEG, JOINTS, RANGE_ALLOWANCE_DEG
from easybite.hand import FINGERS
from easybite.model import SimModel
from easybite.values import ConfigError, number
from easybite.video.proportions import head_frames, trunk_frames
from easybite.video.types import FINGER_POINTS, THUMB_POINTS, RawTrack, Retarget

# The knuckles whose mean sets the palm's x axis, and the two whose line sets its z axis.
_X_KNUCKLES = ("index", "middle", "ring")
_Z_KNUCKLES = ("index", "little")
# The landmarks every fitted frame needs.
_FIT_LANDMARKS = ("spine_base", "spine_top", "neck", "head", "mouth", "shoulder_right", "shoulder_left",
                  "elbow_right", "wrist_right", *[f"{f}_mcp_right" for f in FINGERS])
_SAVGOL_ORDER = 3
JUMPS_THROUGHOUT = ("The tracked hand jumps about throughout the clip ({n} jumps); the tracking cannot be used. Film "
                    "again with the whole arm and hand in view.")
LOST = "The person is lost for {lost:.2f} s at {t:.2f} s; trim the clip with --start and --end."
_NECK = JOINTS.index("neck_bend")


# --- frames and finger angles -------------------------------------------------------------------------------

def mirrored(raw: RawTrack) -> RawTrack:
    """The clip mirrored left to right: camera x negated on every point, ``_right`` and ``_left`` swapped."""
    flip = np.array([-1.0, 1.0, 1.0])

    def swapped(name: str) -> str:
        for a, b in (("_right", "_left"), ("_left", "_right")):
            if name.endswith(a):
                return name.removesuffix(a) + b
        return name

    joints = {swapped(name): np.asarray(points, dtype=float) * flip for name, points in raw.joints.items()}
    return dataclasses.replace(raw, times_s=raw.times_s.copy(), detected=raw.detected.copy(), joints=joints,
                               metadata=dict(raw.metadata))


def _unit(v: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _landmark_frame(wrist: np.ndarray, mcp: dict[str, np.ndarray]) -> np.ndarray:
    """The palm frame the knuckles give, (..., 3, 3), columns x, y, z: x to the knuckles' mean, z little to index."""
    x = _unit(sum(mcp[f] for f in _X_KNUCKLES) / len(_X_KNUCKLES) - wrist)
    across = mcp[_Z_KNUCKLES[0]] - mcp[_Z_KNUCKLES[1]]
    z = _unit(across - np.sum(across * x, axis=-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], axis=-1)


def model_palm_correction(sim: SimModel) -> np.ndarray:
    """``C`` (3, 3): the landmark construction applied to the model's own hand, in its palm frame."""
    proximal = {c.name: c.p0 for c in sim.hand.capsules}
    mcp = {f: np.asarray(proximal[f"{f}_proximal"], dtype=float) for f in FINGERS}
    return _landmark_frame(np.asarray(sim.hand.wrist_in_palm, dtype=float), mcp)


def _world(raw: RawTrack, R: np.ndarray, name: str) -> np.ndarray:
    """A landmark (T, 3) turned into the world's axes (the tracker's scale and origin), NaN where not detected."""
    points = np.asarray(raw.joints[name], dtype=float) @ np.asarray(R, dtype=float).T
    return np.where(np.asarray(raw.detected, dtype=bool)[:, None], points, np.nan)


def palm_frames(raw: RawTrack, R: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(T, 3, 3) the model's palm frame in world at each frame, columns x, y, z; NaN where not detected."""
    mcp = {f: _world(raw, R, f"{f}_mcp_right") for f in FINGERS}
    return _landmark_frame(_world(raw, R, "wrist_right"), mcp) @ np.asarray(C, dtype=float).T


def _turns(segments: list[np.ndarray], start: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Each segment's signed turn toward ``across`` from the one before (the first from ``start``), degrees.

    Everything is in the palm frame, (T, 3); the turns are measured in the plane of ``start`` and ``across``.
    """
    turns, prev = [], start
    for s in segments:
        u = np.stack([np.sum(prev * start, axis=-1), np.sum(prev * across, axis=-1)], axis=-1)
        v = np.stack([np.sum(s * start, axis=-1), np.sum(s * across, axis=-1)], axis=-1)
        turns.append(np.degrees(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], np.sum(u * v, axis=-1))))
        prev = s
    return np.stack(turns, axis=-1)


def finger_angles(raw: RawTrack, R: np.ndarray, C: np.ndarray) -> dict[str, np.ndarray]:
    """Each finger's MCP, PIP and DIP bend (T, 3) and the thumb's abduction, flexion, MCP and IP (T, 4), degrees.

    Measured per frame in the model's palm frame (``palm_frames``); NaN where not detected.
    """
    P = palm_frames(raw, R, C)

    def in_palm(points: tuple[str, ...], prefix: str) -> list[np.ndarray]:
        world = [_world(raw, R, f"{prefix}_{p}_right") for p in points]
        return [np.einsum("tji,tj->ti", P, b - a) for a, b in zip(world, world[1:])]

    T = len(raw.times_s)
    x, y = np.tile([1.0, 0.0, 0.0], (T, 1)), np.tile([0.0, 1.0, 0.0], (T, 1))
    out = {f: _turns(in_palm(FINGER_POINTS, f), x, y) for f in FINGERS}
    thumb = in_palm(THUMB_POINTS, "thumb")
    abduction = np.arctan2(thumb[0][:, 2], thumb[0][:, 0])
    axis = np.stack([np.cos(abduction), np.zeros(T), np.sin(abduction)], axis=-1)
    out["thumb"] = np.column_stack([np.degrees(abduction), _turns(thumb, axis, y)])
    return out


# --- the fit -----------------------------------------------------------------------------------------------

def _rotvec(M: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(M).as_rotvec()


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def fit_bounds(sim: SimModel) -> tuple[np.ndarray, np.ndarray]:
    """The healthy ranges widened by ``RANGE_ALLOWANCE_DEG`` and held within ±``ANGLE_LIMIT_DEG``, radians."""
    allowance, limit = math.radians(RANGE_ALLOWANCE_DEG), math.radians(ANGLE_LIMIT_DEG)
    return np.maximum(sim.lo - allowance, -limit), np.minimum(sim.hi + allowance, limit)


def _detected(raw: RawTrack) -> np.ndarray:
    """Frames with a person and every landmark the fit needs."""
    detected = np.asarray(raw.detected, dtype=bool).copy()
    for name in _FIT_LANDMARKS:
        detected &= np.all(np.isfinite(raw.joints[name]), axis=1)
    return detected


def _checked_span(times: np.ndarray, detected: np.ndarray, defaults: dict) -> tuple[int, int]:
    """The first and last detected frames; too little coverage or too long a gap is a ``ConfigError``."""
    least = number(defaults, "video", "min_detection_coverage", least="zero")
    coverage = float(np.mean(detected)) if len(detected) else 0.0
    if not detected.any() or coverage < least:
        raise ConfigError(f"The person was found in only {100 * coverage:.0f}% of the frames; "
                          f"at least {100 * least:.0f}% are needed.")
    seen = np.flatnonzero(detected)
    longest = number(defaults, "video", "max_gap_s", least="zero")
    for before, after in zip(seen, seen[1:]):
        lost = float(times[after] - times[before + 1])
        if after - before > 1 and lost > longest:
            # rounded up to the hundredth (after the float's own error is rounded off): never shown as the limit
            raise ConfigError(LOST.format(lost=math.ceil(round(lost * 100.0, 6)) / 100.0, t=float(times[before + 1])))
    return int(seen[0]), int(seen[-1])


def _jumps(raw: RawTrack, usable: np.ndarray, times: np.ndarray, height_m: float, defaults: dict) -> np.ndarray:
    """(T,) bool: the usable frames left out because the hand jumped, relative to the mouth, between frames.

    A speed of ``wrist − mouth`` (at the person's scale) above
    ``max_hand_speed_m_s`` between consecutive usable frames cuts them into
    runs; a run shorter than ``min_run_s`` (its span plus one frame interval)
    is left out. A jump with no run that long is ``JUMPS_THROUGHOUT``.
    """
    fastest = number(defaults, "video", "max_hand_speed_m_s", least="positive")
    shortest = number(defaults, "video", "min_run_s", least="zero")
    left_out = np.zeros(len(times), dtype=bool)
    seen = np.flatnonzero(usable)
    if len(seen) < 2:
        return left_out
    hand = (np.asarray(raw.joints["wrist_right"], dtype=float) - np.asarray(raw.joints["mouth"], dtype=float))[seen]
    speed = np.linalg.norm(np.diff(hand, axis=0), axis=1) * (height_m / float(raw.stature_m)) / np.diff(times[seen])
    cuts = np.flatnonzero(speed > fastest)
    if cuts.size == 0:
        return left_out
    runs = np.split(seen, cuts + 1)
    step = float(np.median(np.diff(times)))
    short = [run for run in runs if times[run[-1]] - times[run[0]] + step < shortest]
    if len(runs) > 1 and len(short) == len(runs):
        raise ConfigError(JUMPS_THROUGHOUT.format(n=len(runs) - 1))
    for run in short:
        left_out[run] = True
    return left_out


def _fit_weights(defaults: dict) -> dict[str, float]:
    keys = ("palm_weight", "wrist_mouth_weight", "trunk_weight", "nod_weight", "arm_direction_weight",
            "previous_weight", "first_frame_previous_weight")
    table = {"video.fit": defaults["video"].get("fit")}
    return {key: number(table, "video.fit", key, least="zero") for key in keys}


def _targets(raw: RawTrack, R: np.ndarray, C: np.ndarray, scale: float) -> dict[str, np.ndarray]:
    """Per raw frame: palm and trunk frames (T, 3, 3), wrist-to-mouth (T, 3) m, nod (T,) rad, arm directions."""
    trunk = trunk_frames(raw, R)
    head_z = head_frames(raw, R)[:, :, 2]
    elbow, wrist = _world(raw, R, "elbow_right"), _world(raw, R, "wrist_right")
    return {"palm": palm_frames(raw, R, C), "trunk": trunk,
            "wrist_to_mouth": scale * (_world(raw, R, "mouth") - wrist),
            "nod": np.arctan2(np.sum(head_z * trunk[:, :, 0], axis=-1), np.sum(head_z * trunk[:, :, 2], axis=-1)),
            "upper_arm": _unit(elbow - _world(raw, R, "shoulder_right")), "forearm": _unit(wrist - elbow)}


class _Kinematics:
    """What the fit and the errors read from the model at a posture."""

    def __init__(self, sim: SimModel) -> None:
        self.sim = sim
        self.trunk = sim.model.body("trunk").id

    def at(self, q: np.ndarray) -> dict[str, np.ndarray]:
        sim = self.sim
        sim.set_q(q)
        shoulder, elbow, wrist = sim.site_pos("shoulder"), sim.site_pos("elbow"), sim.site_pos("wrist")
        return {"palm": sim.site_mat("palm"), "trunk": sim.data.xmat[self.trunk].reshape(3, 3).copy(),
                "wrist_to_mouth": sim.site_pos("mouth") - wrist,
                "upper_arm": _unit(elbow - shoulder), "forearm": _unit(wrist - elbow)}


def _fit(kin: _Kinematics, targets: dict[str, np.ndarray], frames: np.ndarray, lo: np.ndarray, hi: np.ndarray,
         weights: dict[str, float], max_evaluations: int) -> np.ndarray:
    """The posture at each of ``frames`` (len, 11), each fitted from the previous answer (the first from neutral)."""
    q_prev = np.clip(kin.sim.neutral_q(), lo, hi)
    out = np.empty((len(frames), len(JOINTS)))
    for k, i in enumerate(frames):
        pull = weights["first_frame_previous_weight" if k == 0 else "previous_weight"]
        t = {key: value[i] for key, value in targets.items()}

        def residual(q, t=t, q_prev=q_prev, pull=pull):
            m = kin.at(q)
            return np.concatenate([
                weights["palm_weight"] * _rotvec(m["palm"].T @ t["palm"]),
                weights["wrist_mouth_weight"] * (m["wrist_to_mouth"] - t["wrist_to_mouth"]),
                weights["trunk_weight"] * _rotvec(m["trunk"].T @ t["trunk"]),
                [weights["nod_weight"] * (q[_NECK] - t["nod"])],
                weights["arm_direction_weight"] * (m["upper_arm"] - t["upper_arm"]),
                weights["arm_direction_weight"] * (m["forearm"] - t["forearm"]),
                pull * (q - q_prev)])

        q_prev = least_squares(residual, q_prev, bounds=(lo, hi), method="trf", max_nfev=max_evaluations).x
        out[k] = q_prev
    return out


# --- the grid ----------------------------------------------------------------------------------------------

def _interp(t: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Each component of ``values`` (len(t), ...) interpolated linearly onto ``grid``."""
    flat = values.reshape(len(t), -1)
    return np.stack([np.interp(grid, t, column) for column in flat.T], axis=-1).reshape((len(grid),) + values.shape[1:])


def _orthonormal(M: np.ndarray) -> np.ndarray:
    """The nearest proper rotation (det = +1) to each matrix of ``M`` (..., 3, 3)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    neg = np.linalg.det(R) < 0.0
    if np.any(neg):
        U = U.copy()
        U[neg, :, -1] *= -1.0
        R = U @ Vt
    return R


def _interp_rotations(t: np.ndarray, rotations: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Interpolate proper rotations ``(len(t), 3, 3)`` geodesically onto ``grid`` via Slerp."""
    if len(t) == 1:
        return np.repeat(rotations, len(grid), axis=0)
    clamped = np.clip(grid, float(t[0]), float(t[-1]))
    return Slerp(t, Rotation.from_matrix(rotations))(clamped).as_matrix()


def _smoothed(t: np.ndarray, Q: np.ndarray, grid: np.ndarray, defaults: dict) -> np.ndarray:
    """The fitted postures on the grid: a cubic spline, then a Savitzky–Golay filter of order 3."""
    Qg = CubicSpline(t, Q, axis=0)(grid) if len(t) > 1 else np.repeat(Q, len(grid), axis=0)
    span = number(defaults, "video", "savgol_window_s", least="zero") * number(defaults, "video", "retarget_fps",
                                                                              least="positive")
    window = min(2 * round((span - 1) / 2) + 1, len(grid) if len(grid) % 2 else len(grid) - 1)
    return savgol_filter(Qg, window, _SAVGOL_ORDER, axis=0) if window > _SAVGOL_ORDER else Qg


def _errors(kin: _Kinematics, Q: np.ndarray, targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``Retarget.error_series`` of the postures ``Q`` against the targets on the same instants."""
    got = [kin.at(q) for q in Q]
    model = {key: np.array([m[key] for m in got]) for key in got[0]}

    def turn(key: str) -> np.ndarray:
        return np.degrees(np.linalg.norm(_rotvec(np.swapaxes(model[key], 1, 2) @ targets[key]), axis=-1))

    return {"palm_orientation_deg": turn("palm"),
            "wrist_to_mouth_mm": 1000.0 * np.linalg.norm(model["wrist_to_mouth"] - targets["wrist_to_mouth"], axis=-1),
            "trunk_deg": turn("trunk"),
            "upper_arm_deg": _angle_deg(model["upper_arm"], targets["upper_arm"]),
            "forearm_deg": _angle_deg(model["forearm"], targets["forearm"])}


def retarget(raw: RawTrack, R: np.ndarray, sim: SimModel, height_m: float, defaults: dict) -> Retarget:
    """The movement of a right-arm clip as the model's joint angles on an even grid, with its errors and fingers.

    ``R`` is ``camera.world_rotation``'s; ``sim`` is the model built with the
    clip's proportions and the healthy condition (its posture is changed);
    ``height_m`` is the person's typed height. Frames before the first and
    after the last detected frame are dropped; too little coverage or a long
    gap inside is a ``ConfigError``. Frames where the hand jumps are left
    out first (``_jumps``) and counted in ``jump_frames``.
    """
    times = np.asarray(raw.times_s, dtype=float)
    detected = _detected(raw)
    jumped = _jumps(raw, detected, times, float(height_m), defaults)
    detected &= ~jumped
    first, last = _checked_span(times, detected, defaults)
    frames = np.flatnonzero(detected)
    C = model_palm_correction(sim)
    targets = _targets(raw, R, C, float(height_m) / float(raw.stature_m))
    lo, hi = fit_bounds(sim)
    kin = _Kinematics(sim)
    max_evaluations = int(number(defaults, "video", "ik_max_evaluations", least="positive"))
    Q_fit = _fit(kin, targets, frames, lo, hi, _fit_weights(defaults), max_evaluations)

    fps = number(defaults, "video", "retarget_fps", least="positive")
    grid = times[first] + np.arange(math.floor((times[last] - times[first]) * fps + 1e-9) + 1) / fps
    t_fit = times[frames]
    Q = np.clip(_smoothed(t_fit, Q_fit, grid, defaults), lo, hi)

    on_grid = {}
    for key, value in targets.items():
        if key in ("palm", "trunk"):
            on_grid[key] = _interp_rotations(t_fit, value[frames], grid)
        else:
            on_grid[key] = _interp(t_fit, value[frames], grid)
    for key in ("upper_arm", "forearm"):
        on_grid[key] = _unit(on_grid[key])
    degrees = np.degrees(Q)
    fingers = finger_angles(raw, R, C)
    for angles in fingers.values():
        angles[jumped] = np.nan
    return Retarget(times_s=grid, Q=Q, finger_deg=fingers, error_series=_errors(kin, Q, on_grid),
                    observed_range_deg={name: (float(degrees[:, j].min()), float(degrees[:, j].max()))
                                        for j, name in enumerate(JOINTS)},
                    trimmed_s=(float(times[first] - times[0]), float(times[-1] - times[last])),
                    jump_frames=int(np.count_nonzero(jumped)))
