"""A complete track from the tracker's landmarks, the same track with other bite instants, and what it says.

Spec 5.4 to 5.7 joined, and the first bullet of 5.11. ``make_track`` takes a
``RawTrack``, the person's typed height and eating arm: a left-arm clip is
mirrored (``retarget.mirrored``) so the eating arm is a right one, then which
way is up (``camera.world_rotation``), the body's proportions
(``proportions.body_fractions``, with the head's centre moved with the
mouth by ``proportions.head_follows_mouth``), the model built with them
(``run.kinematic_config``), the joint angles (``retarget.retarget``) and the
bite (``bite.find_bite``). The track keeps the landmarks as given, not
mirrored, so it can be tracked again for the other arm. Its movement, body
and bite are kept as a track file keeps them (``io.kept_*``), and the bite
is found on those, so a track read back from its file finds the same bite
again (``find_bite_again``), with the run's own settings, at typed instants
or not (``with_instants``). ``frames_between`` keeps the frames of a clip's
landmarks between two times. ``tracking_warnings`` names what was weak in
the tracking, each in one sentence, for every command that shows a track;
``track_lines`` is what ``easybite track`` prints: one fact a line, then
those warnings, then the bite's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np

from easybite.condition import JOINTS
from easybite.evaluate import build, run_defaults
from easybite.hand import FINGERS
from easybite.person import Person, body_dims
from easybite.scene import SceneSetup
from easybite.values import ConfigError, load_defaults, number
from easybite.video.bite import find_bite
from easybite.video.camera import world_rotation
from easybite.video.io import kept_bite, kept_body, kept_number, kept_retarget, kept_times
from easybite.video.proportions import BODY_KEYS, body_fractions, head_follows_mouth
from easybite.video.retarget import mirrored, retarget
from easybite.video.run import kinematic_config
from easybite.video.types import SIDES, RawTrack, Track

PITCH_FROM_PERSON = "A lean toward or away from the camera is measured from the person's most upright moment."
NOT_FOUND = "The person was not found in {n} of the {total} frames."
FELL_BACK_ONE = "The body proportion {keys} measured from the clip was not trusted; the usual value for the height is used."
FELL_BACK = ("The body proportions {keys} measured from the clip were not trusted; the usual values for the height are "
             "used.")
TRIMMED = "The clip's first {before:.2f} s and last {after:.2f} s could not be used."
JUMPED = "{n} frames were left out because the hand jumped between them (a tracking fault)."
JUMPED_ONE = "1 frame was left out because the hand jumped (a tracking fault)."
CAMERA_TURNED = "The camera turned {d:.0f} degrees during the clip; the spill check is less sure."
NO_FRAMES = "No frame of the file lies between {start:g} and {end:g} s, the times --start and --end give."
# The drift directions that matter for the spill check, which leans on "up".
_DRIFT_WARNED = ("roll", "tilt")
# What each error series measures, and its unit, in the order of the fit's targets.
_ERRORS = (("palm_orientation_deg", "palm orientation", "degrees"),
           ("wrist_to_mouth_mm", "wrist to mouth", "mm"),
           ("trunk_deg", "trunk orientation", "degrees"),
           ("upper_arm_deg", "upper arm direction", "degrees"),
           ("forearm_deg", "forearm direction", "degrees"))
_ERROR_PERCENTILE = 95.0
_THUMB_ANGLES = ("abduction", "flexion", "MCP", "IP")
_FINGER_ANGLES = ("MCP", "PIP", "DIP")
_CM_PER_M = 100.0
# Times closer than this are the same instant (a typed time against the clip's frames).
_TIME_TOLERANCE_S = 1e-9


def _fitted_raw(raw: RawTrack, arm: str) -> RawTrack:
    """The clip as the fit takes it: a left-arm clip mirrored to a right-arm one, a copy."""
    if arm not in SIDES:
        raise ConfigError(f"The eating arm is one of {', '.join(SIDES)}, got {arm!r}.")
    return mirrored(raw) if arm == "left" else raw


def _bite(height_cm: float, body: Mapping[str, float], moved, raw: RawTrack, arm: str, defaults: dict,
          mouth_time_s: float | None = None, load_time_s: float | None = None):
    """The bite of the kept movement ``moved``, kept as a track file keeps it.

    The model is built with the kept ``body``, and the raw frames' times are
    taken as the file keeps them, so a track read back finds the same bite.
    """
    sim = build(kinematic_config(height_cm, body))
    fitted = _fitted_raw(raw, arm)
    fitted = dataclasses.replace(fitted, times_s=kept_times(fitted.times_s))
    return kept_bite(find_bite(sim, moved, fitted, defaults, mouth_time_s=mouth_time_s, load_time_s=load_time_s))


def make_track(raw: RawTrack, height_cm: float, arm: str, defaults: dict, *, camera_pitch_deg: float | None = None,
               typed_body: Mapping[str, float] = {}) -> Track:
    """The complete track of a clip's landmarks for a person ``height_cm`` tall eating with ``arm``.

    ``defaults`` are the packaged defaults, possibly with ``[video]``
    overrides. A typed ``camera_pitch_deg`` replaces the pitch measured from
    the person; ``typed_body`` fractions replace the clip's. Mistakes in what
    was given, and a clip that cannot be used, are ``ConfigError``. The
    movement, the body and the bite are as the track file keeps them.
    """
    fitted = _fitted_raw(raw, arm)
    height_cm = kept_number(height_cm, "height_cm")
    R, pitch = world_rotation(fitted, camera_pitch_deg)
    measured, fell_back = body_fractions(fitted, R, defaults, typed_body)
    body = head_follows_mouth(measured, defaults)
    sim = build(kinematic_config(height_cm, body))
    moved = kept_retarget(retarget(fitted, R, sim, float(height_cm) / _CM_PER_M, defaults))
    body = kept_body(body)
    bite = _bite(height_cm, body, moved, raw, arm, defaults)
    return Track(height_cm=float(height_cm), arm=arm, camera_pitch_deg=float(pitch),
                 camera_pitch_from="person" if camera_pitch_deg is None else "typed", raw=raw,
                 body=body, body_fell_back=tuple(fell_back),
                 body_typed=tuple(key for key in BODY_KEYS if key in typed_body), retarget=moved, bite=bite)


def find_bite_again(track: Track, defaults: dict, *, mouth_time_s: float | None = None,
                    load_time_s: float | None = None) -> Track:
    """``track`` with its bite found again with ``defaults`` (a run's own settings), at the typed instants if any.

    With the packaged defaults and no instant typed, the bite is the one the
    track keeps, exactly.
    """
    bite = _bite(track.height_cm, track.body, track.retarget, track.raw, track.arm, defaults, mouth_time_s,
                 load_time_s)
    return dataclasses.replace(track, bite=bite)


def with_instants(track: Track, defaults: dict, *, mouth_time_s: float | None, load_time_s: float | None) -> Track:
    """``track`` with its bite found again at the typed instants; ``track`` itself when neither is given."""
    if mouth_time_s is None and load_time_s is None:
        return track
    return find_bite_again(track, defaults, mouth_time_s=mouth_time_s, load_time_s=load_time_s)


def frames_between(raw: RawTrack, start_s: float | None, end_s: float | None) -> RawTrack:
    """The frames of ``raw`` whose time in the clip is from ``start_s`` to ``end_s`` (``None``: that end of it).

    Times stay the clip's. A range that holds no frame is a ``ConfigError``.
    """
    times = np.asarray(raw.times_s, dtype=float)
    keep = np.ones(len(times), dtype=bool)
    if start_s is not None:
        keep &= times >= float(start_s) - _TIME_TOLERANCE_S
    if end_s is not None:
        keep &= times <= float(end_s) + _TIME_TOLERANCE_S
    if not keep.any():
        raise ConfigError(NO_FRAMES.format(start=float(times[0]) if start_s is None else float(start_s),
                                           end=float(times[-1]) if end_s is None else float(end_s)))
    return dataclasses.replace(raw, times_s=times[keep].copy(), detected=np.asarray(raw.detected)[keep].copy(),
                               joints={k: np.asarray(v)[keep].copy() for k, v in raw.joints.items()},
                               metadata=dict(raw.metadata))


# --- what `easybite track` prints --------------------------------------------------------------------------

def _hips_m(track: Track) -> float:
    """The hips' world height: the default seat plus the body's ``hip_above_seat`` (the trunk body's z)."""
    cfg = kinematic_config(track.height_cm, track.body)
    dims = body_dims(Person(height_cm=track.height_cm, arm="right"), run_defaults(cfg))
    return SceneSetup().seat_height_cm / _CM_PER_M + dims.hip_above_seat


def _angles(values, names) -> str:
    return ", ".join(f"{name} {value:.0f}" for name, value in zip(names, values))


def tracking_warnings(track: Track, defaults: dict) -> list[str]:
    """What was weak in the tracking of ``track``, one sentence each; none when nothing was.

    The person not found in every frame, proportions that fell back to the
    usual ones, time trimmed at the clip's ends, frames left out as jumps, and
    a camera that turned more than ``[video] camera_drift_warn_deg`` in roll
    or tilt. ``defaults`` are a run's (``easybite track`` gives the packaged
    ones). Every command that shows a track says them in these words.
    """
    out = []
    detected = np.asarray(track.raw.detected, dtype=bool)
    if not detected.all():
        out.append(NOT_FOUND.format(n=int(np.count_nonzero(~detected)), total=len(detected)))
    if track.body_fell_back:
        keys = ", ".join(track.body_fell_back)
        out.append((FELL_BACK_ONE if len(track.body_fell_back) == 1 else FELL_BACK).format(keys=keys))
    before, after = track.retarget.trimmed_s
    if before > 0 or after > 0:
        out.append(TRIMMED.format(before=before, after=after))
    jumps = track.retarget.jump_frames
    if jumps:
        out.append(JUMPED_ONE if jumps == 1 else JUMPED.format(n=jumps))
    drift = track.raw.camera_drift_deg
    if drift is not None:
        largest = max((abs(float(drift[k])) for k in _DRIFT_WARNED if k in drift), default=0.0)
        if largest > number(defaults, "video", "camera_drift_warn_deg", least="zero"):
            out.append(CAMERA_TURNED.format(d=largest))
    return out


def track_lines(track: Track) -> list[str]:
    """What ``easybite track`` prints for ``track`` (spec 5.11): one fact a line, the tracking's warnings, the bite's."""
    raw, moved, bite = track.raw, track.retarget, track.bite
    detected = np.asarray(raw.detected, dtype=bool)
    lines = [f"The person was found in {100 * float(np.mean(detected)):.0f}% of the {len(detected)} frames."]
    if track.camera_pitch_from == "person":
        lines += [f"Camera pitch: {track.camera_pitch_deg:.1f} degrees down, measured from the person.",
                  PITCH_FROM_PERSON]
    else:
        lines.append(f"Camera pitch: {track.camera_pitch_deg:.1f} degrees down, as typed.")
    if raw.camera_drift_deg is not None:
        lines.append("Camera drift: " + ", ".join(f"{k} {float(v):.1f}" for k, v in raw.camera_drift_deg.items())
                     + " degrees.")

    height_m = track.height_cm / _CM_PER_M
    for key in BODY_KEYS:
        value = track.body[key]
        note = (" (fell back to the default)" if key in track.body_fell_back
                else " (typed)" if key in track.body_typed else "")
        lines.append(f"Body {key}: {value:.3f} of stature, {value * height_m * _CM_PER_M:.1f} cm{note}.")

    for finger in (*FINGERS, "thumb"):
        names = _THUMB_ANGLES if finger == "thumb" else _FINGER_ANGLES
        lines.append(f"Carry posture, {finger}: {_angles(bite.hand_posture[finger], names)} degrees.")
    widest = max(max(spread) for spread in bite.posture_spread_deg.values())
    lines.append(f"Largest spread of a finger angle over the carry: {widest:.0f} degrees.")

    for key, what, unit in _ERRORS:
        series = np.asarray(moved.error_series[key], dtype=float)
        series = series[np.isfinite(series)]
        lines.append(f"Fit error, {what}: median {np.median(series):.1f} {unit}, "
                     f"95th percentile {np.percentile(series, _ERROR_PERCENTILE):.1f} {unit}.")
    mouth = int(np.argmin(np.abs(np.asarray(moved.times_s, dtype=float) - bite.mouth_time_s)))
    lines.append(f"Fit error, wrist to mouth at the mouth instant: "
                 f"{float(moved.error_series['wrist_to_mouth_mm'][mouth]):.1f} mm.")
    for joint in JOINTS:
        lo, hi = moved.observed_range_deg[joint]
        lines.append(f"Range of {joint}: {lo:.0f} to {hi:.0f} degrees.")

    lines += [f"Load instant: {bite.load_time_s:.2f} s.", f"Mouth instant: {bite.mouth_time_s:.2f} s.",
              f"Table: {(bite.table_height_m - _hips_m(track)) * _CM_PER_M:.1f} cm above the hips, just under the "
              f"lowest point the hand or the food reached over it."]
    return lines + tracking_warnings(track, load_defaults()) + list(bite.warnings)
