"""Retargeting: the synthetic clip's movement and hand posture come back, mirrored clips, gaps and trimmed ends."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from easybite.condition import JOINTS
from easybite.hand import FINGERS
from easybite.values import ConfigError, with_overrides
from easybite.video.camera import world_rotation
from easybite.video.retarget import finger_angles, mirrored, model_palm_correction, retarget
from video_fixtures import Q, clip, defaults, sim, times  # noqa: F401  (fixtures)


def test_the_known_movement_comes_back(sim, times, Q, clip, defaults):
    R, _ = world_rotation(clip)
    got = retarget(clip, R, sim, 1.70, defaults)
    Qk = CubicSpline(times, Q)(got.times_s)
    assert np.degrees(np.abs(got.Q - Qk)).max() < 2.0
    assert np.median(got.error_series["wrist_to_mouth_mm"]) < 2.0
    assert set(got.observed_range_deg) == set(JOINTS)


def test_mirroring_swaps_the_sides_and_the_camera_x(clip):
    left = mirrored(clip)                                   # a left-arm clip: the eating arm's points are named "_left"
    np.testing.assert_array_equal(left.joints["wrist_left"], clip.joints["wrist_right"] * [-1, 1, 1])
    np.testing.assert_array_equal(left.joints["shoulder_right"], clip.joints["shoulder_left"] * [-1, 1, 1])
    np.testing.assert_array_equal(left.joints["mouth"], clip.joints["mouth"] * [-1, 1, 1])
    np.testing.assert_array_equal(mirrored(left).joints["thumb_tip_right"], clip.joints["thumb_tip_right"])


def test_finger_angles_are_the_models(sim, clip):           # the stand-in hand is PER
    C = model_palm_correction(sim)
    got = finger_angles(clip, world_rotation(clip)[0], C)
    np.testing.assert_allclose(np.nanmedian(got["ring"], axis=0), [25.9, 67.9, 23.9], atol=0.5)
    np.testing.assert_allclose(np.nanmedian(got["thumb"], axis=0), [14.1, 27.4, -3.8, 7.2], atol=0.5)


def test_undetected_ends_are_trimmed_and_reported(sim, clip, defaults):       # Review Focus 3
    clip.detected[:6] = False; clip.detected[-3:] = False
    got = retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
    assert got.trimmed_s == pytest.approx((0.2, 0.1), abs=1e-6)
    assert got.times_s[0] == pytest.approx(0.2)


def test_low_coverage_is_refused_with_the_percentage(sim, clip, defaults):
    clip.detected[::2] = False                              # 50%
    with pytest.raises(ConfigError, match="50%"):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)


def test_a_long_gap_inside_the_clip_is_refused(sim, clip, defaults):
    clip.detected[60:81] = False                            # 21 frames: 0.7 s from 2.0 s
    with pytest.raises(ConfigError, match=r"^The person is lost for 0\.70 s at 2\.00 s; trim the clip"):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)


# The right wrist and every point of the right hand: moved together, they keep the palm's frame.
_HAND = ("wrist_right", *[f"{f}_{p}_right" for f in FINGERS for p in ("mcp", "pip", "dip", "tip")],
         *[f"thumb_{p}_right" for p in ("cmc", "mcp", "ip", "tip")])


def _hand_moved(clip, frames, by_m: float):
    """``clip`` with the right hand moved ``by_m`` (at the person's scale, 1.70 m) toward the mouth at ``frames``."""
    scale = clip.stature_m / 1.70
    toward = clip.joints["mouth"][frames] - clip.joints["wrist_right"][frames]
    shift = by_m * scale * toward / np.linalg.norm(toward, axis=1, keepdims=True)
    for name in _HAND:
        clip.joints[name][frames] += shift
    return clip


def test_a_jump_at_the_start_is_left_out_and_trimmed(sim, times, Q, clip, defaults):
    clip = _hand_moved(clip, slice(0, 4), 0.2)
    got = retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
    assert got.jump_frames == 4 and got.trimmed_s[0] == pytest.approx(4 / 30, abs=1e-9)
    assert np.all(np.isnan(got.finger_deg["ring"][:4])) and np.all(np.isfinite(got.finger_deg["ring"][4:]))
    assert np.degrees(np.abs(got.Q - CubicSpline(times, Q)(got.times_s))).max() < 2.0


def test_a_glitch_inside_the_clip_is_left_out_and_filled(sim, times, Q, clip, defaults):
    clip = _hand_moved(clip, slice(60, 63), 0.2)                # three frames displaced, then back
    got = retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
    assert got.jump_frames == 3 and got.trimmed_s == (0.0, 0.0)
    assert np.degrees(np.abs(got.Q - CubicSpline(times, Q)(got.times_s))).max() < 2.0


def test_a_clip_without_jumps_is_retargeted_as_with_jump_detection_off(sim, clip, defaults):
    R = world_rotation(clip)[0]
    got = retarget(clip, R, sim, 1.70, defaults)
    off = retarget(clip, R, sim, 1.70, with_overrides(defaults, {"video.max_hand_speed_m_s": 1e9}))
    assert got.jump_frames == 0 == off.jump_frames
    np.testing.assert_array_equal(got.Q, off.Q)
    np.testing.assert_array_equal(got.times_s, off.times_s)
    for name in got.finger_deg:
        np.testing.assert_array_equal(got.finger_deg[name], off.finger_deg[name])


def test_a_gap_just_over_the_limit_is_never_shown_as_the_limit(sim, clip, defaults):
    """M2: 16 frames lost (0.533 s) against the 0.5 s limit read as 0.54 s, not 0.5 s."""
    clip.detected[60:76] = False
    with pytest.raises(ConfigError, match=r"^The person is lost for 0\.54 s at 2\.00 s; trim the clip"):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)


def test_a_hand_that_jumps_throughout_is_refused(sim, clip, defaults):
    """I9: when every run between jumps is short, the jump rule does not switch itself off: the clip is refused."""
    for start in range(0, len(clip.times_s), 8):                # 4 frames moved, 4 frames back, again and again
        clip = _hand_moved(clip, slice(start, start + 4), 0.2)
    jumps = len(range(0, len(clip.times_s), 8)) * 2 - 1
    with pytest.raises(ConfigError, match=(rf"^The tracked hand jumps about throughout the clip \({jumps} jumps\); "
                                           r"the tracking cannot be used\. Film again with the whole arm and hand in "
                                           r"view\.$")):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
