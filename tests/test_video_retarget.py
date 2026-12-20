"""Retargeting: the synthetic clip's movement and hand posture come back, mirrored clips, gaps and trimmed ends."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from easybite.condition import JOINTS
from easybite.values import ConfigError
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
    with pytest.raises(ConfigError, match=r"^The person is lost for 0\.7 s at 2\.0 s; trim the clip"):
        retarget(clip, world_rotation(clip)[0], sim, 1.70, defaults)
