"""Which way is up: the camera's pitch and the person's heading come back from a synthetic clip."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from easybite.condition import JOINTS
from easybite.values import ConfigError
from easybite.video.camera import world_rotation
from easybite.video.proportions import trunk_frames
from video_fixtures import Q, clip, sim, times  # noqa: F401  (fixtures)
from video_standins import camera_rotation, synthetic_raw


def test_a_known_camera_pitch_comes_back(sim, clip):
    R, pitch = world_rotation(clip)
    assert abs(pitch - 15.0) < 1.0
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) > 0


def test_the_rotation_is_the_cameras(clip):
    """The stand-in is upright and faces the camera for more than a quarter of the clip: R undoes the camera."""
    R, _ = world_rotation(clip)
    np.testing.assert_allclose(R, camera_rotation(15.0).T, atol=1e-6)


def test_another_pitch_comes_back(sim, times, Q):
    R, pitch = world_rotation(synthetic_raw(sim, times, Q, camera_pitch_deg=30.0))
    assert abs(pitch - 30.0) < 1.0
    np.testing.assert_allclose(R, camera_rotation(30.0).T, atol=1e-6)


def test_a_typed_pitch_replaces_it(clip):
    assert world_rotation(clip, camera_pitch_deg=30.0)[1] == 30.0


def test_a_typed_pitch_sets_world_up(clip):
    R, _ = world_rotation(clip, camera_pitch_deg=30.0)
    t = np.radians(30.0)
    np.testing.assert_allclose(R[2], [0.0, -np.cos(t), -np.sin(t)], atol=1e-12)


def test_a_sideways_lean_is_kept(sim, times, Q):
    """Every posture leaning 12 degrees toward the eating arm: the trunk's z leans 12 degrees from world z."""
    Q[:, JOINTS.index("trunk_lean_forward")] = 0.0
    Q[:, JOINTS.index("trunk_lean_side")] = np.radians(12.0)
    raw = synthetic_raw(sim, times, Q)
    z = np.median(trunk_frames(raw, world_rotation(raw)[0])[:, :, 2], axis=0)
    z /= np.linalg.norm(z)
    assert abs(np.degrees(np.arccos(z[2])) - 12.0) < 1.0
    assert z[1] < 0                       # toward the eating arm, the right, on the world's −y side


def test_undetected_frames_are_left_out(clip):
    clip.detected[:20] = False
    for joints in clip.joints.values():
        joints[:20] = np.nan
    R, pitch = world_rotation(clip)
    assert abs(pitch - 15.0) < 1.0 and np.all(np.isfinite(R))


def test_a_clip_without_a_person_is_refused(clip):
    empty = dataclasses.replace(clip, detected=np.zeros_like(clip.detected))
    with pytest.raises(ConfigError, match="^The clip has no frame where the person's spine and shoulders were found.$"):
        world_rotation(empty)


@pytest.mark.parametrize("pitch", [90.0, -95.0, float("nan")])
def test_a_typed_pitch_beyond_vertical_is_refused(clip, pitch):
    with pytest.raises(ConfigError, match="^The camera pitch must be between -90 and 90 degrees"):
        world_rotation(clip, camera_pitch_deg=pitch)
