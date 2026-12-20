"""Body proportions from the landmarks: known fractions come back, a wild one falls back, a typed one wins."""

from __future__ import annotations

import numpy as np
import pytest

from easybite.values import ConfigError
from easybite.video.camera import world_rotation
from easybite.video.proportions import BODY_KEYS, HEAD_KEYS, body_fractions, head_follows_mouth, head_frames, \
    trunk_frames
from video_fixtures import Q, clip, defaults, sim  # noqa: F401  (fixtures)
from video_standins import clip_of, synthetic_config


def test_known_proportions_come_back(defaults):
    body = {"upper_arm": 0.170, "forearm": 0.160, "shoulder_half_width": 0.120, "hand_length": 0.100}
    clip = clip_of(synthetic_config(body=body))
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert fell_back == ()
    for key, value in body.items():
        assert abs(got[key] / value - 1) < 0.01
    packaged = defaults["body"]
    assert abs(got["mouth_up"] / packaged["mouth_up"].value - 1) < 0.01
    assert abs(got["mouth_forward"] / packaged["mouth_forward"].value - 1) < 0.01


def test_the_stand_ins_proportions_are_the_packaged_ones(defaults, clip):
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert tuple(got) == BODY_KEYS and fell_back == ()
    for key in BODY_KEYS:
        assert got[key] == pytest.approx(defaults["body"][key].value, rel=0.01)


def test_a_wild_fraction_falls_back_and_is_named(defaults, clip):
    clip.joints["elbow_right"][:] = clip.joints["wrist_right"]         # a forearm of no length
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert "forearm" in fell_back and got["forearm"] == defaults["body"]["forearm"].value


def _mouth_moved_forward(clip, by: float):
    """``clip`` with its mouth moved ``by`` of stature along the head's forward axis at every frame."""
    R, _ = world_rotation(clip)
    forward = head_frames(clip, R)[:, :, 0] @ R                        # the head's x in the camera's frame
    clip.joints["mouth"] = clip.joints["mouth"] + by * clip.stature_m * forward
    return clip


def test_the_mouths_position_is_kept_from_the_clip(defaults, clip):
    default = defaults["body"]["mouth_forward"].value                  # 0.085
    clip = _mouth_moved_forward(clip, 0.035 - default)
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert got["mouth_forward"] == pytest.approx(0.035, abs=0.001) and fell_back == ()


def test_a_mouth_far_from_the_default_falls_back_and_is_named(defaults, clip):
    clip = _mouth_moved_forward(clip, 0.07)
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    assert fell_back == ("mouth_forward",) and got["mouth_forward"] == defaults["body"]["mouth_forward"].value


def _mouth_moved_up(clip, by: float):
    """``clip`` with its mouth moved ``by`` of stature along the head's up axis at every frame."""
    R, _ = world_rotation(clip)
    up = head_frames(clip, R)[:, :, 2] @ R                             # the head's z in the camera's frame
    clip.joints["mouth"] = clip.joints["mouth"] + by * clip.stature_m * up
    return clip


def test_the_head_moves_with_the_mouth(defaults, clip):
    packaged = defaults["body"]
    clip = _mouth_moved_up(_mouth_moved_forward(clip, 0.035 - packaged["mouth_forward"].value),
                           0.070 - packaged["mouth_up"].value)
    measured, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    got = head_follows_mouth(measured, defaults)
    assert fell_back == () and set(got) == set(BODY_KEYS) | set(HEAD_KEYS)
    assert {key: got[key] for key in BODY_KEYS} == measured
    forward = packaged["head_centre_forward"].value + (0.035 - packaged["mouth_forward"].value)
    up = packaged["head_centre_up"].value + (0.070 - packaged["mouth_up"].value)
    assert got["head_centre_forward"] == pytest.approx(forward, abs=0.001)
    assert got["head_centre_up"] == pytest.approx(up, abs=0.001)
    for head, mouth in zip(HEAD_KEYS, ("mouth_forward", "mouth_up")):
        assert got[head] == pytest.approx(packaged[head].value + measured[mouth] - packaged[mouth].value, abs=1e-12)


def test_a_mouth_that_falls_back_leaves_the_head_where_it_was(defaults, clip):
    clip = _mouth_moved_forward(clip, 0.07)
    measured, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults)
    got = head_follows_mouth(measured, defaults)
    assert "mouth_forward" in fell_back and "head_centre_forward" not in fell_back
    assert got["head_centre_forward"] == defaults["body"]["head_centre_forward"].value


def test_the_head_follows_a_typed_mouth(defaults, clip):
    measured, _ = body_fractions(clip, world_rotation(clip)[0], defaults, typed={"mouth_forward": 0.05})
    got = head_follows_mouth(measured, defaults)
    packaged = defaults["body"]
    assert got["head_centre_forward"] == pytest.approx(
        packaged["head_centre_forward"].value + 0.05 - packaged["mouth_forward"].value, abs=1e-12)


@pytest.mark.parametrize("key", HEAD_KEYS)
def test_the_heads_place_cannot_be_typed(defaults, clip, key):
    with pytest.raises(ConfigError, match=f"^body.{key} is not measured from the clip"):
        body_fractions(clip, world_rotation(clip)[0], defaults, typed={key: 0.03})


def test_a_typed_fraction_wins(defaults, clip):
    got, _ = body_fractions(clip, world_rotation(clip)[0], defaults, typed={"forearm": 0.2})
    assert got["forearm"] == 0.2


def test_a_typed_fraction_is_never_a_fallback(defaults, clip):
    clip.joints["elbow_right"][:] = clip.joints["wrist_right"]
    got, fell_back = body_fractions(clip, world_rotation(clip)[0], defaults, typed={"forearm": 0.2})
    assert got["forearm"] == 0.2 and "forearm" not in fell_back


def test_a_typed_key_that_is_not_measured_is_refused(defaults, clip):
    with pytest.raises(ConfigError, match="^body.trunk_length is not measured from the clip"):
        body_fractions(clip, world_rotation(clip)[0], defaults, typed={"trunk_length": 0.3})


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), True])
def test_a_typed_fraction_must_be_a_positive_number(defaults, clip, value):
    with pytest.raises(ConfigError, match="^body.forearm must be a positive fraction of stature"):
        body_fractions(clip, world_rotation(clip)[0], defaults, typed={"forearm": value})


def test_the_trunk_and_head_frames_are_the_models(sim, Q, clip):
    """The trunk frames are the model's trunk body as it leans and twists; the head frame holds the mouth still."""
    R, _ = world_rotation(clip)
    trunk = trunk_frames(clip, R)
    body = sim.model.body("trunk").id
    for i, q in enumerate(Q):
        sim.set_q(q)
        np.testing.assert_allclose(trunk[i], sim.data.xmat[body].reshape(3, 3), atol=1e-6)
    head = head_frames(clip, R)
    np.testing.assert_allclose(np.einsum("tji,tjk->tik", head, head), np.broadcast_to(np.eye(3), head.shape),
                               atol=1e-9)
    np.testing.assert_allclose(head[:, :, 1], trunk[:, :, 1], atol=1e-9)
    mid = (clip.joints["shoulder_right"] + clip.joints["shoulder_left"]) / 2
    mouth = np.einsum("tji,tj->ti", head, (clip.joints["mouth"] - mid) @ R.T) / clip.stature_m * 1.70
    np.testing.assert_allclose(mouth, np.broadcast_to([sim.dims.mouth_forward, 0.0, sim.dims.mouth_up],
                                                      mouth.shape), atol=1e-6)


def test_undetected_frames_are_nan_in_the_frames(clip):
    clip.detected[:3] = False
    for joints in clip.joints.values():
        joints[:3] = np.nan
    R, _ = world_rotation(clip)
    assert np.all(np.isnan(trunk_frames(clip, R)[:3])) and np.all(np.isfinite(trunk_frames(clip, R)[3:]))
    assert np.all(np.isnan(head_frames(clip, R)[:3]))
