"""The synthetic clips checked against themselves before the video tests trust them."""

from __future__ import annotations

import numpy as np
import pytest

from easybite.condition import JOINTS
from easybite.evaluate import build
from easybite.hand import FINGERS
from video_fixtures import Q, clip, defaults, facts, sim, times  # noqa: F401  (fixtures)
from video_standins import (KNOWN_POSE, TRUNK_JOINTS, camera_rotation, prescribed_trunk, synthetic_config,
                            synthetic_movement, synthetic_raw)

FPS = 30.0


def _end(sim, Q):
    """The working end's position (N, 3) and up axis (N, 3) at each posture, with the utensil at KNOWN_POSE."""
    sim.set_pose(KNOWN_POSE)
    frames = [sim.working_point(q) for q in Q]
    return np.array([p for p, _ in frames]), np.array([axes[:, 2] for _, axes in frames])


def _index(times, t):
    i = int(np.argmin(np.abs(times - t)))
    assert times[i] == pytest.approx(t, abs=1e-9)
    return i


def test_the_movement_is_on_an_even_grid(times, Q, facts):
    assert Q.shape == (len(times), 11)
    np.testing.assert_allclose(np.diff(times), 1 / FPS, atol=1e-12)
    assert times[0] == 0.0 and times[-1] == pytest.approx(4.5)
    assert facts["load_time_s"] == 1.0 and facts["mouth_time_s"] == 3.0


def test_the_working_end_reaches_the_mouth_and_the_scoop(sim, times, Q, facts):
    end, _ = _end(sim, Q)
    m = _index(times, facts["mouth_time_s"])
    sim.set_q(Q[m])
    assert np.linalg.norm(end[m] - sim.site_pos("mouth")) < 0.001
    load = _index(times, facts["load_time_s"])
    assert np.linalg.norm(end[load] - facts["scoop_point_m"]) < 0.001
    np.testing.assert_allclose(facts["scoop_point_m"], [sim.dims.trunk_half_depth + 0.25, -0.12, 0.80])


def test_the_working_end_is_lowest_at_the_load(sim, times, Q, facts):
    end, _ = _end(sim, Q)
    assert int(np.argmin(end[:, 2])) == _index(times, facts["load_time_s"])


def test_the_spoon_stays_level_from_the_scoop_to_the_mouth(sim, times, Q, facts):
    _, up = _end(sim, Q)
    carry = slice(_index(times, facts["load_time_s"]), _index(times, facts["mouth_time_s"]) + 1)
    assert np.degrees(np.arccos(np.clip(up[carry, 2], -1, 1))).max() < 3.0


def test_every_posture_is_within_the_models_bounds(sim, Q):
    assert np.all(Q >= sim.lo) and np.all(Q <= sim.hi)


def test_the_trunk_follows_its_prescription(times, Q):
    """Lean forward and twist rise from 0 at 1.8 s to 10 and 5 degrees at the mouth and fall to 0 at 4.2 s."""
    trunk = np.degrees(Q[:, [JOINTS.index(name) for name in TRUNK_JOINTS]])
    bump = np.where((times <= 1.8) | (times >= 4.2), 0.0,
                    np.where(times <= 3.0, 0.5 * (1 - np.cos(np.pi * (times - 1.8) / 1.2)),
                             0.5 * (1 + np.cos(np.pi * (times - 3.0) / 1.2))))
    np.testing.assert_allclose(trunk, bump[:, None] * [10.0, 0.0, 5.0], atol=1e-9)
    np.testing.assert_allclose(np.degrees(prescribed_trunk(times)), trunk, atol=1e-9)
    assert trunk[_index(times, 3.0)].tolist() == pytest.approx([10.0, 0.0, 5.0])
    upright = np.all(trunk == 0.0, axis=1)
    assert upright.mean() > 0.25 and np.all(upright[(times <= 1.8) | (times >= 4.2)])


def test_the_landmarks_reproduce_the_model(sim, times, Q, clip):
    C = camera_rotation(15.0)
    world = {name: (p / 1.25) @ C for name, p in clip.joints.items()}   # rotated back, the tracker's scale removed
    for i in (0, 30, 57, 90, 120):
        sim.set_q(Q[i])
        for site in ("shoulder", "elbow", "wrist"):
            np.testing.assert_allclose(world[f"{site}_right"][i] - world["mouth"][i],
                                       sim.site_pos(site) - sim.site_pos("mouth"), atol=1e-9)
    assert clip.stature_m == pytest.approx(1.25 * 1.70)
    assert clip.detected.all() and len(clip.times_s) == len(times)


def test_the_left_side_is_the_right_mirrored(sim, Q, clip):
    C = camera_rotation(15.0)
    width = np.linalg.norm(clip.joints["shoulder_left"] - clip.joints["shoulder_right"], axis=1) / 1.25
    np.testing.assert_allclose(width, 2 * sim.dims.shoulder_half_width, atol=1e-9)
    world = {name: clip.joints[name] / 1.25 @ C for name in ("spine_base", "thumb_tip_left", "thumb_tip_right")}
    trunk = sim.model.body("trunk").id
    for i in (0, 70, 90, 110):                       # upright, then leaning and twisted
        sim.set_q(Q[i])
        Rt = sim.data.xmat[trunk].reshape(3, 3)
        left, right = (Rt.T @ (world[f"thumb_tip_{side}"][i] - world["spine_base"][i]) for side in ("left", "right"))
        np.testing.assert_allclose(left * [1, -1, 1], right, atol=1e-9)          # mirrored in the trunk's x-z plane


def test_the_finger_points_follow_the_hand(sim, clip, defaults):
    middle = [clip.joints[f"middle_{p}_right"] / 1.25 for p in ("mcp", "pip", "dip", "tip")]
    lengths = [np.linalg.norm(b - a, axis=1) for a, b in zip(middle, middle[1:])]
    expected = np.array(defaults["hand"]["middle"].value) * sim.dims.hand_length
    for got, want in zip(lengths, expected):
        np.testing.assert_allclose(got, want, atol=1e-9)


def test_an_open_hand_outside_a_span(sim, times, Q):
    raw = synthetic_raw(sim, times, Q, open_hand_outside=(1.3, 2.8))
    reach = sum(np.linalg.norm(raw.joints[f"ring_{b}_right"] - raw.joints[f"ring_{a}_right"], axis=1)
                for a, b in (("mcp", "pip"), ("pip", "dip"), ("dip", "tip")))
    straight = np.linalg.norm(raw.joints["ring_tip_right"] - raw.joints["ring_mcp_right"], axis=1)
    inside = (times >= 1.3) & (times <= 2.8)
    np.testing.assert_allclose(straight[~inside], reach[~inside], rtol=1e-9)       # flat: the finger is straight
    assert np.all(straight[inside] < 0.9 * reach[inside])                          # held: the finger is bent
    held = synthetic_raw(sim, times, Q)
    for f in FINGERS:                                                              # the knuckles do not move
        np.testing.assert_array_equal(raw.joints[f"{f}_mcp_right"], held.joints[f"{f}_mcp_right"])


def test_the_stand_ins_are_the_same_every_time(times, Q, clip):
    other = build(synthetic_config())
    times2, Q2, facts2 = synthetic_movement(other)
    assert times2.tobytes() == times.tobytes() and Q2.tobytes() == Q.tobytes()
    raw = synthetic_raw(other, times2, Q2)
    for name, joints in clip.joints.items():
        assert raw.joints[name].tobytes() == joints.tobytes()
