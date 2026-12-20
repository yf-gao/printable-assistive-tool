"""One pose scored along a recorded movement: stage 1's cost, stage 2's adjustment, the status and the movement."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from easybite.condition import JOINTS
from easybite.pose import POSE_FIELDS, Pose, shifted
from easybite.values import load_defaults
from easybite.video.optimize import (FEASIBLE, HITS_INTO, STAYS_AWAY, STILL_OFF_AXIS, STILL_TILTS, _hit, down,
                                     head_counts, in_mouth_zone, path_cost, prepare, score_pose, up)
from easybite.video.run import tracked_config
from easybite.video.track import make_track
from video_standins import KNOWN_POSE, standard_raw


@pytest.fixture(scope="module")
def synthetic_track():
    """The standard synthetic clip's track at 170 cm, right arm, made once for this module."""
    return make_track(standard_raw(), 170.0, "right", load_defaults())


@pytest.fixture(scope="module")
def prepared(synthetic_track):
    return prepare(synthetic_track, tracked_config(synthetic_track))


@pytest.fixture(scope="module")
def prepared_unchecked(synthetic_track):
    """The same track scored without the hand check: a pose through the hand is scored all the same."""
    return prepare(synthetic_track, tracked_config(synthetic_track, check_hand=False))


@pytest.fixture(scope="module")
def prepared_low_table(synthetic_track):
    """The same track with the table plane 2 mm under the scoop point."""
    bite = dataclasses.replace(synthetic_track.bite,
                               table_height_m=float(synthetic_track.bite.scoop_point_m[2]) - 0.002)
    track = dataclasses.replace(synthetic_track, bite=bite)
    return prepare(track, tracked_config(track))


def _feasible(r) -> str:
    return FEASIBLE.format(rms=r.change.rms_deg, max=r.change.max_deg, joint=r.change.max_joint.replace("_", " "))


def test_the_known_pose_is_feasible_with_no_change(prepared):
    r = score_pose(prepared, KNOWN_POSE)
    assert r.status == "feasible" and r.reason == _feasible(r)
    assert r.recorded.mouth_gap_mm < 5.0 and r.recorded.scoop_gap_mm < 5.0
    assert r.change.max_deg < 1.0
    assert r.recorded.carry_max_tilt_deg < 15.0


def test_recorded_and_adjusted_numbers_are_separate(prepared):
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 25.0))
    assert r.recorded.mouth_gap_mm > 15.0 and r.adjusted.mouth_gap_mm < 5.0
    assert r.change.max_deg > 1.0 and r.change.max_joint in JOINTS


def test_a_pose_through_the_hand_is_rejected(prepared):
    r = score_pose(prepared, Pose(0, 0, 0, 0, 0, 0))
    assert r.status == "rejected" and r.recorded is None


def test_a_far_pose_names_what_fails(prepared):
    r = score_pose(prepared, Pose(60, 50, -40, 90, 60, -90))
    assert r.status in ("needs_adjustment", "infeasible") and not r.reason.startswith("This pose completes the bite")


@pytest.mark.parametrize("pose", [shifted(KNOWN_POSE, "toward_fingers_mm", 40.0), Pose(60, 50, -40, 90, 60, -90)])
def test_the_adjustment_stays_in_the_range_the_clip_shows(prepared_unchecked, pose):
    # The first pose passes 10 mm through the curled fingers, so the hand check would reject it.
    r = score_pose(prepared_unchecked, pose)
    rng = prepared_unchecked.track.retarget.observed_range_deg
    for j, name in enumerate(JOINTS):
        assert np.degrees(r.Q_adjusted[:, j]).max() <= rng[name][1] + 10.0 + 1e-6
        assert np.degrees(r.Q_adjusted[:, j]).min() >= rng[name][0] - 10.0 - 1e-6


def test_a_table_hit_is_a_warning_only(prepared_low_table):
    r = score_pose(prepared_low_table, KNOWN_POSE)
    assert any("estimated table" in w for w in r.warnings) and r.status == "feasible"


def test_a_movement_for_the_replay(prepared):
    m = score_pose(prepared, KNOWN_POSE).to_movement("adjusted")
    assert m.dish is None and m.Q.shape[1] == 11 and len(m.phases) == len(m.times)
    assert np.allclose(np.diff(m.times)[:-1], 0.01)


def test_scoring_twice_gives_the_same(prepared):
    a, b = score_pose(prepared, KNOWN_POSE), score_pose(prepared, KNOWN_POSE)
    assert a.cost == b.cost and np.array_equal(a.Q_adjusted, b.Q_adjusted)


def test_the_cost_is_lowest_near_the_known_pose(prepared):
    x = np.array([getattr(KNOWN_POSE, f) for f in POSE_FIELDS])
    far = np.array([getattr(shifted(KNOWN_POSE, "toward_thumb_mm", 25.0), f) for f in POSE_FIELDS])
    assert path_cost(prepared, x) < path_cost(prepared, far)
    assert score_pose(prepared, KNOWN_POSE).cost == path_cost(prepared, x)


def _with_postures(track, start_s, end_s, q):
    """``track`` with the posture ``q`` held over the instants from ``start_s`` to ``end_s``; the bite unchanged.

    The observed ranges are those of the new movement, as the retargeting would give them.
    """
    times = track.retarget.times_s
    Q = track.retarget.Q.copy()
    Q[(times >= start_s - 1e-9) & (times <= end_s + 1e-9)] = q
    degrees = np.degrees(Q)
    observed = {name: (float(degrees[:, j].min()), float(degrees[:, j].max())) for j, name in enumerate(JOINTS)}
    return dataclasses.replace(track, retarget=dataclasses.replace(track.retarget, Q=Q, observed_range_deg=observed))


def test_a_hand_held_at_the_mouth_is_not_a_head_hit(synthetic_track):
    mouth = int(np.argmin(np.abs(synthetic_track.retarget.times_s - synthetic_track.bite.mouth_time_s)))
    track = _with_postures(synthetic_track, 2.7, 3.3, synthetic_track.retarget.Q[mouth])
    p = prepare(track, tracked_config(track))
    held = (track.retarget.times_s >= 2.7 - 1e-9) & (track.retarget.times_s <= 3.3 + 1e-9)
    assert not head_counts(p, KNOWN_POSE)[held].any()
    assert head_counts(p, KNOWN_POSE)[~held].any()
    r = score_pose(p, KNOWN_POSE)
    assert r.status == "feasible" and r.reason == _feasible(r)


def test_a_utensil_through_the_head_away_from_the_mouth_is_a_hit(synthetic_track):
    # At the mouth instant's posture turned 20 degrees in shoulder rotation, the working end is about 10 cm
    # from the mouth and the spoon's handle passes through the head; held there during the return.
    mouth = int(np.argmin(np.abs(synthetic_track.retarget.times_s - synthetic_track.bite.mouth_time_s)))
    q = synthetic_track.retarget.Q[mouth].copy()
    q[JOINTS.index("shoulder_rotation")] -= np.radians(20.0)
    track = _with_postures(synthetic_track, 3.6, 3.7, q)
    p = prepare(track, tracked_config(track))
    r = score_pose(p, KNOWN_POSE)
    depth = -r.adjusted.clearance_mm["head"]
    assert r.status == "infeasible" and r.reason == HITS_INTO.format(d=up(depth), part="head", t=3.6)
    assert r.reason.startswith("The utensil goes ") and r.reason.endswith(" mm into the head at 3.60 s.")
    assert r.recorded.clearance_mm["head"] < 0.0 and r.adjusted.clearance_mm["head"] < 0.0


def _held_at_mouth(track):
    """``track`` with the mouth instant's posture held from 2.7 s to 3.3 s, and the held instants outside its window."""
    mouth = int(np.argmin(np.abs(track.retarget.times_s - track.bite.mouth_time_s)))
    held_track = _with_postures(track, 2.7, 3.3, track.retarget.Q[mouth])
    times = held_track.retarget.times_s
    window = (times >= track.bite.mouth_window_s[0] - 1e-9) & (times <= track.bite.mouth_window_s[1] + 1e-9)
    held = (times >= 2.7 - 1e-9) & (times <= 3.3 + 1e-9)
    return held_track, held & ~window


@pytest.mark.parametrize("pose", [Pose(35.1, 6.9, 38.6, 2.0, 20.7, 5.7), Pose(8.9, 37.1, 29.6, 19.1, 37.5, -49.8)])
def test_a_utensil_pushed_into_the_face_near_the_mouth_is_a_hit(synthetic_track, pose):
    # The working end is within 80 mm of the mouth but 40 mm or more behind the face: in the nose or the cheek.
    track, held_outside = _held_at_mouth(synthetic_track)
    p = prepare(track, tracked_config(track, check_hand=False))
    assert held_outside.any() and head_counts(p, pose)[held_outside].all()
    assert score_pose(p, pose).status != "feasible"


def test_a_spoon_in_the_mouth_is_exempt(synthetic_track):
    track, held_outside = _held_at_mouth(synthetic_track)
    p = prepare(track, tracked_config(track))
    assert not head_counts(p, KNOWN_POSE)[held_outside].any()
    assert score_pose(p, KNOWN_POSE).status == "feasible"


@pytest.mark.parametrize("ahead_mm, off_mm, inside", [
    (-39.9, 0.0, True), (-40.1, 0.0, False),          # depth behind the mouth's plane
    (0.0, 39.9, True), (0.0, 40.1, False),            # distance off the face's forward axis
    (79.9, 0.0, True), (80.1, 0.0, False),            # distance in front
    (-39.9, 39.9, True), (79.9, 39.9, True)])
def test_the_mouths_zone_is_a_cylinder_along_the_face(ahead_mm, off_mm, inside):
    forward = np.array([[np.cos(0.3), np.sin(0.3), 0.0]])
    across = np.array([[-np.sin(0.3), np.cos(0.3), 0.0]])
    offset = (ahead_mm * forward + off_mm * across) / 1000.0
    assert in_mouth_zone(offset, forward, (0.040, 0.040, 0.080))[0] == inside


# --- the final review's findings --------------------------------------------------------------------------------

def test_the_feasible_sentence_gives_the_change_and_never_says_the_recorded_movement_works(prepared):
    """C1: feasible is judged on the adjusted movement, so its sentence says how much the movement changed."""
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 10.0))
    assert r.status == "feasible"
    assert r.reason == (f"This pose completes the bite when the recorded movement is changed by {r.change.rms_deg:.1f} "
                        f"degrees RMS, at most {r.change.max_deg:.1f} degrees "
                        f"({r.change.max_joint.replace('_', ' ')}).")
    assert "works" not in r.reason


def _shifted_in_time(track, by_s):
    """``track`` with every time moved ``by_s`` later: the same movement, as if the clip had started earlier."""
    raw = dataclasses.replace(track.raw, times_s=track.raw.times_s + by_s)
    ret = dataclasses.replace(track.retarget, times_s=track.retarget.times_s + by_s)
    b = track.bite
    bite = dataclasses.replace(b, mouth_time_s=b.mouth_time_s + by_s, load_time_s=b.load_time_s + by_s,
                               mouth_window_s=tuple(t + by_s for t in b.mouth_window_s),
                               load_window_s=tuple(t + by_s for t in b.load_window_s))
    return dataclasses.replace(track, raw=raw, retarget=ret, bite=bite)


def test_the_replays_movement_is_in_the_clips_time(synthetic_track):
    """I3: the movement a holder is replayed on starts at the first tracked instant, not at 0."""
    track = _shifted_in_time(synthetic_track, 0.5)
    r = score_pose(prepare(track, tracked_config(track)), KNOWN_POSE)
    for variant in ("recorded", "adjusted"):
        m = r.to_movement(variant)
        assert m.times[0] == track.retarget.times_s[0] == pytest.approx(0.5)
        assert m.times[-1] == track.retarget.times_s[-1]
        assert np.allclose(np.diff(m.times)[:-1], 0.01)
    unshifted = score_pose(prepare(synthetic_track, tracked_config(synthetic_track)), KNOWN_POSE).to_movement("adjusted")
    m = r.to_movement("adjusted")
    assert np.allclose(m.times, unshifted.times + 0.5, atol=1e-12, rtol=0)
    assert np.allclose(m.Q, unshifted.Q, atol=1e-9, rtol=0)
    assert m.phases == unshifted.phases


@pytest.fixture(scope="module")
def starts_in_the_food():
    """The standard clip cut just after the scoop (1.0 s): the load is its first instant (spec 5.7)."""
    raw = standard_raw()
    keep = raw.times_s >= 1.1 - 1e-9
    cut = dataclasses.replace(raw, times_s=raw.times_s[keep], detected=raw.detected[keep],
                              joints={k: v[keep] for k, v in raw.joints.items()})
    track = make_track(cut, 170.0, "right", load_defaults())
    assert track.bite.load_time_s == track.retarget.times_s[0]
    return prepare(track, tracked_config(track))


def test_a_load_at_the_first_instant_is_adjusted(starts_in_the_food):
    """I4: an end instant that is the load is adjusted like any other, so the working end reaches the scoop."""
    reach = load_defaults()["video"]["tube_max_reach_mm"].value
    r = score_pose(starts_in_the_food, shifted(KNOWN_POSE, "toward_thumb_mm", 15.0))
    assert r.recorded.scoop_gap_mm > 10.0
    assert r.adjusted.scoop_gap_mm < reach and not r.reason.startswith("The working end stays")
    assert not np.array_equal(r.Q_adjusted[0], r.Q_recorded[0])


def test_an_end_instant_outside_the_bite_keeps_no_change(prepared):
    """I4: the standard clip starts before the load window and ends in the return: both ends stay as recorded."""
    r = score_pose(prepared, shifted(KNOWN_POSE, "toward_thumb_mm", 25.0))
    assert r.phases[0] == "load" and not prepared.plan.load_window[0] and r.phases[-1] == "return"
    assert np.array_equal(r.Q_adjusted[0], r.Q_recorded[0]) and np.array_equal(r.Q_adjusted[-1], r.Q_recorded[-1])


@pytest.mark.parametrize("d, t, words", [
    (1.975, 0.13, "The utensil comes within 1.97 mm of the trunk at 0.13 s; the margin is 2 mm."),
    (1.9999999, 0.1, "The utensil comes within 1.99 mm of the trunk at 0.10 s; the margin is 2 mm."),
    (0.0, 1.0, "The utensil comes within 0.00 mm of the trunk at 1.00 s; the margin is 2 mm."),
    (-0.004, 2.5, "The utensil goes 0.01 mm into the trunk at 2.50 s."),
    (-3.456, 2.5, "The utensil goes 3.46 mm into the trunk at 2.50 s."),
])
def test_a_hit_says_how_near_or_how_deep(d, t, words):
    """I7: a shortfall of a hundredth reads as one, never as a deep hit, and never as the margin itself."""
    assert _hit("trunk", d, t, 2.0) == words


def test_shown_clearances_never_contradict_the_verdict():
    assert down(1.9999999999999998) == 1.99 and down(2.0) == 2.0 and down(2.004) == 2.0 and down(-0.001) == -0.01
    assert up(0.0001) == 0.01 and up(3.0) == 3.0


def test_the_gap_that_stays_is_given_to_a_tenth():
    """M2: a gap just over the 5 mm reach never reads as "stays 5 mm"."""
    assert STAYS_AWAY.format(g=5.04, what="scoop") == ("The working end stays 5.0 mm from the scoop however the "
                                                       "movement is adjusted.")


def test_limits_the_adjustment_leaves_broken_are_warnings(synthetic_track):
    """I8: an adjusted movement still tilted beyond the tolerance, or off the mouth's axis, is warned about."""
    settings = (("bite.spoon_level_tolerance_deg", 0.0), ("bite.mouth_cone_half_angle_deg", 0.0))
    p = prepare(synthetic_track, tracked_config(synthetic_track, overrides=settings))
    r = score_pose(p, KNOWN_POSE)
    tilt = STILL_TILTS.format(utensil="spoon", d=r.adjusted.carry_max_tilt_deg, t=0.0)
    cone = STILL_OFF_AXIS.format(d=r.adjusted.mouth_cone_deg, t=0.0)
    assert tilt in r.warnings and cone in r.warnings
    assert tilt.startswith("After the adjustment the spoon still tilts up to ") and tilt.endswith("; the limit is 0.0.")
    assert cone.startswith("After the adjustment the working end still approaches the mouth ")
    assert cone.endswith(" degrees off the face's forward direction; the limit is 0.0.")
    assert STILL_TILTS.format(utensil="spoon", d=15.3, t=15.0) == ("After the adjustment the spoon still tilts up to "
                                                                   "15.3 degrees while carrying; the limit is 15.0.")
    plain = score_pose(prepare(synthetic_track, tracked_config(synthetic_track)), KNOWN_POSE)
    assert not any(w.startswith("After the adjustment") for w in plain.warnings)
