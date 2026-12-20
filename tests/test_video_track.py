"""A complete track: the synthetic clip's track and its level 1 run, a left arm, refusals, and the test clip's gate."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from easybite.evaluate import RunConfig, build
from easybite.person import Person
from easybite.values import ConfigError, load_defaults, with_overrides
from easybite.video.bite import CARRY_TOO_SHORT
from easybite.video.io import read_landmarks, read_track, write_track
from easybite.video.retarget import mirrored
from easybite.video.run import kinematic_config, tracked_config
from easybite.video.track import (CAMERA_TURNED, PITCH_FROM_PERSON, find_bite_again, frames_between, make_track,
                                  track_lines, tracking_warnings, with_instants)
from video_fixtures import clip, defaults, facts  # noqa: F401  (fixtures)
from video_standins import standard_raw

DATA = Path(__file__).resolve().parent / "data" / "video"


@pytest.fixture(scope="module")
def synthetic_track():
    """The standard synthetic clip's track at 170 cm, right arm, made once for this module."""
    return make_track(standard_raw(), 170.0, "right", load_defaults())


@pytest.fixture(scope="module")
def test_clip_track():
    """The test clip's track: the committed landmarks of Eating-test.mp4, a child 115 cm tall, right arm."""
    return make_track(read_landmarks(DATA / "eating_test_landmarks.json"), 115.0, "right", load_defaults())


def test_a_synthetic_clip_becomes_a_track(defaults, clip, facts):
    t = make_track(clip, 170.0, "right", defaults)
    assert abs(t.camera_pitch_deg - 15.0) < 1.0 and t.camera_pitch_from == "person"
    assert abs(t.bite.mouth_time_s - facts["mouth_time_s"]) < 0.05
    cfg = tracked_config(t)
    assert cfg.scene.no_dish and cfg.scene.table_height_cm == pytest.approx(100 * t.bite.table_height_m)
    assert dict(cfg.overrides)["hand_posture"] == t.bite.hand_posture
    assert "hand_posture" not in dict(tracked_config(t, hand_posture="default").overrides)
    build(cfg)                                              # an ordinary level 1 model


def test_a_left_arm_clip(defaults, clip):
    t = make_track(mirrored(clip), 170.0, "left", defaults)
    np.testing.assert_allclose(t.retarget.Q, make_track(clip, 170.0, "right", defaults).retarget.Q, atol=1e-9)
    assert tracked_config(t).person.arm == "left"


def test_body_cannot_be_changed_after_tracking(defaults, clip):
    with pytest.raises(ConfigError, match="easybite track"):
        tracked_config(make_track(clip, 170.0, "right", defaults), overrides=(("body.forearm", 0.2),))


def test_the_track_keeps_the_landmarks_as_given(defaults, clip):
    left = mirrored(clip)                                   # can be tracked again for the other arm
    t = make_track(left, 170.0, "left", defaults)
    assert t.raw is left and t.arm == "left"


def test_the_run_has_the_tracks_person_body_and_table(synthetic_track):
    t = synthetic_track
    cfg = tracked_config(t, utensil="fork", overrides=(("search.shortlist", 3),), check_hand=False)
    over = dict(cfg.overrides)
    assert cfg.person.height_cm == 170.0 and cfg.conditions == ("healthy",) and cfg.utensil == "fork"
    assert {k.removeprefix("body."): v for k, v in over.items() if k.startswith("body.")} == t.body
    assert over["search.shortlist"] == 3 and not cfg.check_hand
    assert [k for k, _ in cfg.overrides][-2:] == ["hand_posture", "search.shortlist"]
    assert cfg.scene.edge_distance_cm == pytest.approx(100 * t.bite.edge_distance_m)


@pytest.mark.parametrize("key, words", [
    ("body.forearm", r"^body proportions are part of the track: run 'easybite track' again on the track file "
                     r"with --set body\.forearm=VALUE to change one$"),
    ("hand_posture", r"^with --track, choose the hand with --hand-posture clip or --hand-posture default$"),
    ("joint.elbow_bend.range_max", r"^joint settings cannot be given with --track: the clip is the condition$"),
])
def test_what_the_clip_says_cannot_be_set(synthetic_track, key, words):
    with pytest.raises(ConfigError, match=words):
        tracked_config(synthetic_track, overrides=((key, 0.2),))


def test_a_typed_pitch_is_kept(defaults, clip):
    t = make_track(clip, 170.0, "right", defaults, camera_pitch_deg=12.0)
    assert t.camera_pitch_deg == 12.0 and t.camera_pitch_from == "typed"
    assert PITCH_FROM_PERSON not in track_lines(t)


def test_typed_body_fractions_are_named(defaults, clip):
    t = make_track(clip, 170.0, "right", defaults, typed_body={"forearm": 0.15})
    assert t.body["forearm"] == 0.15 and t.body_typed == ("forearm",)


def test_moving_an_instant_finds_the_bite_again(synthetic_track, defaults):
    t = synthetic_track
    assert with_instants(t, defaults, mouth_time_s=None, load_time_s=None) is t
    moved = with_instants(t, defaults, mouth_time_s=t.bite.mouth_time_s - 0.3, load_time_s=None)
    assert moved.bite.mouth_time_s == pytest.approx(t.bite.mouth_time_s - 0.3, abs=1e-9)
    assert moved.retarget is t.retarget and moved.body == t.body


def test_what_track_prints(synthetic_track):
    t = synthetic_track
    lines = track_lines(t)
    assert lines[:3] == ["The person was found in 100% of the 136 frames.",
                         "Camera pitch: 15.0 degrees down, measured from the person.", PITCH_FROM_PERSON]
    assert not any(line.startswith("Camera drift") for line in lines)          # not measured
    forearm = t.body["forearm"]
    assert f"Body forearm: {forearm:.3f} of stature, {forearm * 170:.1f} cm." in lines
    assert any(line.startswith("Fit error, wrist to mouth at the mouth instant: ") for line in lines)
    assert any(line.startswith("Range of elbow_bend: ") for line in lines)
    assert f"Mouth instant: {t.bite.mouth_time_s:.2f} s." in lines
    sim = build(kinematic_config(t.height_cm, t.body))
    hips = sim.data.xpos[sim.model.body("trunk").id][2]                         # the trunk body's world z
    assert (f"Table: {100 * (t.bite.table_height_m - hips):.1f} cm above the hips, just under the lowest point "
            f"the hand or the food reached over it.") in lines
    assert not any(line.startswith("Warning") or "could not be used" in line for line in lines)
    assert tracking_warnings(t, load_defaults()) == []


def test_fallbacks_and_trimmed_ends_are_named(synthetic_track):
    t = dataclasses.replace(synthetic_track, body_fell_back=("mouth_forward",), body_typed=("forearm",),
                            retarget=dataclasses.replace(synthetic_track.retarget, trimmed_s=(0.2, 0.0)))
    lines = track_lines(t)
    assert any(line.startswith("Body mouth_forward: ") and line.endswith(" (fell back to the default).")
               for line in lines)
    assert any(line.startswith("Body forearm: ") and line.endswith(" (typed).") for line in lines)
    assert "The clip's first 0.20 s and last 0.00 s could not be used." in lines
    assert ("The body proportion mouth_forward measured from the clip was not trusted; the usual value for the "
            "height is used.") in lines


@pytest.mark.parametrize("n, line", [
    (1, "1 frame was left out because the hand jumped (a tracking fault)."),
    (4, "4 frames were left out because the hand jumped between them (a tracking fault)."),
])
def test_frames_left_out_as_jumps_are_said(synthetic_track, n, line):
    t = dataclasses.replace(synthetic_track, retarget=dataclasses.replace(synthetic_track.retarget,
                                                                          trimmed_s=(0.13, 0.0), jump_frames=n))
    lines = track_lines(t)
    assert lines[lines.index(line) - 1] == "The clip's first 0.13 s and last 0.00 s could not be used."
    assert not any("jumped" in x for x in track_lines(synthetic_track))


def test_a_turning_camera_is_a_warning_after_the_facts(synthetic_track):
    raw = dataclasses.replace(synthetic_track.raw, camera_drift_deg={"roll": 1.0, "tilt": 6.4, "pan": 20.0})
    lines = track_lines(dataclasses.replace(synthetic_track, raw=raw))
    assert lines[-1] == CAMERA_TURNED.format(d=6.4) == ("The camera turned 6 degrees during the clip; "
                                                        "the spill check is less sure.")
    assert "Camera drift: roll 1.0, tilt 6.4, pan 20.0 degrees." in lines


def test_the_test_clip_meets_the_retargeting_gate(defaults):                  # spec 7.2.2
    raw = read_landmarks(DATA / "eating_test_landmarks.json")
    t = make_track(raw, 115.0, "right", defaults)
    e, i = t.retarget.error_series, int(np.argmin(np.abs(t.retarget.times_s - t.bite.mouth_time_s)))
    assert np.median(e["wrist_to_mouth_mm"]) <= 10.0
    assert e["wrist_to_mouth_mm"][i] <= 15.0
    assert np.median(e["palm_orientation_deg"]) <= 3.0


def _mouth_outside_head_m(sim) -> float:
    """How far the mouth site is outside the head's sphere, metres."""
    head = sim.model.geom("head/head").id
    gap = np.linalg.norm(sim.site_pos("mouth") - sim.data.geom_xpos[head])
    return float(gap - sim.model.geom_size[head][0])


def test_the_test_clips_mouth_is_outside_the_head_as_in_level_1(test_clip_track):
    """The clip moves the mouth; the head's sphere moves with it, so the mouth stays just outside it."""
    tracked = build(tracked_config(test_clip_track))
    default = build(RunConfig(person=Person(height_cm=test_clip_track.height_cm, arm="right")))
    assert test_clip_track.body["mouth_forward"] != load_defaults()["body"]["mouth_forward"].value
    assert _mouth_outside_head_m(tracked) > 0.0
    assert _mouth_outside_head_m(tracked) == pytest.approx(_mouth_outside_head_m(default), abs=1e-9)


def test_the_test_clips_bite_is_found_at_the_raised_hand(test_clip_track):
    """The child starts bent over the bowl, the wrist as near the mouth as at the bite: the hand must be raised."""
    b = test_clip_track.bite
    assert 4.4 <= b.mouth_time_s <= 5.0 and b.load_time_s <= b.mouth_time_s - 1.0
    assert CARRY_TOO_SHORT not in b.warnings                                 # the fingers come from the carry
    assert set(b.phases) == {"load", "carry", "mouth", "return"}


def test_the_test_clips_first_frames_are_left_out_as_a_jump(test_clip_track):
    """The tracker's hand jumps 21 cm toward the mouth after the fourth frame: those four frames are left out."""
    t = test_clip_track
    assert t.retarget.jump_frames >= 4 and t.retarget.trimmed_s[0] > 0.1
    assert t.bite.load_time_s >= t.raw.times_s[0] + 1.0 and 4.4 <= t.bite.mouth_time_s <= 5.0
    assert any("jumped" in line for line in track_lines(t))


def test_the_test_clips_table_is_under_the_hand_and_the_food(test_clip_track):
    """The child scoops from a tall bowl with the hand beside it: the plane is under the palm and forearm too,
    wherever they are over the table."""
    t = test_clip_track
    b = t.bite
    sim = build(kinematic_config(t.height_cm, t.body))
    edge_x = sim.dims.trunk_half_depth + b.edge_distance_m
    r, fr = sim.hand.palm_sphere_radius, sim.dims.forearm_radius
    for q in t.retarget.Q:
        sim.set_q(q)
        palm, frame = sim.site_pos("palm"), sim.site_mat("palm")
        elbow, wrist = sim.site_pos("elbow"), sim.site_pos("wrist")
        spheres = [(palm + frame @ c, r) for c in sim.hand.palm_spheres]
        spheres += [(elbow + k / 4 * (wrist - elbow), fr) for k in range(5)]
        assert all(p[2] - radius >= b.table_height_m for p, radius in spheres if p[0] > edge_x)
    assert b.table_height_m < b.scoop_point_m[2]
    assert b.edge_distance_m == pytest.approx(load_defaults()["scene"]["edge_distance_cm"].value / 100)


# --- the final review's findings --------------------------------------------------------------------------------

def test_the_tracking_warnings_are_one_sentence_each_and_track_prints_them(synthetic_track):
    """I6: every weakness of the tracking is worked out from the track alone, in the words track itself prints."""
    detected = synthetic_track.raw.detected.copy()
    detected[[10, 11]] = False
    raw = dataclasses.replace(synthetic_track.raw, detected=detected,
                              camera_drift_deg={"roll": 1.0, "tilt": 6.4, "pan": 20.0})
    t = dataclasses.replace(synthetic_track, raw=raw, body_fell_back=("forearm", "mouth_up"),
                            retarget=dataclasses.replace(synthetic_track.retarget, trimmed_s=(0.13, 0.05),
                                                         jump_frames=4))
    warnings = tracking_warnings(t, load_defaults())
    assert warnings == [
        "The person was not found in 2 of the 136 frames.",
        "The body proportions forearm, mouth_up measured from the clip were not trusted; the usual values for the "
        "height are used.",
        "The clip's first 0.13 s and last 0.05 s could not be used.",
        "4 frames were left out because the hand jumped between them (a tracking fault).",
        "The camera turned 6 degrees during the clip; the spill check is less sure."]
    lines = track_lines(t)
    assert lines[-len(warnings):] == warnings
    assert warnings[-1] not in tracking_warnings(t, with_overrides(load_defaults(), {"video.camera_drift_warn_deg": 10}))


@pytest.mark.parametrize("which", ["synthetic", "test clip"])
def test_the_bite_found_again_at_the_defaults_is_the_kept_one(tmp_path, synthetic_track, test_clip_track, which):
    """I5: a run finds the bite again with its own settings; at the packaged defaults it is the track's own, exactly,
    whether the track is the one just made or the one read back from its file."""
    t = synthetic_track if which == "synthetic" else test_clip_track
    write_track(tmp_path / "t.json", t)
    back = read_track(tmp_path / "t.json")
    for track in (t, back):
        again = find_bite_again(track, load_defaults()).bite
        for field in dataclasses.fields(again):
            a, b = getattr(again, field.name), getattr(t.bite, field.name)
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, field.name
    write_track(tmp_path / "again.json", find_bite_again(back, load_defaults()))
    assert (tmp_path / "again.json").read_bytes() == (tmp_path / "t.json").read_bytes()


def test_a_made_track_is_what_its_file_gives_back(tmp_path, synthetic_track):
    """The movement, body and bite of a new track are kept as the file keeps them (so I5 holds in memory too)."""
    write_track(tmp_path / "t.json", synthetic_track)
    back = read_track(tmp_path / "t.json")
    assert back.body == synthetic_track.body and back.height_cm == synthetic_track.height_cm
    ret, kept = back.retarget, synthetic_track.retarget
    assert np.array_equal(ret.Q, kept.Q) and np.array_equal(ret.times_s, kept.times_s)
    assert ret.observed_range_deg == kept.observed_range_deg and ret.trimmed_s == kept.trimmed_s
    for name in kept.finger_deg:
        np.testing.assert_array_equal(ret.finger_deg[name], kept.finger_deg[name])


def test_a_bite_setting_takes_effect_when_the_bite_is_found_again(synthetic_track):
    lower = find_bite_again(synthetic_track, with_overrides(load_defaults(), {"video.table_below_scoop_mm": 60.0}))
    assert lower.bite.table_height_m < synthetic_track.bite.table_height_m - 0.04


def test_frames_between_two_times_keep_the_clips_times(clip):
    """I10: --start and --end on a landmarks or track file keep the frames in the range, in clip time."""
    got = frames_between(clip, 1.0, 2.0)
    assert got.times_s[0] == pytest.approx(1.0) and got.times_s[-1] == pytest.approx(2.0) and len(got.times_s) == 31
    assert got.joints["mouth"].shape == (31, 3) and got.detected.shape == (31,)
    assert len(frames_between(clip, None, 1.0).times_s) == 31 and len(frames_between(clip, 4.0, None).times_s) == 16
    with pytest.raises(ConfigError, match=r"^No frame of the file lies between 9 and 10 s"):
        frames_between(clip, 9.0, 10.0)
