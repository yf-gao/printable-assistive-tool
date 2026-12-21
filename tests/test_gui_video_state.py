"""The interface's video setup and the run it builds (no NiceGUI)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from easybite.condition import list_presets
from easybite.gui import video
from easybite.gui.state import FieldError, GuiState, to_config
from easybite.gui.video import (CLIP_TYPES, VideoRun, VideoSetup, is_landmarks_file, locked_values, open_track,
                                safe_name, timeline, video_prepared, video_run)
from easybite.values import ConfigError
from easybite.video.io import read_track, write_landmarks
from easybite.video.run import tracked_prepared
from video_fixtures import synthetic_track_file  # noqa: F401  (a fixture)


def _setup(path, **fields) -> VideoSetup:
    return VideoSetup(track=open_track(path), track_path=path, **fields)


def test_a_video_setup_builds_the_command_lines_run(synthetic_track_file):
    setup = VideoSetup(track=open_track(synthetic_track_file), track_path=synthetic_track_file)
    ours = video_prepared(setup, GuiState())
    theirs = tracked_prepared(read_track(synthetic_track_file), utensil="spoon", hand_posture="clip", overrides=(),
                              check_hand=True, mouth_time_s=None, load_time_s=None)
    assert ours.cfg == theirs.cfg and np.array_equal(ours.p_palm, theirs.p_palm)


def test_the_setups_person_conditions_and_scene_do_not_reach_a_video_run(synthetic_track_file):
    condition = next(name for name in list_presets() if name != "healthy")
    state = GuiState(height_cm=150.0, ticked_conditions=[condition], dishes=["bowl"], table_height_cm=60.0)
    # the run is the track's: 170 cm, healthy, no dish, the bite's table
    prepared = video_prepared(VideoSetup(track=open_track(synthetic_track_file)), state)
    cfg = prepared.cfg
    assert cfg.person.height_cm == 170.0 and cfg.conditions == ("healthy",) and cfg.scene.no_dish
    assert cfg.scene.table_height_cm == pytest.approx(100.0 * prepared.track.bite.table_height_m)


def test_the_default_hand_posture_and_the_utensil_reach_the_run(synthetic_track_file):
    clip_hand = video_prepared(_setup(synthetic_track_file), GuiState()).cfg
    assert "hand_posture" in dict(clip_hand.overrides)
    cfg = video_prepared(_setup(synthetic_track_file, hand_posture="default"), GuiState(utensil="fork")).cfg
    assert "hand_posture" not in dict(cfg.overrides)
    assert cfg.utensil == "fork"


def test_typed_instants_move_the_bite(synthetic_track_file):
    setup = _setup(synthetic_track_file)
    kept = setup.track.bite.mouth_time_s
    times = setup.track.retarget.times_s
    step = float(times[1] - times[0])
    moved = video_prepared(_setup(synthetic_track_file, mouth_time_s=kept + 0.2), GuiState())
    assert moved.track.bite.mouth_time_s - kept == pytest.approx(0.2, abs=step / 2 + 1e-9)


def test_a_refused_instant_names_the_timeline(synthetic_track_file):
    track = open_track(synthetic_track_file)
    with pytest.raises(FieldError) as e:
        video_prepared(VideoSetup(track=track, load_time_s=track.bite.mouth_time_s), GuiState())
    assert e.value.field == "timeline"
    assert str(e.value).startswith("--load-time")
    with pytest.raises(FieldError) as e:
        video_prepared(VideoSetup(track=track, mouth_time_s=float(track.retarget.times_s[-1]) + 5.0), GuiState())
    assert e.value.field == "timeline" and str(e.value).startswith("--mouth-time")


def test_a_missing_utensil_names_the_utensil(synthetic_track_file, tmp_path):
    missing = str(tmp_path / "missing.stl")
    with pytest.raises(FieldError) as level_1:
        to_config(GuiState(utensil=missing))
    with pytest.raises(FieldError) as e:
        video_prepared(_setup(synthetic_track_file), GuiState(utensil=missing))
    assert e.value.field == "utensil" and str(e.value) == str(level_1.value)


def test_any_other_refusal_names_the_video_group(synthetic_track_file):
    with pytest.raises(FieldError) as e:
        video_prepared(_setup(synthetic_track_file, hand_posture="fist"), GuiState())
    assert e.value.field == "video"
    assert str(e.value) == "the hand posture is one of clip, default, got 'fist'"


def test_a_file_that_is_not_a_track_is_refused_with_read_tracks_sentence(tmp_path):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"config": {}, "poses": []}), encoding="utf-8")
    hello = tmp_path / "x.json"
    hello.write_bytes(b"hello")
    for path in (result, hello):
        with pytest.raises(ConfigError) as theirs:
            read_track(path)
        with pytest.raises(FieldError) as e:
            open_track(path)
        assert e.value.field == "video" and str(e.value) == str(theirs.value)


def test_a_landmarks_file_is_told_from_a_track(tmp_path, synthetic_track_file):
    landmarks = tmp_path / "clip.landmarks.json"
    write_landmarks(landmarks, read_track(synthetic_track_file).raw)
    text = tmp_path / "notes.json"
    text.write_text("not a file of easybite", encoding="utf-8")
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert is_landmarks_file(landmarks)
    assert not is_landmarks_file(synthetic_track_file)
    assert not is_landmarks_file(text)
    assert not is_landmarks_file(result)
    assert not is_landmarks_file(tmp_path / "missing.json")


def test_safe_name_keeps_no_part_of_a_path():
    assert safe_name("../../My clip (1).MOV", CLIP_TYPES, "clip") == "My_clip__1_.mov"
    with pytest.raises(ConfigError):
        safe_name("notes.txt", CLIP_TYPES, "clip")
    assert safe_name("C:\\Users\\me\\eating.mp4", CLIP_TYPES, "clip") == "eating.mp4"
    assert safe_name(".mp4", CLIP_TYPES, "clip") == "clip.mp4"


def test_locked_values_are_the_tracks(synthetic_track_file):
    prepared = video_prepared(_setup(synthetic_track_file), GuiState(height_cm=150.0, arm="left"))
    scene = prepared.cfg.scene
    assert locked_values(prepared) == {"height_cm": 170.0, "arm": "right", "seat_height_cm": scene.seat_height_cm,
                                       "table_height_cm": scene.table_height_cm,
                                       "edge_distance_cm": scene.edge_distance_cm}
    assert locked_values(prepared)["table_height_cm"] == prepared.cfg.scene.table_height_cm
    assert locked_values(prepared)["table_height_cm"] == pytest.approx(100.0 * prepared.track.bite.table_height_m)


def test_the_timeline_spans_the_movement_and_holds_the_bites_instants(synthetic_track_file):
    prepared = video_prepared(_setup(synthetic_track_file), GuiState())
    times, bite = prepared.track.retarget.times_s, prepared.track.bite
    line = timeline(prepared)
    assert (line.start_s, line.end_s) == (float(times[0]), float(times[-1]))
    assert line.step_s == float(times[1] - times[0])
    assert (line.load_s, line.mouth_s) == (bite.load_time_s, bite.mouth_time_s)
    assert line.start_s < line.load_s < line.mouth_s < line.end_s


def test_a_video_run_is_built_apart_from_the_setups_prepared(synthetic_track_file, monkeypatch):
    checked = []
    real_run_files = video.run_files

    def run_files(cfg):
        checked.append(cfg)
        return real_run_files(cfg)

    monkeypatch.setattr(video, "run_files", run_files)
    setup = _setup(synthetic_track_file, hand_posture="default", mouth_time_s=None)
    state = GuiState()
    run = video_run(setup, state)
    assert isinstance(run, VideoRun)
    assert run.prepared.sim is not video_prepared(setup, state).sim
    assert checked == [run.prepared.cfg]
    assert (run.track_path, run.hand_posture, run.mouth_time_s, run.load_time_s) == (
        synthetic_track_file, "default", None, None)
    with pytest.raises(ConfigError):
        video_run(VideoSetup(track=setup.track), state)
