"""The interface's video setup and the run it builds (no NiceGUI)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from easybite.condition import list_presets
from easybite.gui import video
from easybite.gui.state import PLAYBACK_FPS, FieldError, GuiState, HolderState, holder_lines, holder_shape, to_config
from easybite.gui.video import (CANCELLED, CLIP_TYPES, VARIANTS, VIDEO_COLUMNS, VideoRun, VideoSetup,
                                default_variant, is_landmarks_file, locked_values, movement_frames, movements,
                                open_track,
                                safe_name, timeline, variant_title, video_first_to_watch, video_frames,
                                video_generate, video_notes, video_playable, video_prepared, video_report_files,
                                video_run, video_table_rows)
from easybite.holder.assemble import HolderRequest
from easybite.holder.replay import Hit, Replay
from easybite.pose import Pose
from easybite.report import pose_option, pose_words
from easybite.values import ConfigError
from easybite.video.bite import NO_BITE, NO_TIME_BEFORE_MOUTH
from easybite.video.io import read_track, write_landmarks
from easybite.video.optimize import TrackedPoseResult, joint_words
from easybite.video.report import (CLAIMS, COLUMNS, REJECTED_NO_REPLAY, REPLAY_ADJUSTED, SEARCH_NOTE, row_cells,
                                   tracked_rows, write_result)
from easybite.video.run import tracked_prepared
from easybite.video.search import search
from easybite.video.track import tracking_warnings
from video_fixtures import synthetic_track_file, weak_track_file  # noqa: F401  (fixtures)
from video_standins import KNOWN_POSE

THROUGH_THE_HAND = Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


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


def test_names_only_names_each_file_and_leaves_the_folder_out(tmp_path):
    folder = tmp_path / "easybite-video-abc"
    inside = folder / "tmp1x_y" / "dinner.landmarks.json"
    message = f"[Errno 28] No space left on device: '{inside}'; cannot write in {folder}, nor in {folder}/tmp1x_y."
    assert video.names_only(message, folder) == ("[Errno 28] No space left on device: 'dinner.landmarks.json'; "
                                                 "cannot write in , nor in tmp1x_y.")
    elsewhere = f"{tmp_path}/easybite-video-abcdef/x.json and {tmp_path}/other.json"
    assert video.names_only(elsewhere, folder) == elsewhere        # another folder, even one whose name starts so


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


def test_the_bites_own_refusals_name_the_timeline(synthetic_track_file, monkeypatch):
    late = NO_TIME_BEFORE_MOUTH.format(t=0.12, h=0.25, s=0.04)
    for message in (NO_BITE, late):
        def refuse(*args, message=message, **kwargs):
            raise ConfigError(message)

        monkeypatch.setattr(video, "tracked_prepared", refuse)
        with pytest.raises(FieldError) as e:
            video_prepared(_setup(synthetic_track_file), GuiState())
        assert e.value.field == "timeline" and str(e.value) == message


# --- a video run's results ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def run(synthetic_track_file):
    """A video run on the synthetic track, made as the page makes one: the spoon, the clip's hand, no instants."""
    return video_run(_setup(synthetic_track_file), GuiState())


@pytest.fixture(scope="module")
def searched(synthetic_track_file):
    """The real video search on a run of the synthetic track, with a baseline that passes through the hand."""
    return search(video_run(_setup(synthetic_track_file), GuiState()).prepared, baseline=THROUGH_THE_HAND)


@pytest.fixture(scope="module")
def generated(run):
    """The known pose's holder on ``run``, as the page generates it: holder, replay, mesh, notes."""
    return video_generate(run, KNOWN_POSE, HolderRequest())


def _changed(searched) -> TrackedPoseResult:
    return next(r for r in searched.shortlist if r.change is not None and r.change.max_deg > 0)


def _result(status: str) -> TrackedPoseResult:
    """A result with only a status that means anything: enough for the choice of the row to watch."""
    return TrackedPoseResult(THROUGH_THE_HAND, status, "", None, None, None, (), None, np.zeros(2), ("carry",) * 2,
                             np.zeros((2, 11)), None)


def test_the_video_columns_are_the_terminals_with_the_warnings_before_the_status():
    assert VIDEO_COLUMNS == (*COLUMNS[:-1], ("warnings", "warnings"), COLUMNS[-1])
    assert VIDEO_COLUMNS[-1][0] == "status"
    assert VARIANTS == ("recorded", "adjusted")
    assert CANCELLED == "The search was cancelled; a cancelled video search keeps no results."


def test_the_pages_rows_hold_the_terminals_numbers(searched):
    rows = video_table_rows(tracked_rows(searched))
    assert [row["label"] for row in rows] == [label for label, _ in tracked_rows(searched)]
    for row, (label, r) in zip(rows, tracked_rows(searched)):
        assert {k: row[k] for k, _ in COLUMNS} == row_cells(label, r)
        assert row["warnings"] == (str(len(r.warnings)) if r.warnings else "")
        assert row["playable"] is (r.status != "rejected") and row["exportable"] is False and row["points"] == []
        assert row["lines"][0] == r.reason and all(w in row["lines"] for w in r.warnings)
        assert row["pose_words"] == pose_words(r.pose)
    feasible = _changed(searched)
    row = rows[[r for _, r in tracked_rows(searched)].index(feasible)]
    assert row["lines"][1].startswith("recorded: mouth gap ") and row["lines"][2].startswith("adjusted: mouth gap ")
    assert row["lines"][3].startswith("change to the movement: RMS ")
    assert not any(line.startswith((" ", "- ")) for line in row["lines"])


def test_a_rejected_pose_has_no_numbers_and_cannot_be_watched(searched):
    baseline = searched.baseline
    assert baseline.status == "rejected"
    row = video_table_rows([("your pose", baseline)])[0]
    assert row["mouth_gap"] == row["carry_tilt"] == row["change"] == row["hand_clearance"] == ""
    assert row["status"] == "rejected" and row["playable"] is False and not video_playable(baseline)
    assert row["lines"] == [baseline.reason, *baseline.warnings]
    first = searched.shortlist[0]
    assert video_first_to_watch([("your pose", baseline), ("A", first)]) == "A"
    assert video_first_to_watch([("your pose", baseline)]) is None
    assert default_variant(baseline) == "recorded" and default_variant(first) == "adjusted"


def test_the_first_to_watch_is_the_first_feasible_else_the_first_playable():
    rows = [("your pose", _result("rejected")), ("A", _result("needs_adjustment")), ("B", _result("feasible")),
            ("C", _result("feasible"))]
    assert video_first_to_watch(rows) == "B"
    rows = [("your pose", _result("rejected")), ("A", _result("infeasible")), ("B", _result("needs_adjustment"))]
    assert video_first_to_watch(rows) == "A"
    assert video_first_to_watch([("your pose", _result("rejected"))]) is None
    assert video_first_to_watch([]) is None


def test_a_row_offers_the_recorded_movement_and_its_adjusted_one_when_it_has_one(searched):
    baseline, first = searched.baseline, searched.shortlist[0]
    assert baseline.status == "rejected" and first.Q_adjusted is not None
    assert movements(first) == ("recorded", "adjusted") == VARIANTS
    assert movements(baseline) == ("recorded",)
    without = dataclasses.replace(first, Q_adjusted=None, adjusted=None, change=None)
    assert movements(without) == ("recorded",)
    for r in (baseline, first, without):
        assert default_variant(r) == movements(r)[-1]                  # the same condition decides both


def test_frames_are_in_clip_time_at_the_playback_rate(run, searched):
    r = searched.shortlist[0]
    frames, times, phases = video_frames(run.prepared.sim, r, "adjusted")
    assert times[0] == pytest.approx(r.times_s[0]) and times[-1] == pytest.approx(r.times_s[-1])
    assert np.allclose(np.diff(times)[:-1], 1 / PLAYBACK_FPS) and len(frames) == len(times) == len(phases)
    assert phases[0] == r.phases[0] and set(phases) <= set(r.phases)
    assert all(isinstance(t, float) for t in times)
    # an instant takes the phase of the last tracked instant at or before it
    for t, phase in zip(times, phases):
        assert phase == r.phases[int(np.searchsorted(r.times_s, t + 1e-9, side="right")) - 1]


def test_movement_frames_interpolate_the_postures_between_tracked_instants(run):
    sim = run.prepared.sim
    times_s = np.array([1.0, 1.1, 1.2])
    Q = np.zeros((3, 11))
    Q[:, 0] = [0.0, 0.2, 0.4]
    frames, times, phases = movement_frames(sim, times_s, Q, ("reach", "carry", "mouth"), fps=20)
    assert times == pytest.approx([1.0, 1.05, 1.1, 1.15, 1.2])
    assert phases == ["reach", "reach", "carry", "carry", "mouth"]
    halfway = sim.frame(np.r_[0.1, np.zeros(10)])
    assert all(np.allclose(frames[1][name][0], halfway[name][0]) for name in halfway)


def test_the_two_variants_differ_where_the_movement_was_changed(run, searched):
    r = _changed(searched)
    recorded, rec_times, _ = video_frames(run.prepared.sim, r, "recorded")
    adjusted, adj_times, _ = video_frames(run.prepared.sim, r, "adjusted")
    assert rec_times == adj_times
    assert any(not np.allclose(a[name][0], b[name][0]) for a, b in zip(recorded, adjusted) for name in a)


def test_a_variant_without_a_movement_is_a_value_error(run, searched):
    baseline = searched.baseline
    for variant in VARIANTS:
        with pytest.raises(ValueError):
            video_frames(run.prepared.sim, baseline, variant)
    with pytest.raises(ValueError):
        video_frames(run.prepared.sim, searched.shortlist[0], "smoothed")
    with pytest.raises(ValueError):
        variant_title("your pose", baseline, "adjusted")


def test_the_title_names_the_movement_and_its_change(searched):
    r = searched.shortlist[0]
    assert variant_title("A", r, "recorded") == "A, recorded movement"
    assert variant_title("A", r, "adjusted") == f"A, adjusted movement (changed by {r.change.rms_deg:.1f} degrees RMS)"


def test_the_notes_are_the_tracking_warnings_the_search_note_and_the_claims(run, weak_track_file):
    weak = video_run(_setup(weak_track_file), GuiState())
    warnings = tracking_warnings(weak.prepared.track, weak.prepared.defaults)
    assert warnings
    assert video_notes(weak, True) == [*warnings, SEARCH_NOTE, *CLAIMS]
    assert video_notes(weak, False) == [*warnings, *CLAIMS]
    assert video_notes(run, False) == [*tracking_warnings(run.prepared.track, run.prepared.defaults), *CLAIMS]


def test_the_report_files_are_the_command_lines_three(run, searched, tmp_path):
    files = video_report_files(run, tracked_rows(searched), searched=True)
    paths = write_result(tmp_path, run.prepared, tracked_rows(searched), track_path=run.track_path,
                         hand_posture="clip", mouth_time_s=None, load_time_s=None, searched=True)
    assert files == {p.name: p.read_bytes() for p in paths}
    assert list(files) == ["result.json", "report.html", "track.json"]


def test_a_holder_is_generated_on_its_own_model_and_says_which_movement_was_replayed(run, monkeypatch):
    worked_on = []
    real_tracked_holder = video.tracked_holder

    def tracked_holder(prepared, pose, request):
        worked_on.append(prepared)
        return real_tracked_holder(prepared, pose, request)

    monkeypatch.setattr(video, "tracked_holder", tracked_holder)
    run.prepared.sim.set_pose(THROUGH_THE_HAND)
    holder, replay, mesh, notes = video_generate(run, KNOWN_POSE, HolderRequest())
    assert run.prepared.sim.pose == THROUGH_THE_HAND
    assert len(worked_on) == 1 and worked_on[0] is not run.prepared and worked_on[0].sim is not run.prepared.sim
    assert worked_on[0].cfg == run.prepared.cfg
    assert holder.outcome == "built" and replay is not None and notes["replayed_on"] == "adjusted"
    change = notes["change"]
    assert notes["replay_line"] == REPLAY_ADJUSTED.format(rms=change["rms_deg"], max=change["max_deg"],
                                                          joint=joint_words(change["max_joint"]))
    assert notes["score_command"].startswith(f"easybite score --track {run.track_path.name} {pose_option(KNOWN_POSE)}")
    assert np.allclose(mesh.vertices, holder_shape(holder).vertices)


def test_holder_lines_put_the_replay_line_after_the_replays_sentence(generated):
    holder = dataclasses.replace(generated[0], warnings=("A first warning.", "A second warning."))
    line = "The replay used the adjusted movement, which differs from the recorded one by 1.0 degrees RMS."
    hits = Replay("hits", (Hit("trunk", None, 0.0, 0.0, "carry", 1.2, 0.4),), "The holder hits the trunk.")
    clear = Replay("clear", (), "The holder clears the table and body.")
    notes = {"replay_line": line}
    assert holder_lines(HolderState(holder=holder, replay=hits, notes=notes)) == \
        [hits.reason, line, holder.reason, *holder.warnings]
    assert holder_lines(HolderState(holder=holder, replay=clear, notes=notes)) == \
        [holder.reason, *holder.warnings, clear.reason, line]
    assert holder_lines(HolderState(holder=holder, replay=None, notes={"replay_line": REJECTED_NO_REPLAY})) == \
        [holder.reason, *holder.warnings, REJECTED_NO_REPLAY]
    assert holder_lines(HolderState(holder=holder, replay=clear, notes=None)) == \
        [holder.reason, *holder.warnings, clear.reason]
    assert holder_lines(HolderState(holder=holder, replay=None, notes={"replay_line": None})) == \
        [holder.reason, *holder.warnings]
