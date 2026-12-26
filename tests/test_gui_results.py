"""The results' plain helpers (no page): table rows, point rows, which row plays first, playback frames, run state.

Every result here is hand-built (``standins.played_pose``); nothing solves a bite.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile

import numpy as np
import pytest

from conftest import variant
from easybite import cli
from easybite.condition import JOINTS, load_condition, save_condition, save_user_condition
from easybite.evaluate import RunConfig, build, config_to_dict, run_defaults, saved_config, saved_name
from easybite.gui.state import (RUN_IN_PROGRESS, GuiState, HolderState, RunState, can_generate, can_start,
                                condition_to_save, first_to_watch, frames_for, holder_lines, holder_words, idle_posture,
                                playback_times, point_rows, reference_zip, report_files, save_uploaded_utensil,
                                table_rows, to_config, utensils_folder)
from easybite.holder.assemble import generate_holder
from easybite.holder.replay import Hit, Replay
from easybite.model import SimModel
from easybite.pose import Pose
from easybite.reference import POSE_FILE, export_reference
from easybite.report import COLUMNS, YOUR_POSE, result_cells, result_dict, write_report_html, write_result_json
from easybite.values import ConfigError, config_folder
from holder_poses import BUILDS
from standins import played_evaluate, played_pose


@pytest.fixture(scope="module")
def feasible():
    return played_pose("feasible", shoulder=40.0, score=0.3)


@pytest.fixture(scope="module")
def feasible_worse():
    return played_pose("feasible", shoulder=50.0, score=0.5, pose=Pose(10, 15, 20, 20, 0, 0))


@pytest.fixture(scope="module")
def infeasible():
    return played_pose("infeasible")


@pytest.fixture(scope="module")
def errored():
    return played_pose("error")


@pytest.fixture(scope="module")
def sim():
    state = GuiState()
    model = build(to_config(state))
    model.set_pose(state.pose)
    return model


# --- the basic cases ------------------------------------------------------------------------------------

def test_table_rows_use_the_shared_formatter(feasible):
    rows = table_rows([("A", feasible)]); assert rows[0]["shoulder_lift"] == result_cells("A", feasible)["shoulder_lift"]


def test_failed_rows_sort_last_and_keep_their_reason(feasible, feasible_worse, infeasible, errored):
    rows = table_rows([("C", infeasible), ("A", feasible), ("D", errored), ("B", feasible_worse)], sort_key="shoulder_lift")
    assert [r["label"] for r in rows] == ["A", "B", "C", "D"] and rows[2]["status"].startswith("No movement found") and rows[3]["status"].startswith("Error:")


def test_first_to_watch(feasible, feasible_worse, infeasible):
    assert first_to_watch([("your pose", feasible_worse), ("A", feasible)]) == "A" and first_to_watch([("C", infeasible)]) is None


def test_point_rows_one_per_tested_point(feasible):
    assert len(point_rows(feasible)) == 7 and point_rows(feasible)[0]["dish"] == "plate"


def test_frames_for_a_point(sim, feasible):
    f = frames_for(sim, feasible.points[0]); assert len(f) == round(5.7 * 20) + 1 and set(f[0]) == {g.name for g in sim.visual_geoms()}


def test_second_start_is_refused():
    assert can_start(RunState(running=True)) == (False, "A run is already in progress. Cancel it or wait.")


# --- table rows -----------------------------------------------------------------------------------------

def test_every_row_has_every_column_and_its_label(feasible, infeasible):
    results = {"A": feasible, "C": infeasible}
    for row in table_rows(list(results.items())):
        assert {key for key, _ in COLUMNS} | {"label"} <= set(row)
        assert {key: row[key] for key, _ in COLUMNS} == result_cells(row["label"], results[row["label"]])


def test_failed_rows_stay_last_whichever_way_the_sort_goes(feasible, feasible_worse, infeasible, errored):
    rows = [("C", infeasible), ("A", feasible), ("D", errored), ("B", feasible_worse)]
    assert [r["label"] for r in table_rows(rows, "shoulder_lift", descending=True)] == ["B", "A", "C", "D"]
    assert [r["label"] for r in table_rows(rows)] == ["A", "B", "C", "D"]           # the default: sort order


def test_columns_sort_by_their_numbers_not_their_text():
    small, large = played_pose(shoulder=9.0, score=0.9), played_pose(shoulder=100.0, score=0.1)
    # As text "100°" comes before "9°"; as numbers 9 comes first.
    assert [r["label"] for r in table_rows([("L", large), ("S", small)], "shoulder_lift")] == ["S", "L"]
    assert [r["label"] for r in table_rows([("S", small), ("L", large)], "sort_order")] == ["L", "S"]
    assert [r["label"] for r in table_rows([("S", small), ("L", large)], "pose", descending=True)] == ["S", "L"]


def test_an_unknown_column_is_refused(feasible):
    with pytest.raises(ValueError, match="unknown column"):
        table_rows([("A", feasible)], "elbow")


def test_rows_say_what_can_be_watched_and_exported(feasible, infeasible, errored):
    rows = {r["label"]: r for r in table_rows([("A", feasible), ("C", infeasible), ("D", errored)])}
    assert (rows["A"]["playable"], rows["A"]["exportable"]) == (True, True)
    assert (rows["C"]["playable"], rows["C"]["exportable"]) == (True, False)     # its centre point has a movement
    assert (rows["D"]["playable"], rows["D"]["exportable"]) == (False, False)    # an error is never played
    assert len(rows["A"]["points"]) == 7


def test_a_row_holds_nothing_a_browser_table_cannot_show(feasible):
    (row,) = table_rows([("A", feasible)])
    json.dumps(row)                                                              # plain data only
    assert all(isinstance(row[key], str) for key, _ in COLUMNS)


def test_first_to_watch_takes_the_first_of_equal_rows():
    a, b = played_pose(score=0.2), played_pose(score=0.2)
    assert first_to_watch([("B", b), ("A", a)]) == "B"


# --- point rows -----------------------------------------------------------------------------------------

def test_point_rows_use_the_shared_formatter(feasible):
    rows = point_rows(feasible)
    assert rows[0]["shoulder_lift"] == "40°" and rows[1]["shoulder_lift"] == "39°"
    assert rows[0]["sort_order"] == f"{feasible.points[0].measures.score:.3f}"
    assert rows[0]["pose"] == "plate, centre (20 cm from the edge, 5 cm sideways)"
    assert rows[1]["pose"].startswith("plate, ring 1 (25 cm from the edge")
    assert [r["index"] for r in rows] == list(range(7))


def test_a_point_with_no_movement_shows_its_reason_and_no_numbers(infeasible, errored):
    rows = point_rows(infeasible)
    assert rows[0]["outcome"] == "found" and rows[0]["shoulder_lift"]
    assert rows[1]["outcome"] == "not_found" and rows[1]["shoulder_lift"] == ""
    assert rows[1]["status"].startswith("No movement found") and "25 cm from the table edge" in rows[1]["status"]
    assert point_rows(errored)[1]["status"].startswith("Error:")


def test_point_rows_name_each_dish():
    both = played_pose(setup=to_config(GuiState(dishes=["plate", "bowl"])).scene)
    rows = point_rows(both)
    assert [r["dish"] for r in rows] == ["plate"] * 7 + ["bowl"] * 7
    assert rows[7]["pose"].startswith("bowl, centre")


# --- playback -------------------------------------------------------------------------------------------

def test_playback_times_end_on_the_last_instant():
    assert np.allclose(playback_times(1.0, 4), [0, 0.25, 0.5, 0.75, 1.0])
    times = playback_times(1.1, 4)
    assert times[-1] == 1.1 and np.allclose(times[:-1], [0, 0.25, 0.5, 0.75, 1.0])
    assert playback_times(5.7)[-1] == 5.7 and len(playback_times(5.7, 10)) == 58


def test_frames_follow_the_curve(sim, feasible):
    point = feasible.points[0]
    frames = frames_for(sim, point, fps=10)
    assert len(frames) == 58
    middle = point.bite.curve.at(np.array([2.0]))[0]
    expected = sim.frame(middle)
    assert all(np.allclose(frames[20][name][0], expected[name][0]) for name in expected)


def test_a_point_with_no_movement_has_nothing_to_play(sim, infeasible):
    with pytest.raises(ValueError, match="nothing to play"):
        frames_for(sim, infeasible.points[1])


# --- the idle view --------------------------------------------------------------------------------------

def _lowest_z(sim: SimModel, frame: dict, group: str) -> float:
    lowest = np.inf
    for g in sim.visual_geoms():
        if not g.name.startswith(group + "/"):
            continue
        p, R = frame[g.name]
        if g.kind == "mesh":
            z = (np.asarray(g.mesh.vertices) @ R.T)[:, 2] + p[2]
        elif g.kind == "capsule":
            z = p[2] - abs(R[2, 2]) * g.size[1] - g.size[0]
        elif g.kind == "sphere":
            z = p[2] - g.size[0]
        else:
            z = p[2] - np.abs(R[2]) @ np.asarray(g.size)
        lowest = min(lowest, float(np.min(z)))
    return lowest


@pytest.mark.parametrize("state", [GuiState(), GuiState(arm="left"), GuiState(utensil="fork"),
                                   GuiState(ticked_conditions=["wrist-fixed-angle"])],
                         ids=["default", "left arm", "fork", "wrist fixed at an angle"])
def test_the_idle_posture_holds_the_hand_and_utensil_above_the_table(state):
    cfg = to_config(state)
    sim = build(cfg)
    sim.set_pose(state.pose)
    q = idle_posture(sim, run_defaults(cfg))
    frame = sim.frame(q)
    top = cfg.scene.table_height_cm / 100.0
    assert _lowest_z(sim, frame, "hand") > top
    assert sim.working_point(q)[0][2] > top


def test_the_idle_posture_keeps_locked_joints_at_their_locks():
    state = GuiState(ticked_conditions=["wrist-fixed-angle"], edits={"joint.wrist_bend.locked_at": -20.0})
    cfg = to_config(state)
    sim = build(cfg)
    q = idle_posture(sim, run_defaults(cfg))
    wrist = JOINTS.index("wrist_bend")
    assert not sim.free[wrist] and np.isclose(np.degrees(q[wrist]), -20.0)


# --- a saved result stands on its own -------------------------------------------------------------------

def test_a_result_keeps_a_user_conditions_contents(tmp_path, monkeypatch, feasible):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    stem = save_user_condition(condition_to_save(GuiState(ticked_conditions=["stiff-elbow"],
                                                          edits={"joint.elbow_bend.range_max": 100.0}), "My elbow"))
    cfg = RunConfig(conditions=(stem,))
    saved = (tmp_path / "conditions" / f"{stem}.toml").read_text(encoding="utf-8")
    assert result_dict(cfg, [("A", feasible)])["user_conditions"] == {stem: saved}
    paths = export_reference(tmp_path / "export", cfg, feasible.pose)
    pose_json = json.loads(next(p for p in paths if p.name == POSE_FILE).read_text(encoding="utf-8"))
    assert pose_json["user_conditions"] == {stem: saved}
    # The text is enough to run it again: read back, it is the same condition.
    copy = tmp_path / "elsewhere.toml"
    copy.write_text(pose_json["user_conditions"][stem], encoding="utf-8")
    assert load_condition(copy) == load_condition(stem)


def test_a_result_keeps_an_uploaded_utensils_files(tmp_path, feasible):
    stl, toml = variant(tmp_path)
    cfg = RunConfig(utensil=str(stl))
    files = result_dict(cfg, [])["utensil_files"]
    assert files == {"stl_name": stl.name, "stl_sha256": hashlib.sha256(stl.read_bytes()).hexdigest(),
                     "description_name": toml.name, "description": toml.read_text(encoding="utf-8")}
    paths = export_reference(tmp_path / "export", cfg, feasible.pose)
    assert json.loads(paths[3].read_text(encoding="utf-8"))["utensil_files"] == files


def test_a_packaged_run_keeps_no_extra_files(feasible):
    d = result_dict(RunConfig(conditions=("stiff-elbow",)), [("A", feasible)])
    assert "user_conditions" not in d and "utensil_files" not in d


# --- a saved result names no folder of the user's (fix round 1) -----------------------------------------

def _saved_files(cfg: RunConfig, result) -> dict[str, bytes]:
    """Every file the page saves for ``result``: result.json, report.html and the reference zip's files."""
    files = report_files(cfg, [(YOUR_POSE, result)], None)
    archive = zipfile.ZipFile(io.BytesIO(reference_zip(cfg, result.pose, YOUR_POSE)))
    return {**files, **{name: archive.read(name) for name in archive.namelist()}}


def _assert_no_folders(files: dict[str, bytes], *folders) -> None:
    for name, data in files.items():
        for folder in folders:
            assert str(folder).encode() not in data, f"{name} holds {folder}"


# The folders TemporaryDirectory makes, as reference_zip and report_files use them.
_TEMPORARY = os.path.join(tempfile.gettempdir(), "tmp")


def test_a_saved_result_names_an_uploaded_utensil_by_its_file_name(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "config"))
    stl, toml = variant(tmp_path, base="fork")
    kept = save_uploaded_utensil("my fork.stl", stl.read_bytes(), toml.read_bytes(), utensils_folder())
    cfg = to_config(GuiState(utensil=str(kept), radius_cm=0.0))
    files = _saved_files(cfg, played_pose(kind="fork", setup=cfg.scene))
    _assert_no_folders(files, tmp_path, config_folder(), _TEMPORARY)
    result = json.loads(files["result.json"])
    assert result["config"]["utensil"] == "my_fork.stl"
    assert result["utensil_files"]["description"] == toml.read_text(encoding="utf-8")     # still carried
    assert result["utensil_files"]["stl_sha256"] == hashlib.sha256(stl.read_bytes()).hexdigest()
    assert json.loads(files[POSE_FILE])["utensil_files"] == result["utensil_files"]
    assert b"my_fork.stl" in files["report.html"]


def test_a_saved_result_names_a_user_condition_by_its_name(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "config"))
    stem = save_user_condition(condition_to_save(GuiState(ticked_conditions=["stiff-elbow"],
                                                          edits={"joint.elbow_bend.range_max": 100.0}), "My elbow"))
    cfg = to_config(GuiState(ticked_conditions=[stem], radius_cm=0.0))
    files = _saved_files(cfg, played_pose(setup=cfg.scene))
    _assert_no_folders(files, tmp_path, config_folder(), _TEMPORARY)
    text = (config_folder() / "conditions" / f"{stem}.toml").read_text(encoding="utf-8")
    result = json.loads(files["result.json"])
    assert result["config"]["conditions"] == [stem] and result["user_conditions"] == {stem: text}
    assert json.loads(files[POSE_FILE])["user_conditions"] == {stem: text}


def test_the_command_line_names_files_given_by_path_by_their_file_names(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("easybite.cli.evaluate_pose", played_evaluate)
    (tmp_path / "conditions").mkdir()
    (tmp_path / "utensils").mkdir()
    condition = tmp_path / "conditions" / "my-elbow.toml"
    save_condition(condition, load_condition("stiff-elbow"))
    stl, toml = variant(tmp_path / "utensils")
    out, ref = tmp_path / "out", tmp_path / "ref"
    assert cli.main(["score", "--condition", str(condition), "--utensil", str(stl), "--radius", "0",
                     "--pose", "0,15,20,20,0,0", "--out", str(out), "--export-reference", str(ref)]) == 0
    files = {p.name: p.read_bytes() for folder in (out, ref) for p in folder.iterdir()}
    assert len(files) == 7
    _assert_no_folders(files, tmp_path)
    result = json.loads(files["result.json"])
    assert result["config"]["conditions"] == ["my-elbow.toml"] and result["config"]["utensil"] == "spoon.stl"
    assert result["user_conditions"] == {"my-elbow.toml": condition.read_text(encoding="utf-8")}
    assert result["utensil_files"]["description"] == toml.read_text(encoding="utf-8")
    pose_json = json.loads(files[POSE_FILE])
    assert pose_json["conditions"] == ["my-elbow.toml"] and pose_json["user_conditions"] == result["user_conditions"]


def test_saved_names_keep_names_and_drop_folders():
    assert saved_name("stiff-elbow", "condition") == "stiff-elbow"
    assert saved_name("/home/someone/conditions/mine.toml", "condition") == "mine.toml"
    assert saved_name("C:\\Users\\someone\\mine.toml", "condition") == "mine.toml"
    assert saved_name("fork", "utensil") == "fork"
    assert saved_name("/home/someone/.config/easybite/utensils/my_fork.stl", "utensil") == "my_fork.stl"
    assert saved_config(RunConfig(conditions=("stiff-elbow",), utensil="fork")) == \
        config_to_dict(RunConfig(conditions=("stiff-elbow",), utensil="fork"))


def test_two_condition_files_of_one_name_are_refused(tmp_path):
    for folder, name in (("a", "stiff-elbow"), ("b", "weak-shoulder")):
        (tmp_path / folder).mkdir()
        save_condition(tmp_path / folder / "mine.toml", load_condition(name))
    with pytest.raises(ConfigError, match="both called mine.toml"):
        result_dict(RunConfig(conditions=(str(tmp_path / "a" / "mine.toml"), str(tmp_path / "b" / "mine.toml"))), [])


# --- uploads --------------------------------------------------------------------------------------------

def test_an_over_long_upload_name_is_cut(tmp_path):
    (tmp_path / "src").mkdir()
    stl, toml = variant(tmp_path / "src")
    kept = save_uploaded_utensil("x" * 300 + ".stl", stl.read_bytes(), toml.read_bytes(), tmp_path / "kept")
    assert kept.name == "x" * 100 + ".stl" and kept.with_suffix(".toml").is_file()


def test_a_folder_that_cannot_be_written_is_a_message(tmp_path):
    (tmp_path / "src").mkdir()
    stl, toml = variant(tmp_path / "src")
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    with pytest.raises(ConfigError, match="cannot keep the utensil"):
        save_uploaded_utensil("spoon.stl", stl.read_bytes(), toml.read_bytes(), blocked / "utensils")


# --- downloads ------------------------------------------------------------------------------------------

def test_the_reference_download_is_a_zip_of_the_export(tmp_path, feasible):
    data = reference_zip(RunConfig(), feasible.pose, "A")
    archive = zipfile.ZipFile(io.BytesIO(data))
    assert sorted(archive.namelist()) == sorted(p.name for p in export_reference(tmp_path, RunConfig(), feasible.pose,
                                                                                 "A"))
    for name in archive.namelist():
        assert archive.read(name) == (tmp_path / name).read_bytes()


def test_the_report_download_is_the_command_lines_files(tmp_path, feasible, infeasible):
    rows, extra = [("A", feasible), ("C", infeasible)], {"caveat": "Two poses were tried."}
    files = report_files(RunConfig(), rows, extra)
    assert list(files) == [cli.RESULT_FILE, cli.REPORT_FILE]
    write_result_json(tmp_path / "result.json", RunConfig(), rows, extra)
    write_report_html(tmp_path / "report.html", RunConfig(), rows, extra)
    assert files["result.json"] == (tmp_path / "result.json").read_bytes()
    assert files["report.html"] == (tmp_path / "report.html").read_bytes()


def test_run_in_progress_message_is_the_briefs():
    assert RUN_IN_PROGRESS == "A run is already in progress. Cancel it or wait."
    assert can_start(RunState()) == (True, "")


# --- the holder: its words and when it can be generated -------------------------------------------------

@pytest.fixture(scope="module")
def built():
    h = generate_holder(RunConfig(), BUILDS)
    assert h.outcome == "built"
    return h


def test_holder_words_built(built):
    words = holder_words(built, Replay("clear", (), "The holder clears the dish, table and body through every replayed bite."))
    assert words[0] == "The holder was built." and words[-1].startswith("The holder clears")


def test_holder_words_hits_first(built):
    hit = Hit("rim", "plate", 20.0, 5.0, "load", 0.8, 3.2)
    words = holder_words(built, Replay("hits", (hit,), "The holder hits rim at 1 of 1 food positions; the deepest is 3.2 mm, in the load phase."))
    assert words[0].startswith("The holder hits rim") and words[1] == "The holder was built."


def test_holder_words_carry_the_warnings_between_the_outcome_and_the_replay(built):
    from dataclasses import replace
    h = replace(built, warnings=("A first warning.", "A second warning."))
    words = holder_words(h, Replay("clear", (), "clear."))
    assert words == ["The holder was built.", "A first warning.", "A second warning.", "clear."]
    assert holder_words(h, None) == ["The holder was built.", "A first warning.", "A second warning."]


def test_holder_words_of_a_refusal_have_its_reason_and_no_replay(built):
    from dataclasses import replace
    h = replace(built, outcome="refused", reason="No room for the pocket.", warnings=())
    assert holder_words(h, Replay("not_done", (), "The replay was not done: the holder was not built.")) == \
        ["No room for the pocket.", "The replay was not done: the holder was not built."]


def test_holder_lines_are_the_error_when_nothing_was_built():
    assert holder_lines(HolderState()) == []
    assert holder_lines(HolderState(error="The holder could not be generated: boom")) == \
        ["The holder could not be generated: boom"]


def test_can_generate():
    feas = played_pose("feasible")
    assert not can_generate(RunState(), HolderState())
    assert not can_generate(RunState(rows=[("A", feas)], watching="A", running=True), HolderState())
    assert can_generate(RunState(rows=[("A", feas)], watching="A"), HolderState())
    assert not can_generate(RunState(rows=[("A", feas)], watching="A"), HolderState(running=True))
    assert not can_generate(RunState(rows=[("A", feas)]), HolderState())                     # nothing watched


# --- a video run in the results area ------------------------------------------------------------------

def test_a_video_run_has_the_terminal_tables_columns_unsorted_and_a_run_of_the_setup_the_reports():
    from easybite.gui import results
    from easybite.gui.video import VIDEO_COLUMNS
    video, level_1 = results._columns(video=True), results._columns(video=False)
    assert [(c["field"], c["label"]) for c in video] == list(VIDEO_COLUMNS) and not any(c["sortable"] for c in video)
    assert [(c["field"], c["label"]) for c in level_1] == list(COLUMNS) and all(c["sortable"] for c in level_1)


def test_an_opened_video_row_lists_its_lines_under_the_pose_numbers_and_no_tested_points():
    from easybite.gui import results
    opened = results._BODY.split('v-show="props.expand"')[1]
    assert opened.index("props.row.pose_words") < opened.index('v-for="(line, i) in props.row.lines"')
    assert '<table v-if="!props.row.lines"' in opened          # a row of the setup has no lines: its points show
    assert "lines" not in table_rows([("A", played_pose("feasible"))])[0]
