"""Runs from the page, through NiceGUI's simulated ``user``: scoring, searching, cancelling, watching, downloads.

The page reaches ``evaluate_pose`` and ``search`` through ``easybite.gui.app``'s
names, and the ``stand_ins`` fixture puts stand-ins there: a scored pose is
a hand-built result (``standins.played_pose``), and a search is the real
``search`` (its worker processes, progress and cancelling) with a hand-built
evaluator and small rounds. Only ``test_a_real_score_from_the_page``
solves a bite.
"""

from __future__ import annotations

import asyncio
import io
import json
import multiprocessing
import time
import zipfile

import numpy as np
import pytest
from nicegui import ui
from nicegui.testing.user_simulation import user_simulation

import standins
from holder_poses import BUILDS, ON_SKIN
from conftest import _element, button, choose, click, edit, open_expansion, set_number, tick
from easybite.condition import load_condition, save_condition
from easybite.evaluate import PoseResult, RunConfig, evaluate_pose
from easybite.gui import app as gui_app
from easybite.gui.results import ResultsTable
from easybite.gui.scene3d import IDLE_CAPTION, PALM_AXES
from easybite.gui.state import (GuiState, first_to_watch, frames_for, idle_posture, pose_label, report_files,
                                table_rows, to_config)
from easybite.holder.assemble import HolderRequest, generate_holder
from easybite.holder.output import holder_zip, pose_from_result_file, write_holder
from easybite.holder.replay import Hit, Replay, movements_from_file
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import YOUR_POSE, pose_option, pose_words, result_cells, write_result_json
from easybite.scene import SceneSetup
from easybite.search import SearchSettings, search_settings
from easybite.search import search as real_search
from easybite.values import ConfigError

SMALL = SearchSettings(n_round1=8, n_round2=4, shortlist=3, workers=2)


class StandIns:
    """What the stand-ins were given and gave back; ``result`` and ``evaluator`` choose what they do."""

    def __init__(self) -> None:
        self.scored: list[tuple] = []           # (cfg, pose, sim) for each scored pose
        self.results: list[PoseResult] = []
        self.result = lambda cfg, pose: standins.played_evaluate(cfg, pose)
        self.evaluator = standins.played_evaluate


@pytest.fixture
def stand_ins(monkeypatch):
    s = StandIns()

    def evaluate_pose_stand_in(cfg, pose, sim=None, *, stop_at_first_failure=False):
        s.scored.append((cfg, pose, sim))
        r = s.result(cfg, pose)
        s.results.append(r)
        return r

    def search_stand_in(cfg, settings=None, **kwargs):
        return real_search(cfg, SMALL, evaluate=s.evaluator, **kwargs)

    monkeypatch.setattr(gui_app, "evaluate_pose", evaluate_pose_stand_in)
    monkeypatch.setattr(gui_app, "search", search_stand_in)
    yield s
    assert multiprocessing.active_children() == []


async def until(condition, timeout: float = 60.0, what: str = "the condition") -> None:
    """Let the page run until ``condition()`` holds."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout:g} s"
        await asyncio.sleep(0.05)


def runs() -> gui_app.Runs:
    assert gui_app._runs is not None
    return gui_app._runs


def table(user) -> ResultsTable:
    (found,) = user.find(kind=ResultsTable).elements
    return found


def labels(user) -> list[str]:
    return [row["label"] for row in table(user).rows]


def _scene(user) -> ui.scene:
    (scene,) = user.find(kind=ui.scene).elements
    return scene


def _dots(user) -> list:
    return sorted((o for o in _scene(user).objects.values() if (o.name or "").startswith("point/")),
                  key=lambda o: o.name)


def _object(user, name: str):
    (found,) = [o for o in _scene(user).objects.values() if o.name == name]
    return found


async def finished(timeout: float = 60.0) -> None:
    await until(lambda: not runs().state.running, timeout, "the run's end")
    await asyncio.sleep(2 * gui_app.POLL_S)         # the page draws it at its next look


# --- the brief's cases ----------------------------------------------------------------------------------

async def test_score_then_rows_appear(user, stand_ins):
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
    await user.should_see("your pose", retries=60); await user.should_see("sort order (not a verdict)")


async def test_screen_numbers_equal_command_line_numbers(user, stand_ins):
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose"); await user.should_see("your pose", retries=60)
    (received,) = stand_ins.results
    expected = result_cells("your pose", received)
    for key in ("shoulder_lift", "trunk_lean", "neck_bend", "margin", "effort"): await user.should_see(expected[key])
    # The page ran the command line's configuration of the same setup, with a model built for it...
    ((cfg, pose, sim),) = stand_ins.scored
    assert cfg == to_config(GuiState(radius_cm=0)) and pose == GuiState().pose and sim is not None
    assert all(type(getattr(pose, name)) is float for name in POSE_FIELDS)      # as the command line reads it
    # ...and its rows are table_rows of that result, whose cells are result_cells: the numbers cannot differ.
    assert table(user).rows == table_rows([(YOUR_POSE, received)])


async def test_no_movement_found_row(user, stand_ins):
    stand_ins.result = lambda cfg, pose: standins.played_pose("infeasible", pose=pose, setup=cfg.scene)
    # Stiff elbow lists its range, not a lock, under "edit values": the edited number is its range max.
    await user.open("/"); tick(user, "Stiff elbow"); edit(user, "joint.elbow_bend.range_max", 40); set_number(user, "Variation radius", 0)
    click(user, "Score this pose"); await user.should_see("No movement found", retries=60)
    ((cfg, _, _),) = stand_ins.scored
    assert ("joint.elbow_bend.range_max", 40) in cfg.overrides and cfg.conditions == ("stiff-elbow",)


async def test_second_start_refused_and_cancel_keeps_results(user, stand_ins):
    stand_ins.evaluator = standins.slow_played_evaluate
    await user.open("/"); click(user, "Search for best poses"); click(user, "Search for best poses")
    await user.should_see("A run is already in progress")
    await until(lambda: any(label.startswith("tried") for label, _ in runs().state.rows), 60, "a scored pose")
    click(user, "Cancel")
    await user.should_see("cancelled before it finished", retries=600)
    assert multiprocessing.active_children() == []
    kept = labels(user)
    assert kept and kept[0] in ("A", YOUR_POSE) and not any(label.startswith("tried") for label in kept)
    if "A" in kept:                     # cancelled in round 1, so no pose-error check ran (final review I7)
        await user.should_see("A not checked")


async def test_export_is_offered_only_for_feasible_rows(user, stand_ins):
    stand_ins.result = lambda cfg, pose: standins.played_pose("infeasible", pose=pose, setup=cfg.scene)
    await user.open("/"); tick(user, "Stiff elbow"); edit(user, "joint.elbow_bend.range_max", 40); set_number(user, "Variation radius", 0)
    click(user, "Score this pose"); await user.should_see("No movement found", retries=60)
    assert button(user, "Export reference file").enabled is False


# --- the rulings' cases ---------------------------------------------------------------------------------

async def test_a_reload_during_a_run_shows_the_run(user, stand_ins):
    stand_ins.evaluator = standins.slow_played_evaluate
    await user.open("/"); click(user, "Search for best poses")
    await user.open("/")                                    # the page again, as after a reload
    await user.should_see("Cancel"); await user.should_see("Scored"); await user.should_see("elapsed")
    assert button(user, "Cancel").visible
    click(user, "Cancel")
    await finished()


async def test_an_error_row_is_shown_as_an_error(user, stand_ins):
    stand_ins.result = lambda cfg, pose: standins.played_pose("error", pose=pose, setup=cfg.scene)
    await user.open("/"); click(user, "Score this pose")
    await user.should_see("Error:", retries=60)
    await finished()
    assert runs().state.watching is None                    # nothing plays by itself
    user.find(kind=ResultsTable).trigger("watch", YOUR_POSE)
    assert runs().state.watching is None                    # nor when picked
    assert table(user).rows[0]["playable"] is False
    assert button(user, "Export reference file").enabled is False


async def test_a_search_shows_its_progress_and_elapsed_time(user, stand_ins):
    stand_ins.evaluator = standins.slow_played_evaluate
    await user.open("/"); await user.should_see("can take hours")
    click(user, "Search for best poses")
    await user.should_see("elapsed", retries=60)
    await until(lambda: runs().state.progress[0] >= 1, 60, "a scored pose")
    await user.should_see("Scored ", retries=10)
    assert runs().state.progress[1] == 1 + SMALL.n_round1 + SMALL.n_round2      # the baseline and both rounds
    click(user, "Cancel")
    await finished()


async def test_a_search_fills_the_list_and_plays_the_best_pose(user, stand_ins):
    await user.open("/"); click(user, "Search for best poses")
    await finished(120)
    state = runs().state
    assert {YOUR_POSE, "A", "B"} <= set(labels(user)) and labels(user) == [r["label"] for r in table_rows(state.rows)]
    assert state.watching == first_to_watch(state.rows) is not None
    await user.should_see("poses were tried. A better pose outside those tried may exist.")
    await user.should_see("Tried poses by status"); await user.should_see("held 12/12")
    assert state.extra["poses"]["A"].startswith("--pose=")
    playback = user.find(kind=ui.timer)
    assert any(t.active for t in playback.elements if t.interval == pytest.approx(1 / 20))
    assert button(user, "Export reference file for").enabled is True


async def test_a_config_error_in_the_run_is_a_message(user, stand_ins):
    def broken(cfg, pose):
        raise ConfigError("a hand-built mistake")
    stand_ins.result = broken
    await user.open("/"); click(user, "Score this pose")
    await user.should_see("The run stopped at a mistake in the setup: a hand-built mistake", retries=60)
    stand_ins.result = lambda cfg, pose: standins.played_evaluate(cfg, pose)
    click(user, "Score this pose")                           # the page still works
    await user.should_see("your pose", retries=60)


async def test_a_setup_with_a_mistake_is_not_run(user, stand_ins):
    await user.open("/"); set_number(user, "Height", 1.7); click(user, "Score this pose")
    await user.should_see("Fix the setup first")
    assert not runs().state.running and stand_ins.scored == []


def test_two_condition_files_of_one_name_are_refused_when_the_run_starts(tmp_path):
    # Final review I5: the page refused them only when the report was saved, after the run.
    files = []
    for folder, name in (("a", "stiff-elbow"), ("b", "weak-shoulder")):
        (tmp_path / folder).mkdir()
        save_condition(tmp_path / folder / "mine.toml", load_condition(name))
        files.append(str(tmp_path / folder / "mine.toml"))
    r = gui_app.Runs()
    allowed, message = r.start("score", RunConfig(conditions=tuple(files)), GuiState().pose)
    assert not allowed and "both called mine.toml" in message
    assert not r.state.running and r.version == 0


async def test_a_column_sorts_on_the_server(user, stand_ins):
    await user.open("/"); click(user, "Search for best poses")
    await finished(120)
    rows = runs().state.rows
    user.find(kind=ResultsTable).trigger("request", {"pagination": {"sortBy": "shoulder_lift", "descending": True}})
    assert table(user).rows == table_rows(rows, "shoulder_lift", descending=True)
    assert table(user).pagination["sortBy"] == "shoulder_lift" and table(user).pagination["descending"] is True
    user.find(kind=ResultsTable).trigger("request", {"pagination": {"sortBy": None, "descending": False}})
    assert table(user).rows == table_rows(rows)


async def test_picking_a_row_plays_it_and_a_ghost_plays_in_step(user, stand_ins):
    await user.open("/"); click(user, "Search for best poses")
    await finished(120)
    user.find(kind=ResultsTable).trigger("watch", "B")
    state = runs().state
    assert state.watching == "B" and [r["label"] for r in table(user).selected] == ["B"]
    assert _object(user, "ghost/utensil/hull0").visible_ is False
    with user:
        _element(user, "checkbox", "show second pose as ghost").value = True
    (menu,) = [s for s in user.find(kind=ui.select).elements if "A" in (s.options or [])]
    with user:
        menu.value = "A"
    assert state.ghost == "A" and _object(user, "ghost/utensil/hull0").visible_ is True
    # The ghost is pose A's bite at the instant shown for pose B.
    rows = dict(state.rows)
    sim = gui_app.build(state.cfg)
    sim.set_pose(rows["A"].pose)
    ghost_frames = frames_for(sim, rows["A"].points[state.point_index])
    hull = _object(user, "ghost/utensil/hull0")
    assert any(np.allclose((hull.x, hull.y, hull.z), f["utensil/hull0"][0]) for f in ghost_frames)


async def test_a_tested_point_is_chosen_from_a_row_the_menu_or_a_dot(user, stand_ins):
    await user.open("/"); click(user, "Search for best poses")
    await finished(120)
    user.find(kind=ResultsTable).trigger("point", {"label": "B", "index": 3})
    state = runs().state
    assert (state.watching, state.point_index) == ("B", 3)
    await user.should_see("plate, ring 3")
    user.find(kind=ui.scene).trigger("click3d", {"click_type": "click", "button": 0, "alt_key": False,
                                                 "ctrl_key": False, "meta_key": False, "shift_key": False,
                                                 "hits": [{"object_id": "x", "object_name": "table/top",
                                                           "point": {"x": 0, "y": 0, "z": 0}},
                                                          {"object_id": "y", "object_name": "point/5",
                                                           "point": {"x": 0, "y": 0, "z": 0}}]})
    assert state.point_index == 5
    (menu,) = [s for s in user.find(kind=ui.select).elements if s.props.get("label") == "Food position"]
    with user:
        menu.value = 1
    assert state.point_index == 1
    dots = _dots(user)
    assert len(dots) == 7 and all(d.color == "#2e7d32" for d in dots)      # found at every point


async def test_a_point_with_no_movement_shows_why_and_cannot_play(user, stand_ins):
    stand_ins.result = lambda cfg, pose: standins.played_pose("infeasible", pose=pose, setup=cfg.scene)
    await user.open("/"); click(user, "Score this pose")
    await finished()
    assert runs().state.watching == YOUR_POSE                # its centre point has a movement
    user.find(kind=ResultsTable).trigger("point", {"label": YOUR_POSE, "index": 1})
    await user.should_see("No movement found: the elbow bend reaches its limit")
    play = [b for b in user.find(kind=ui.button).elements if b.props.get("icon") in ("play_arrow", "pause")]
    assert len(play) == 1 and play[0].enabled is False
    dots = _dots(user)
    assert [d.color for d in dots[:3]] == ["#2e7d32", "#e65100", "#9e9e9e"]   # found, not found, untested


async def test_the_idle_view_says_it_is_not_a_result(user):
    await user.open("/")
    await user.should_see(IDLE_CAPTION)


async def test_a_score_plays_its_bite(user, stand_ins):
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
    await finished()
    await user.should_see("your pose, plate, centre"); await user.should_see("pitch scoop")
    before = _object(user, "utensil/hull0").z
    await asyncio.sleep(0.5)
    assert _object(user, "utensil/hull0").z != before      # it moves
    set_number(user, "Height", 180)                         # a change to the setup goes back to the setup
    await user.should_see(IDLE_CAPTION)


async def test_save_report_gives_the_command_lines_two_files(user, stand_ins):
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
    await finished()
    click(user, "Save report")
    await until(lambda: len(user.download.http_responses) == 2, 30, "two downloads")
    state = runs().state
    expected = report_files(state.cfg, state.rows, state.extra)
    assert [r.content for r in user.download.http_responses] == list(expected.values())
    assert json.loads(expected["result.json"])["poses"][0]["label"] == YOUR_POSE


async def test_export_gives_a_zip_of_the_reference_files(user, stand_ins):
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
    await finished()
    assert button(user, "Export reference file for your pose").enabled is True
    click(user, "Export reference file")
    archive = zipfile.ZipFile(io.BytesIO((await user.download.next(timeout=30)).content))
    assert sorted(archive.namelist()) == ["README.txt", "hand.stl", "pose.json", "reference.stl", "utensil.stl"]
    assert json.loads(archive.read("pose.json"))["label"] == YOUR_POSE


async def test_a_dish_dropped_while_the_setup_has_a_mistake_is_drawn_where_the_fields_say(user):
    await user.open("/")
    plate = _object(user, "plate")
    edge_x = plate.x - 0.20
    set_number(user, "Height", 1.7)
    user.find(kind=ui.scene).trigger("dragend", {"type": "dragend", "object_id": plate.id, "object_name": "plate",
                                                 "x": edge_x + 5.0, "y": -0.30, "z": plate.z})
    from_edge, sideways = _element(user, "number", "From table edge").value, _element(user, "number", "Sideways").value
    assert (plate.x, plate.y) == pytest.approx((edge_x + from_edge / 100.0, -sideways / 100.0))


async def test_stopping_the_server_cancels_a_search(stand_ins, request):
    stand_ins.evaluator = standins.slow_played_evaluate
    main_file = request.config.inipath.parent / request.config.getini("main_file")
    async with user_simulation(main_file=main_file) as user:
        await user.open("/"); click(user, "Search for best poses")
        await until(lambda: multiprocessing.active_children(), 30, "a worker process")
    assert multiprocessing.active_children() == []
    assert gui_app._runs is not None and gui_app._runs._idle.is_set()


# --- one real bite (ruling R2) --------------------------------------------------------------------------

@pytest.mark.slow
async def test_a_real_score_from_the_page(user):
    state = GuiState(utensil="fork", radius_cm=0)
    await user.open("/"); set_number(user, "Variation radius", 0); choose(user, "fork")
    click(user, "Score this pose")
    await until(lambda: runs().state.rows and not runs().state.running, 120, "the scored row")
    await asyncio.sleep(2 * gui_app.POLL_S)
    cfg = to_config(state)
    expected = result_cells(YOUR_POSE, evaluate_pose(cfg, state.pose))
    row = table(user).rows[0]
    assert runs().state.cfg == cfg
    assert {key: row[key] for key in expected} == expected


# --- the final review's page items ----------------------------------------------------------------------

def _pose_fields(user) -> Pose:
    return Pose(*(_element(user, "number", pose_label(name)[0]).value for name in POSE_FIELDS))


async def test_an_opened_row_shows_the_pose_numbers_and_use_this_pose_copies_them(user, stand_ins):
    # Final review I2: the six numbers of a short-listed pose were never shown on the page.
    await user.open("/"); click(user, "Search for best poses")
    await finished(120)
    rows = dict(runs().state.rows)
    a = rows["A"].pose
    assert next(r for r in table(user).rows if r["label"] == "A")["pose_words"] == pose_words(a)
    await user.should_see(pose_words(a))
    assert runs().state.extra["poses"]["A"] == pose_option(a)           # the numbers the result file keeps
    user.find(kind=ResultsTable).trigger("watch", "A")
    await user.should_see(f"Pose (palm frame): {pose_words(a)}")         # under the playback caption
    assert _pose_fields(user) != a
    user.find(kind=ResultsTable).trigger("use", "A")
    assert _pose_fields(user) == a                                       # exactly, every digit
    stand_ins.scored.clear()
    click(user, "Score this pose")
    await finished()
    ((_, scored_pose, _),) = stand_ins.scored
    assert scored_pose == a and pose_option(scored_pose) == pose_option(a)


async def test_a_click_on_a_row_watches_it():
    # Spec 5.13 (deferred [271]): the row itself, not only its watch button, emits "watch" for a playable row.
    from easybite.gui import results
    cells = results._BODY.split("<q-td v-for=")[1]
    assert "@click=\"props.row.playable && $parent.$emit('watch', props.row.label)\"" in cells


async def test_a_failure_while_the_results_are_taken_still_ends_the_run(user, stand_ins, monkeypatch):
    # Deferred [271]: _finish ran outside the try, so a failure there left the run "running" for ever.
    def broken(rows):
        raise RuntimeError("a hand-built failure")
    monkeypatch.setattr(gui_app, "first_to_watch", broken)
    await user.open("/"); set_number(user, "Variation radius", 0); click(user, "Score this pose")
    await until(lambda: not runs().state.running, 60, "the run's end")
    assert "a hand-built failure" in runs().state.message
    await user.should_see("a hand-built failure", retries=20)
    assert button(user, "Score this pose").enabled


async def test_the_palm_axes_are_drawn_at_the_palm_and_can_be_hidden(user):
    # Final review I3: three labelled arrows at the model's own palm frame, mirrored for a left arm.
    await user.open("/")
    names = {o.name for o in _scene(user).objects.values()}
    for label in ("toward fingers", "out of palm", "toward thumb"):
        assert {f"palm_axes/{label}/{part}" for part in ("shaft", "head", "label")} <= names
    group = _object(user, "palm_axes")
    cfg = to_config(GuiState())
    sim = gui_app.build(cfg)
    sim.set_pose(GuiState().pose)
    origin, R = sim.palm_pose(sim.frame(idle_posture(sim, gui_app.run_defaults(cfg))))
    assert np.allclose((group.x, group.y, group.z), origin) and np.allclose(group.R, R)
    tick(user, "palm axes")
    assert not group.visible_ and not _object(user, "palm_axes/toward thumb/label").visible_
    tick(user, "palm axes")
    assert group.visible_


async def test_the_palm_axes_are_mirrored_for_a_left_arm(user):
    await user.open("/"); choose(user, "left")
    await asyncio.sleep(0.5)
    group = _object(user, "palm_axes")
    cfg = to_config(GuiState(arm="left"))
    sim = gui_app.build(cfg)
    sim.set_pose(GuiState().pose)
    origin, R = sim.palm_pose(sim.frame(idle_posture(sim, gui_app.run_defaults(cfg))))
    M = np.diag([1.0, -1.0, 1.0])
    assert np.allclose((group.x, group.y, group.z), M @ origin) and np.allclose(group.R, M @ R @ M)
    # Each arrow, turned with the group, points along the mirrored hand's own axis.
    for label, axis, _ in PALM_AXES:
        head = _object(user, f"palm_axes/{label}/head")
        drawn = np.asarray(group.R) @ np.array([head.x, head.y, head.z])
        assert np.allclose(drawn / np.linalg.norm(drawn), M @ R[:, axis])


async def test_search_sizes_edited_on_the_page_reach_the_search(user, stand_ins, monkeypatch):
    # Final review M5/M10: the search's sizes can be overridden on the page, through --set's path.
    seen = []
    def search_stand_in(cfg, settings=None, **kwargs):
        seen.append(cfg)
        return real_search(cfg, SMALL, evaluate=stand_ins.evaluator, **kwargs)
    monkeypatch.setattr(gui_app, "search", search_stand_in)
    await user.open("/"); open_expansion(user, "edit values")
    edit(user, "search.n_round1", 2.5)
    click(user, "Search for best poses")
    await user.should_see("search.n_round1 must be a whole number, got 2.5")
    assert seen == [] and not runs().state.running
    edit(user, "search.n_round1", 8); edit(user, "search.n_round2", 0); edit(user, "bite.scoop_depth_cm", 1.5)
    click(user, "Search for best poses")
    await finished(120)
    (cfg,) = seen
    settings = search_settings(gui_app.run_defaults(cfg))
    assert (settings.n_round1, settings.n_round2) == (8, 0)
    assert gui_app.run_defaults(cfg)["bite"]["scoop_depth_cm"].source == "user"


# --- the holder: generate, show, download (Task 12) ---------------------------------------------------------

_GENERATED: list = []                           # every holder the page generated in this test, oldest first


def last_holder(user):
    """The holder the page generated last (``user`` is only there to say which page: one page per test)."""
    assert _GENERATED, "the page generated no holder"
    return _GENERATED[-1]


@pytest.fixture
def holder_log(monkeypatch):
    """Record what ``generate_holder`` returns to the page; ``SLOW_S`` makes it take that long first."""
    _GENERATED.clear()
    real = gui_app.generate_holder
    log = type("Log", (), {"slow_s": 0.0, "calls": []})()

    def recording(cfg, pose, request):
        log.calls.append((cfg, pose, request))
        time.sleep(log.slow_s)
        h = real(cfg, pose, request)
        _GENERATED.append(h)
        return h

    monkeypatch.setattr(gui_app, "generate_holder", recording)
    yield log
    _GENERATED.clear()


@pytest.fixture
def downloaded_names(monkeypatch):
    """The file names the page asked the browser to download, oldest first (the simulated user keeps only bytes)."""
    names: list[str] = []
    real = ui.download.content

    def recording(content, filename=None, media_type=""):
        names.append(filename)
        real(content, filename, media_type)

    monkeypatch.setattr(ui.download, "content", recording)
    return names


async def score_pose(user, pose: Pose = BUILDS) -> None:
    """Open the page, type ``pose`` and score it (the stand-in evaluator), and wait for the page to show the run."""
    await user.open("/"); set_number(user, "Variation radius", 0)
    for name in POSE_FIELDS:
        set_number(user, pose_label(name)[0], getattr(pose, name))
    click(user, "Score this pose")
    await finished()
    await user.should_see("Generate holder for your pose")


@pytest.fixture
async def scored_page(user, stand_ins, holder_log):
    """``BUILDS`` scored through the page with the hand-built evaluator: nothing solves a bite."""
    await score_pose(user)
    return user


def _holder_args(user):
    (found,) = [o for o in _scene(user).objects.values() if o.name == "holder"]
    return found.args[0]


def test_the_page_replays_the_stored_samples_as_the_command_line_does(tmp_path, monkeypatch):
    # The page's holder for a run's pose equals the command line's for that run saved and read back: the same
    # movements (the samples result.json keeps, one every 0.1 s, interpolated), the same replay, the same holder.json.
    scene = SceneSetup(radius_cm=0)
    cfg, r, request = RunConfig(scene=scene), standins.played_pose(pose=BUILDS, setup=scene), HolderRequest()
    replayed = []
    real = gui_app.replay

    def recording(cfg, holder, movements):
        replayed.append(movements)
        return real(cfg, holder, movements)

    monkeypatch.setattr(gui_app, "replay", recording)
    holder, page_replay, _ = gui_app._generate(cfg, YOUR_POSE, r, request)
    path = tmp_path / "result.json"
    write_result_json(path, cfg, [(YOUR_POSE, r)])
    saved_cfg, pose, entry = pose_from_result_file(path, YOUR_POSE, tmp_path / "scratch")
    from_file = movements_from_file(entry)
    ((page_movements),) = replayed
    assert len(page_movements) == len(from_file) == 1
    for a, b in zip(page_movements, from_file):
        assert np.array_equal(a.times, b.times) and np.array_equal(a.Q, b.Q) and a.phases == b.phases
        assert (a.dish, a.from_edge_m, a.sideways_m) == (b.dish, b.from_edge_m, b.sideways_m)
    command_line = generate_holder(saved_cfg, pose, request)
    command_replay = real(saved_cfg, command_line, from_file)
    assert page_replay == command_replay
    write_holder(tmp_path / "out", command_line, command_replay)
    with zipfile.ZipFile(io.BytesIO(holder_zip(holder, page_replay))) as archive:
        assert archive.read("holder.json") == (tmp_path / "out" / "holder.json").read_bytes()


async def test_generate_uses_the_runs_setup(user, scored_page):      # Review Focus 4
    user.find("Height").type("190").trigger("change")                 # changed after scoring
    user.find("Generate holder for your pose").click()
    await user.should_see("The holder was built.", retries=100)
    assert last_holder(user).cfg.person.height_cm == 170.0
    assert last_holder(user).cfg is runs().state.cfg


async def test_unticking_strap_openings_generates_without_them(user, scored_page):    # Review Focus 5
    user.find("strap openings").click()
    user.find("Generate holder for your pose").click()
    await user.should_see("The holder was built.", retries=50)
    # the request is what the tick box changes (the example band has openings of its own, so none are cut either way)
    assert last_holder(user).request.strap_openings is False


async def test_download_holder_files(user, scored_page, downloaded_names):
    assert button(user, "Download holder files").enabled is False      # nothing built yet
    user.find("Generate holder for your pose").click(); await user.should_see("The holder was built.", retries=100)
    user.find("Download holder files").click()
    archive = zipfile.ZipFile(io.BytesIO((await user.download.next(timeout=30)).content))
    assert downloaded_names == ["easybite-holder.zip"]
    assert "holder.json" in archive.namelist() and "README.txt" in archive.namelist()


async def test_holder_files_are_given_only_for_the_pose_still_watched(user, stand_ins, holder_log, monkeypatch):
    pages = []

    class Recording(gui_app._Page):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pages.append(self)

    monkeypatch.setattr(gui_app, "_Page", Recording)
    await score_pose(user)
    click(user, "Generate holder"); await user.should_see("The holder was built.", retries=100)
    (page,) = pages
    assert list(await page._holder_files()) == ["easybite-holder.zip"]
    # the watched label now names another result (the page has not yet drawn the change that would clear the holder)
    runs().state.rows = [(YOUR_POSE, standins.played_pose(pose=BUILDS))]
    with pytest.raises(ConfigError, match="generate a holder for the watched pose"):
        await page._holder_files()


async def test_the_holder_is_built_for_the_watched_pose_and_the_runs_setup(user, scored_page, holder_log):
    click(user, "Generate holder")
    await user.should_see("The holder was built.", retries=100)
    ((cfg, pose, request),) = holder_log.calls
    assert cfg is runs().state.cfg and pose == BUILDS and request == gui_app.to_holder_request(GuiState())
    h = last_holder(user)
    # ... then the replay of the found movements, whose sentence is shown too.
    await user.should_see("The holder clears the dish, table and body through every replayed bite.")
    assert h.outcome == "built"


async def test_the_buttons_are_disabled_while_generating(user, scored_page, holder_log):
    holder_log.slow_s = 1.5
    assert button(user, "Generate holder for your pose").enabled
    click(user, "Generate holder")
    await user.should_see("Generating the holder…")
    assert button(user, "Generating the holder…").enabled is False
    assert button(user, "Export reference file").enabled is False and button(user, "Download holder files").enabled is False
    await user.should_see("The holder was built.", retries=100)
    assert button(user, "Generate holder for your pose").enabled and button(user, "Export reference file").enabled
    assert button(user, "Download holder files").enabled


async def test_a_built_holder_is_drawn_in_place_of_the_band_and_in_playback(user, scored_page):
    await _until_drawn(user, 1)
    band = _holder_args(user)
    click(user, "Generate holder")
    await user.should_see("The holder was built.", retries=100)
    await until(lambda: _holder_args(user) != band, 10, "the holder to be drawn")
    assert holder_count(user) == 1                              # in place of the band, not beside it
    drawn = _holder_args(user)
    user.find(kind=ResultsTable).trigger("point", {"label": YOUR_POSE, "index": 1})   # playing another point
    await asyncio.sleep(0.3)
    assert holder_count(user) == 1 and _holder_args(user) == drawn


async def test_a_new_run_clears_the_holder_back_to_the_band(user, scored_page):
    await _until_drawn(user, 1)
    band = _holder_args(user)
    click(user, "Generate holder"); await user.should_see("The holder was built.", retries=100)
    click(user, "Score this pose"); await finished()
    await user.should_not_see("The holder was built.")
    await until(lambda: holder_count(user) == 1 and _holder_args(user) == band, 10, "the band to be back")
    assert button(user, "Download holder files").enabled is False


async def test_watching_another_pose_clears_the_holder(user, stand_ins, holder_log):
    await user.open("/"); set_number(user, "Variation radius", 0)
    for name in POSE_FIELDS:
        set_number(user, pose_label(name)[0], getattr(BUILDS, name))
    click(user, "Search for best poses"); await finished(120)
    others = [label for label in labels(user) if label != runs().state.watching]
    assert others
    await user.should_see("Generate holder for")
    await _until_drawn(user, 1)
    band = _holder_args(user)
    click(user, "Generate holder"); await user.should_see("The holder was built.", retries=100)
    assert button(user, "Download holder files").enabled
    user.find(kind=ResultsTable).trigger("watch", others[0])
    await user.should_not_see("The holder was built.")
    assert button(user, "Download holder files").enabled is False
    await until(lambda: holder_count(user) == 1 and _holder_args(user) == band, 10, "the band to be back")


async def test_a_refused_holder_says_why_and_offers_no_download(user, stand_ins, holder_log):
    await score_pose(user, ON_SKIN)
    click(user, "Generate holder")
    await until(lambda: len(_GENERATED) == 1, 30, "the holder")
    (h,) = _GENERATED
    assert h.outcome == "refused"
    await user.should_see(h.reason, retries=100)
    (line,) = [e for e in user.find(content=h.reason).elements]
    assert "text-negative" in line.classes                      # the refusal in the error colour, unlike a hit
    await user.should_not_see("The replay was not done")         # a refusal has nothing to replay and says no more
    assert button(user, "Download holder files").enabled is False
    assert holder_count(user) == 1                              # the band preview, not a holder


async def test_replay_hits_come_first_in_a_legible_colour(user, scored_page, monkeypatch):
    hit = Hit("rim", "plate", 20.0, 5.0, "load", 0.8, 3.2)
    sentence = "The holder hits rim at 1 of 1 food positions; the deepest is 3.2 mm, in the load phase."
    monkeypatch.setattr(gui_app, "replay", lambda cfg, holder, movements: Replay("hits", (hit,), sentence))
    click(user, "Generate holder")
    await user.should_see(sentence, retries=100)
    (first,) = [e for e in user.find(content=sentence).elements]
    # a hit is the thing to act on: dark orange and bold, not pale yellow, and not the refusal's red
    assert {"text-orange-10", "font-bold"} <= set(first.classes)
    assert "text-warning" not in first.classes and "text-negative" not in first.classes
    (built,) = [e for e in user.find(content="The holder was built.").elements]
    assert "text-orange-10" not in built.classes and "text-negative" not in built.classes
    lines = [e.text for e in sorted(user.find(kind=ui.label).elements, key=lambda e: e.id)
             if e.text in (sentence, "The holder was built.")]
    assert lines == [sentence, "The holder was built."]
    assert button(user, "Download holder files").enabled          # a holder that hits is still a holder


async def test_a_failing_generation_is_shown_and_the_page_stays_usable(user, scored_page, monkeypatch):
    def broken(cfg, pose, request):
        raise ConfigError("clip file missing")
    monkeypatch.setattr(gui_app, "generate_holder", broken)
    click(user, "Generate holder")
    await user.should_see("The holder could not be generated: clip file missing", retries=100)
    assert button(user, "Generate holder for your pose").enabled and button(user, "Download holder files").enabled is False


async def test_a_mistake_in_the_holder_fields_is_shown_beside_them_and_nothing_is_generated(user, scored_page, holder_log):
    set_number(user, "Scale factor", 9.0)
    await asyncio.sleep(0.3)
    click(user, "Generate holder")
    await asyncio.sleep(0.5)
    assert holder_log.calls == []
    await user.should_see("0.5")                                  # the limits, in the message beside the field


async def test_the_band_is_marked_busy_before_its_task_runs(user, monkeypatch):
    pages = []

    class Recording(gui_app._Page):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pages.append(self)

    monkeypatch.setattr(gui_app, "_Page", Recording)
    await user.open("/")
    await _until_drawn(user, 1)
    (page,) = pages
    page.state.holder_scale = 1.3
    with user:
        page.update_band()
        assert page._band_busy is True                           # before any task has had a turn
        page.update_band()                                       # a second change: noted, no second loop
        assert page._band_dirty is True
    await until(lambda: not page._band_busy, 30, "the band to be placed")
    assert holder_count(user) == 1


def holder_count(user) -> int:
    return sum(o.name == "holder" for o in _scene(user).objects.values())


async def _until_drawn(user, n: int) -> None:
    await until(lambda: holder_count(user) == n, 30, f"{n} band(s) to be drawn")
