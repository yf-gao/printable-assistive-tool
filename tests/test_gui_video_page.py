"""Video mode on the page, through NiceGUI's simulated ``user``: the VIDEO group, opening a track file, clearing it,
and scoring or searching the track, watching its rows and saving its report.

A track file is opened as an upload (``conftest.open_track_file``). The
page's own state (its model and the band's key) is reached through a
``_Page`` that records itself, as ``tests/test_gui_run.py`` does. The real
video score and search run on the synthetic track (they take seconds); a
stand-in at ``gui_app.tracked_search`` is used only where a run must wait
or be cancelled.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time

import numpy as np
import pytest
from nicegui import ui

from conftest import (_element, choose, click, downloaded_names, open_track_file, runs, set_number,  # noqa: F401
                      stand_ins, table, tick)
from easybite.gui import app as gui_app
from easybite.gui.results import ResultsTable
from easybite.gui.scene3d import IDLE_CAPTION, MARKER_NAME
from easybite.gui.state import RUN_IN_PROGRESS, GuiState, pose_label, run_pose, to_config
from easybite.gui.video import (CANCELLED, VIDEO_COLUMNS, movement_frames, variant_title, video_first_to_watch,
                                video_frames, video_table_rows)
from easybite.gui.videopage import IDLE_VIDEO_CAPTION, SEARCH_HINT_VIDEO
from easybite.gui.videopanel import BADGE, CLEAR_VIDEO, HEADING, OPEN_TRACK
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import COLUMNS as LEVEL_1_COLUMNS
from easybite.report import YOUR_POSE, pose_words
from easybite.values import ConfigError
from easybite.video.io import read_track
from easybite.video.optimize import score_pose
from easybite.video.report import CLAIMS, SEARCH_NOTE, pose_from_video_result, row_cells, write_result
from easybite.video.run import tracked_prepared
from easybite.video.search import search as real_tracked_search
from easybite.video.track import JUMPED
from video_fixtures import left_track_file, synthetic_track_file, weak_track_file  # noqa: F401  (fixtures)
from video_standins import KNOWN_POSE


@pytest.fixture
def pages(monkeypatch) -> list:
    """The pages opened in the test, in order."""
    opened = []

    class Recording(gui_app._Page):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(gui_app, "_Page", Recording)
    return opened


async def until(condition, timeout: float = 30.0, what: str = "the condition") -> None:
    """Let the page run until ``condition()`` holds."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout:g} s"
        await asyncio.sleep(0.05)


def _scene(user) -> ui.scene:
    (scene,) = user.find(kind=ui.scene).elements
    return scene


def _named(user, name: str) -> list:
    return [o for o in _scene(user).objects.values() if o.name == name]


def _dish_drawn(user) -> bool:
    return any(o.name in ("plate", "bowl") or (o.name or "").startswith(("rim", "dish_floor"))
               for o in _scene(user).objects.values())


def _marker(user):
    found = _named(user, MARKER_NAME)
    assert len(found) == 1, f"expected one scoop marker, found {len(found)}"
    return found[0]


def _arm_radio(user) -> ui.radio:
    (radio,) = [r for r in user.find(kind=ui.radio, content="left").elements if r.options == ["right", "left"]]
    return radio


def _hand_radio(user) -> ui.radio:
    (radio,) = user.find(kind=ui.radio, content="From the clip").elements
    return radio


def _band_settled(page) -> bool:
    return not page._band_busy and page._band_key is not None and page._band_key == page._band_key_of()


def _refusal(path) -> str:
    """``read_track``'s sentence for ``path``, naming the file by its name as the page does."""
    with pytest.raises(ConfigError) as e:
        read_track(path)
    return str(e.value).replace(str(path), path.name)


# --- the brief's cases ----------------------------------------------------------------------------------

async def test_the_video_group_is_under_conditions_and_the_page_starts_in_level_1_mode(user):
    await user.open("/")
    await user.should_see(HEADING); await user.should_see(OPEN_TRACK); await user.should_not_see(BADGE)
    headings = [e.text for e in user.client.layout.descendants()          # in the order shown
                if isinstance(e, ui.label) and e.text in ("PERSON", "CONDITIONS", HEADING, "UTENSIL", "DISH")]
    assert headings == ["PERSON", "CONDITIONS", HEADING, "UTENSIL", "DISH"]
    assert _named(user, MARKER_NAME) == []
    assert _element(user, "number", "Height").enabled


async def test_opening_a_track_file_enters_video_mode(user, pages, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE); await user.should_see("synthetic-track.json"); await user.should_see(IDLE_VIDEO_CAPTION)
    height = _element(user, "number", "Height")
    assert height.value == 170 and not height.enabled
    assert not _dish_drawn(user)
    (page,) = pages
    prepared = page.video.prepared
    bite = prepared.track.bite
    np.testing.assert_allclose(bite.scoop_point_m, read_track(synthetic_track_file).bite.scoop_point_m)
    marker = _marker(user)
    np.testing.assert_allclose((marker.x, marker.y, marker.z), bite.scoop_point_m, atol=1e-9)
    _, times, _ = movement_frames(prepared.sim, prepared.track.retarget.times_s, prepared.track.retarget.Q,
                                  bite.phases)
    nearest = int(np.argmin(np.abs(np.asarray(times) - bite.mouth_time_s)))
    assert not page.playback.playing
    assert page.playback.slider.value == nearest
    assert f"{times[nearest]:.2f} s" in page.playback.caption.text
    assert not page.playback.points.visible and not page.playback.variant.visible
    assert page.cfg is prepared.cfg and page.sim is prepared.sim


async def test_the_locked_groups_show_the_track_and_come_back_on_clear(user, pages, synthetic_track_file):
    await user.open("/")
    set_number(user, "Height", 150); set_number(user, "Weight", 90); tick(user, "bowl")
    weight = _element(user, "number", "Weight")
    await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    (page,) = pages
    assert not weight.visible                       # a video run is kinematic: the weight plays no part
    height, bowl = _element(user, "number", "Height"), _element(user, "checkbox", "bowl")
    assert height.value == 170 and not height.enabled
    assert bowl.value is False and not bowl.enabled
    table = _element(user, "number", "Table height")
    assert table.value == pytest.approx(page.video.prepared.cfg.scene.table_height_cm) and not table.enabled
    assert table.value == pytest.approx(100.0 * read_track(synthetic_track_file).bite.table_height_m)
    assert page.state.height_cm == 150 and page.state.dishes == ["plate", "bowl"]     # the setup is not changed
    await user.should_not_see("pitch scoop")
    click(user, CLEAR_VIDEO)
    await user.should_not_see(BADGE)
    assert height.value == 150 and height.enabled
    assert weight.visible and weight.enabled and weight.value == 90
    assert bowl.value is True and bowl.enabled
    assert _named(user, MARKER_NAME) == []
    assert _dish_drawn(user)
    await user.should_see("pitch scoop")
    assert page.video.prepared is None and not page.video.active


async def test_the_hand_posture_selection_changes_the_hand_and_the_band(user, pages, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    (page,) = pages
    assert _hand_radio(user).value == "clip"
    assert "hand_posture" in dict(page.cfg.overrides)
    await until(lambda: _band_settled(page), what="the band to be placed")
    before = page._band_key
    choose(user, "Default")
    assert "hand_posture" not in dict(page.cfg.overrides)
    await until(lambda: _band_settled(page) and page._band_key != before, what="the band to be placed again")
    assert "hand_posture" not in dict(page._band_key[-1])
    await user.should_see(BADGE)


async def test_the_utensil_and_the_pose_still_follow_the_setup(user, pages, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    (page,) = pages
    assert page.sim.utensil.kind == "spoon"
    hull = _named(user, "utensil/hull3")[0].args
    choose(user, "fork")
    assert page.sim.utensil.kind == "fork" and page.sim is page.video.prepared.sim
    assert _named(user, "utensil/hull3")[0].args != hull
    (utensil,) = [o for o in _scene(user).objects.values() if o.name == "utensil/hull0"]
    placed = ((utensil.x, utensil.y, utensil.z), np.array(utensil.R))
    set_number(user, "tilt up", 30)
    assert page.state.pose.tilt_up_deg == 30
    (utensil,) = [o for o in _scene(user).objects.values() if o.name == "utensil/hull0"]
    moved = ((utensil.x, utensil.y, utensil.z), np.array(utensil.R))
    assert not (np.allclose(placed[0], moved[0]) and np.allclose(placed[1], moved[1]))
    await user.should_see(BADGE)


async def test_a_file_that_is_not_a_track_says_why_and_the_page_stays_as_it_was(user, tmp_path, synthetic_track_file):
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"config": {}, "poses": []}), encoding="utf-8")
    hello = tmp_path / "x.json"
    hello.write_text("hello", encoding="utf-8")
    await user.open("/")
    for path in (result, hello):
        await open_track_file(user, path)
        await user.should_see(_refusal(path))
        await user.should_not_see(BADGE)
        assert _element(user, "number", "Height").enabled and _dish_drawn(user)
    await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    await user.should_not_see(_refusal(hello))


async def test_a_left_arm_track_is_drawn_mirrored(user, left_track_file):
    await user.open("/"); await open_track_file(user, left_track_file)
    await user.should_see(BADGE)
    arm = _arm_radio(user)
    assert arm.value == "left" and not arm.enabled
    scoop = read_track(left_track_file).bite.scoop_point_m
    marker = _marker(user)
    np.testing.assert_allclose((marker.x, marker.y, marker.z), (scoop[0], -scoop[1], scoop[2]), atol=1e-9)


async def test_the_setup_is_the_pages_own(user, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    await user.open("/")                                    # a second page
    await user.should_see(OPEN_TRACK)
    await user.should_not_see(BADGE)
    assert _element(user, "number", "Height").enabled


# --- more of the same ------------------------------------------------------------------------------------

async def test_a_landmarks_file_is_refused_until_it_can_be_fitted(user, tmp_path, synthetic_track_file):
    from easybite.video.io import write_landmarks
    landmarks = tmp_path / "clip.landmarks.json"
    write_landmarks(landmarks, read_track(synthetic_track_file).raw)
    await user.open("/"); await open_track_file(user, landmarks)
    await user.should_see("This is a landmarks file, not a whole track: track it with 'easybite track' first.")
    await user.should_not_see(BADGE)


async def test_a_second_track_replaces_the_first(user, pages, synthetic_track_file, left_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    choose(user, "Default")
    await open_track_file(user, left_track_file)
    await user.should_see("left-track.json"); await user.should_not_see("synthetic-track.json")
    (page,) = pages
    assert page.video.setup.track_path.name == "left-track.json"
    assert page.video.setup.hand_posture == "clip" and _hand_radio(user).value == "clip"
    assert page.cfg.person.arm == "left"


# --- scoring and searching a track (Task 5) ----------------------------------------------------------------

THROUGH_THE_HAND = Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
HAND_BUILT_STEP = "A hand-built step."


async def finished(timeout: float = 120.0) -> None:
    """Wait for the run to end and for the page to draw it at its next look."""
    await until(lambda: not runs().state.running, timeout, "the run's end")
    await asyncio.sleep(2 * gui_app.POLL_S)


def _type_pose(user, pose: Pose) -> None:
    for name in POSE_FIELDS:
        set_number(user, pose_label(name)[0], getattr(pose, name))


def _pose_fields(user) -> Pose:
    return Pose(*(_element(user, "number", pose_label(name)[0]).value for name in POSE_FIELDS))


def _labels(user) -> list[str]:
    return [row["label"] for row in table(user).rows]


def _headings(user) -> list[str]:
    return [column["label"] for column in table(user).columns]


async def _run_track(user, path, kind: str = "score", pose: Pose | None = None) -> None:
    """Open the page and the track at ``path``, type ``pose`` (if given), start a ``kind`` run, wait for its end."""
    await user.open("/"); await open_track_file(user, path)
    if pose is not None:
        _type_pose(user, pose)
    click(user, "Score this pose" if kind == "score" else "Search for best poses")
    await finished()


def _waiting_search(release: threading.Event, then=lambda prepared, baseline: None):
    """A stand-in for the video search: one step of progress, then it waits for ``release`` and returns ``then``'s."""
    def stand_in(prepared, *, baseline=None, progress=None, cancel=None):
        progress(1, 3, HAND_BUILT_STEP)
        release.wait(30)
        return then(prepared, baseline)
    return stand_in


def _theirs(path):
    """The run ``easybite score --track`` builds for the track at ``path``, with the spoon and the clip's hand."""
    return tracked_prepared(read_track(path), utensil="spoon", hand_posture="clip", overrides=(), check_hand=True,
                            mouth_time_s=None, load_time_s=None)


async def test_scoring_a_track_shows_the_command_lines_numbers(user, synthetic_track_file):
    await _run_track(user, synthetic_track_file, pose=KNOWN_POSE)
    assert _headings(user) == [heading for _, heading in VIDEO_COLUMNS]
    assert not any(column["sortable"] for column in table(user).columns)
    expected = row_cells(YOUR_POSE, score_pose(_theirs(synthetic_track_file), KNOWN_POSE))
    (row,) = table(user).rows
    assert {key: row[key] for key in expected} == expected          # the screen equals `easybite score --track`
    for cell in expected.values():
        await user.should_see(cell)
    assert runs().state.kind == "score" and runs().state.video is not None


async def test_a_video_result_carries_its_claims_and_tracking_warnings(user, synthetic_track_file, weak_track_file):
    await _run_track(user, synthetic_track_file)
    for sentence in CLAIMS:
        await user.should_see(sentence)
    jumped = JUMPED.format(n=3)
    await user.should_not_see(jumped)
    await open_track_file(user, weak_track_file)
    click(user, "Score this pose")
    await finished()
    await user.should_see(jumped)
    assert len(user.find(content=jumped).elements) == 1
    (notes,) = [label for label in user.find(kind=ui.label, content=jumped).elements]
    assert notes.text.count(jumped) == 1
    for sentence in CLAIMS:
        await user.should_see(sentence)


async def test_a_search_lists_the_short_list_and_plays_the_first_feasible_pose(user, pages, synthetic_track_file):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(SEARCH_HINT_VIDEO)
    (page,) = pages
    click(user, "Search for best poses")
    await until(lambda: page.results.progress_text.text.startswith("Step "), what="the search's first step")
    await finished()
    state = runs().state
    assert state.progress_words.startswith("Refined start")            # the search's own words, step by step
    shown = _labels(user)
    assert shown == [label for label, _ in state.rows] and len(shown) >= 3
    assert shown[0] == YOUR_POSE and shown[1:] == [chr(ord("A") + i) for i in range(len(shown) - 1)]
    await user.should_see(SEARCH_NOTE)
    label = video_first_to_watch(state.rows)
    r = dict(state.rows)[label]
    assert state.watching == label and r.status == "feasible"
    assert page.playback.caption.text.startswith(variant_title(label, r, "adjusted"))
    assert page.playback.playing


async def test_the_switch_plays_the_recorded_movement_and_says_so(user, pages, synthetic_track_file):
    await _run_track(user, synthetic_track_file)
    (page,) = pages
    r = dict(runs().state.rows)[YOUR_POSE]
    toggle = page.playback.variant
    assert toggle.visible and toggle.value == "adjusted" and set(toggle.options) == {"recorded", "adjusted"}
    assert page.playback.caption.text.startswith(variant_title(YOUR_POSE, r, "adjusted"))
    assert not page.playback.points.visible
    with user:
        toggle.value = "recorded"
    assert page.video.variant == "recorded" and page.playback.playing
    assert page.playback.caption.text.startswith("your pose, recorded movement")
    sim = gui_app.build(runs().state.cfg)
    frames, times, phases = video_frames(sim, r, "recorded")
    adjusted, _, _ = video_frames(sim, r, "adjusted")
    assert page.playback._times == times and page.playback._phases == phases
    assert len(page.playback._frames) == len(frames)
    for drawn, expected in zip(page.playback._frames, frames):
        assert drawn.keys() == expected.keys()
        for name in expected:
            np.testing.assert_allclose(drawn[name][0], expected[name][0], atol=1e-12)
            np.testing.assert_allclose(drawn[name][1], expected[name][1], atol=1e-12)
    assert not all(np.allclose(a[name][0], b[name][0]) for a, b in zip(adjusted, frames) for name in b)
    with user:
        toggle.value = "adjusted"
    assert page.playback.caption.text.startswith(variant_title(YOUR_POSE, r, "adjusted"))


async def test_an_opened_row_gives_the_reason_both_sets_of_numbers_and_the_warnings(user, synthetic_track_file):
    await _run_track(user, synthetic_track_file)
    r = dict(runs().state.rows)[YOUR_POSE]
    (row,) = table(user).rows
    lines = row["lines"]
    assert lines == video_table_rows([(YOUR_POSE, r)])[0]["lines"]
    assert lines[0] == r.reason
    assert any(line.startswith("recorded: mouth gap") for line in lines)
    assert any(line.startswith("adjusted: mouth gap") for line in lines)
    assert r.warnings and all(warning in lines for warning in r.warnings)
    for line in lines:
        await user.should_see(line)


async def test_use_this_pose_copies_a_video_rows_pose(user, synthetic_track_file):
    await _run_track(user, synthetic_track_file, kind="search")
    a = dict(runs().state.rows)["A"].pose
    assert next(row for row in table(user).rows if row["label"] == "A")["pose_words"] == pose_words(a)
    assert _pose_fields(user) != a
    user.find(kind=ResultsTable).trigger("use", "A")
    assert _pose_fields(user) == a                                       # exactly, every digit
    await user.should_see(BADGE); await user.should_see(IDLE_VIDEO_CAPTION)


async def test_a_pose_through_the_hand_is_shown_without_numbers(user, pages, synthetic_track_file, downloaded_names):
    await _run_track(user, synthetic_track_file, pose=THROUGH_THE_HAND)
    (page,) = pages
    state = runs().state
    ((label, r),) = state.rows
    assert label == YOUR_POSE and r.status == "rejected"
    (row,) = table(user).rows
    assert row["status"] == "rejected" and row["playable"] is False
    assert all(row[key] == "" for key, _ in VIDEO_COLUMNS[1:-2])         # every number cell, and no warnings
    await user.should_see(r.reason)
    # Nothing plays, by itself or when picked.
    assert state.watching is None and not page.playback.playing
    user.find(kind=ResultsTable).trigger("watch", YOUR_POSE)
    assert state.watching is None and not page.playback.playing
    assert not page.playback.variant.visible and not page.playback.points.visible
    # Were it watched, it shows why there is nothing to play, and no switch or tested-point menu.
    state.watching = YOUR_POSE
    with user:
        page.play()
    assert page.playback.caption.text == YOUR_POSE
    assert page.playback.reason.visible and page.playback.reason.text == r.reason
    assert not page.playback.play_button.enabled and not page.playback.playing
    assert not page.playback.variant.visible and not page.playback.points.visible
    assert page.playback.pose_line.text == f"Pose (palm frame): {pose_words(r.pose)}"
    state.watching = None
    click(user, "Save report")
    await until(lambda: len(downloaded_names) == 3, what="three downloads")
    assert downloaded_names == ["result.json", "report.html", "track.json"]


async def test_save_report_gives_the_three_files_the_command_line_writes(user, synthetic_track_file, downloaded_names,
                                                                          tmp_path):
    await _run_track(user, synthetic_track_file)
    click(user, "Save report")
    await until(lambda: len(user.download.http_responses) == 3, what="three downloads")
    assert downloaded_names == ["result.json", "report.html", "track.json"]
    state = runs().state
    run = state.video
    expected = write_result(tmp_path / "theirs", run.prepared, state.rows, track_path=run.track_path,
                            hand_posture="clip", mouth_time_s=None, load_time_s=None, searched=False)
    received = [response.content for response in user.download.http_responses]
    assert received == [path.read_bytes() for path in expected]
    ours = tmp_path / "ours"
    ours.mkdir()
    for name, content in zip(downloaded_names, received):
        (ours / name).write_bytes(content)
    prepared, pose = pose_from_video_result(ours / "result.json", YOUR_POSE)
    assert pose == run_pose(GuiState().pose) and prepared.cfg == state.cfg


async def test_export_and_the_ghost_are_not_offered_for_a_video_run(user, pages, synthetic_track_file):
    await _run_track(user, synthetic_track_file)
    (page,) = pages
    results = page.results
    assert results.actions.visible and results.save_button.visible
    assert not results.export_button.visible
    assert not results.ghost_box.visible and not results.ghost_menu.visible
    with pytest.raises(ConfigError):
        await page._reference()                                         # nor given if asked for


async def test_cancelling_a_video_search_says_it_keeps_nothing(user, pages, synthetic_track_file, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(gui_app, "tracked_search", _waiting_search(release))
    try:
        await user.open("/"); await open_track_file(user, synthetic_track_file)
        click(user, "Search for best poses")
        await until(lambda: runs().state.progress == (1, 3), what="the stand-in's step")
        await user.should_see(f"Step 1 of 3: {HAND_BUILT_STEP}", retries=20)
        (page,) = pages
        assert page.results.cancel_button.visible
        click(user, "Cancel")
        await finished()
    finally:
        release.set()
    await user.should_see(CANCELLED)
    state = runs().state
    assert state.rows == [] and state.watching is None and state.video is not None
    assert not page.results.table.visible and not page.results.actions.visible


async def test_a_second_start_is_refused_while_a_video_run_is_in_progress(user, synthetic_track_file, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(gui_app, "tracked_search", _waiting_search(release))
    try:
        await user.open("/"); await open_track_file(user, synthetic_track_file)
        click(user, "Search for best poses")
        await until(lambda: runs().state.progress == (1, 3), what="the stand-in's step")
        started = runs().state
        click(user, "Score this pose")
        await user.should_see(RUN_IN_PROGRESS)
        click(user, "Search for best poses")
        assert runs().state is started and started.running
        click(user, "Cancel")
        await finished()
    finally:
        release.set()
    await user.should_see(CANCELLED)


async def test_video_results_stay_watchable_after_clear_video_and_level_1_columns_return(user, pages,
                                                                                         synthetic_track_file,
                                                                                         stand_ins):
    # Review Focus 5.
    await user.open("/"); set_number(user, "Height", 150); set_number(user, "Variation radius", 0)
    await open_track_file(user, synthetic_track_file)
    click(user, "Score this pose")
    await finished()
    (page,) = pages
    r = dict(runs().state.rows)[YOUR_POSE]
    click(user, CLEAR_VIDEO)
    await user.should_not_see(BADGE)
    height = _element(user, "number", "Height")
    assert height.value == 150 and height.enabled                       # the setup shows its own height again
    user.find(kind=ResultsTable).trigger("watch", YOUR_POSE)            # the video row still plays
    assert page.playback.caption.text.startswith(variant_title(YOUR_POSE, r, "adjusted"))
    assert page.playback.playing and _headings(user) == [heading for _, heading in VIDEO_COLUMNS]
    set_number(user, "Height", 160)                                     # a change of the setup: its own idle view
    assert page.playback.caption.text == IDLE_CAPTION
    assert not page.playback.variant.visible and not page.playback.points.visible
    click(user, "Score this pose")                                      # a run of the setup (the stand-ins)
    await finished()
    assert _headings(user) == [heading for _, heading in LEVEL_1_COLUMNS]
    assert runs().state.video is None and stand_ins.scored
    assert page.results.export_button.visible and page.results.ghost_box.visible
    await user.should_see("your pose, plate, centre")
    assert not page.playback.variant.visible


async def test_a_page_opened_during_a_video_run_shows_it(user, pages, synthetic_track_file, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(gui_app, "tracked_search", _waiting_search(
        release, lambda prepared, baseline: real_tracked_search(prepared, baseline=baseline)))
    try:
        await user.open("/"); await open_track_file(user, synthetic_track_file)
        click(user, "Search for best poses")
        await until(lambda: runs().state.progress == (1, 3), what="the stand-in's step")
        await user.open("/")                                            # a second page, with no track of its own
        await user.should_see(f"Step 1 of 3: {HAND_BUILT_STEP}", retries=20)
        await user.should_not_see(BADGE)
        second = pages[1]
        assert second.results.cancel_button.visible
    finally:
        release.set()
    await finished()
    state = runs().state
    assert _labels(user) == [label for label, _ in state.rows] and len(state.rows) >= 2
    await user.should_see(SEARCH_NOTE)
    label = video_first_to_watch(state.rows)
    assert second.playback.caption.text.startswith(variant_title(label, dict(state.rows)[label], "adjusted"))
    assert second.playback.playing and len(_named(user, MARKER_NAME)) == 1


async def test_a_level_1_run_shown_in_video_mode_plays_level_1s_way(user, pages, synthetic_track_file, stand_ins):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    (page,) = pages
    release = threading.Event()
    scored = stand_ins.result
    stand_ins.result = lambda cfg, pose: release.wait(30) and scored(cfg, pose)    # held until the page sees it run
    try:
        allowed, _ = runs().start("score", to_config(GuiState(radius_cm=0)), run_pose(GuiState().pose))  # another page
        assert allowed
        await until(lambda: page._was_running, what="the page to see the run")
    finally:
        release.set()
    await finished()
    assert _headings(user) == [heading for _, heading in LEVEL_1_COLUMNS]
    await user.should_see("your pose, plate, centre")
    assert _named(user, MARKER_NAME) == []
    assert not page.playback.variant.visible and page.playback.points.visible
    set_number(user, "tilt up", 30)                                     # a change of the setup: the video idle view
    await user.should_see(IDLE_VIDEO_CAPTION)
    assert len(_named(user, MARKER_NAME)) == 1 and not page.playback.variant.visible
