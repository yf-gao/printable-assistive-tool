"""Video mode on the page, through NiceGUI's simulated ``user``: the VIDEO group, opening a track file, clearing it.

A track file is opened as an upload (``conftest.open_track_file``). The
page's own state (its model and the band's key) is reached through a
``_Page`` that records itself, as ``tests/test_gui_run.py`` does.
"""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
from nicegui import ui

from conftest import _element, choose, click, open_track_file, set_number, tick
from easybite.gui import app as gui_app
from easybite.gui.scene3d import MARKER_NAME
from easybite.gui.video import movement_frames
from easybite.gui.videopage import IDLE_VIDEO_CAPTION
from easybite.gui.videopanel import BADGE, CLEAR_VIDEO, HEADING, OPEN_TRACK
from easybite.values import ConfigError
from easybite.video.io import read_track
from video_fixtures import left_track_file, synthetic_track_file  # noqa: F401  (fixtures)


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
