"""An uploaded hand on the page: the "Add a hand" dialog, the Hand selector, and a holder built on the hand.

The hand is the synthetic one of ``hand_fixtures``, turned and moved as a scan's file is, so a test knows where its palm
really is. The page runs through NiceGUI's simulated ``user``; clicks on the dialog's 3D view are sent as the browser
sends them (a press, then a click, each with what lies under the pointer).
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from nicegui import events, ui
from nicegui.elements.upload_files import SmallFileUpload

from conftest import (_element, button, choose, click, downloaded_names, runs, set_number, stand_ins)  # noqa: F401
from easybite.gui import app as gui_app
from easybite.gui import hand_dialog
from easybite.gui.hand_dialog import HAND_MESH, HAND_UPLOAD, HAND_VIEW
from easybite.gui.scene3d import CUSTOM_HAND_NAME, HOLDER_NAME, VIEW
from easybite.gui.state import pose_label
from easybite.holder.hand_mesh import load_hand
from easybite.pose import POSE_FIELDS, Pose
from hand_fixtures import HandFile, open_wrist, palm_only_sheet, refined, right_hand

# The breadth and thickness of the synthetic palm where the band sits (hand_fixtures), and a pose its holder builds at.
BREADTH, THICKNESS = 82.0, 27.0
BUILDS_CONTOURED = Pose(45, 20, 10, 30, 0, 0)
MODEL_HAND = "model hand (default)"
CONTOURED = "contoured to hand"
FILES = {"holder.stl", "screw.stl", "pocket-test.stl", "holder.json", "README.txt"}


@pytest.fixture(scope="module")
def hand() -> HandFile:
    return HandFile(refined(right_hand(), 6.0))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch) -> Path:
    """The hands folder of a user's folder of this test's own."""
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    return tmp_path / "hands"


async def until(condition, timeout: float = 60.0, what: str = "the condition") -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout:g} s"
        await asyncio.sleep(0.05)


def view(user, marker: str) -> ui.scene:
    (scene,) = user.find(kind=ui.scene, marker=marker).elements
    return scene


def names(scene) -> list[str]:
    return [o.name for o in scene.objects.values()]


def named(scene, name: str):
    found = [o for o in scene.objects.values() if o.name == name]
    assert len(found) == 1, f"expected one {name!r} in the view, found {len(found)}"
    return found[0]


def select(user, label: str) -> ui.select:
    return _element(user, "select", label)


def pick(user, label: str, option: str) -> None:
    """Choose ``option``, as shown, in the drop-down labelled ``label``."""
    element = select(user, label)
    with user:
        element.value = next(value for value, words in element.options.items() if words == option)


def dialog(user) -> hand_dialog.HandDialog:
    return page(user).panel.hand_dialog


_PAGES: list = []                               # the page objects opened in this test, oldest first


def page(user):
    """The page opened last (``user`` is only there to say whose)."""
    return _PAGES[-1]


@pytest.fixture(autouse=True)
def _pages(monkeypatch):
    _PAGES.clear()
    real = gui_app._Page.__init__

    def keeping(self, *args, **kwargs):
        _PAGES.append(self)
        real(self, *args, **kwargs)

    monkeypatch.setattr(gui_app._Page, "__init__", keeping)
    yield
    _PAGES.clear()


async def open_dialog(user) -> None:
    await user.open("/")
    await user.should_see("HOLDER")
    user.find(marker="add-hand").click()
    await user.should_see("Add a hand")


async def upload(user, data: bytes, name: str) -> None:
    (element,) = user.find(kind=ui.upload, marker=HAND_UPLOAD).elements
    with user:
        await element.handle_uploads([SmallFileUpload(name, "application/octet-stream", data)])


def file_bytes(mesh: trimesh.Trimesh, suffix: str) -> bytes:
    data = mesh.export(file_type=suffix)
    return data.encode() if isinstance(data, str) else data


async def settled(user) -> None:
    """The dialog has aligned the hand and measured it."""
    await until(lambda: dialog(user).settled, what="the hand to be measured")


async def upload_hand(user, hand: HandFile, name: str = "scan of mine.stl") -> None:
    await upload(user, file_bytes(hand.file_mesh, name.rsplit(".", 1)[1]), name)
    await until(lambda: dialog(user).frame is not None, what="the hand to be aligned")
    await settled(user)


def angle(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0))))


def readout(user, what: str) -> float:
    """The millimetres shown after ``what`` in the dialog."""
    (text,) = [e.text for e in user.find(kind=ui.label, content=what).elements if e.text.startswith(what)]
    return float(text.removeprefix(what).strip().removesuffix(" mm"))


def press(user, point_in_file, kind: str = "click", on: str = HAND_MESH) -> None:
    """The browser's event for the pointer over ``point_in_file`` of the drawn hand."""
    x, y, z = dialog(user).shown.to_view(np.asarray(point_in_file, dtype=float))
    scene = view(user, HAND_VIEW)
    with user:
        scene._handle_click(events.GenericEventArguments(sender=scene, client=scene.client, args={
            "click_type": kind, "button": 0, "alt_key": False, "ctrl_key": False, "meta_key": False, "shift_key": False,
            "hits": [{"object_id": "x", "object_name": "something in front", "point": {"x": 9.0, "y": 9.0, "z": 9.0}},
                     {"object_id": "x", "object_name": on, "point": {"x": x, "y": y, "z": z}}]}))


def click_on(user, point_in_file) -> None:
    press(user, point_in_file, "mousedown")
    press(user, point_in_file, "click")


async def saved(user, folder: Path, name: str) -> Path:
    """Press Save and wait for the dialog to close."""
    click(user, "Save hand")
    await until(lambda: not dialog(user).is_open, what="the dialog to close")
    return folder / f"{name}.stl"


# --- the selector ---------------------------------------------------------------------------------------

async def test_the_hand_selector_starts_at_the_model_hand(user):
    await user.open("/")
    chosen = select(user, "Hand")
    assert chosen.options[chosen.value] == MODEL_HAND and list(chosen.options.values()) == [MODEL_HAND]
    assert list(select(user, "Clip").options.values()) == ["example band"]
    assert _element(user, "number", "Scale factor").visible
    assert page(user).state.holder_hand is None


async def test_the_hands_kept_before_are_offered(user, folder, hand):
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    assert list(select(user, "Hand").options.values()) == [MODEL_HAND, "anna"]


async def test_choosing_a_hand_chooses_the_contoured_band_and_back(user, folder, hand):
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    await user.should_see("gap 24.0 mm", retries=100)
    pick(user, "Hand", "anna")
    state = page(user).state
    assert state.holder_hand == str(folder / "anna.stl") and state.holder_clip == "contoured"
    clip = select(user, "Clip")
    assert list(clip.options.values()) == [CONTOURED, "example band"] and clip.value == "contoured"
    await user.should_not_see("Scale factor")
    scene = view(user, VIEW)
    await until(lambda: CUSTOM_HAND_NAME in names(scene), what="the uploaded hand to be drawn")
    assert HOLDER_NAME in names(scene)
    await user.should_see("for a palm 82 mm broad")
    assert not any(o.visible_ for o in scene.objects.values() if (o.name or "").startswith("hand/"))

    pick(user, "Clip", "example band")                      # an uploaded hand can wear a clip, at a scale
    await user.should_see("Scale factor")
    pick(user, "Clip", CONTOURED)
    pick(user, "Hand", MODEL_HAND)
    assert state.holder_hand is None and state.holder_clip == "example"
    assert list(clip.options.values()) == ["example band"] and clip.value == "example"
    await user.should_see("Scale factor")
    await until(lambda: CUSTOM_HAND_NAME not in names(scene), what="the model hand to be drawn again")
    await user.should_see("gap 24.0 mm", retries=100)
    assert all(o.visible_ for o in scene.objects.values() if (o.name or "").startswith("hand/"))


async def test_one_choice_of_a_hand_places_the_band_once(user, folder, hand, monkeypatch):
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    await user.should_see("gap 24.0 mm", retries=100)
    asked = []
    real = gui_app.band_view
    monkeypatch.setattr(gui_app, "band_view", lambda state, sim: asked.append(state) or real(state, sim))
    pick(user, "Hand", "anna")
    await user.should_see("for a palm 82 mm broad", retries=200)
    assert [(s.holder_hand, s.holder_clip) for s in asked] == [(str(folder / "anna.stl"), "contoured")]


async def test_a_clip_of_the_users_is_kept_when_the_model_hand_is_chosen_again(user, folder, hand, tmp_path):
    from conftest import example_clip_files
    stl, toml = example_clip_files()
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "mine.stl").write_bytes(stl)
    (tmp_path / "clips" / "mine.toml").write_bytes(toml)
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    pick(user, "Hand", "anna")
    pick(user, "Clip", "mine")
    pick(user, "Hand", MODEL_HAND)
    assert page(user).state.holder_clip == str(tmp_path / "clips" / "mine.stl")


async def test_a_right_hand_on_the_left_arm_is_a_message_beside_the_hand(user, folder, hand):
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    pick(user, "Hand", "anna")
    scene = view(user, VIEW)
    await until(lambda: CUSTOM_HAND_NAME in names(scene), what="the uploaded hand to be drawn")
    choose(user, "left")
    await until(lambda: CUSTOM_HAND_NAME not in names(scene), what="the wrong hand to be taken away")
    message = page(user).panel._messages["holder_hand"]
    assert message.visible and "right" in message.text and "left" in message.text
    choose(user, "right")
    await until(lambda: CUSTOM_HAND_NAME in names(scene), what="the hand to be drawn again")
    assert not message.visible


# --- the dialog: alignment ------------------------------------------------------------------------------

async def test_an_uploaded_hand_is_aligned_drawn_and_measured_at_once(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    frame = dialog(user).frame
    assert angle(frame.out_of_palm, hand.out_of_palm) < 15 and angle(frame.toward_fingers, hand.toward_fingers) < 15
    drawn = names(view(user, HAND_VIEW))
    assert HAND_MESH in drawn and hand_dialog.BAND_RING in drawn
    for label in ("toward fingers", "out of palm", "toward thumb"):
        assert f"palm_axes/{label}/shaft" in drawn
    # an STL in millimetres is read in its own unit
    assert dialog(user).use_units and dialog(user).units == "mm"
    assert readout(user, "Measured palm breadth:") == pytest.approx(BREADTH, abs=2.0)
    assert readout(user, "Measured palm thickness:") == pytest.approx(THICKNESS, abs=3.0)
    assert _element(user, "input", "Name").value == "scan of mine"


async def test_flip_reverse_and_reset(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    auto = dialog(user).frame
    click(user, "Flip palm / back")
    flipped = dialog(user).frame
    assert angle(flipped.out_of_palm, auto.out_of_palm) == pytest.approx(180)
    assert np.linalg.norm(flipped.palm_point - auto.palm_point) == pytest.approx(THICKNESS, abs=5)
    click(user, "Reverse wrist / fingers")
    assert angle(dialog(user).frame.toward_fingers, auto.toward_fingers) == pytest.approx(180)
    assert np.allclose(dialog(user).frame.palm_point, flipped.palm_point)
    click(user, "Reset to auto")
    await settled(user)
    for name in ("palm_point", "out_of_palm", "toward_fingers"):
        assert np.allclose(getattr(dialog(user).frame, name), getattr(auto, name))


async def test_the_arrows_and_the_ring_follow_the_frame(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    scene = view(user, HAND_VIEW)

    def arrow(label: str) -> np.ndarray:
        shaft = named(scene, f"palm_axes/{label}/shaft")
        return np.array([shaft.x, shaft.y, shaft.z])

    before, ring = {a: arrow(a) for a in ("toward fingers", "out of palm", "toward thumb")}, named(scene, "band ring")
    click(user, "Flip palm / back")
    await settled(user)
    assert angle(arrow("out of palm"), before["out of palm"]) == pytest.approx(180)
    assert angle(arrow("toward thumb"), before["toward thumb"]) == pytest.approx(180)
    assert angle(arrow("toward fingers"), before["toward fingers"]) == pytest.approx(0, abs=1e-3)
    assert named(scene, "band ring") is not ring


async def test_two_points_on_the_palm_align_it(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    click(user, "Reverse wrist / fingers")                  # so what the points give is not what was there
    click(user, "Pick 2 points on palm")
    await user.should_see("1. Click the palm's centre")
    centre, toward = hand._to_file([4.0, 0.0, 3.0]), hand._to_file([44.0, 1.0, 3.0])
    click_on(user, centre)
    await user.should_see("2. Click toward the middle finger")
    assert "palm centre" in names(view(user, HAND_VIEW))
    click_on(user, toward)
    await settled(user)
    frame = dialog(user).frame
    assert np.linalg.norm(frame.palm_point - centre) < 3
    assert angle(frame.out_of_palm, hand.out_of_palm) < 15 and angle(frame.toward_fingers, hand.toward_fingers) < 10
    await user.should_not_see("2. Click toward the middle finger")
    assert {"palm centre", "toward middle finger"} <= set(names(view(user, HAND_VIEW)))
    click(user, "Reset to auto")
    assert "palm centre" not in names(view(user, HAND_VIEW))


async def test_turning_the_view_while_picking_is_not_a_click(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    click(user, "Pick 2 points on palm")
    press(user, hand._to_file([4.0, 0.0, 3.0]), "mousedown")        # the browser sends a click where a drag ends
    press(user, hand._to_file([30.0, 0.0, -20.0]), "click")
    press(user, hand._to_file([4.0, 0.0, 3.0]), "mousedown", on="palm_axes/out of palm/shaft")     # and off the hand
    press(user, hand._to_file([4.0, 0.0, 3.0]), "click", on="palm_axes/out of palm/shaft")
    await user.should_see("1. Click the palm's centre")


async def test_clicks_do_nothing_until_picking_is_chosen(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    before = dialog(user).frame
    click_on(user, hand._to_file([4.0, 0.0, 3.0]))
    click_on(user, hand._to_file([40.0, 0.0, 3.0]))
    assert dialog(user).frame is before


async def test_two_points_at_the_same_place_ask_for_the_second_again(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    before = dialog(user).frame
    click(user, "Pick 2 points on palm")
    click_on(user, hand._to_file([4.0, 0.0, 3.0]))
    click_on(user, hand._to_file([4.5, 0.0, 3.0]))
    await user.should_see("The second point is at the palm's centre")
    await user.should_see("2. Click toward the middle finger")
    assert dialog(user).frame is before


async def test_the_other_hand_is_aligned_again_for_its_own_side(user, hand):
    left = HandFile(hand.mesh, hand="left")
    await open_dialog(user)
    await upload_hand(user, left)
    assert dialog(user).frame.hand == "right"               # the setup's arm, until the user says
    choose(user, "left hand")
    await until(lambda: dialog(user).frame.hand == "left", what="the left hand to be aligned")
    await settled(user)
    assert angle(dialog(user).frame.out_of_palm, left.out_of_palm) < 15
    # a frame the user has set is kept: only the side changes
    click(user, "Flip palm / back")
    kept = dialog(user).frame
    choose(user, "right hand")
    assert dialog(user).frame.hand == "right" and np.allclose(dialog(user).frame.out_of_palm, kept.out_of_palm)


async def test_the_dialog_starts_with_the_setups_arm(user):
    await user.open("/")
    choose(user, "left")
    user.find(marker="add-hand").click()
    await user.should_see("Add a hand")
    assert dialog(user).hand == "left"


# --- the dialog: size -----------------------------------------------------------------------------------

async def test_a_glb_is_scaled_to_the_palms_breadth(user, folder, hand):
    unscaled = HandFile(hand.mesh, units="unknown", mm_per_unit=105.0)
    await open_dialog(user)
    await upload_hand(user, unscaled, "meshy.glb")
    assert not dialog(user).use_units
    await user.should_see("Measure across the palm")
    assert hand_dialog.BAND_RING in names(view(user, HAND_VIEW))    # where the band will sit is shown before the size is known
    click(user, "Save hand")
    await user.should_see("palm_breadth_mm: must be given")
    assert not folder.exists() and dialog(user).is_open
    set_number(user, "Palm breadth", 74)
    await settled(user)
    assert readout(user, "Measured palm breadth:") == pytest.approx(74, abs=0.1)
    own = readout(user, "Measured palm thickness:")
    assert own == pytest.approx(74 * THICKNESS / BREADTH, abs=3)
    field = _element(user, "number", "Palm thickness (optional)")
    assert float(field.props["placeholder"]) == pytest.approx(own, abs=0.05)
    set_number(user, "Palm thickness (optional)", 34)
    await settled(user)
    assert readout(user, "Measured palm thickness:") == pytest.approx(34, abs=0.1)
    assert float(field.props["placeholder"]) == pytest.approx(own, abs=0.05)
    await user.should_see("stretched the hand mesh by")
    path = await saved(user, folder, "meshy")
    desc = tomllib.loads(path.with_suffix(".toml").read_text(encoding="utf-8"))
    assert (desc["units"], desc["palm_breadth_mm"], desc["palm_thickness_mm"]) == ("unknown", 74.0, 34.0)
    loaded = load_hand(path)
    assert loaded.palm_breadth_mm == pytest.approx(74, abs=0.1) and loaded.palm_thickness_mm == pytest.approx(34, abs=0.1)


@pytest.mark.parametrize("mm_per_unit, units, use_units", [(1.0, "mm", True), (10.0, "cm", True), (1000.0, "m", True),
                                                           (105.0, "mm", False)])
async def test_the_units_of_an_stl_are_guessed_from_its_size(user, hand, mm_per_unit, units, use_units):
    await open_dialog(user)
    await upload_hand(user, HandFile(hand.mesh, mm_per_unit=mm_per_unit))
    assert (dialog(user).units, dialog(user).use_units) == (units, use_units)


async def test_the_wrong_unit_is_a_message(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    choose(user, "cm")
    await settled(user)
    await user.should_see("check units or palm_breadth_mm")
    await user.should_not_see("Measured palm breadth: 82")


async def test_a_measurement_out_of_range_is_a_message(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    choose(user, hand_dialog.TO_BREADTH)
    set_number(user, "Palm breadth", 8.2)                   # typed in centimetres
    await settled(user)
    await user.should_see("palm_breadth_mm: must be 40 to 140 mm, got 8.2")


# --- the dialog: what cannot be used, and saving ---------------------------------------------------------

async def test_a_sheet_of_one_side_is_a_message_and_cannot_be_saved(user, folder):
    await open_dialog(user)
    await upload_hand(user, HandFile(palm_only_sheet()))
    await user.should_see("capture both the palm and the back")
    assert HAND_MESH in names(view(user, HAND_VIEW))        # it is drawn, so the user sees what is missing
    click(user, "Save hand")
    await asyncio.sleep(0.5)
    assert dialog(user).is_open and not folder.exists()


async def test_an_open_wrist_is_closed_and_said(user, hand):
    scan = HandFile(open_wrist(refined(right_hand(forearm=True), 6.0), -70.0))
    await open_dialog(user)
    await upload_hand(user, scan)
    await user.should_see("The hand mesh is open at the wrist")


@pytest.mark.parametrize("name, data", [("notes.stl", b"not a mesh at all"), ("empty.obj", b"# nothing\n")])
async def test_a_file_that_is_no_mesh_is_a_message(user, name, data):
    await open_dialog(user)
    await upload(user, data, name)
    message = dialog(user)._message
    await until(lambda: message.visible, what="the message")
    assert name in message.text and dialog(user).frame is None
    assert "/tmp" not in message.text                       # the file's own name, not where it was read


async def test_a_file_of_another_kind_or_too_large_is_refused(user, monkeypatch):
    await open_dialog(user)
    await upload(user, b"x", "hand.ply")
    await user.should_see("Choose an STL, OBJ or GLB file")
    monkeypatch.setattr(hand_dialog, "MAX_UPLOAD_BYTES", 10)
    await upload(user, b"x" * 11, "hand.stl")
    await user.should_see("The file must be at most")


async def test_a_saved_hand_is_kept_chosen_and_worn(user, folder, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    set_number(user, "Palm thickness (optional)", 28)
    name = _element(user, "input", "Name")
    with user:
        name.value = "Anna right"
    path = await saved(user, folder, "Anna_right")
    assert sorted(p.name for p in folder.iterdir()) == ["Anna_right.stl", "Anna_right.toml"]
    desc = tomllib.loads(path.with_suffix(".toml").read_text(encoding="utf-8"))
    assert desc["hand"] == "right" and desc["units"] == "mm" and "palm_breadth_mm" not in desc
    assert desc["palm_thickness_mm"] == 28.0
    # the mesh is kept in the file's own coordinates
    assert np.allclose(trimesh.load_mesh(path).bounds, hand.file_mesh.bounds, atol=1e-3)
    state = page(user).state
    assert (state.holder_hand, state.holder_clip) == (str(path), "contoured")
    assert list(select(user, "Hand").options.values()) == [MODEL_HAND, "Anna_right"]
    assert select(user, "Hand").value == str(path) and select(user, "Clip").value == "contoured"
    await user.should_not_see("Scale factor")
    await user.should_see("mm broad", retries=200)
    await until(lambda: CUSTOM_HAND_NAME in names(view(user, VIEW)), what="the uploaded hand to be drawn")
    assert user.find(kind=ui.scene).elements == {view(user, VIEW)}        # the dialog's view is gone with it


async def test_saving_over_a_kept_hand_is_said_first(user, folder, hand):
    folder.mkdir()
    before = hand.write(folder, "anna").read_bytes()
    await open_dialog(user)
    await upload_hand(user, hand, "other.stl")
    await user.should_not_see("is replaced when you save")
    name = _element(user, "input", "Name")
    with user:
        name.value = "anna"
    await user.should_see("The hand kept as anna is replaced when you save")
    click(user, "Cancel")
    await until(lambda: not dialog(user).is_open, what="the dialog to close")
    assert (folder / "anna.stl").read_bytes() == before and page(user).state.holder_hand is None


async def test_saving_the_hand_in_use_again_draws_the_new_one(user, folder, hand):
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    pick(user, "Hand", "anna")
    await user.should_see("for a palm 82 mm broad", retries=200)
    pick(user, "Clip", "example band")
    user.find(marker="add-hand").click()
    await user.should_see("Add a hand")
    await upload_hand(user, hand, "anna.stl")
    choose(user, hand_dialog.TO_BREADTH)
    set_number(user, "Palm breadth", 90)
    await settled(user)
    await saved(user, folder, "anna")
    assert page(user).state.holder_clip == "contoured"
    await user.should_see("for a palm 90 mm broad", retries=200)


async def test_another_file_replaces_the_hand_and_its_name_unless_one_was_typed(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand, "anna.stl")
    first = dialog(user).mesh
    set_number(user, "Palm thickness (optional)", 28)
    await upload(user, file_bytes(hand.file_mesh, "obj"), "ben.obj")
    await until(lambda: dialog(user).mesh is not first and dialog(user).frame is not None, what="the second hand")
    await settled(user)
    name = _element(user, "input", "Name")
    assert name.value == "ben" and _element(user, "number", "Palm thickness (optional)").value is None
    assert names(view(user, HAND_VIEW)).count(HAND_MESH) == 1
    with user:
        name.value = "carl"
    second = dialog(user).mesh
    await upload(user, file_bytes(hand.file_mesh, "stl"), "anna.stl")
    await until(lambda: dialog(user).mesh is not second and dialog(user).frame is not None, what="the third hand")
    assert name.value == "carl"


async def test_a_file_that_breaks_the_reader_is_a_message(user, monkeypatch):
    def breaks(name, data):
        raise RuntimeError("the reader's own mistake")

    monkeypatch.setattr(hand_dialog, "_read", breaks)
    await open_dialog(user)
    await upload(user, b"x", "a.stl")
    await user.should_see("The file could not be read: RuntimeError", retries=20)
    assert dialog(user).settled


async def test_opening_the_dialog_again_starts_afresh(user, hand):
    await open_dialog(user)
    await upload_hand(user, hand)
    click(user, "Cancel")
    await until(lambda: not dialog(user).is_open, what="the dialog to close")
    assert dialog(user).frame is None
    user.find(marker="add-hand").click()
    await user.should_see("Add a hand")
    assert HAND_MESH not in names(view(user, HAND_VIEW))


async def test_an_alignment_that_ends_after_the_dialog_was_closed_is_dropped(user, hand, monkeypatch):
    real = hand_dialog.auto_align_hand

    def slow(mesh, side):
        time.sleep(0.5)
        return real(mesh, side)

    monkeypatch.setattr(hand_dialog, "auto_align_hand", slow)
    await open_dialog(user)
    await upload(user, file_bytes(hand.file_mesh, "stl"), "a.stl")
    click(user, "Cancel")
    await asyncio.sleep(1.5)
    assert dialog(user).frame is None and not dialog(user).is_open


# --- a holder on the uploaded hand ------------------------------------------------------------------------

async def test_a_holder_is_generated_shown_and_downloaded_for_a_scored_pose(
        user, folder, hand, stand_ins, downloaded_names):  # noqa: F811
    folder.mkdir()
    hand.write(folder, "anna")
    await user.open("/")
    set_number(user, "Variation radius", 0)
    for name in POSE_FIELDS:
        set_number(user, pose_label(name)[0], getattr(BUILDS_CONTOURED, name))
    pick(user, "Hand", "anna")
    click(user, "Score this pose")
    await until(lambda: not runs().state.running, what="the run's end")
    await user.should_see("Generate holder for your pose", retries=40)
    scene = view(user, VIEW)
    await until(lambda: CUSTOM_HAND_NAME in names(scene), what="the uploaded hand to be drawn")
    band = named(scene, HOLDER_NAME).args[0]
    drawn_hand = named(scene, CUSTOM_HAND_NAME).args[0]
    click(user, "Generate holder")
    await user.should_see("The holder was built.", retries=300)
    assert named(scene, HOLDER_NAME).args[0] != band and named(scene, CUSTOM_HAND_NAME).args[0] == drawn_hand

    click(user, "Download holder files")
    response = await user.download.next()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == FILES
        report = json.loads(archive.read("holder.json"))
        assert len(archive.read("holder.stl")) > 10_000
        text = archive.read("holder.json").decode() + archive.read("README.txt").decode()
    assert report["custom_hand"]["name"] == "anna" and report["request"]["clip"] == "contoured"
    assert str(folder) not in text                          # the file's name only, never where it is kept

    # the holder stays on the hand it was made for, while the setup goes back to the model hand
    pick(user, "Hand", MODEL_HAND)
    await user.should_see("gap 24.0 mm", retries=100)
    assert named(scene, CUSTOM_HAND_NAME).args[0] == drawn_hand
