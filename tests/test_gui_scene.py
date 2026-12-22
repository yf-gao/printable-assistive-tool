"""The page, through NiceGUI's simulated ``user``: setup column, 3D view, dragging, mistakes, the notice.

The page is started by ``tests/gui_main.py`` (``easybite.gui.app.run``) for each test.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import replace
from importlib import resources

import numpy as np
import pytest
import trimesh
from nicegui import ui
from nicegui.elements.upload_files import SmallFileUpload

from conftest import _element, choose, edit, example_clip_files, holder_object_count, open_expansion, set_number, tick
from easybite.condition import list_presets
from easybite.evaluate import build as build_model
from easybite.gui import app as gui_app
from easybite.gui.panels import MOVEMENT_NOTE
from easybite.gui import scene3d
from easybite.gui.state import GuiState, to_config
from easybite.scene import SceneSetup
from easybite.values import NOTICE


def _scene(user) -> ui.scene:
    (scene,) = user.find(kind=ui.scene).elements
    return scene


def _object(user, name: str):
    found = [o for o in _scene(user).objects.values() if o.name == name]
    assert len(found) == 1, f"expected one scene object {name!r}, found {len(found)}"
    return found[0]


def _placed(obj) -> tuple:
    return (obj.x, obj.y, obj.z), np.array(obj.R)


def _number(user, label: str) -> ui.number:
    return _element(user, "number", label)


# --- the brief's cases ----------------------------------------------------------------------------------

async def test_page_loads_with_setup_and_notice(user):
    await user.open("/"); await user.should_see("PERSON"); await user.should_see("CONDITIONS")
    await user.should_see("Variation radius"); await user.should_see(NOTICE)
    for name in ("Wrist fixed straight", "Stiff elbow", "Weak shoulder"): await user.should_see(name)


async def test_bad_height_shows_message_not_crash(user):
    await user.open("/"); set_number(user, "Height", 1.7); await user.should_see("centimetres")


async def test_edit_values_shows_movement_preference(user):
    await user.open("/"); tick(user, "Stiff elbow"); open_expansion(user, "edit values")
    await user.should_see("Movement preference"); await user.should_see("estimate")


# --- the setup column -----------------------------------------------------------------------------------

async def test_the_setup_column_has_every_part(user):
    await user.open("/")
    for text in ("UTENSIL", "DISH", "POSE", "Score this pose", "Search for best poses", "pitch scoop", "roll scoop",
                 "plate", "bowl", "Table and chair", "Seat height", "Table height", "Distance to table edge",
                 "From table edge", "Sideways", "Weight", "tilt up", "toward fingers", "+ add"):
        await user.should_see(text)
    await user.should_not_see("Healthy")          # nothing ticked is the healthy body


async def test_the_height_message_is_the_command_lines_and_goes_away(user):
    await user.open("/")
    set_number(user, "Height", 1.7)
    height = _number(user, "Height")
    assert height.error == ("height_cm must be between 100 and 220, got 1.7; "
                            "give the height in centimetres (170, not 1.7)")
    set_number(user, "Height", 180)
    assert height.error is None


async def test_edit_values_lists_sources_bite_values_and_cost_balances(user):
    await user.open("/"); tick(user, "Stiff elbow"); open_expansion(user, "edit values")
    await user.should_see(MOVEMENT_NOTE)
    for text in ("elbow bend: range min", "elbow bend: range max", "shoulder lift", "Kee and Karwowski 2003",
                 "food mass", "fork press force", "position tolerance", "Cost balance", "posture"):
        await user.should_see(text)
    tick(user, "Stiff elbow")
    await user.should_not_see("elbow bend: range min")


async def test_a_typed_value_is_marked_as_the_users(user):
    await user.open("/"); tick(user, "Stiff elbow")
    set_number(user, "elbow bend: range max", 100)
    assert _element(user, "label", "user") is not None


async def test_unticking_both_scoop_styles_shows_the_message(user):
    await user.open("/"); tick(user, "pitch scoop"); tick(user, "roll scoop")
    await user.should_see("allow at least one scoop style (pitch, roll)")
    tick(user, "roll scoop")
    await user.should_not_see("allow at least one scoop style")


async def test_scoop_boxes_are_shown_for_a_spoon_only(user):
    await user.open("/")
    choose(user, "fork")
    await user.should_not_see("pitch scoop")
    choose(user, "spoon")
    await user.should_see("pitch scoop")


async def test_unticking_every_dish_shows_the_message(user):
    await user.open("/"); tick(user, "plate")
    await user.should_see("tick at least one dish (plate, bowl)")


async def test_a_mistake_in_the_table_group_opens_it(user):
    await user.open("/")
    set_number(user, "Table height", 0)
    assert _number(user, "Table height").error == "table_height_cm must be greater than 0, got 0"
    assert _element(user, "expansion", "Table and chair").value is True


async def test_a_bad_pose_number_is_shown_and_the_pose_kept(user):
    await user.open("/")
    before = _placed(_object(user, "utensil/hull0"))
    set_number(user, "tilt up", None)
    assert _number(user, "tilt up").error == "pose tilt_up_deg: must be a finite number, got None"
    after = _placed(_object(user, "utensil/hull0"))
    assert after[0] == before[0] and np.array_equal(after[1], before[1])


async def test_a_condition_is_saved_into_the_users_folder(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/"); tick(user, "Stiff elbow")
    set_number(user, "elbow bend: range max", 100)
    with user:
        _element(user, "input", "Save as my condition").value = "My elbow"
    user.find(kind=ui.button, content="Save").click()
    await user.should_see("Saved as 'My elbow'")
    assert (tmp_path / "conditions" / "my-elbow.toml").is_file() and "my-elbow" in list_presets()
    assert _element(user, "checkbox", "My elbow").value is True
    assert _element(user, "checkbox", "Stiff elbow").value is False


async def test_a_packaged_name_is_not_saved(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    with user:
        _element(user, "input", "Save as my condition").value = "Stiff elbow"
    user.find(kind=ui.button, content="Save").click()
    await user.should_see("is the name of a packaged preset")
    assert not (tmp_path / "conditions").exists()


def _example(name: str) -> tuple[bytes, bytes]:
    folder = resources.files("easybite").joinpath("data/utensils")
    return folder.joinpath(f"{name}.stl").read_bytes(), folder.joinpath(f"{name}.toml").read_bytes()


async def test_an_uploaded_fork_is_kept_chosen_and_drawn(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    spoon_hull = _object(user, "utensil/hull3").args
    stl, toml = _example("fork")
    (upload,) = user.find(kind=ui.upload, marker="utensil-upload").elements
    with user:
        await upload.handle_uploads([SmallFileUpload("my fork.stl", "model/stl", stl),
                                     SmallFileUpload("whatever.toml", "text/plain", toml)])
    await user.should_see("my_fork")              # the upload is handled in the background
    kept = tmp_path / "utensils" / "my_fork.stl"
    assert kept.is_file() and kept.with_suffix(".toml").read_bytes() == toml
    (utensils,) = user.find(kind=ui.radio, content="my_fork").elements
    assert utensils.value == str(kept)
    await user.should_not_see("pitch scoop")
    assert _object(user, "utensil/hull3").args != spoon_hull


async def test_a_bad_upload_shows_load_utensils_message_and_is_not_kept(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    stl, toml = _example("spoon")
    (upload,) = user.find(kind=ui.upload, marker="utensil-upload").elements
    with user:
        await upload.handle_uploads([SmallFileUpload("spoon.stl", "model/stl", stl),
                                     SmallFileUpload("spoon.toml", "text/plain", toml.replace(b'"mm"', b'"m"'))])
    await user.should_see("check units")
    assert not (tmp_path / "utensils").exists()
    with user:
        await upload.handle_uploads([SmallFileUpload("spoon.stl", "model/stl", stl)])
    await user.should_see("Choose the STL file and its .toml description together.")


# --- the 3D view ----------------------------------------------------------------------------------------

async def test_the_body_table_utensil_dish_and_points_are_drawn(user):
    await user.open("/")
    names = {o.name for o in _scene(user).objects.values()}
    assert {"table/top", "chair/seat", "trunk/middle", "head/head", "hand/palm", "utensil/hull0", "plate"} <= names
    assert "table/solid" not in names and "bowl" not in names
    assert sum(n.startswith("point/") for n in names) == 7
    assert sum(n.startswith("rim/plate/") for n in names) == 24
    assert _object(user, "plate").draggable_


async def test_a_mistake_redraws_nothing(user):
    await user.open("/")
    before = {o.id: _placed(o) for o in _scene(user).objects.values()}
    set_number(user, "Height", 1.7)
    after = {o.id: _placed(o) for o in _scene(user).objects.values()}
    assert before.keys() == after.keys()
    assert all(before[k][0] == after[k][0] and np.array_equal(before[k][1], after[k][1]) for k in before)


async def test_a_new_height_redraws_the_body(user):
    await user.open("/")
    head = _object(user, "head/head").z
    set_number(user, "Height", 190)
    assert _object(user, "head/head").z > head


async def test_typing_a_pose_moves_the_utensil(user):
    await user.open("/")
    before = _placed(_object(user, "utensil/hull0"))
    set_number(user, "tilt up", 30)
    after = _placed(_object(user, "utensil/hull0"))
    assert not np.allclose(after[1], before[1])


async def test_a_wrist_lock_angle_turns_the_hand(user):
    await user.open("/")
    tick(user, "Wrist fixed at an angle")
    palm = _placed(_object(user, "hand/palm"))[1]
    set_number(user, "wrist bend: locked at", -30)
    assert not np.allclose(_placed(_object(user, "hand/palm"))[1], palm)


async def test_ticking_the_bowl_draws_it(user):
    await user.open("/"); tick(user, "bowl")
    assert _object(user, "bowl").visible_ and _object(user, "plate").visible_


async def test_a_dragged_dish_is_kept_on_the_table_and_the_numbers_follow(user):
    await user.open("/")
    plate = _object(user, "plate")
    dots = sorted((o for o in _scene(user).objects.values() if o.name and o.name.startswith("point/")),
                  key=lambda o: o.name)
    first_dot = (dots[0].x, dots[0].y)
    edge_x = plate.x - 0.20                                   # the plate starts 20 cm from the edge
    user.find(kind=ui.scene).trigger("dragend", {"type": "dragend", "object_id": plate.id, "object_name": "plate",
                                                 "x": edge_x + 5.0, "y": -0.30, "z": plate.z})
    assert _number(user, "From table edge").value == pytest.approx(80 - 13 - 5)
    assert _number(user, "Sideways").value == pytest.approx(30)
    assert (plate.x, plate.y) == pytest.approx((edge_x + 0.62, -0.30))
    new_dots = [o for o in _scene(user).objects.values() if o.name == "point/0"]
    assert (new_dots[0].x, new_dots[0].y) == pytest.approx((edge_x + 0.62, -0.30))
    assert (new_dots[0].x, new_dots[0].y) != pytest.approx(first_dot)


async def test_the_left_arm_mirrors_the_view(user):
    await user.open("/")
    palm = _object(user, "hand/palm")
    right, right_url = (palm.x, palm.y, palm.z), palm.args[0]
    right_arm_y = _object(user, "upper_arm/upper_arm").y
    plate_y = _object(user, "plate").y
    choose(user, "left")
    palm = _object(user, "hand/palm")
    assert (palm.x, palm.y, palm.z) == pytest.approx((right[0], -right[1], right[2]))
    # The starting posture reaches across the body, so the side is told by the upper arm, not the hand.
    assert right_arm_y < 0 < _object(user, "upper_arm/upper_arm").y
    assert _object(user, "plate").y == pytest.approx(-plate_y)
    assert right_url.startswith("/easybite-meshes/") and palm.args[0].startswith("/easybite-meshes/")
    assert palm.args[0] != right_url                  # the mesh is mirrored too, as a file of its own


# --- the holder group -----------------------------------------------------------------------------------

async def _band_shows(user, text: str) -> None:
    """Wait for ``text``: the band is placed in a thread, which takes a few tenths of a second."""
    await user.should_see(text, retries=50)


async def _until(check, seconds: float = 10.0) -> None:
    """Wait until ``check()`` is true (a band placed in a thread changes the page a little later)."""
    for _ in range(int(seconds / 0.1)):
        if check():
            return
        await asyncio.sleep(0.1)
    assert check()


async def test_band_drawn_on_the_hand(user):
    await user.open("/")
    user.find("Scale factor").type("1.2").trigger("change")
    await _band_shows(user, "gap 28.8 mm")
    assert holder_object_count(user) == 1


async def test_the_holder_group_has_every_part(user):
    await user.open("/")
    for text in ("HOLDER", "Clip", "example band", "Scale factor", "thumb side", "little-finger side",
                 "Band position toward fingers", "edit holder settings"):
        await user.should_see(text)
    await _band_shows(user, "gap 24.0 mm for a palm 27.5 mm thick; inner length")
    await user.should_see("for a palm 81 mm broad")
    await user.should_see("The band overlaps the model hand by")       # the band's own warning, the report's sentence
    (note,) = [e for e in user.find(kind=ui.label).elements if e.text.startswith("The band overlaps the model hand by")]
    assert "text-warning" not in note.classes and "text-orange-10" in note.classes      # legible, not pale yellow
    assert holder_object_count(user) == 1
    assert _number(user, "Scale factor").value is None and "1.0" in _number(user, "Scale factor").props["placeholder"]


async def test_the_band_sits_at_the_palm_frame_with_the_palm_axes(user):
    await user.open("/")
    await _band_shows(user, "gap 24.0 mm")
    band, axes = _object(user, "holder"), _object(user, "palm_axes")
    assert (band.x, band.y, band.z) == pytest.approx((axes.x, axes.y, axes.z))
    assert np.array(band.R) == pytest.approx(np.array(axes.R))


async def test_the_band_is_mirrored_for_a_left_arm_and_kept_across_redraws(user):
    await user.open("/")
    await _band_shows(user, "gap 24.0 mm")
    right = _object(user, "holder")
    right_pos, right_url = (right.x, right.y, right.z), right.args[0]
    choose(user, "left")
    await _band_shows(user, "gap 24.0 mm")
    left = _object(user, "holder")                       # still one, though the scene was made again
    assert (left.x, left.y, left.z) == pytest.approx((right_pos[0], -right_pos[1], right_pos[2]))
    assert left.args[0].startswith("/easybite-meshes/") and left.args[0] != right_url
    assert holder_object_count(user) == 1


async def test_the_other_closed_end_and_position_redraw_the_band(user):
    await user.open("/")
    await _band_shows(user, "gap 24.0 mm")
    before = _object(user, "holder").args[0]
    choose(user, "little-finger side")
    set_number(user, "Band position toward fingers", 30)
    await _until(lambda: _object(user, "holder").args[0] != before)
    assert holder_object_count(user) == 1


async def test_typing_back_to_the_shown_value_while_another_is_placed_keeps_the_shown_one(user):
    await user.open("/")
    set_number(user, "Scale factor", 1.0)
    await _band_shows(user, "gap 24.0 mm")
    await _until(lambda: holder_object_count(user) == 1)
    shown = _object(user, "holder").args[0]
    set_number(user, "Scale factor", 1.2)                 # a thread starts for 1.2 ...
    await asyncio.sleep(0.05)
    set_number(user, "Scale factor", 1.0)                 # ... and the box goes back before it ends
    await asyncio.sleep(2.0)
    await user.should_see("gap 24.0 mm")
    await user.should_not_see("gap 28.8 mm")
    assert _number(user, "Scale factor").value == 1.0 and _object(user, "holder").args[0] == shown


async def test_a_scale_outside_the_limits_is_a_message_and_no_band(user):
    await user.open("/")
    await _band_shows(user, "gap 24.0 mm")
    set_number(user, "Scale factor", 3)
    await _until(lambda: _number(user, "Scale factor").error)
    assert _number(user, "Scale factor").error == "scale factor: must be a number from 0.5 to 2, got 3"
    await user.should_not_see("gap 24.0 mm")
    assert holder_object_count(user) == 0
    set_number(user, "Scale factor", 1.0)
    await _until(lambda: _number(user, "Scale factor").error is None and holder_object_count(user) == 1)
    await user.should_see("gap 24.0 mm")


async def test_a_prefilled_scale_out_of_the_limits_shows_a_message_not_a_crash(user, monkeypatch):
    monkeypatch.setattr("easybite.gui.state.prefill_scale", lambda clip, hand_length_m: 3.0)
    await user.open("/")
    await _until(lambda: _number(user, "Scale factor").error)
    assert "from 0.5 to 2" in _number(user, "Scale factor").error and "got 3.0" in _number(user, "Scale factor").error
    assert holder_object_count(user) == 0 and "3.00" in _number(user, "Scale factor").props["placeholder"]


async def test_a_thin_band_warning_is_shown_under_the_fit_line(user):
    await user.open("/")
    open_expansion(user, "edit holder settings")
    await user.should_see("estimate")
    edit(user, "holder.wall_mm", 50)
    await _band_shows(user, "is the minimum wall")
    assert _element(user, "label", "user") is not None


async def test_a_bad_holder_setting_is_shown_beside_it(user):
    await user.open("/")
    open_expansion(user, "edit holder settings")
    edit(user, "holder.wall_mm", -1)
    (field,) = user.find(kind=ui.number, marker="holder.wall_mm").elements
    await _until(lambda: field.error)
    assert field.error == "holder.wall_mm must be greater than 0, got -1"


async def test_an_uploaded_clip_is_kept_chosen_and_drawn(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    stl, toml = example_clip_files()
    (upload,) = user.find(kind=ui.upload, marker="clip-upload").elements
    with user:
        await upload.handle_uploads([SmallFileUpload("my clip.stl", "model/stl", stl),
                                     SmallFileUpload("whatever.toml", "text/plain", toml)])
    await _band_shows(user, "my_clip")
    assert (tmp_path / "clips" / "my_clip.stl").is_file()
    assert _element(user, "select", "Clip").value == str(tmp_path / "clips" / "my_clip.stl")
    await _band_shows(user, "gap 24.0 mm")


async def test_a_bad_clip_upload_shows_the_libraries_message_and_is_not_kept(user, tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    await user.open("/")
    stl, toml = example_clip_files()
    (upload,) = user.find(kind=ui.upload, marker="clip-upload").elements
    with user:
        await upload.handle_uploads([SmallFileUpload("c.stl", "model/stl", stl),
                                     SmallFileUpload("c.toml", "text/plain", toml.replace(b'"mm"', b'"m"'))])
    await _band_shows(user, "check units")
    assert not (tmp_path / "clips").exists()


# --- a recorded movement: no dish, the scoop marker, a paused start, two movements ----------------------

def _setup_model(no_dish: bool = False):
    """The page's starting setup built as a model, with no dish if asked."""
    cfg = to_config(GuiState())
    return build_model(replace(cfg, scene=SceneSetup(no_dish=True)) if no_dish else cfg)


async def _parts_page(user, path: str, **playback_args) -> dict:
    """Open a page of its own at ``path`` with one ``SceneView`` and its ``Playback``; returns them by name."""
    parts: dict = {}

    @ui.page(path)
    def _page() -> None:
        parts["view"] = scene3d.SceneView(on_dish_moved=lambda from_edge_m, sideways_m: None)
        parts["playback"] = scene3d.Playback(parts["view"], on_point_chosen=lambda index: None, **playback_args)

    await user.open(path)
    return parts


def _named(user, name: str) -> list:
    return [o for o in _scene(user).objects.values() if o.name == name]


async def test_a_scene_without_a_dish_is_drawn_without_one(user):
    parts = await _parts_page(user, "/no-dish")
    sim = _setup_model(no_dish=True)
    assert sim.setup.no_dish
    with user:
        parts["view"].rebuild(sim, "right")
    names = {o.name for o in _scene(user).objects.values()}
    assert "plate" not in names and "bowl" not in names
    assert not any(n.startswith(("rim/", "dish_floor/")) for n in names if n)
    assert {"table/top", "hand/palm", "utensil/hull0"} <= names


async def test_the_scoop_marker_is_drawn_where_it_is_put_and_survives_a_rebuild(user):
    parts = await _parts_page(user, "/marker")
    view = parts["view"]
    with user:
        view.rebuild(_setup_model(no_dish=True), "right")
        view.show_marker((0.4, -0.1, 0.8))
    (marker,) = _named(user, scene3d.MARKER_NAME)
    assert (marker.x, marker.y, marker.z) == pytest.approx((0.4, -0.1, 0.8))
    assert marker.args[0] == pytest.approx(scene3d.MARKER_RADIUS_M) and marker.color == scene3d.MARKER_COLOUR
    with user:
        view.rebuild(_setup_model(), "right")          # another model: the scene is made again
    assert "plate" in {o.name for o in _scene(user).objects.values()}
    (marker,) = _named(user, scene3d.MARKER_NAME)
    assert (marker.x, marker.y, marker.z) == pytest.approx((0.4, -0.1, 0.8))
    with user:
        view.show_marker(None)
    assert _named(user, scene3d.MARKER_NAME) == []
    with user:
        view.rebuild(_setup_model(no_dish=True), "right")
    assert _named(user, scene3d.MARKER_NAME) == []


async def test_the_scoop_marker_is_mirrored_for_a_left_arm(user):
    parts = await _parts_page(user, "/marker-left")
    view, sim = parts["view"], _setup_model(no_dish=True)
    with user:
        view.rebuild(sim, "left")
        view.show_marker((0.4, -0.1, 0.8))
    (marker,) = _named(user, scene3d.MARKER_NAME)
    assert (marker.x, marker.y, marker.z) == pytest.approx((0.4, 0.1, 0.8))
    with user:
        view.rebuild(sim, "right")                     # the same marker, drawn for a right arm again
    (marker,) = _named(user, scene3d.MARKER_NAME)
    assert (marker.x, marker.y, marker.z) == pytest.approx((0.4, -0.1, 0.8))


# --- an uploaded hand in place of the model's -----------------------------------------------------------

async def test_an_uploaded_hand_takes_the_model_hands_place_and_survives_a_rebuild(user):
    parts = await _parts_page(user, "/custom-hand")
    view, sim, other = parts["view"], _setup_model(no_dish=True), _setup_model()
    mesh = trimesh.creation.box((0.18, 0.03, 0.08))
    with user:
        view.rebuild(sim, "right")
        view.show(sim.frame(sim.neutral_q()))
    capsules = lambda: [o for o in _scene(user).objects.values() if (o.name or "").startswith("hand/")]
    rest = lambda: [o for o in _scene(user).objects.values() if (o.name or "").startswith(("forearm/", "utensil/"))]
    assert capsules() and all(o.visible_ for o in capsules())
    with user:
        view.set_custom_hand_shape(mesh)
    (drawn,), (axes,) = _named(user, scene3d.CUSTOM_HAND_NAME), _named(user, "palm_axes")
    assert (drawn.x, drawn.y, drawn.z) == pytest.approx((axes.x, axes.y, axes.z)) and drawn.R == axes.R
    assert not any(o.visible_ for o in capsules()) and rest() and all(o.visible_ for o in rest())
    with user:
        view.rebuild(other, "right")                                        # the scene is made again
        view.show(other.frame(other.neutral_q()))
    assert len(_named(user, scene3d.CUSTOM_HAND_NAME)) == 1 and not any(o.visible_ for o in capsules())
    with user:
        view.set_custom_hand_shape(None)
    assert _named(user, scene3d.CUSTOM_HAND_NAME) == [] and capsules() and all(o.visible_ for o in capsules())


async def test_an_uploaded_hand_is_mirrored_for_a_left_arm(user):
    parts = await _parts_page(user, "/custom-hand-left")
    view, sim, mesh = parts["view"], _setup_model(no_dish=True), trimesh.creation.box((0.18, 0.03, 0.08))
    places = {}
    for arm in ("right", "left"):
        with user:
            view.rebuild(sim, arm)
            view.set_custom_hand_shape(mesh)
            view.show(sim.frame(sim.neutral_q()))
        (drawn,) = _named(user, scene3d.CUSTOM_HAND_NAME)
        places[arm] = (drawn.x, drawn.y, drawn.z)
    assert places["left"] == pytest.approx((places["right"][0], -places["right"][1], places["right"][2]))


def _dots(user) -> list:
    return [o for o in _scene(user).objects.values() if (o.name or "").startswith("point/")]


async def test_no_points_can_be_shown_on_a_scene_without_a_dish(user):
    parts = await _parts_page(user, "/no-dish-points")
    view = parts["view"]
    with user:
        view.rebuild(_setup_model(), "right")
        view.show_points([(0.20, 0.0), (0.25, 0.05)])
    assert len(_dots(user)) == 2
    with user:
        view.show_points([])                           # a dish scene: the dots are cleared as before
    assert _dots(user) == []
    with user:
        view.show_points([(0.20, 0.0)])
        view.rebuild(_setup_model(no_dish=True), "right")
        view.show_points([])
    assert _dots(user) == []


def _bite(sim, n: int = 12) -> tuple[list[dict], list[float], list[str]]:
    """``n`` frames of the setup's starting posture, their instants (s) and phases."""
    frame = sim.frame(sim.neutral_q())
    return [frame] * n, [0.1 * i for i in range(n)], ["reach"] * n


async def test_playback_can_start_paused_at_a_frame(user):
    parts = await _parts_page(user, "/paused")
    view, playback, sim = parts["view"], parts["playback"], _setup_model(no_dish=True)
    frames, times, phases = _bite(sim)
    with user:
        view.rebuild(sim, "right")
        playback.load("Recorded movement", frames, times, phases, "", start_at=7, autoplay=False)
    assert not playback.playing
    assert playback.slider.value == 7 and playback.slider.max == len(frames) - 1
    assert playback.caption.text == f"Recorded movement: reach, {times[7]:.2f} s"
    assert playback.play_button.props["icon"] == "play_arrow"
    with user:
        playback.load("Recorded movement", frames, times, phases, "")      # the defaults: from the start, playing
    assert playback.playing and playback.slider.value == 0


async def test_the_variant_switch_is_hidden_until_given_and_reports_the_choice(user):
    chosen: list[str] = []
    parts = await _parts_page(user, "/variants", on_variant_chosen=chosen.append)
    playback = parts["playback"]
    toggle = playback.variant
    assert isinstance(toggle, ui.toggle) and not toggle.visible
    with user:
        playback.variants({"recorded": "recorded", "adjusted": "adjusted"}, "adjusted")
    assert toggle.visible and toggle.value == "adjusted" and chosen == []
    assert user.find(kind=ui.toggle).elements == {toggle}                     # shown now
    assert toggle.parent_slot.parent is playback.play_button.parent_slot.parent      # in the controls row
    with user:
        toggle.value = "recorded"
    assert chosen == ["recorded"]
    with user:
        playback.variants(None)
    assert not toggle.visible
    with user:
        playback.variants({"recorded": "recorded", "adjusted": "adjusted"}, "recorded")
        assert toggle.visible
        playback.idle()
    assert not toggle.visible and chosen == ["recorded"]


async def test_no_tested_points_hides_the_menu(user):
    parts = await _parts_page(user, "/no-points")
    playback = parts["playback"]
    with user:
        playback.choices({0: "first point", 1: "second point"}, 1)
    assert playback.points.visible and playback.points.value == 1
    with user:
        playback.choices({}, 0)
    assert not playback.points.visible


# --- starting -------------------------------------------------------------------------------------------

def test_importing_the_interface_starts_nothing():
    code = (
        "import threading\n"
        "import nicegui\n"
        "from nicegui import app, core\n"
        "routes = sorted(r.path for r in app.routes)\n"
        "threads = threading.active_count()\n"
        "import easybite.gui, easybite.gui.app, easybite.gui.panels, easybite.gui.results, easybite.gui.scene3d\n"
        "import easybite.gui.state\n"
        "assert sorted(r.path for r in app.routes) == routes, 'a route was added'\n"
        "assert core.root is None and not app.is_started, 'the interface was set up'\n"
        "assert not core.script_mode and core.script_client is None, 'an element was made'\n"
        "assert threading.active_count() == threads, 'a thread was started'\n"
        "print('nothing started')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "nothing started", r.stderr


@pytest.mark.parametrize("host, warned", [("127.0.0.1", False), ("localhost", False), ("::1", False),
                                           ("0.0.0.0", True), ("192.168.1.5", True), ("my-host", True)])
def test_an_address_others_can_reach_is_warned_about(host, warned, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(gui_app.ui, "run", lambda *args, **kwargs: started.append(kwargs))
    monkeypatch.setattr(gui_app.nicegui_app, "add_static_files", lambda *args: None)
    gui_app.run(host=host, port=8123, show=False)
    err = capsys.readouterr().err
    assert started == [dict(host=host, port=8123, show=False, reload=False, title="easybite",
                            show_welcome_message=False)]
    if warned:
        assert len(err.strip().splitlines()) == 1 and "no login" in err and f"{host}:8123" in err
    else:
        assert err == ""
