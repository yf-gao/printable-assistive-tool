"""The interface's state and its pure helpers (no NiceGUI)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from easybite.condition import list_presets, load_condition
from easybite.evaluate import RunConfig, run_settings
from conftest import build, example_clip_files
from easybite.gui.state import (MAX_UPLOAD_BYTES, FieldError, GuiState, band_preview, band_view, clamp_dish,
                                clips_folder, condition_to_save, editable_values, fit_words, holder_values,
                                prefilled_scale, save_uploaded_clip, save_uploaded_hand, save_uploaded_utensil,
                                to_config, to_holder_request, uploaded_clips, uploaded_hands, view_transform)
from easybite.holder.assemble import HolderRequest
from easybite.holder.band import BandFit
from easybite.holder.clip import load_clip
from easybite.holder.hand_mesh import load_hand
from easybite.scene import SceneSetup, validate_scene
from easybite.utensil import load_utensil
from easybite.values import ConfigError, hands_folder, load_defaults
from hand_fixtures import HandFile, refined, right_hand

D = load_defaults()


def test_to_config():
    s = GuiState(ticked_conditions=["wrist-fixed-angle"], edits={"joint.wrist_bend.locked_at": 10.0}, dishes=["plate", "bowl"])
    c = to_config(s)
    assert c.conditions == ("wrist-fixed-angle",) and c.overrides == (("joint.wrist_bend.locked_at", 10.0),)
    assert c.scene.dishes == ("plate", "bowl")


def test_nothing_ticked_means_healthy(): assert to_config(GuiState()).conditions == ("healthy",)


def test_holder_fields_never_reach_the_run():
    s = GuiState(holder_edits={"holder.wall_mm": 3.0}, holder_scale=1.2, holder_toward_fingers_mm=30.0)
    assert to_config(s).overrides == ()
    # a holder key typed among the run's own edits is refused beside it
    with pytest.raises(FieldError, match="Holder group") as e:
        to_config(GuiState(edits={"holder.wall_mm": 3.0}))
    assert e.value.field == "holder.wall_mm"


def test_the_band_position_defaults_to_the_holder_setting(monkeypatch):
    # One source of truth: [holder] band_toward_fingers_mm, read when the state (or a placement) is made.
    import easybite.gui.state as gui_state
    import easybite.holder.band as band
    from easybite.values import with_overrides
    value = D["holder"]["band_toward_fingers_mm"].value
    assert GuiState().holder_toward_fingers_mm == value and band.BandPlacement(1.0).toward_fingers_mm == value
    moved = with_overrides(D, {"holder.band_toward_fingers_mm": 41.0})
    monkeypatch.setattr(gui_state, "load_defaults", lambda: moved)
    monkeypatch.setattr(band, "load_defaults", lambda: moved)
    assert GuiState().holder_toward_fingers_mm == 41.0 and band.BandPlacement(1.0).toward_fingers_mm == 41.0


def test_scoop_tick_boxes():
    assert to_config(GuiState()).scoop_styles == ("pitch", "roll") and to_config(GuiState(scoop_pitch=False)).scoop_styles == ("roll",)
    with pytest.raises(ConfigError, match="at least one scoop style"): to_config(GuiState(scoop_pitch=False, scoop_roll=False))


def test_bad_height_message_matches_cli():
    with pytest.raises(ConfigError, match="centimetres"): to_config(GuiState(height_cm=1.7))


def test_editable_values_show_sources_and_weights():
    rows = editable_values(GuiState(ticked_conditions=["stiff-elbow"], edits={"joint.elbow_bend.range_max": 100.0}))
    r = next(r for r in rows if r.key == "joint.elbow_bend.range_max"); assert (r.value, r.source) == (100.0, "user")
    assert any(r.key == "joint.shoulder_lift.weight" for r in rows)


def test_clamp_keeps_the_dish_and_its_ring_on_the_table():
    fe, sw = clamp_dish(GuiState(radius_cm=5), 500, 0, D)
    validate_scene(SceneSetup(from_edge_cm=fe, sideways_cm=sw, radius_cm=5), D)       # does not raise


def test_left_arm_view_is_mirrored():
    p, R = view_transform("left", np.array([0.3, -0.2, 0.9]), np.eye(3)); assert p == [0.3, 0.2, 0.9]


# --- beyond the brief's cases -----------------------------------------------------------------------

def test_the_config_is_the_command_lines():
    s = GuiState(height_cm=180, weight_kg=80, arm="left", utensil="fork", dishes=["bowl"], from_edge_cm=25,
                 sideways_cm=-3, radius_cm=4, seat_height_cm=47, table_height_cm=72, edge_distance_cm=12,
                 edits={"bite.food_mass_g": 20.0})
    c = to_config(s)
    assert c.person.height_cm == 180 and c.person.weight_kg == 80 and c.person.arm == "left"
    assert c.scene == SceneSetup(dishes=("bowl",), from_edge_cm=25, sideways_cm=-3, radius_cm=4, seat_height_cm=47,
                                 table_height_cm=72, edge_distance_cm=12)
    assert c.utensil == "fork" and c.overrides == (("bite.food_mass_g", 20.0),)
    assert (c.n_starts, c.check_hand) == (RunConfig().n_starts, RunConfig().check_hand)


def test_a_fork_ignores_the_scoop_tick_boxes():
    assert to_config(GuiState(utensil="fork", scoop_pitch=False, scoop_roll=False)).scoop_styles == ("pitch", "roll")


@pytest.mark.parametrize("state, field, words", [
    (GuiState(height_cm=1.7), "height_cm", "centimetres"),
    (GuiState(weight_kg=500), "weight_kg", "weight_kg must be between"),
    (GuiState(radius_cm=-1), "radius_cm", "must not be negative"),
    (GuiState(from_edge_cm=200), "dish_position", "off the table"),
    (GuiState(radius_cm=60), "radius_cm", "off the table"),
    (GuiState(table_height_cm=0), "table_height_cm", "greater than 0"),
    (GuiState(dishes=[]), "dishes", "tick at least one dish"),
    (GuiState(scoop_pitch=False, scoop_roll=False), "scoop", "at least one scoop style"),
    (GuiState(utensil="/nowhere/mine.stl"), "utensil", "not found"),
    (GuiState(ticked_conditions=["stiff-elbow"], edits={"joint.elbow_bend.range_min": 200.0}), "conditions",
     "is above range_max"),
    (GuiState(edits={"joint.elbow_bend.weight": -1.0}), "joint.elbow_bend.weight", "must not be negative"),
    (GuiState(edits={"bite.food_mass_g": None}), "bite.food_mass_g", "must be a number"),
])
def test_a_mistake_names_the_field_that_caused_it(state, field, words):
    with pytest.raises(ConfigError, match=words) as e:
        to_config(state)
    assert e.value.field == field


def test_an_edited_search_size_is_checked_for_a_search_as_the_command_line_checks_it(capsys):
    from easybite.cli import main
    assert main(["search", "--poses", "4,0", "--set", "search.n_round1=2.5"]) == 2
    err = capsys.readouterr().err
    state = GuiState(edits={"search.n_round1": 2.5})
    to_config(state)                                   # a score does not read the search's sizes
    with pytest.raises(ConfigError) as e:
        to_config(state, search=True)
    assert err.strip() == f"easybite: error: {e.value}" and e.value.field == "search.n_round1"


def test_the_messages_are_the_command_lines(capsys):
    from easybite.cli import main
    assert main(["score", "--pose", "0,15,20,20,0,0", "--height", "1.7"]) == 2
    err = capsys.readouterr().err
    with pytest.raises(ConfigError) as e:
        to_config(GuiState(height_cm=1.7))
    assert err.strip() == f"easybite: error: {e.value}"


def test_editable_values_list_condition_fields_bite_values_and_cost_balances():
    rows = editable_values(GuiState(ticked_conditions=["stiff-elbow", "weak-shoulder"]))
    by_key = {r.key: r for r in rows}
    elbow = by_key["joint.elbow_bend.range_min"]
    assert (elbow.value, elbow.unit, elbow.source, elbow.group) == (30.0, "°", "estimate", "condition")
    assert by_key["joint.shoulder_lift.strength_scale"].value == 0.3
    assert {r.key for r in rows if r.group == "movement"} == {f"joint.{j}.weight" for j in run_settings(RunConfig()).joints}
    weight = by_key["joint.shoulder_lift.weight"]
    assert weight.source == "estimate (ranks from Kee and Karwowski 2003)"
    bite = {r.key for r in rows if r.group == "bite"}
    assert {"bite.food_mass_g", "bite.fork_press_force_n", "bite.position_tolerance_mm",
            "bite.spoon_level_tolerance_deg"} <= bite and "bite.reach_in_s" not in bite
    assert by_key["bite.food_mass_g"].unit == "g" and by_key["bite.fork_press_force_n"].unit == "N"
    assert {r.key for r in rows if r.group == "cost"} == {"cost.balance_posture", "cost.balance_effort",
                                                         "cost.balance_smoothness"}
    # Final review M5 and M10: the scoop's numbers, the phase durations and the search's sizes, each sourced.
    assert {"bite.scoop_entry_tilt_deg", "bite.scoop_stroke_cm", "bite.scoop_depth_cm"} <= bite
    assert (by_key["bite.scoop_stroke_cm"].label, by_key["bite.scoop_stroke_cm"].unit) == ("scoop stroke length", "cm")
    assert {r.key for r in rows if r.group == "phases"} == {f"bite.{k}_s" for k in
                                                           ("reach_in", "stroke", "press", "lift", "carry", "mouth",
                                                            "return")}
    assert all(r.unit == "s" and r.source == "estimate" for r in rows if r.group == "phases")
    search = [by_key[f"search.{k}"] for k in ("n_round1", "n_round2", "shortlist")]
    assert [(r.value, r.source, r.group) for r in search] == [(200.0, "definition", "search"),
                                                              (100.0, "definition", "search"),
                                                              (5.0, "definition", "search")]
    assert not any(r.key.startswith("joint.wrist") and r.group == "condition" for r in rows)


def test_a_later_condition_and_a_typed_value_win():
    rows = editable_values(GuiState(ticked_conditions=["wrist-fixed-straight", "wrist-fixed-angle"],
                                    edits={"cost.balance_effort": 2.0}))
    by_key = {r.key: r for r in rows}
    assert by_key["joint.wrist_bend.locked_at"].value == 20.0
    assert (by_key["cost.balance_effort"].value, by_key["cost.balance_effort"].source) == (2.0, "user")
    assert [r.key for r in rows].count("joint.wrist_bend.locked_at") == 1


def test_clamp_keeps_a_dish_where_it_fits_and_pulls_it_back_on_every_side():
    s = GuiState(radius_cm=5, dishes=["plate", "bowl"])
    assert clamp_dish(s, 20, 5, D) == (20, 5)
    for fe, sw in ((-50, 0), (500, 0), (20, 300), (20, -300), (-50, -300)):
        fe2, sw2 = clamp_dish(s, fe, sw, D)
        validate_scene(SceneSetup(dishes=("plate", "bowl"), from_edge_cm=fe2, sideways_cm=sw2, radius_cm=5), D)
    assert clamp_dish(s, 500, 300, D) == (80 - 13 - 5, 60 - 13 - 5)


def test_view_transform_keeps_a_right_arm_and_mirrors_rotations_for_a_left():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    p, Rr = view_transform("right", np.array([0.1, -0.2, 0.3]), R)
    assert p == [0.1, -0.2, 0.3] and Rr == R.tolist()
    p, Rl = view_transform("left", np.array([0.1, -0.2, 0.3]), R)
    M = np.diag([1.0, -1.0, 1.0])
    assert np.allclose(Rl, M @ R @ M) and math.isclose(np.linalg.det(Rl), 1.0)


def test_a_saved_condition_gives_the_same_joints(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    s = GuiState(ticked_conditions=["stiff-elbow", "weak-shoulder"],
                 edits={"joint.elbow_bend.range_max": 100.0, "joint.neck_bend.weight": 3.0, "bite.food_mass_g": 20.0})
    c = condition_to_save(s, "My elbow")
    assert c.name == "My elbow" and "Stiff elbow" in c.description and "Weak shoulder" in c.description
    assert c.joint["elbow_bend"]["range_max"].source == "user" and c.joint["elbow_bend"]["range_min"].source == "estimate"
    from easybite.condition import save_user_condition
    stem = save_user_condition(c)
    after = GuiState(ticked_conditions=[stem], edits={"bite.food_mass_g": 20.0})
    assert run_settings(to_config(after)).joints == run_settings(to_config(s)).joints
    assert load_condition(stem).name == "My elbow" and stem in list_presets()


def test_a_broken_setup_is_not_saved():
    with pytest.raises(ConfigError, match="is above range_max"):
        condition_to_save(GuiState(ticked_conditions=["stiff-elbow"], edits={"joint.elbow_bend.range_min": 200.0}),
                          "broken")


# --- uploads ------------------------------------------------------------------------------------------

def _example(name: str) -> tuple[bytes, bytes]:
    from importlib import resources
    folder = resources.files("easybite").joinpath("data/utensils")
    return folder.joinpath(f"{name}.stl").read_bytes(), folder.joinpath(f"{name}.toml").read_bytes()


def test_an_uploaded_utensil_is_kept_under_a_safe_name(tmp_path):
    stl, toml = _example("fork")
    path = save_uploaded_utensil("../../etc/my fork!.stl", stl, toml, tmp_path)
    assert path.parent == tmp_path and path.name == "______etc_my_fork_.stl"
    assert path.with_suffix(".toml").read_bytes() == toml
    assert load_utensil(path).kind == "fork"
    assert to_config(GuiState(utensil=str(path))).utensil == str(path)


def test_a_bad_upload_gives_load_utensils_message_and_is_not_kept(tmp_path):
    stl, toml = _example("spoon")
    with pytest.raises(ConfigError, match="units"):
        save_uploaded_utensil("spoon.stl", stl, toml.replace(b'units = "mm"', b'units = "m"'), tmp_path)
    with pytest.raises(ConfigError, match="description file"):
        save_uploaded_utensil("spoon.stl", stl, b"kind = ", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_an_upload_over_the_size_limit_is_refused(tmp_path):
    stl, toml = _example("spoon")
    with pytest.raises(ConfigError, match="20 MB"):
        save_uploaded_utensil("big.stl", b"x" * (MAX_UPLOAD_BYTES + 1), toml, tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- the holder group ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sim():
    return build()


def test_default_request():
    r = to_holder_request(GuiState())
    assert r == HolderRequest(clip="example", scale=None, closed_end="thumb", toward_fingers_mm=35.0, overrides=())


def test_request_carries_strap_openings():
    assert to_holder_request(GuiState()).strap_openings is True
    assert to_holder_request(GuiState(holder_strap_openings=False)).strap_openings is False


def test_the_request_carries_what_was_typed():
    s = GuiState(holder_clip=str(__file__), holder_scale=1.2, holder_closed_end="little_finger",
                 holder_toward_fingers_mm=30.0, holder_edits={"holder.wall_mm": 3.0})
    r = to_holder_request(s)
    assert (r.scale, r.closed_end, r.toward_fingers_mm, r.overrides) == (1.2, "little_finger", 30.0,
                                                                         (("holder.wall_mm", 3.0),))


@pytest.mark.parametrize("scale", [0.0, -1.0, 2.5, float("nan"), 0.49])
def test_bad_scale_is_a_field_error(scale):                  # Review Focus 2
    with pytest.raises(FieldError) as e:
        to_holder_request(GuiState(holder_scale=scale))
    assert e.value.field == "holder_scale" and "from 0.5 to 2" in str(e.value)


def test_a_bad_band_position_is_a_field_error():
    with pytest.raises(FieldError) as e:
        to_holder_request(GuiState(holder_toward_fingers_mm=None))
    assert e.value.field == "holder_toward_fingers_mm" and "millimetres" in str(e.value)


def test_a_missing_clip_is_a_field_error():
    with pytest.raises(FieldError) as e:
        to_holder_request(GuiState(holder_clip="/no/such/clip.stl"))
    assert e.value.field == "holder_clip" and "/no/such/clip.stl" in str(e.value)


def test_a_bad_holder_setting_is_a_field_error_naming_its_key():
    with pytest.raises(FieldError) as e:
        to_holder_request(GuiState(holder_edits={"holder.wall_mm": -1.0}))
    assert e.value.field == "holder.wall_mm"


def test_fit_words():
    fit = BandFit(24.0, 27.5, 76.0, 80.8, 3.5, 2.5)
    assert fit_words(fit) == "gap 24.0 mm for a palm 27.5 mm thick; inner length 76 mm for a palm 81 mm broad"


def test_band_preview_follows_the_scale(sim):
    small = band_preview(GuiState(holder_scale=1.0), sim)[0]
    big = band_preview(GuiState(holder_scale=1.2), sim)[0]
    assert big.volume == pytest.approx(small.volume * 1.2 ** 3, rel=1e-3)


def test_band_preview_is_in_the_palm_frame_in_metres(sim):
    mesh, fit, notes = band_preview(GuiState(holder_scale=1.0), sim)
    assert mesh.is_watertight and 0.05 < mesh.extents.max() < 0.3
    assert fit.gap_mm == pytest.approx(24.0, abs=1.0)
    assert fit.palm_thickness_mm == pytest.approx(27.5, abs=0.5)


def test_band_preview_gives_the_bands_own_warnings(sim):
    _, fit, notes = band_preview(GuiState(holder_scale=1.0), sim)
    assert ("overlaps the model hand" in " ".join(notes)) == (fit.overlap_mm > 3.0)
    assert all(isinstance(n, str) for n in notes)


def test_the_prefilled_scale_is_the_hand_over_the_clips(sim):
    assert prefilled_scale(GuiState(), sim) == pytest.approx(1.0, abs=0.01)


def test_an_empty_scale_box_draws_the_prefilled_band(sim):
    assert band_preview(GuiState(), sim)[0].volume == pytest.approx(
        band_preview(GuiState(holder_scale=prefilled_scale(GuiState(), sim)), sim)[0].volume)


def test_band_view_with_an_out_of_bounds_prefill_is_a_field_error_and_no_band(sim, monkeypatch):
    monkeypatch.setattr("easybite.gui.state.prefill_scale", lambda clip, hand_length_m: 3.0)
    view = band_view(GuiState(), sim)
    assert view.mesh is None and view.prefill == 3.0
    assert isinstance(view.error, FieldError) and view.error.field == "holder_scale"
    assert "from 0.5 to 2" in str(view.error)


def test_band_view_of_a_good_setup_has_no_error(sim):
    view = band_view(GuiState(holder_scale=1.0), sim)
    assert view.error is None and view.mesh is not None and view.fit is not None and view.prefill == pytest.approx(1.0, abs=0.01)


def test_the_holder_values_list_every_holder_number_with_its_source():
    rows = holder_values(GuiState(holder_edits={"holder.wall_mm": 3.0}))
    by_key = {r.key: r for r in rows}
    assert (by_key["holder.wall_mm"].value, by_key["holder.wall_mm"].source) == (3.0, "user")
    assert by_key["holder.clearance_mm"].source == "estimate" and by_key["holder.clearance_mm"].unit == "mm"
    assert "holder.band_toward_fingers_mm" not in by_key          # it has its own field
    assert "holder.scale_min" not in by_key and "holder.scale_max" not in by_key
    assert by_key["holder.bridge_min_area_mm2"].unit == "mm²"
    assert all(r.group == "holder" for r in rows)


def test_uploaded_clip_kept(tmp_path):
    stl, toml = example_clip_files()
    p = save_uploaded_clip("my clip.stl", stl, toml, tmp_path)
    assert p.name == "my_clip.stl" and load_clip(p).hand_length_mm == 183.6
    assert p.with_suffix(".toml").read_bytes() == toml


def test_bad_uploaded_clip_not_kept(tmp_path):
    with pytest.raises(ConfigError):
        save_uploaded_clip("x.stl", b"not an stl", b"units = 'mm'", tmp_path)
    assert not any(tmp_path.iterdir())


def test_the_clips_folder_lists_only_clips_with_a_description(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    assert clips_folder() == tmp_path / "clips" and uploaded_clips() == []
    stl, toml = example_clip_files()
    kept = save_uploaded_clip("mine.stl", stl, toml, clips_folder())
    (clips_folder() / "loose.stl").write_bytes(stl)
    assert uploaded_clips() == [kept]


# --- an uploaded hand -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hand_file():
    return HandFile(refined(right_hand(), 6.0))


@pytest.fixture
def kept_hand(hand_file, tmp_path, monkeypatch):
    """The synthetic hand in the user's hands folder."""
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    return save_uploaded_hand("my hand", hand_file.file_mesh, hand_file.description(), hands_folder())


def _on(hand, **more) -> GuiState:
    return GuiState(holder_hand=str(hand), holder_clip="contoured", **more)


def test_the_hands_folder_lists_only_hands_with_a_description(kept_hand, tmp_path):
    assert hands_folder() == tmp_path / "hands"
    (hands_folder() / "loose.stl").write_bytes(kept_hand.read_bytes())
    assert uploaded_hands() == [kept_hand] and kept_hand == hands_folder() / "my_hand.stl"


def test_no_hands_folder_is_no_hands(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path / "none"))
    assert uploaded_hands() == [] and not hands_folder().exists()


def test_a_kept_hand_loads_and_is_the_same_file_each_time(kept_hand, hand_file, tmp_path):
    hand = load_hand(kept_hand)
    assert hand.hand == "right" and hand.palm_breadth_mm == pytest.approx(82.0, abs=0.5)
    again = save_uploaded_hand("again", hand_file.file_mesh, hand_file.description(), tmp_path / "other")
    assert again.read_bytes() == kept_hand.read_bytes()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("change, words", [
    (dict(hand="up"), "hand"), (dict(palm_breadth_mm=300.0), "palm"), (dict(out_of_palm=[0.0, 0.0, 0.0]), "out_of_palm")])
def test_a_hand_that_cannot_be_used_is_not_kept(hand_file, tmp_path, change, words):
    with pytest.raises(ConfigError, match=words):
        save_uploaded_hand("bad", hand_file.file_mesh, hand_file.description(**change), tmp_path / "hands")
    assert not (tmp_path / "hands").exists()


def test_a_mesh_with_too_many_triangles_is_not_kept(hand_file, tmp_path, monkeypatch):
    monkeypatch.setattr("easybite.gui.state.MAX_UPLOAD_BYTES", 84 + 50 * 100)
    with pytest.raises(ConfigError, match="triangles.* at most 100"):
        save_uploaded_hand("big", hand_file.file_mesh, hand_file.description(), tmp_path / "hands")
    assert not (tmp_path / "hands").exists()


def test_the_holder_request_has_the_hand_and_no_scale_for_a_contoured_band(kept_hand):
    r = to_holder_request(_on(kept_hand, holder_scale=7.0))              # a number left in the hidden box is not used
    assert (r.hand, r.clip, r.scale) == (str(kept_hand), "contoured", None)
    r = to_holder_request(GuiState(holder_hand=str(kept_hand), holder_scale=1.1))
    assert (r.hand, r.clip, r.scale) == (str(kept_hand), "example", 1.1)
    with pytest.raises(FieldError) as e:
        to_holder_request(GuiState(holder_hand=str(kept_hand), holder_scale=7.0))
    assert e.value.field == "holder_scale"


@pytest.mark.parametrize("state, field", [(GuiState(holder_hand="/no/such/hand.stl"), "holder_hand"),
                                          (GuiState(holder_clip="contoured"), "holder_clip")])
def test_a_missing_hand_is_a_field_error(state, field):
    with pytest.raises(FieldError) as e:
        to_holder_request(state)
    assert e.value.field == field


def test_band_view_shapes_the_band_to_the_uploaded_hand(kept_hand, sim):
    view = band_view(_on(kept_hand), sim)
    assert view.error is None and view.prefill is None
    assert view.fit.palm_breadth_mm == pytest.approx(82.0, abs=0.5) and view.fit.overlap_mm == 0.0
    assert 0.02 < view.mesh.extents[0] < 0.03                             # the band's width, metres
    np.testing.assert_allclose(view.hand_mesh.bounds, load_hand(kept_hand).mesh_mm.bounds * 0.001)
    assert view.warnings == ()
    assert band_view(_on(kept_hand, holder_closed_end="little_finger"), sim).hand_mesh is view.hand_mesh   # loaded once


def test_band_view_puts_a_clip_on_the_uploaded_hand(kept_hand, sim):
    view = band_view(GuiState(holder_hand=str(kept_hand), holder_scale=0.8), sim)
    assert view.error is None and view.prefill == prefilled_scale(GuiState(holder_hand=str(kept_hand)), sim)
    assert view.fit.palm_breadth_mm == pytest.approx(82.0, abs=0.5) and view.hand_mesh is not None
    assert any("overlaps the uploaded hand" in w for w in view.warnings)


def test_band_view_without_an_uploaded_hand_has_no_hand(sim):
    assert band_view(GuiState(), sim).hand_mesh is None


def test_a_band_that_does_not_fit_still_shows_the_hand(kept_hand, sim):
    view = band_view(_on(kept_hand, holder_toward_fingers_mm=110.0), sim)
    assert view.mesh is None and view.hand_mesh is not None
    assert view.error.field == "holder_toward_fingers_mm" and "No continuous palm" in str(view.error)


def test_the_uploaded_hands_own_warnings_come_first(hand_file, sim, tmp_path):
    path = save_uploaded_hand("flat", hand_file.file_mesh, hand_file.description(palm_thickness_mm=18.0), tmp_path)
    view = band_view(_on(path), sim)
    assert view.error is None and "calibration compressed" in view.warnings[0]


def test_a_hand_of_the_other_side_is_a_message_about_the_hand(kept_hand, sim):
    view = band_view(_on(kept_hand, arm="left"), sim)
    assert view.error.field == "holder_hand" and "is a right hand, but the run is for the left arm" in str(view.error)
    assert view.hand_mesh is None and view.mesh is None


@pytest.fixture
def small_hand(hand_file, tmp_path, monkeypatch):
    """The synthetic hand with a 56 mm palm, which ends before the band's default position."""
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    return save_uploaded_hand("small", hand_file.file_mesh, hand_file.description(palm_breadth_mm=56.0), hands_folder())


def test_the_default_position_follows_a_small_palm(small_hand, sim):
    state = _on(small_hand)
    assert to_holder_request(state).toward_fingers_mm is None               # so the holder built follows it too
    view = band_view(state, sim)
    assert view.error is None and view.mesh is not None
    note, = [w for w in view.warnings if "not at the default 35 mm" in w]
    centre = 1000 * view.mesh.bounds[:, 0].mean()
    assert f"sits {centre:.0f} mm toward the fingers" in note and 5.0 < centre < 30.0


def test_a_position_typed_for_a_small_palm_is_kept(small_hand, sim):
    typed = _on(small_hand, holder_toward_fingers_mm=34.0)
    assert to_holder_request(typed).toward_fingers_mm == 34.0
    view = band_view(typed, sim)
    assert view.error.field == "holder_toward_fingers_mm" and "On this hand it fits from" in str(view.error)
    fits = band_view(_on(small_hand, holder_toward_fingers_mm=15.0), sim)
    assert fits.error is None and not any("default" in w for w in fits.warnings)


def test_the_default_position_is_kept_on_a_palm_long_enough(kept_hand, sim):
    view = band_view(_on(kept_hand), sim)
    assert 1000 * view.mesh.bounds[:, 0].mean() == pytest.approx(35.0, abs=0.01) and view.warnings == ()


def test_a_hand_changed_on_disk_is_loaded_again(kept_hand, hand_file, sim):
    before = band_view(_on(kept_hand), sim)
    save_uploaded_hand("my hand", hand_file.file_mesh, hand_file.description(palm_breadth_mm=70.0), hands_folder())
    after = band_view(_on(kept_hand), sim)
    assert before.fit.palm_breadth_mm > 80.0 and after.fit.palm_breadth_mm == pytest.approx(70.0, abs=0.5)
    kept_hand.with_suffix(".toml").unlink()
    assert band_view(_on(kept_hand), sim).error.field == "holder_hand"


def test_the_contoured_bands_settings_are_listed_in_words():
    rows = {r.key: r for r in holder_values(GuiState())}
    assert (rows["holder.band_width_mm"].label, rows["holder.band_width_mm"].unit) == ("band width", "mm")
    assert (rows["holder.warn_thickness_scale"].value, rows["holder.warn_thickness_scale"].unit) == (0.25, "share")
