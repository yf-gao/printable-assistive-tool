"""The interface's state and its pure helpers (no NiceGUI)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from easybite.condition import list_presets, load_condition
from easybite.evaluate import RunConfig, run_settings
from easybite.gui.state import (MAX_UPLOAD_BYTES, GuiState, clamp_dish, condition_to_save, editable_values,
                                save_uploaded_utensil, to_config, view_transform)
from easybite.scene import SceneSetup, validate_scene
from easybite.utensil import load_utensil
from easybite.values import ConfigError, load_defaults

D = load_defaults()


def test_to_config():
    s = GuiState(ticked_conditions=["wrist-fixed-angle"], edits={"joint.wrist_bend.locked_at": 10.0}, dishes=["plate", "bowl"])
    c = to_config(s)
    assert c.conditions == ("wrist-fixed-angle",) and c.overrides == (("joint.wrist_bend.locked_at", 10.0),)
    assert c.scene.dishes == ("plate", "bowl")


def test_nothing_ticked_means_healthy(): assert to_config(GuiState()).conditions == ("healthy",)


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
