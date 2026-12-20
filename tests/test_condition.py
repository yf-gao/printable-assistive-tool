import math
import os
from pathlib import Path

import pytest

from easybite.condition import (
    JOINTS,
    Condition,
    apply_conditions,
    condition_text,
    list_presets,
    load_condition,
    save_condition,
    save_user_condition,
    user_conditions_folder,
)
from easybite.values import ConfigError, Sourced, config_folder, load_defaults

D = load_defaults()
def S(*names, **ov): return apply_conditions(D, [load_condition(n) for n in names], ov or None)


def test_presets_listed():
    assert list_presets()[0] == "healthy"
    assert set(list_presets()) == {"healthy", "wrist-fixed-straight", "wrist-fixed-angle",
        "limited-wrist-forearm", "stiff-elbow", "limited-shoulder", "weak-shoulder"}

def test_healthy_matches_defaults():
    s = S("healthy")
    assert s.joints["elbow_bend"].hi == pytest.approx(math.radians(150))
    assert s.joints["elbow_bend"].locked_at is None
    assert s.strength_reduced is False and s.hand_posture == "relaxed"

def test_lock():
    j = S("wrist-fixed-straight").joints["wrist_bend"]
    assert j.locked_at == 0.0 and j.lo == j.hi == 0.0

def test_combining_later_overrides_earlier():
    s = S("limited-wrist-forearm", "wrist-fixed-angle")
    assert s.joints["wrist_bend"].locked_at == pytest.approx(math.radians(20))
    assert s.joints["forearm_rotation"].hi == pytest.approx(math.radians(40))

def test_strength_scale_and_flag():
    s = S("weak-shoulder")
    assert s.joints["shoulder_lift"].strength_pos == pytest.approx(15.0)
    assert s.strength_reduced is True

def test_override_is_marked_user():
    s = S("healthy", **{"joint.elbow_bend.range_max": 120})
    assert s.joints["elbow_bend"].hi == pytest.approx(math.radians(120))
    assert s.joints["elbow_bend"].sources["range_max"] == "user"

def test_no_preset_changes_weights():
    for n in list_presets():
        for j in JOINTS:
            assert S(n).joints[j].weight == S("healthy").joints[j].weight

def test_min_above_max_is_an_error():
    with pytest.raises(ConfigError, match="elbow_bend.*range_min.*range_max"):
        S("stiff-elbow", **{"joint.elbow_bend.range_max": 20})

def test_zero_strength_is_an_error():
    with pytest.raises(ConfigError, match="strength_scale must be greater than 0"):
        S("healthy", **{"joint.shoulder_lift.strength_scale": 0})

def test_unknown_joint_or_field():
    with pytest.raises(ConfigError, match="knee"):
        S("healthy", **{"joint.knee.range_max": 10})

def test_condition_number_without_source(tmp_path):
    p = tmp_path / "c.toml"; p.write_text('name="x"\ndescription=""\n[joint.elbow_bend]\nrange_max={value=100}\n')
    with pytest.raises(ConfigError, match="source"): load_condition(p)

def test_save_round_trip(tmp_path):
    c = load_condition("stiff-elbow"); save_condition(tmp_path / "mine.toml", c)
    assert load_condition(tmp_path / "mine.toml") == c


# Further checks beyond the brief.

def test_joints_are_the_defaults_joints_in_order():
    assert JOINTS == tuple(D["joints"])
    assert len(JOINTS) == 11

def test_unknown_field_is_named():
    with pytest.raises(ConfigError, match="elbow_bend.*range_top"):
        S("healthy", **{"joint.elbow_bend.range_top": 10})

def test_unknown_field_in_file_is_named(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('name="x"\ndescription=""\n[joint.elbow_bend]\nstrength = {value=1, source="estimate"}\n')
    with pytest.raises(ConfigError, match="elbow_bend.*strength"):
        load_condition(p)

def test_unknown_preset_is_named():
    with pytest.raises(ConfigError, match="no-such-thing"):
        load_condition("no-such-thing")

def test_lock_outside_reduced_range_still_locks():
    s = S("stiff-elbow", **{"joint.elbow_bend.locked_at": 0})
    j = s.joints["elbow_bend"]
    assert j.lo == j.hi == j.locked_at == 0.0
    assert j.sources["locked_at"] == "user"

def test_sources_follow_the_condition():
    j = S("stiff-elbow").joints["elbow_bend"]
    assert set(j.sources) == {"range_min", "range_max", "neutral", "strength_pos",
                              "strength_neg", "weight", "locked_at"}
    assert j.sources["range_min"] == "estimate" and j.lo == pytest.approx(math.radians(30))
    assert S("wrist-fixed-straight").joints["wrist_bend"].sources["locked_at"] == "definition"

def test_strength_scale_applies_both_directions_and_later_replaces_earlier():
    s = S("weak-shoulder", **{"joint.shoulder_lift.strength_scale": 0.5})
    j = s.joints["shoulder_lift"]
    assert j.strength_pos == pytest.approx(25.0) and j.strength_neg == pytest.approx(25.0)
    assert j.sources["strength_pos"] == "user"
    assert s.joints["shoulder_plane"].strength_neg == pytest.approx(12.0)

def test_hand_posture_and_names_carried_through():
    s = S("healthy", "stiff-elbow", hand_posture="gripping")
    assert s.hand_posture == "gripping"
    assert s.condition_names == (load_condition("healthy").name, load_condition("stiff-elbow").name)

def test_hand_posture_table_round_trips(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('name = "Curled \\"tight\\""\ndescription = "fingers stuck"\n'
                 '[hand_posture]\nfingers = { value = [80, 90, 45], source = "estimate" }\n'
                 'thumb = { value = [40, 30, 30, 30], source = "estimate" }\n')
    c = load_condition(p)
    save_condition(tmp_path / "again.toml", c)
    assert load_condition(tmp_path / "again.toml") == c
    assert apply_conditions(D, [c]).hand_posture == c.hand_posture

def test_hand_posture_table_override_is_marked_user():
    s = S("healthy", hand_posture={"fingers": [1, 2, 3], "thumb": [4, 5, 6, 7]})
    assert s.hand_posture == {"fingers": Sourced((1.0, 2.0, 3.0), "user"),
                              "thumb": Sourced((4.0, 5.0, 6.0, 7.0), "user")}
    with pytest.raises(ConfigError, match="hand_posture.fingers"):
        S("healthy", hand_posture={"fingers": [1, "a", 3]})

def test_locked_joint_neutral_is_the_lock():
    j = S("wrist-fixed-angle").joints["wrist_bend"]
    assert j.neutral == pytest.approx(math.radians(20))
    assert j.sources["neutral"] == "definition"

def test_neutral_outside_a_narrowed_range_moves_to_the_nearest_limit():
    j = S("healthy", **{"joint.elbow_bend.range_min": 90}).joints["elbow_bend"]       # neutral 80
    assert j.neutral == j.lo == pytest.approx(math.radians(90)) and j.sources["neutral"] == "user"
    j = S("healthy", **{"joint.shoulder_plane.range_max": 20}).joints["shoulder_plane"]  # neutral 30
    assert j.neutral == j.hi == pytest.approx(math.radians(20)) and j.sources["neutral"] == "user"
    j = S("stiff-elbow").joints["elbow_bend"]                                           # 80 inside 30..110
    assert j.neutral == pytest.approx(math.radians(80)) and j.sources["neutral"] == "estimate"
    for name in list_presets():
        for joint in S(name).joints.values():
            assert joint.lo <= joint.neutral <= joint.hi

def test_zero_width_range_without_lock_is_an_error():
    with pytest.raises(ConfigError, match="elbow_bend.*locked_at"):
        S("healthy", **{"joint.elbow_bend.range_min": 90, "joint.elbow_bend.range_max": 90})
    j = S("healthy", **{"joint.elbow_bend.range_min": 90, "joint.elbow_bend.range_max": 90,
                        "joint.elbow_bend.locked_at": 90}).joints["elbow_bend"]
    assert j.lo == j.hi == pytest.approx(math.radians(90))

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_override_is_an_error(bad):
    with pytest.raises(ConfigError, match=r"joint\.elbow_bend\.range_max.*finite"):
        S("healthy", **{"joint.elbow_bend.range_max": bad})
    with pytest.raises(ConfigError, match=r"hand_posture\.fingers.*finite"):
        S("healthy", hand_posture={"fingers": [1, bad, 3]})

@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_condition_number_is_an_error(tmp_path, bad):
    p = tmp_path / "c.toml"
    p.write_text(f'name="x"\ndescription=""\n[joint.elbow_bend]\nrange_max={{value={bad}, source="estimate"}}\n')
    with pytest.raises(ConfigError, match=r"joint\.elbow_bend\.range_max.*finite"):
        load_condition(p)
    p.write_text(f'name="x"\ndescription=""\n[hand_posture]\nfingers={{value=[1, {bad}, 3], source="estimate"}}\n')
    with pytest.raises(ConfigError, match=r"hand_posture\.fingers.*finite"):
        load_condition(p)

def test_defaults_are_not_changed():
    S("weak-shoulder", **{"joint.elbow_bend.range_max": 100})
    assert load_defaults() == D


# --- the user's own conditions ---------------------------------------------------------------------

PACKAGED = ["healthy", "limited-shoulder", "limited-wrist-forearm", "stiff-elbow", "weak-shoulder",
            "wrist-fixed-angle", "wrist-fixed-straight"]


def test_the_user_folder_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    assert config_folder() == tmp_path and user_conditions_folder() == tmp_path / "conditions"
    monkeypatch.delenv("EASYBITE_CONFIG_DIR")
    assert config_folder() == Path.home() / ".config" / "easybite"


def test_tests_never_use_the_real_home_folder():
    assert Path(os.environ["EASYBITE_CONFIG_DIR"]) != Path.home() / ".config" / "easybite"


def test_user_conditions_follow_the_packaged_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    assert list_presets() == PACKAGED
    mine = Condition("My elbow", "Mine.", {"elbow_bend": {"range_max": Sourced(100.0, "user")}}, None)
    assert save_user_condition(mine) == "my-elbow"
    save_user_condition(Condition("A first", "", {}, None))
    assert (tmp_path / "conditions" / "my-elbow.toml").is_file()
    assert list_presets() == PACKAGED + ["a-first", "my-elbow"]
    assert load_condition("my-elbow") == mine
    assert S("my-elbow").joints["elbow_bend"].hi == pytest.approx(math.radians(100))


def test_a_user_condition_may_not_take_a_packaged_name(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYBITE_CONFIG_DIR", str(tmp_path))
    with pytest.raises(ConfigError, match="packaged preset"):
        save_user_condition(Condition("Stiff elbow", "", {}, None))
    with pytest.raises(ConfigError, match="letter or digit"):
        save_user_condition(Condition(" ?! ", "", {}, None))
    folder = tmp_path / "conditions"
    folder.mkdir()
    (folder / "stiff-elbow.toml").write_text('name = "Not the preset"\ndescription = ""\n')
    assert list_presets() == PACKAGED and load_condition("stiff-elbow").name == "Stiff elbow"


# --- final review M2: a lock or range far outside the body is a typing mistake ---------------------------

@pytest.mark.parametrize("key, value, words", [
    ("joint.wrist_bend.locked_at", 500, r"joint\.wrist_bend\.locked_at must be between -100° and 110° \(the healthy "
                                        r"range -70° to 80°, widened by 30° on each side\), got 500°"),
    ("joint.elbow_bend.range_max", 1500, r"joint\.elbow_bend\.range_max must be between -30° and 180° \(the healthy "
                                         r"range 0° to 150°, widened by 30° on each side\), got 1500°"),
    ("joint.shoulder_lift.range_max", 181, r"joint\.shoulder_lift\.range_max must be between -30° and 180° \(the "
                                           r"healthy range 0° to 180°, widened by 30° on each side and kept within "
                                           r"±180°\)"),
    ("joint.shoulder_rotation.range_min", -121, r"joint\.shoulder_rotation\.range_min must be between -120° and 100°"),
])
def test_a_lock_or_range_outside_a_sane_bound_is_refused(key, value, words):
    with pytest.raises(ConfigError, match=words):
        S("healthy", **{key: value})


def test_the_bound_allows_the_healthy_range_widened_by_the_allowance():
    j = S("healthy", **{"joint.wrist_bend.range_min": -100, "joint.wrist_bend.range_max": 110}).joints["wrist_bend"]
    assert (j.lo, j.hi) == (pytest.approx(math.radians(-100)), pytest.approx(math.radians(110)))
    assert S("healthy", **{"joint.elbow_bend.locked_at": 180}).joints["elbow_bend"].locked_at == \
        pytest.approx(math.pi)


def test_a_condition_file_with_a_value_outside_the_bound_is_refused(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('name="x"\ndescription=""\n[joint.wrist_bend]\nlocked_at={value=-500, source="user"}\n')
    with pytest.raises(ConfigError, match=r"joint\.wrist_bend\.locked_at must be between"):
        apply_conditions(load_defaults(), [load_condition(str(p))])


# Per-finger postures: a table with each finger by name travels like the shared one.

PER = {"index": [38.8, 37.1, 13.2], "middle": [41.9, 60.7, 19.8], "ring": [25.9, 67.9, 23.9],
       "little": [4.0, 56.7, 31.5], "thumb": [14.1, 27.4, -3.8, 7.2]}


def test_a_per_finger_posture_round_trips(tmp_path):
    c = Condition(name="Measured", description="from a clip", joint={},
                  hand_posture={k: Sourced(tuple(v), "video") for k, v in PER.items()})
    p = tmp_path / "c.toml"; p.write_text(condition_text(c))
    assert load_condition(p) == c
    assert apply_conditions(D, [c]).hand_posture == c.hand_posture


def test_a_per_finger_posture_override_is_marked_user():
    s = apply_conditions(D, [], {"hand_posture": PER})
    assert set(s.hand_posture) == {"index", "middle", "ring", "little", "thumb"}
    assert s.hand_posture["ring"] == Sourced((25.9, 67.9, 23.9), "user")
