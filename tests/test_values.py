import pytest

from easybite.values import (
    NOTICE,
    ConfigError,
    Sourced,
    load_defaults,
    read_sourced,
    with_overrides,
)


def test_read_sourced_requires_source():
    with pytest.raises(ConfigError, match="elbow.*source"):
        read_sourced({"elbow": {"value": 150}}, "elbow")


def test_read_sourced_ok():
    s = read_sourced({"x": {"value": 2, "source": "estimate"}}, "x")
    assert s == Sourced(2.0, "estimate")


def test_every_default_has_a_source():
    def walk(node):
        for v in node.values():
            if isinstance(v, dict): walk(v)
            else: assert isinstance(v, (Sourced, str, list)), v
    walk(load_defaults())


def test_defaults_start_as_estimates_or_definitions():
    # Task 18 replaces this test when it verifies sources.
    seen = set()
    def walk(node):
        for v in node.values():
            if isinstance(v, Sourced): seen.add(v.source)
            elif isinstance(v, dict): walk(v)
    walk(load_defaults())
    assert seen <= {"estimate", "definition"}


def test_with_overrides_marks_user_and_rejects_unknown_keys():
    d = with_overrides(load_defaults(), {"bite.food_mass_g": 30, "joint.elbow_bend.range_max": 100})
    assert d["bite"]["food_mass_g"] == Sourced(30.0, "user")
    assert load_defaults()["bite"]["food_mass_g"].value == 15      # the original is untouched
    with pytest.raises(ConfigError, match="bite.fod_mass_g"):
        with_overrides(load_defaults(), {"bite.fod_mass_g": 30})


def test_with_overrides_rejects_plural_joints_prefix():
    with pytest.raises(ConfigError, match=r"joints\.elbow_bend\.range_max.*joint\.elbow_bend\.range_max"):
        with_overrides(load_defaults(), {"joints.elbow_bend.range_max": 100})


def test_notice_text_is_exact():
    assert NOTICE.startswith("These results come from a model that uses typical condition values")
    assert NOTICE.endswith("does not replace an occupational therapist.")
