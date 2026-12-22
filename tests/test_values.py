import pytest

from easybite.values import (
    NOTICE,
    ConfigError,
    Sourced,
    load_defaults,
    number,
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


def test_with_overrides_marks_user_and_rejects_unknown_keys():
    d = with_overrides(load_defaults(), {"bite.food_mass_g": 30, "joint.elbow_bend.range_max": 100})
    assert d["bite"]["food_mass_g"] == Sourced(30.0, "user")
    assert load_defaults()["bite"]["food_mass_g"].value == 15      # the original is untouched
    with pytest.raises(ConfigError, match="bite.fod_mass_g"):
        with_overrides(load_defaults(), {"bite.fod_mass_g": 30})


def test_with_overrides_rejects_plural_joints_prefix():
    with pytest.raises(ConfigError, match=r"joints\.elbow_bend\.range_max.*joint\.elbow_bend\.range_max"):
        with_overrides(load_defaults(), {"joints.elbow_bend.range_max": 100})


def test_number_reads_one_checked_value():
    d = load_defaults()
    assert number(d, "bite", "stroke_s") == d["bite"]["stroke_s"].value
    assert number(with_overrides(d, {"bite.stroke_s": -2}), "bite", "stroke_s") == -2.0   # no bound asked for
    assert number(with_overrides(d, {"cost.balance_spoon_jerk": 0}), "cost", "balance_spoon_jerk", least="zero") == 0


@pytest.mark.parametrize("table, key, value, least, message", [
    ("bite", "stroke_s", 0, "positive", r"bite\.stroke_s must be greater than 0, got 0"),
    ("bite", "stroke_s", -1, "zero", r"bite\.stroke_s must not be negative, got -1"),
    ("cost", "limit_zone", float("nan"), None, r"cost\.limit_zone: value must be finite, got nan"),
    ("cost", "limit_zone", float("inf"), "positive", r"cost\.limit_zone: value must be finite"),
])
def test_number_refuses_values_out_of_bounds(table, key, value, least, message):
    d = load_defaults()
    d[table][key] = Sourced(value, "user")
    with pytest.raises(ConfigError, match=message):
        number(d, table, key, least=least)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_with_overrides_and_read_sourced_refuse_non_finite(bad):
    with pytest.raises(ConfigError, match="value must be finite"):
        with_overrides(load_defaults(), {"cost.limit_zone": bad})
    with pytest.raises(ConfigError, match="value must be finite"):
        read_sourced({"x": {"value": bad, "source": "estimate"}}, "x")


def test_number_refuses_missing_or_list_values():
    d = load_defaults()
    with pytest.raises(ConfigError, match=r"bite\.nothing: missing or not a single number"):
        number(d, "bite", "nothing")
    with pytest.raises(ConfigError, match=r"nowhere\.x: missing or not a single number"):
        number(d, "nowhere", "x")
    with pytest.raises(ConfigError, match=r"search\.toward_fingers_mm: missing or not a single number"):
        number(d, "search", "toward_fingers_mm")


def test_notice_text_is_exact():
    assert NOTICE.startswith("These results come from a model that uses typical condition values")
    assert NOTICE.endswith("does not replace an occupational therapist.")
