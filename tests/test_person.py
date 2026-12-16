import pytest

from easybite.person import Person, body_dims
from easybite.values import ConfigError, load_defaults


def test_lengths_scale_with_height():
    d = body_dims(Person(170, 65), load_defaults())
    assert d.upper_arm == pytest.approx(0.186 * 1.70)
    assert d.forearm == pytest.approx(0.146 * 1.70)
    assert d.hand_length == pytest.approx(0.108 * 1.70)
    assert d.trunk_length == pytest.approx(0.288 * 1.70)
    assert d.shoulder_half_width == pytest.approx(0.129 * 1.70)
    assert d.trunk_side_offset == pytest.approx(0.04 * 1.70)


def test_masses_scale_with_weight():
    d = body_dims(Person(170, 80), load_defaults())
    assert d.upper_arm_mass == pytest.approx(0.028 * 80)
    assert d.trunk_mass == pytest.approx(0.497 * 80)


@pytest.mark.parametrize("h", [1.7, 99, 221])
def test_height_out_of_range(h):
    with pytest.raises(ConfigError, match="height_cm must be between 100 and 220"):
        body_dims(Person(h, 65), load_defaults())


def test_height_in_metres_gets_a_hint():
    with pytest.raises(ConfigError, match="centimetres"):
        body_dims(Person(1.7, 65), load_defaults())


@pytest.mark.parametrize("w", [0, 19, 201])
def test_weight_out_of_range(w):
    with pytest.raises(ConfigError, match="weight_kg must be between 20 and 200"):
        body_dims(Person(170, w), load_defaults())


def test_bad_arm():
    with pytest.raises(ConfigError, match="arm"):
        body_dims(Person(170, 65, arm="both"), load_defaults())
