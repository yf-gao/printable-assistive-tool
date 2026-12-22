"""The holder's settings: read from defaults.toml, only holder.* keys can be changed."""

from __future__ import annotations

import pytest

from easybite.holder.settings import holder_settings
from easybite.values import ConfigError, load_defaults


def test_defaults_read():
    s = holder_settings(load_defaults())
    assert (s.clearance_mm, s.wall_mm, s.screw_diameter_mm, s.screw_pitch_mm) == (0.3, 2.4, 10.0, 2.5)
    assert (s.scale_min, s.scale_max, s.footprint_mm, s.band_toward_fingers_mm) == (0.5, 2.0, 25.0, 35.0)


def test_overrides_only_holder_keys():
    assert holder_settings(load_defaults(), {"holder.wall_mm": 3.0}).wall_mm == 3.0
    with pytest.raises(ConfigError, match="bite.food_mass_g: only holder settings"):
        holder_settings(load_defaults(), {"bite.food_mass_g": 20})
    with pytest.raises(ConfigError, match="unknown setting holder.nope"):
        holder_settings(load_defaults(), {"holder.nope": 1})


def test_lengths_must_be_positive():
    with pytest.raises(ConfigError, match="holder.wall_mm must be greater than 0"):
        holder_settings(load_defaults(), {"holder.wall_mm": 0})


def test_the_contoured_band_settings_read():
    s = holder_settings(load_defaults())
    assert (s.band_width_mm, s.band_thickness_mm, s.band_clearance_mm) == (25.0, 3.5, 0.5)
    assert (s.band_hand_smooth_mm, s.band_edge_round_mm, s.warn_thickness_scale) == (1.0, 1.0, 0.25)
