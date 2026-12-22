"""The holder's settings: the ``[holder]`` table of defaults.toml, kept apart from the run's settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields

from easybite.values import ConfigError, number, with_overrides


@dataclass(frozen=True)
class HolderSettings:
    """Every ``[holder]`` number. Lengths are in millimetres, the density in g/cm³, ``warn_thickness_scale`` a share."""

    clearance_mm: float
    wall_mm: float
    depth_beyond_seat_mm: float
    screw_diameter_mm: float
    screw_pitch_mm: float
    thread_clearance_mm: float
    boss_length_mm: float
    knob_diameter_mm: float
    knob_height_mm: float
    knob_room_mm: float
    skin_clearance_mm: float
    bridge_min_area_mm2: float
    footprint_mm: float
    band_toward_fingers_mm: float
    scale_min: float
    scale_max: float
    warn_overlap_mm: float
    warn_bridge_mm: float
    density_g_cm3: float
    strap_opening_length_mm: float
    strap_opening_width_mm: float
    strap_opening_inset_mm: float
    strap_room_mm: float
    band_width_mm: float
    band_thickness_mm: float
    band_clearance_mm: float
    band_hand_smooth_mm: float
    band_edge_round_mm: float
    warn_thickness_scale: float


# The settings that only a holder on an uploaded hand uses: reports of the model hand leave them out.
CUSTOM_HAND_SETTINGS = ("band_width_mm", "band_thickness_mm", "band_clearance_mm", "band_hand_smooth_mm",
                        "band_edge_round_mm", "warn_thickness_scale")


def holder_settings(defaults: dict, overrides: Mapping[str, float] = {}) -> HolderSettings:
    """The holder settings of ``defaults`` with ``overrides`` (keys ``"holder.<name>"``) applied.

    Any other key raises ``ConfigError``: a holder's own settings never
    change the run. Every number must be finite and greater than 0.
    """
    for key in overrides:
        if not key.startswith("holder."):
            raise ConfigError(f"{key}: only holder settings (holder.*) can be set here")
    merged = with_overrides(defaults, overrides)
    return HolderSettings(**{f.name: number(merged, "holder", f.name, least="positive")
                             for f in fields(HolderSettings)})
