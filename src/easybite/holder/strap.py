"""Strap openings: a slot through the plate and one through the arm, near their free ends, for a hook-and-loop strap.

Each opening is ``strap_opening_length_mm`` across the band (palm x) and ``strap_opening_width_mm`` along it (palm z),
centred ``strap_opening_inset_mm`` from the part's free end toward the closed end. Across the band it is centred on
its part where the part is cut: the middle, in x, of the part's width over the opening's span along the band. That
width (the narrowest over the span) must leave ``wall_mm`` of band each side of the opening, or no openings are cut.

An opening is cut with a plain box: the footprint over the part's thickness there, 1 mm past each face. Only band
material is inside it, since it lies in the room. The room is taken out of the bridge; the pocket and the screw's
boss are never cut for it, and if they meet it no openings are cut at all (``assemble.py``, ``STRAP_IN_THE_WAY``).
The room is:

- the opening's footprint over the part's thickness, plus ``strap_room_mm`` each side, where the strap enters and
  leaves;
- the strap's path on the part's outer side (the plate's +y, away from the palm; the arm's -y, away from the back of
  the hand): the opening's width across, from the opening to ``strap_room_mm`` past the part's free end, and
  ``STRAP_PATH_MM`` beyond the part's outer surface there.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3
import numpy as np

from easybite.holder.band import PlacedBand
from easybite.holder.settings import HolderSettings

STRAP_TOO_NARROW = "The band is too narrow for the strap openings ({w:.1f} mm wide); none were cut."
STRAP_TOO_SHORT = "The band's {part} is too short for the strap openings; none were cut."
STRAP_IN_THE_WAY = "The pocket or screw is in the strap's way; no strap openings were cut."
STRAP_PATH_MM = 3.0                     # the strap's path is kept clear this far beyond the part's outer surface
STRAP_PLAY_MM = 2.0                     # an opening takes a strap this much narrower than its length (18 mm: 16 mm)
_OUTWARD = {"plate": 1.0, "arm": -1.0}  # each part's outer side, along palm y
_REACH_MM = 1000.0                      # a measuring box reaches this far along x and y, through its part
_PAST_FACE_MM = 1.0                     # the cutting box reaches this far past each face of its part
_WIDTH_SAMPLES = 5                      # cross-sections over the opening's span at which the part's width is found


@dataclass(frozen=True, eq=False)
class StrapOpenings:
    openings: m3.Manifold               # the boxes cut, each through its own part only, palm frame mm; empty if none
    room: m3.Manifold                   # what nothing else of the holder may fill (module docstring); empty if none
    count: int                          # 0 or 2: both openings are cut, or neither
    band_width_mm: float                # the narrower part's width where its opening is (the band's, if none was found)
    too_narrow: bool                    # no openings: a part is too narrow, or too short, where its opening would be
    short_part: str | None = None       # the part that does not reach as far as its opening, if one does not

    @property
    def warning(self) -> str | None:
        """The warning for openings that did not fit, or None."""
        if not self.too_narrow:
            return None
        if self.short_part is not None:
            return STRAP_TOO_SHORT.format(part=self.short_part)
        return STRAP_TOO_NARROW.format(w=self.band_width_mm)


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> m3.Manifold:
    return m3.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def _width_over(part: m3.Manifold, z0: float, z1: float) -> tuple[float, float] | None:
    """The x-range in which the part's cross-section spans every z from ``z0`` to ``z1``; None if the part does not
    reach one of them."""
    lo, hi = -np.inf, np.inf
    for z in np.linspace(z0, z1, _WIDTH_SAMPLES):
        section = part.slice(float(z))
        if section.is_empty():
            return None
        b = section.bounds()
        lo, hi = max(lo, b[0]), min(hi, b[2])
    return (lo, hi) if hi > lo else (0.0, 0.0)


def strap_openings(band: PlacedBand, settings: HolderSettings, enabled: bool) -> StrapOpenings:
    """The strap openings of a placed band; none when ``enabled`` is false or a part is too narrow where one would be."""
    box = band.solid.bounding_box()
    none = StrapOpenings(m3.Manifold(), m3.Manifold(), 0, box[3] - box[0], False)
    if not enabled:
        return none

    thumb = band.placement.closed_end == "thumb"            # closed end toward +z; free ends at -z
    toward_closed = 1.0 if thumb else -1.0
    half_x = settings.strap_opening_length_mm / 2
    half_z = settings.strap_opening_width_mm / 2
    places, widths = [], []
    for name in _OUTWARD:
        part = band.parts[name]
        pb = part.bounding_box()
        free = pb[2] if thumb else pb[5]
        z = free + toward_closed * settings.strap_opening_inset_mm
        span = _width_over(part, z - half_z, z + half_z)
        if span is None:
            return StrapOpenings(m3.Manifold(), m3.Manifold(), 0, 0.0, True, short_part=name)
        x_lo, x_hi = span
        widths.append(x_hi - x_lo)
        places.append((name, part, free, z, (x_lo + x_hi) / 2))
    narrowest = min(widths)
    if narrowest < settings.strap_opening_length_mm + 2 * settings.wall_mm:
        return StrapOpenings(m3.Manifold(), m3.Manifold(), 0, narrowest, True)

    openings, rooms = [], []
    for name, part, free, z, x_mid in places:
        x0, x1, z0, z1 = x_mid - half_x, x_mid + half_x, z - half_z, z + half_z
        cut = (_box(x0, x1, -_REACH_MM, _REACH_MM, z0, z1) ^ part).bounding_box()
        openings.append(_box(x0, x1, cut[1] - _PAST_FACE_MM, cut[4] + _PAST_FACE_MM, z0, z1))
        rooms.append(_box(x0, x1, cut[1] - settings.strap_room_mm, cut[4] + settings.strap_room_mm, z0, z1))
        # the strap's path: from the opening to strap_room_mm past the free end, on the part's outer side
        past = free - toward_closed * settings.strap_room_mm
        p0, p1 = sorted((past, z + toward_closed * half_z))
        along = (_box(x0, x1, -_REACH_MM, _REACH_MM, p0, p1) ^ part).bounding_box()
        middle = (cut[1] + cut[4]) / 2
        if _OUTWARD[name] > 0:
            rooms.append(_box(x0, x1, middle, along[4] + STRAP_PATH_MM, p0, p1))
        else:
            rooms.append(_box(x0, x1, along[1] - STRAP_PATH_MM, middle, p0, p1))
    return StrapOpenings(m3.Manifold.batch_boolean(openings, m3.OpType.Add),
                         m3.Manifold.batch_boolean(rooms, m3.OpType.Add), len(openings), narrowest, False)
