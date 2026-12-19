"""Strap openings: a slot through the plate and one through the arm, near their free ends, for a hook-and-loop strap.

Each opening is ``strap_opening_length_mm`` across the band (palm x) and ``strap_opening_width_mm`` along it (palm z),
centred ``strap_opening_inset_mm`` from the part's free end toward the closed end and at the band's centre in x.
It goes through its own part only. The room is the opening's footprint over the part's local thickness plus
``strap_room_mm`` each side, where the strap enters and leaves; nothing else of the holder may fill it.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3

from easybite.holder.band import PlacedBand
from easybite.holder.settings import HolderSettings

STRAP_TOO_NARROW = "The band is too narrow for the strap openings ({w:.1f} mm wide); none were cut."
_PARTS = ("plate", "arm")
_REACH_MM = 1000.0                      # the cutting box reaches this far along y, through its part


@dataclass(frozen=True, eq=False)
class StrapOpenings:
    openings: m3.Manifold               # the material each opening removes (inside its part), palm frame mm; empty if none
    room: m3.Manifold                   # each opening's footprint over its part's local thickness, plus strap_room_mm each side
    count: int                          # 0 or 2
    band_width_mm: float                # the placed band's extent along palm x
    too_narrow: bool


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> m3.Manifold:
    return m3.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def strap_openings(band: PlacedBand, settings: HolderSettings, enabled: bool) -> StrapOpenings:
    """The strap openings of a placed band; none when ``enabled`` is false or the band is too narrow."""
    box = band.solid.bounding_box()
    x_lo, x_hi = box[0], box[3]
    width = x_hi - x_lo
    none = StrapOpenings(m3.Manifold(), m3.Manifold(), 0, width, False)
    if not enabled:
        return none
    if width < settings.strap_opening_length_mm + 2 * settings.wall_mm:
        return StrapOpenings(m3.Manifold(), m3.Manifold(), 0, width, True)

    thumb = band.placement.closed_end == "thumb"            # closed end toward +z; free ends at -z
    x_mid = (x_lo + x_hi) / 2
    half_x = settings.strap_opening_length_mm / 2
    half_z = settings.strap_opening_width_mm / 2
    openings, rooms, count = [], [], 0
    for name in _PARTS:
        part = band.parts[name]
        pb = part.bounding_box()
        free = pb[2] if thumb else pb[5]
        z = free + settings.strap_opening_inset_mm if thumb else free - settings.strap_opening_inset_mm
        cutter = _box(x_mid - half_x, x_mid + half_x, -_REACH_MM, _REACH_MM, z - half_z, z + half_z)
        opening = cutter ^ part
        if opening.is_empty():
            continue
        ob = opening.bounding_box()
        room = _box(x_mid - half_x, x_mid + half_x, ob[1] - settings.strap_room_mm, ob[4] + settings.strap_room_mm,
                    z - half_z, z + half_z)
        openings.append(opening)
        rooms.append(room)
        count += 1
    if not openings:
        return none
    return StrapOpenings(m3.Manifold.batch_boolean(openings, m3.OpType.Add),
                         m3.Manifold.batch_boolean(rooms, m3.OpType.Add), count, width, False)
