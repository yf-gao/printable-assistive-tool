"""A band shaped to an uploaded hand: an open C round the palm that slides on from the side.

Built in the palm frame of the right arm (mm), ``band_width_mm`` wide and centred ``toward_fingers_mm`` toward the
fingers. In what follows w is z counted toward the closed end, so the hand slides in toward +w and out toward -w.

- **Inside.** At stations along x the palm's own outline (``CustomHand.palm_component_slices``: a thumb beside it is
  left out) is grown by ``band_clearance_mm`` and swept toward the open side: at any w the inside is as open as the
  palm is anywhere nearer the closed end. So the closed end hugs the palm's edge, the plate bridges the palm's hollow,
  and nothing catches while the hand slides, because the slide runs along w at every station.
- **Outside.** The inside grown by ``band_thickness_mm`` in all three directions: at each station, the inside of every
  station within reach grown by what is left of the thickness there. A palm that widens along x keeps a full wall.
- **Rims.** Toward both rims the inside opens and the outside draws in along a quarter circle of
  ``band_edge_round_mm``, held back so that at least a tenth of the wall is left at the rim itself.
- **Free ends.** Both end on one plane, at the palm's edge on the open side.
- **Place.** The palm must reach across the band's whole width. Where it is too short for the default position, the
  band's default is as far toward the fingers as it fits (``default_position``); a position asked for is never moved.

Inside and outside are sampled at the same places round the C, so a wall is a grid of quads between them and the band
is closed however the palm is shaped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import manifold3d as m3
import numpy as np
import trimesh

from easybite.holder.band import NO_PALM_AT_POSITION, BandFit, BandPlacement, PlacedBand, _thinnest
from easybite.holder.checks import depth_into
from easybite.holder.settings import HolderSettings
from easybite.holder.solid import to_manifold
from easybite.values import ConfigError

if TYPE_CHECKING:
    from easybite.holder.hand_mesh import CustomHand

TOO_SHARP = ("The hand's outline changes too sharply within the band's width at {x:.0f} mm toward the fingers (a thumb or "
             "finger may be resting on the palm there); move the band position, or use a hand mesh with the thumb and "
             "fingers clear of the palm.")

FITS_FROM = " On this hand it fits from {low:.0f} to {high:.0f} mm."
MOVED_BACK = ("The band sits {x:.0f} mm toward the fingers, not at the default {default:g} mm: this palm is too short "
              "for the band there.")

_LOOK_MM = 90                        # how far from the palm's centre places for the band are looked for
_STATION_MM = 2.0                    # stations are at most this far apart
_STATIONS_LEAST = 11
_RIM_STATIONS = 4                    # extra stations over each rounded rim
_ROUND_OF_WALL, _ROUND_OF_WIDTH = 0.45, 0.24         # a rim's rounding is at most these shares of the wall and width
_STRAIGHT_MM = 2.0                   # samples along the plate and the arm are at most this far apart
_ROUND_THE_END = 36                  # steps round the closed end
_SEGMENTS = 64                       # corners of a full circle when an outline is grown
_JUMP_MM = 5.0                       # from one station to the next, a palm's skin moves less than this
_SPLIT_OF_WALL = 0.25                # the closed end begins this share of the wall before the inside's end


@dataclass(frozen=True, eq=False)
class _Inside:
    """The band's inside at one station: its two sides over w, from beyond the open side to the closed end."""

    w: np.ndarray                    # rising to the inside's end
    top: np.ndarray                  # y of the side toward the palm's skin: never less further toward the open side
    low: np.ndarray                  # y of the side toward the back of the hand: never more

    @property
    def end(self) -> float:
        return float(self.w[-1])

    @property
    def end_y(self) -> float:
        return float(self.top[-1] + self.low[-1]) / 2

    @property
    def gap(self) -> float:
        return float(self.top[0] - self.low[0])

    def region(self) -> m3.CrossSection:
        """As an outline in (y, w)."""
        return m3.CrossSection([np.concatenate([np.stack([self.top, self.w], axis=1),
                                                np.stack([self.low, self.w], axis=1)[::-1]])])


def _grown(region: m3.CrossSection, by: float) -> m3.CrossSection:
    return region if by == 0 else region.offset(by, m3.JoinType.Round, 2.0, _SEGMENTS)


def _sides(region: m3.CrossSection) -> tuple[np.ndarray, np.ndarray]:
    """The edges of an outline: their starts and ends."""
    polygons = region.to_polygons()
    return np.concatenate(polygons), np.concatenate([np.roll(p, -1, axis=0) for p in polygons])


def _span_at(region: m3.CrossSection, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The greatest and least y of a (y, w) outline at each ``w``."""
    a, b = _sides(region)
    low, high = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    w = np.asarray(w)[:, None]
    met = (low <= w + 1e-9) & (w - 1e-9 <= high)
    run = b[:, 1] - a[:, 1]
    flat = np.abs(run) < 1e-9
    t = np.clip((w - a[:, 1]) / np.where(flat, 1.0, run), 0.0, 1.0)
    y = a[:, 0] + t * (b[:, 0] - a[:, 0])
    tops = np.where(flat, np.maximum(a[:, 0], b[:, 0]), y)
    lows = np.where(flat, np.minimum(a[:, 0], b[:, 0]), y)
    return np.where(met, tops, -np.inf).max(axis=1), np.where(met, lows, np.inf).min(axis=1)


def _inside(palm: m3.CrossSection, side: float, clearance: float, open_w: float) -> _Inside:
    """The inside for the palm's outline (y, z), swept from the closed end to ``open_w``."""
    polygons = [p * np.array([1.0, side]) for p in _grown(palm, clearance).to_polygons()]
    if side < 0:
        polygons = [p[::-1] for p in polygons]
    grown = m3.CrossSection(polygons)
    w = np.unique(np.concatenate(polygons)[:, 1])
    top, low = _span_at(grown, w)
    top = np.maximum.accumulate(top[::-1])[::-1]
    low = np.minimum.accumulate(low[::-1])[::-1]
    return _Inside(np.concatenate([[min(open_w, w[0] - 1.0)], w]), np.concatenate([top[:1], top]),
                   np.concatenate([low[:1], low]))


def _reach(region: m3.CrossSection, y: float, w: float, angles: np.ndarray) -> np.ndarray:
    """How far an outline reaches from (y, w) along each angle, counted from +y toward +w."""
    a, b = _sides(region)
    a, along = a - [y, w], b - a
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :]
    cross = d[..., 0] * along[:, 1] - d[..., 1] * along[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[:, 0] * along[:, 1] - a[:, 1] * along[:, 0]) / cross
        s = (a[:, 0] * d[..., 1] - a[:, 1] * d[..., 0]) / cross
    met = (np.abs(cross) > 1e-12) & (s >= -1e-9) & (s <= 1 + 1e-9) & (t > 0)
    return np.where(met, t, 0.0).max(axis=1)


def _outline(region: m3.CrossSection, middle_y: float, straight: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """An outline sampled as (y, w) from the plate's free end round the closed end to the arm's: at the same w and
    along the same rays from (``middle_y``, the last w) at every station, so neighbours are joined place by place."""
    top, low = _span_at(region, straight)
    far = _reach(region, middle_y, straight[-1], angles)
    return np.concatenate([np.stack([top, straight], axis=1),
                           np.stack([middle_y + far * np.cos(angles), straight[-1] + far * np.sin(angles)], axis=1),
                           np.stack([low, straight], axis=1)[::-1]])


def _stations(centre: float, width: float, edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the outlines are taken along x, and how far the rounding draws the wall in at each."""
    count = max(_STATIONS_LEAST, math.ceil(width / _STATION_MM) + 1)
    half = width / 2
    x = np.linspace(edge - half, half - edge, count)
    turn = np.linspace(0.0, math.pi / 2, _RIM_STATIONS, endpoint=False)
    out, inset = edge * (1.0 - np.cos(turn)) - half, edge * (1.0 - np.sin(turn))
    return (centre + np.concatenate([out, x, -out[::-1]]),
            np.concatenate([inset, np.zeros(count), inset[::-1]]))


def _lofted(inner: np.ndarray, outer: np.ndarray) -> m3.Manifold:
    """The solid between two surfaces given as (station, place, xyz) grids of one shape."""
    stations, places = inner.shape[:2]
    ring = 2 * stations                                   # round the wall at one place: along the inside and back outside
    vertices = np.concatenate([inner, outer[::-1]]).transpose(1, 0, 2).reshape(-1, 3)
    i, u = (g.ravel() for g in np.meshgrid(np.arange(ring), np.arange(places - 1), indexing="ij"))
    j = (i + 1) % ring
    quads = [np.stack([u * ring + i, u * ring + j, (u + 1) * ring + j, (u + 1) * ring + i], axis=1)]
    k = np.arange(stations - 1)
    cap = np.stack([k + 1, k, ring - 1 - k, ring - 2 - k], axis=1)
    quads += [cap, cap[:, ::-1] + (places - 1) * ring]
    q = np.concatenate(quads)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    tri = (vertices - vertices.mean(axis=0))[faces]
    if np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) < 0:
        faces = faces[:, ::-1]
    return to_manifold(trimesh.Trimesh(vertices, faces, process=False))


def _fits(hand: CustomHand, width: float) -> tuple[int, int] | None:
    """The first and the last whole mm toward the fingers at which the palm reaches across a band ``width`` wide, in the
    stretch round the palm's centre; ``None`` for a palm shorter than the band."""
    def last(way: int) -> int:
        return next((d - 1 for d in range(1, _LOOK_MM) if hand.palm_component_slices([way * d])[0].is_empty()), _LOOK_MM)
    low, high = math.ceil(width / 2 - last(-1)), math.floor(last(1) - width / 2)
    return (low, high) if low <= high else None


def default_position(hand: CustomHand, settings: HolderSettings) -> float:
    """Where the band goes when no position is asked for: ``band_toward_fingers_mm``, or on a palm that ends before the
    band would there, as far toward the fingers as the band fits."""
    default = settings.band_toward_fingers_mm
    rim = default + settings.band_width_mm / 2
    if not hand.palm_component_slices([rim])[0].is_empty():
        return default
    fits = _fits(hand, settings.band_width_mm)
    return default if fits is None else min(default, float(fits[1]))


def way_in(hand: CustomHand, closed_end: Literal["thumb", "little_finger"], x0: float, x1: float,
           from_z: float) -> m3.Manifold:
    """The room the palm between ``x0`` and ``x1`` passes through as it slides into the band from ``from_z`` on the open
    side, and where it ends up. The thumb and the fingers are left out: they can be moved aside."""
    side = 1.0 if closed_end == "thumb" else -1.0
    count = max(1, math.ceil((x1 - x0) / _STATION_MM))
    step = (x1 - x0) / count
    starts = x0 + step * np.arange(count)
    slabs = [_inside(palm, side, 0.0, side * from_z).region().extrude(step).transform(
                [[0.0, 0.0, 1.0, float(start)], [1.0, 0.0, 0.0, 0.0], [0.0, side, 0.0, 0.0]])
             for start, palm in zip(starts, hand.palm_component_slices(starts + step / 2)) if not palm.is_empty()]
    return m3.Manifold.batch_boolean(slabs, m3.OpType.Add) if slabs else m3.Manifold()


def build_contoured_band(hand: CustomHand, closed_end: Literal["thumb", "little_finger"], toward_fingers_mm: float,
                         settings: HolderSettings) -> PlacedBand:
    """The band round ``hand``'s palm, ``toward_fingers_mm`` from the palm's centre, open on the side away from
    ``closed_end``. ``ConfigError`` when the palm does not reach across the band's whole width there, or a thumb or
    finger is joined to it over a part of that width."""
    if closed_end not in ("thumb", "little_finger"):
        raise ConfigError(f"closed end: must be 'thumb' or 'little_finger', got {closed_end!r}")
    side = 1.0 if closed_end == "thumb" else -1.0
    centre, wall, width = float(toward_fingers_mm), settings.band_thickness_mm, settings.band_width_mm
    edge = min(settings.band_edge_round_mm, _ROUND_OF_WALL * wall, _ROUND_OF_WIDTH * width)

    x, inset = _stations(centre, width, edge)
    palms = hand.palm_component_slices([*x, centre])
    if any(p.is_empty() for p in palms):
        fits = _fits(hand, width)
        raise ConfigError(NO_PALM_AT_POSITION.format(x=centre)
                          + ("" if fits is None else FITS_FROM.format(low=fits[0], high=fits[1])))
    boxes = np.array([p.bounds() for p in palms])                                   # y0, z0, y1, z1
    open_w = float((side * boxes[:, 1 if side > 0 else 3]).min())                   # the palm's edge on the open side
    *insides, middle = [_inside(p, side, settings.band_clearance_mm, open_w - 4 * wall) for p in palms]
    regions = [i.region() for i in insides]

    nearest_end = min(i.end for i in insides)
    turn_w = max(nearest_end - middle.gap / 2, (open_w + nearest_end) / 2)          # where the way round the end begins
    straight = np.linspace(open_w, turn_w, max(2, math.ceil((turn_w - open_w) / _STRAIGHT_MM) + 1))
    angles = np.linspace(0.0, math.pi, _ROUND_THE_END + 1)[1:-1]

    middle_y = float(np.median([i.end_y for i in insides]))

    surfaces = []
    for k in range(len(x)):
        left = np.sqrt(np.maximum(wall**2 - (x - x[k]) ** 2, 0.0)) - inset[k]       # the wall left at station k
        outside = m3.CrossSection.batch_boolean([_grown(regions[j], float(left[j])) for j in np.flatnonzero(left > 0)],
                                                m3.OpType.Add)
        surfaces.append([_outline(r, middle_y, straight, angles)
                         for r in (_grown(regions[k], float(inset[k])), outside)])
    flat = np.array(surfaces).transpose(1, 0, 2, 3)                                 # inside/outside, station, place, (y, w)
    if np.linalg.norm(np.diff(flat[0], axis=0), axis=2).max() > _JUMP_MM:
        raise ConfigError(TOO_SHARP.format(x=centre))
    points = np.stack([np.broadcast_to(x[None, :, None], flat.shape[:3]), flat[..., 0], side * flat[..., 1]], axis=-1)
    solid = _lofted(points[0], points[1])

    closed, rest = solid.split_by_plane((0.0, 0.0, side), nearest_end - _SPLIT_OF_WALL * wall)
    # the inside reaches past that plane at every station, so what is left is two pieces: the plate and the arm
    pieces = sorted(rest.decompose(), key=lambda p: p.bounding_box()[1] + p.bounding_box()[4])
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1 or len(pieces) != 2 or closed.is_empty():
        raise ConfigError(TOO_SHARP.format(x=centre))
    arm, plate = pieces

    palm = boxes[-1]
    fit = BandFit(gap_mm=middle.gap, palm_thickness_mm=float(palm[2] - palm[0]), inner_length_mm=middle.end - open_w,
                  palm_breadth_mm=float(palm[3] - palm[1]), overlap_mm=depth_into(hand.solid, solid),
                  thinnest_mm=_thinnest(solid))
    return PlacedBand(solid, {"plate": plate, "closed_end": closed, "arm": arm}, fit,
                      BandPlacement(scale=1.0, closed_end=closed_end, toward_fingers_mm=centre))
