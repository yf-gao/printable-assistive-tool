"""The pocket that holds the utensil's handle, and the utensil's way in, in the utensil's own frame (mm).

**The way in** is the space the utensil passes through as it slides into the
pocket free end first: the utensil cut into slabs 2 mm long along its handle,
each slab's convex hull grown by the clearance and swept outward (toward +x)
by the pocket's length and 10 mm more, all unioned, then shifted by the
clearance toward the screw. The wall opposite the screw therefore sits on the
handle's face; the screw side has twice the clearance and the edges have the
clearance (plan decision 2). It is cut off at the handle's free end, so the
pocket's closed end is an exact stop that puts the handle seat where the pose
says. It is removed from the whole holder, so the pocket never narrows toward
its mouth (plan decision 3).

**The block** is the way in within the pocket's length (from the handle's free
end to ``depth_beyond_seat_mm`` past the seat), grown by the wall thickness.
Growing it by the wall also carries it ``wall_mm`` past the free end, which is
kept as the closed end, ``wall_mm`` thick; past the mouth it is cut off.

Both are unions of convex pieces, and each piece is grown as the convex hull
of its vertices summed with a sphere's (or a capsule's), which is the
Minkowski sum of two convex shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3
import numpy as np
import trimesh

from easybite.holder.settings import HolderSettings
from easybite.holder.solid import closed_solid
from easybite.utensil import Utensil
from easybite.values import ConfigError

_SLAB_MM = 2.0                  # the utensil is cut into slabs this long along the handle
_SWEEP_BEYOND_MM = 10.0         # each slab is swept this much further than the pocket's length
_WORKING_END_MARGIN_MM = 20.0   # the pocket's mouth must stop this far short of the working end
# The growing spheres' segments around. Their vertices include the six on the axes, so growth along the utensil
# frame's axes is exact; elsewhere it falls short by r·(1 - cos(180°/segments)): 0.006 mm and 0.02 mm by default.
_CLEARANCE_SEGMENTS = 16
_WALL_SEGMENTS = 24
_ROUND_RATIO = 1.01             # second moments within this ratio of each other: a round section, no wide side
_X = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True, eq=False)
class Pocket:
    """The pocket in the utensil frame, in millimetres."""

    block: m3.Manifold          # the way in, within the pocket's length, grown by wall_mm; closed at the free end
    way_in: m3.Manifold         # the whole utensil swept outward, grown and shifted (plan decision 2); x >= free_end_x
    axes: np.ndarray            # 3x3 columns: along the handle, across its width, through its thickness
    side: int                   # +1 or -1: the screw presses from +side·axes[:, 2]
    pressed_point: np.ndarray   # (3,) on the handle's face on the screw's side, at the seat's x
    free_end_x: float
    mouth_x: float


def _handle_solid(utensil: Utensil) -> m3.Manifold:
    """The utensil as one closed solid, in millimetres."""
    return closed_solid(trimesh.Trimesh(np.asarray(utensil.mesh.vertices) * 1000.0, utensil.mesh.faces, process=False))


def _seat_section(solid: m3.Manifold) -> tuple[np.ndarray, np.ndarray]:
    """The centroid (y, z) of the solid's cross-section at x = 0, and the handle axes from its second moments."""
    # Turned so that x becomes the slicing height: (x, y, z) -> (y, z, x).
    turned = solid.transform(np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]))
    polygons = [np.asarray(p, dtype=float) for p in turned.slice(0.0).to_polygons()]
    area = cu = cv = iuu = ivv = iuv = 0.0
    for p in polygons:
        u, v = p[:, 0], p[:, 1]
        un, vn = np.roll(u, -1), np.roll(v, -1)
        a = u * vn - un * v
        area += a.sum() / 2
        cu += ((u + un) * a).sum() / 6
        cv += ((v + vn) * a).sum() / 6
        iuu += ((u * u + u * un + un * un) * a).sum() / 12
        ivv += ((v * v + v * vn + vn * vn) * a).sum() / 12
        iuv += ((u * vn + 2 * u * v + 2 * un * vn + un * v) * a).sum() / 24
    if abs(area) < 1e-6:
        raise ConfigError("handle_seat: the utensil has no cross-section across its handle at the handle seat; "
                          "put handle_seat on the handle")
    cu, cv = cu / area, cv / area
    moments = np.array([[iuu - area * cu * cu, iuv - area * cu * cv],
                        [iuv - area * cu * cv, ivv - area * cv * cv]]) * np.sign(area)
    values, vectors = np.linalg.eigh(moments)                 # ascending: the thickness first, the width last
    if values[1] <= values[0] * _ROUND_RATIO:                 # round: no wide side, keep the utensil frame's
        thick = np.array([0.0, 1.0])
    else:
        thick = vectors[:, 0]
        if thick[1] < 0 or (abs(thick[1]) < 1e-12 and thick[0] < 0):   # toward the utensil's up side
            thick = -thick
    z = np.array([0.0, thick[0], thick[1]])
    axes = np.column_stack([_X, np.cross(z, _X), z])
    return np.array([cu, cv]), axes


def handle_axes(utensil: Utensil) -> np.ndarray:
    """The handle's axes as columns: along the handle (the utensil frame's x), across its width, through its thickness.

    The last two are the principal axes of the handle's cross-section at the seat, wide first; the thickness axis
    points to the utensil's up side.
    """
    return _seat_section(_handle_solid(utensil))[1]


def _vertices(solid: m3.Manifold) -> np.ndarray:
    return np.asarray(solid.to_mesh().vert_properties, dtype=float)[:, :3]


def _grown(points: np.ndarray, ball: np.ndarray) -> m3.Manifold:
    """The convex hull of ``points`` summed with ``ball`` (the Minkowski sum of their hulls)."""
    return m3.Manifold.hull_points((points[:, None, :] + ball[None, :, :]).reshape(-1, 3))


def _slabs(solid: m3.Manifold, start: float, step: float) -> list[m3.Manifold]:
    """``solid`` cut across x every ``step`` from ``start`` on, the pieces in order."""
    end = solid.bounding_box()[3]
    slabs, rest, cut = [], solid, start + step
    while cut < end:
        rest, below = rest.split_by_plane(_X, cut)
        if not below.is_empty():
            slabs.append(below)
        cut += step
    if not rest.is_empty():
        slabs.append(rest)
    return slabs


def _pressed_point(solid: m3.Manifold, centre: np.ndarray, toward: np.ndarray) -> np.ndarray:
    """Where a line through ``centre`` along ``toward`` first meets the solid, coming from far out on that side."""
    lo, hi = np.array(solid.bounding_box()[:3]), np.array(solid.bounding_box()[3:])
    reach = float(np.linalg.norm(hi - lo)) + 1.0
    start = centre + toward * reach
    hits = [np.asarray(h.position, dtype=float) for h in solid.ray_cast(start, centre - toward * reach)
            if float(np.dot(h.normal, toward)) > 0]           # entering, coming against ``toward``
    if not hits:
        raise ConfigError("handle_seat: the handle's face at the handle seat cannot be found")
    return min(hits, key=lambda p: float(np.linalg.norm(p - start)))


def build_pocket(utensil: Utensil, side: int, settings: HolderSettings) -> Pocket:
    """The pocket for ``utensil``, the screw pressing from ``side`` (+1 or -1) along the handle's thickness axis.

    Refused with ``ConfigError`` when the pocket's mouth would reach within 20 mm of the working end.
    """
    if side not in (1, -1):
        raise ValueError(f"side must be +1 or -1, not {side!r}")
    solid = _handle_solid(utensil)
    free_end_x = float(solid.bounding_box()[0])
    mouth_x = float(settings.depth_beyond_seat_mm)
    working_x = float(utensil.working_point[0]) * 1000.0
    if mouth_x > working_x - _WORKING_END_MARGIN_MM:
        seat_from_free_end = -free_end_x
        raise ConfigError(f"the pocket would reach the {'bowl' if utensil.kind == 'spoon' else 'tines'}: the handle "
                          f"seat is {seat_from_free_end:.0f} mm from the handle's free end and the pocket runs "
                          f"holder.depth_beyond_seat_mm ({mouth_x:g} mm) past the seat. Put handle_seat nearer the "
                          "handle's free end, or lower holder.depth_beyond_seat_mm.")
    centre, axes = _seat_section(solid)
    thick = axes[:, 2]
    shift = settings.clearance_mm * side * thick

    sweep = (mouth_x - free_end_x) + _SWEEP_BEYOND_MM
    clearance_ball = _vertices(m3.Manifold.sphere(settings.clearance_mm, _CLEARANCE_SEGMENTS))
    capsule = np.vstack([clearance_ball, clearance_ball + _X * sweep])
    wall_ball = _vertices(m3.Manifold.sphere(settings.wall_mm, _WALL_SEGMENTS))

    way_pieces, wall_pieces = [], []
    for slab in _slabs(solid, free_end_x, _SLAB_MM):
        # Cut off at the handle's free end, so the pocket's closed end is an exact stop there.
        piece = _grown(_vertices(slab.hull()), capsule).translate(shift).trim_by_plane(_X, free_end_x)
        way_pieces.append(piece)
        inner = piece.trim_by_plane(-_X, -mouth_x)                                  # within the pocket's length
        if not inner.is_empty():
            wall_pieces.append(_grown(_vertices(inner), wall_ball))
    way_in = m3.Manifold.batch_boolean(way_pieces, m3.OpType.Add)
    block = m3.Manifold.batch_boolean(wall_pieces, m3.OpType.Add).trim_by_plane(-_X, -mouth_x)

    pressed = _pressed_point(solid, np.array([0.0, centre[0], centre[1]]), side * thick)
    axes.setflags(write=False)
    pressed.setflags(write=False)
    return Pocket(block=block, way_in=way_in, axes=axes, side=side, pressed_point=pressed,
                  free_end_x=free_end_x, mouth_x=mouth_x)
