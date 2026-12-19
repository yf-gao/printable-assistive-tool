"""Checks at the pose: measuring a built holder, and the refusals and warnings that follow (design section 5.7).

Every sentence here is used exactly as written. Shapes are in the right-arm palm frame, in millimetres.

How the checks measure:

- **Screw.** How deep a knob room reaches into what it meets (the hand's keep-out or the band): the greatest
  distance to that solid's surface over the surface of their common part, sampled.
- **Band.** Where the way in, the knob room or the threaded hole cut the band: the faces the cut leaves on the band
  (found by the cut's original id in ``manifold3d``) are sampled, and the band's material is measured inward from
  each with ``thickness``. The figure is the 5th percentile, because single rays at sharp edges read too thin
  (plan decision 8).
- **Pocket wall.** Up to 600 points on the way in's surface within the pocket's length, leaving out those within
  1 mm of the mouth plane and within ``screw_diameter_mm / 2 + 1`` of the screw's axis. The holder's material is
  measured along each point's outward normal; a point with no material just outside it has a wall of 0. A wall is
  thin below ``wall_mm`` less ``WALL_TOLERANCE_MM`` (the growing sphere's facets fall short of the wall by up to
  0.02 mm), and it counts when the thin spot's exit point lies within ``skin_clearance_mm + 0.5`` of the hand.
- **Bridge.** Slices of the holder perpendicular to the line from the block's centroid to the footprint's centre,
  at most 1 mm apart, over the stretch where a slice meets neither the block nor the band. An empty stretch passes.
- **Bridge in the hand.** Within the footprint the bridge is not kept off the hand, so the holder less the band is
  measured into the model hand (``band.model_hand``) with ``depth_into``; it may go as deep as the band's own overlap
  (``BandFit.overlap_mm``) plus ``WALL_TOLERANCE_MM``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from easybite.holder.band import BandFit
from easybite.holder.solid import surface_points, thickness, to_trimesh
from easybite.holder.strap import STRAP_TOO_NARROW

# Refusals, in the order they are checked.
SCREW_UNREACHABLE = ("The screw cannot be reached: on both sides of the handle the knob's room meets {what} "
                     "(by {mm:.1f} mm on the nearer side).")
BAND_CUT_IN_TWO = "The utensil passes through the clip's band: it would cut the band in two."
BAND_TOO_THIN = ("The utensil passes through the clip's band: the band is left {t:.1f} mm thick where {wall:g} mm "
                 "is needed.")
NO_ROOM_FOR_POCKET = ("No room for the pocket between the utensil and the hand: its wall is {t:.1f} mm thick there, "
                      "where {wall:g} mm is needed.")
NOT_ONE_PIECE = "No solid path from the clip to the pocket: the pocket and the band do not meet."
BRIDGE_TOO_NARROW = ("No solid path from the clip to the pocket: the bridge is {a:.0f} mm² at its narrowest, where "
                     "{min:g} mm² is needed.")
BRIDGE_IN_HAND = "The bridge goes {d:.1f} mm into the model hand, deeper than the band's own overlap ({o:.1f} mm)."
NOT_CLOSED = ("Error: the holder is not one closed solid ({detail}). This is a fault in easybite, not a property of "
              "the pose.")

# Warnings, in the order they are given.
BAND_THIN = "The band is {t:.1f} mm thick in places after scaling; {wall:g} mm is the minimum wall."
BAND_OVERLAPS = ("The band overlaps the model hand by {o:.1f} mm: a real clip would spring open by about that much. "
                 "Raising the scale factor removes it.")
ON_THE_ARM = ("The pocket is fused to the clip's springy arm: the clip will open less easily, and a strap is "
              "recommended.")
ON_THE_ARM_MOVES = (" The utensil may sit up to {o:.1f} mm from the scored pose, because the arm springs open by that "
                    "much on the hand.")
LONG_BRIDGE = "The handle seat is {d:.0f} mm from the band: a long bridge twists the clip harder on the hand."
SCREW_TOWARD_HAND = "The screw is on the handle's side toward the hand, because there was no room on the other side."

POCKET_SAMPLES = 600
BAND_CUT_SAMPLES = 400
WALL_TOLERANCE_MM = 0.05            # walls this much under wall_mm still pass: the facets of the growing sphere
_MOUTH_MARGIN_MM = 1.0
_AXIS_MARGIN_MM = 1.0
NEAR_HAND_MM = 0.5                  # a thin spot counts when it ends within skin_clearance_mm + this of the hand
_PIECE_MM3 = 1e-3                   # pieces smaller than this are numerical dust, not pieces
_INSIDE_MM = 0.01                   # how far past a surface point material is looked for
_PERCENTILE = 5.0
_SLICE_MM = 1.0
_DEPTH_SAMPLES = 20_000
DEPTH_POINTS = 2000


def warnings(fit: BandFit, wall_mm: float, warn_overlap_mm: float, warn_bridge_mm: float,
             band_to_seat_mm: float | None, attaches_to: tuple[str, ...], screw_side: str | None,
             strap_narrow_mm: float | None = None) -> tuple[str, ...]:
    """The warnings for a holder, in order, from whichever of its numbers exist."""
    out = []
    if fit.thinnest_mm < wall_mm:
        out.append(BAND_THIN.format(t=fit.thinnest_mm, wall=wall_mm))
    if fit.overlap_mm > warn_overlap_mm:
        out.append(BAND_OVERLAPS.format(o=fit.overlap_mm))
    if "arm" in attaches_to:
        out.append(ON_THE_ARM + (ON_THE_ARM_MOVES.format(o=fit.overlap_mm) if fit.overlap_mm > 0 else ""))
    if band_to_seat_mm is not None and band_to_seat_mm > warn_bridge_mm:
        out.append(LONG_BRIDGE.format(d=band_to_seat_mm))
    if screw_side == "toward the hand":
        out.append(SCREW_TOWARD_HAND)
    if strap_narrow_mm is not None:
        out.append(STRAP_TOO_NARROW.format(w=strap_narrow_mm))
    return tuple(out)


def depth_into(obstacle: m3.Manifold, solid: m3.Manifold) -> float:
    """How deep ``solid`` reaches into ``obstacle``: the greatest distance to the obstacle's surface over the surface
    of their common part (its vertices and ``DEPTH_POINTS`` points sampled on it). 0 when they do not meet."""
    common = obstacle ^ solid
    if common.volume() <= _PIECE_MM3:
        return 0.0
    points = np.vstack([np.asarray(to_trimesh(common).vertices), surface_points(common, DEPTH_POINTS)[0]])
    mesh = to_trimesh(obstacle)
    # The nearest of many surface samples is never nearer than the surface: an upper bound that orders the points,
    # so the exact distance (to every triangle) is only worked out until no point can beat it.
    samples, _ = trimesh.sample.sample_surface(mesh, _DEPTH_SAMPLES, seed=0)
    bound, _ = cKDTree(np.vstack([samples, mesh.vertices])).query(points)
    triangles = mesh.triangles
    depth = 0.0
    for i in np.argsort(-bound):
        if bound[i] <= depth:
            break
        nearest = trimesh.triangles.closest_point(triangles, np.broadcast_to(points[i], (len(triangles), 3)))
        depth = max(depth, float(np.linalg.norm(nearest - points[i], axis=1).min()))
    return depth


def _inside(solid: m3.Manifold, points: np.ndarray) -> np.ndarray:
    return np.asarray(solid.winding_number(np.asarray(points, dtype=float).reshape(-1, 3))) != 0


def _wall(solid: m3.Manifold, points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """``thickness`` of ``solid`` from each point along its direction, 0 where no material lies just past it."""
    t = thickness(solid, points, directions)
    t[~_inside(solid, points + _INSIDE_MM * directions)] = 0.0
    return t


@dataclass(frozen=True)
class BandCut:
    """What the way in, knob room and hole leave of the band."""

    in_two: bool
    thinnest_mm: float | None       # 5th percentile at the cut faces; None when nothing is cut


def band_cut(band: m3.Manifold, cut: m3.Manifold) -> BandCut:
    """Whether ``cut`` leaves ``band`` in more pieces than it was, and how thick the band is left at the cut."""
    if (band ^ cut).volume() <= _PIECE_MM3:
        return BandCut(False, None)
    cut = cut.as_original()
    left = band - cut

    def pieces(solid: m3.Manifold) -> int:
        return sum(1 for p in solid.decompose() if p.volume() > _PIECE_MM3)

    if pieces(left) > pieces(band):
        return BandCut(True, None)
    mesh = left.to_mesh()
    run_index, run_id = np.asarray(mesh.run_index), np.asarray(mesh.run_original_id)
    faces = np.concatenate([np.arange(run_index[r] // 3, run_index[r + 1] // 3)
                            for r in range(len(run_id)) if run_id[r] == cut.original_id()] or [np.zeros(0, int)])
    if len(faces) == 0:
        return BandCut(False, None)
    faces_mesh = trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)[faces],
                                 process=False)
    points, face = trimesh.sample.sample_surface(faces_mesh, BAND_CUT_SAMPLES, seed=0)
    normals = np.asarray(faces_mesh.face_normals)[face]
    t = _wall(left, np.asarray(points), -normals)
    t = t[np.isfinite(t)]
    return BandCut(False, float(np.percentile(t, _PERCENTILE)) if len(t) else 0.0)


def pocket_wall(solid: m3.Manifold, way_in: m3.Manifold, T: np.ndarray, mouth_x: float,
                screw_point: np.ndarray, screw_axis: np.ndarray, screw_diameter_mm: float, wall_mm: float,
                near_hand: Callable[[], m3.Manifold]) -> float | None:
    """The thinnest pocket wall whose thin spot ends near the hand, or None if there is none.

    ``way_in``, ``screw_point`` and ``screw_axis`` are in the utensil frame (mm), ``T`` places it in the palm frame
    and ``solid`` (the holder for the right arm before its thread is cut) is there. ``near_hand()`` gives the hand
    grown by ``skin_clearance_mm + 0.5``; it is only called when a wall is thin.
    """
    # the way in starts at the free end; it is cut short of the mouth here, and the cut's cap is left out below
    inner = way_in.trim_by_plane((-1.0, 0.0, 0.0), -(mouth_x - _MOUTH_MARGIN_MM))
    if inner.is_empty():
        return None
    mesh = to_trimesh(inner)
    points, face = trimesh.sample.sample_surface(mesh, POCKET_SAMPLES, seed=0)
    normals = np.asarray(mesh.face_normals)[face]
    axis = np.asarray(screw_axis, dtype=float) / np.linalg.norm(screw_axis)
    offset = points - np.asarray(screw_point, dtype=float)
    from_axis = np.linalg.norm(offset - np.outer(offset @ axis, axis), axis=1)
    keep = (points[:, 0] < mouth_x - _MOUTH_MARGIN_MM - 1e-6) & (from_axis > screw_diameter_mm / 2 + _AXIS_MARGIN_MM)
    if not keep.any():
        return None
    points = points[keep] @ T[:3, :3].T + T[:3, 3]
    normals = normals[keep] @ T[:3, :3].T
    t = _wall(solid, points, normals)
    thin = t < wall_mm - WALL_TOLERANCE_MM
    if not thin.any():
        return None
    exits = points[thin] + t[thin, None] * normals[thin]
    near = _inside(near_hand(), exits)
    return float(t[thin][near].min()) if near.any() else None


def bridge_narrowest(solid: m3.Manifold, block: m3.Manifold, band: m3.Manifold, centroid: np.ndarray,
                     footprint_centre: np.ndarray) -> float | None:
    """The smallest cross-section (mm²) of ``solid`` between the block and the band, or None when no plane
    perpendicular to the line from ``centroid`` to ``footprint_centre`` lies between them."""
    line = np.asarray(footprint_centre, dtype=float) - np.asarray(centroid, dtype=float)
    length = float(np.linalg.norm(line))
    if length < 1e-9:
        return None
    d = line / length

    def along(s: m3.Manifold) -> np.ndarray:
        return np.asarray(s.to_mesh().vert_properties, dtype=float)[:, :3] @ d

    start, end = float(along(block).max()), float(along(band).min())
    if start >= end:
        return None
    # A rotation taking d to +z, so each plane is a height to slice at.
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    R = np.zeros((3, 4))
    R[:, :3] = np.vstack([u, v, d])
    turned = solid.transform(R)
    count = max(1, math.ceil((end - start) / _SLICE_MM))
    heights = start + (np.arange(count) + 0.5) * (end - start) / count
    return float(min(turned.slice(float(h)).area() for h in heights))
