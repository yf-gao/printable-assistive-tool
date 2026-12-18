"""The clip's band placed on the model hand: its fit numbers, the prefilled scale factor and the keep-out solid.

Everything here is in millimetres in the palm frame of ``docs/palm-frame.md`` (right arm).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Literal

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from easybite.hand import hand_mesh
from easybite.holder.clip import Clip
from easybite.holder.settings import HolderSettings
from easybite.holder.solid import surface_points, thickness, to_manifold, to_trimesh
from easybite.model import SimModel
from easybite.values import ConfigError, mm

_SPHERE_SEGMENTS = 32
_THIN_SAMPLES = 1000                 # surface points for the thinnest-wall figure
_THIN_PERCENTILE = 5.0               # single rays at sharp edges read too thin: take the 5th percentile
_RAY_START_MM = 1e-3                 # rays start this far off a face, into the gap


@dataclass(frozen=True)
class BandPlacement:
    scale: float
    closed_end: Literal["thumb", "little_finger"] = "thumb"
    toward_fingers_mm: float = 25.0


@dataclass(frozen=True)
class BandFit:
    gap_mm: float                    # plate's inner face to the arm, at the band's centre
    palm_thickness_mm: float
    inner_length_mm: float           # inside of the closed end to the plate's far end
    palm_breadth_mm: float
    overlap_mm: float                # deepest band vertex inside the model hand; 0 if none
    thinnest_mm: float               # 5th percentile of the band's thickness


@dataclass(frozen=True, eq=False)
class PlacedBand:
    solid: m3.Manifold
    parts: dict[str, m3.Manifold]
    fit: BandFit
    placement: BandPlacement


def prefill_scale(clip: Clip, hand_length_m: float) -> float:
    """The scale factor that makes the clip suit a hand of this length, rounded to 0.01."""
    return round(mm(hand_length_m) / clip.hand_length_mm, 2)


def check_scale(scale: object, settings: HolderSettings) -> float:
    """``scale`` as a float, refused with a ``ConfigError`` unless it is a finite number within the settings' bounds."""
    lo, hi = settings.scale_min, settings.scale_max
    if (isinstance(scale, bool) or not isinstance(scale, numbers.Real) or not math.isfinite(scale)
            or not lo <= scale <= hi):
        raise ConfigError(f"scale factor: must be a number from {lo:g} to {hi:g}, got {scale!r}")
    return float(scale)


def _ball(centre: np.ndarray, radius: float) -> m3.Manifold:
    return m3.Manifold.sphere(radius, _SPHERE_SEGMENTS).translate(tuple(float(c) for c in centre))


def _capsule(p0: np.ndarray, p1: np.ndarray, radius: float) -> m3.Manifold:
    return m3.Manifold.batch_hull([_ball(p0, radius), _ball(p1, radius)])


def keep_out(sim: SimModel, grown_mm: float) -> m3.Manifold:
    """The hand and forearm at the neutral posture, every radius increased by ``grown_mm``, as one solid."""
    pieces = []
    hand = sim.hand
    radius = mm(hand.palm_sphere_radius) + grown_mm
    pieces.append(m3.Manifold.batch_hull([_ball(np.asarray(c) * 1000.0, radius) for c in hand.palm_spheres]))
    for c in hand.capsules:
        pieces.append(_capsule(np.asarray(c.p0) * 1000.0, np.asarray(c.p1) * 1000.0, mm(c.radius) + grown_mm))

    frame = sim.frame(sim.neutral_q())
    origin, axes = sim.palm_pose(frame)
    for geom in sim.visual_geoms():
        if not geom.name.startswith("forearm/"):
            continue
        if geom.kind != "capsule":
            raise ValueError(f"forearm geom {geom.name} is a {geom.kind}; only capsules are supported")
        pos, rot = frame[geom.name]
        radius, half = geom.size
        axis = np.asarray(rot)[:, 2] * half
        ends = [axes.T @ (np.asarray(pos) + s * axis - origin) * 1000.0 for s in (-1.0, 1.0)]
        pieces.append(_capsule(ends[0], ends[1], mm(radius) + grown_mm))
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


def _first_hit(solid: m3.Manifold, start: np.ndarray, direction: np.ndarray, reach: float = 1000.0) -> np.ndarray | None:
    hits = solid.ray_cast(tuple(start), tuple(start + direction * reach))
    return np.asarray(hits[0].position) if hits else None


def _palm_dimensions(sim: SimModel) -> tuple[float, float]:
    """The palm's thickness (y) and breadth (z), mm."""
    h = sim.hand
    extent = np.ptp(np.asarray(h.palm_spheres), axis=0) + 2 * h.palm_sphere_radius
    return mm(extent[1]), mm(extent[2])


_HAND_SAMPLES = 200_000
_PROBE = np.array([0.31, 0.52, 0.79]) / np.linalg.norm([0.31, 0.52, 0.79])    # off every mesh axis and edge


def _overlap(solid: m3.Manifold, sim: SimModel) -> float:
    """The deepest a vertex of ``solid`` lies inside the model hand (its distance to the hand's surface), or 0.

    The hand is a manifold; a vertex is inside when the first surface a ray from it meets is one it leaves. The
    depth is the exact distance to the nearest triangle (``trimesh.proximity.signed_distance`` would need ``rtree``,
    which is not a dependency).
    """
    hand_mesh_mm = hand_mesh(sim.hand)
    hand_mesh_mm = trimesh.Trimesh(np.asarray(hand_mesh_mm.vertices) * 1000.0, hand_mesh_mm.faces, process=False)
    hand = to_manifold(hand_mesh_mm)
    vertices = np.asarray(to_trimesh(solid).vertices)
    inside = []
    for v in vertices:
        hits = hand.ray_cast(tuple(v), tuple(v + _PROBE * 1000.0))
        if hits and float(np.dot(hits[0].normal, _PROBE)) > 0:
            inside.append(v)
    if not inside:
        return 0.0
    # Distance to the nearest of many surface samples is never less than the distance to the surface: an upper
    # bound, tight to the samples' spacing, that orders the candidates, so the exact (all-triangle) distance is
    # only worked out until no vertex can beat it.
    inside = np.array(inside)
    samples, _ = trimesh.sample.sample_surface(hand_mesh_mm, _HAND_SAMPLES, seed=0)
    bound, _ = cKDTree(samples).query(inside)
    triangles = hand_mesh_mm.triangles
    depth = 0.0
    for i in np.argsort(-bound):
        if bound[i] <= depth:
            break
        nearest = trimesh.triangles.closest_point(triangles, np.broadcast_to(inside[i], (len(triangles), 3)))
        depth = max(depth, float(np.linalg.norm(nearest - inside[i], axis=1).min()))
    return depth


def _thinnest(solid: m3.Manifold) -> float:
    points, normals = surface_points(solid, _THIN_SAMPLES)
    t = thickness(solid, points, -normals)
    t = t[np.isfinite(t)]
    return float(np.percentile(t, _THIN_PERCENTILE)) if len(t) else 0.0


def place_band(clip: Clip, placement: BandPlacement, sim: SimModel, settings: HolderSettings) -> PlacedBand:
    """The clip's band scaled, turned for the closed end's side and put on the palm."""
    scale = check_scale(placement.scale, settings)
    if placement.closed_end not in ("thumb", "little_finger"):
        raise ConfigError(f"closed end: must be 'thumb' or 'little_finger', got {placement.closed_end!r}")
    side = 1.0 if placement.closed_end == "thumb" else -1.0            # the closed end's side of the palm, in z
    thickness_mm, breadth_mm = _palm_dimensions(sim)

    def turned(solid: m3.Manifold) -> m3.Manifold:
        solid = solid.scale((scale, scale, scale))
        return solid if side > 0 else solid.rotate((0.0, 180.0, 0.0))

    band = turned(clip.band)
    inside = _first_hit(band, np.array([0.0, -thickness_mm / 2, 0.0]), np.array([0.0, 0.0, side]))
    if inside is None:
        raise ConfigError("the band has no closed end in its centre plane: nothing to put against the palm's edge")
    shift = (placement.toward_fingers_mm, 0.0, side * breadth_mm / 2 - inside[2])
    solid = band.translate(shift)
    parts = {name: turned(p).translate(shift) for name, p in clip.parts.items()}

    centre = np.array([placement.toward_fingers_mm, -_RAY_START_MM, shift[2]])
    arm = _first_hit(solid, centre, np.array([0.0, -1.0, 0.0]))
    gap = math.inf if arm is None else float(-arm[1])
    plate = parts["plate"].bounding_box()
    far_end = plate[2] if side > 0 else plate[5]                        # the plate's end away from the closed end
    fit = BandFit(gap_mm=gap, palm_thickness_mm=thickness_mm, inner_length_mm=float(breadth_mm / 2 - side * far_end),
                  palm_breadth_mm=breadth_mm, overlap_mm=_overlap(solid, sim), thinnest_mm=_thinnest(solid))
    return PlacedBand(solid, parts, fit, placement)
