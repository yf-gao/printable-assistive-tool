"""The clip's band placed on the hand: its fit numbers, the prefilled scale factor and the keep-out solid.

The hand is level 1's model hand, or an uploaded one (``hand_mesh.CustomHand``) where ``custom_hand`` is given.
Everything here is in millimetres in the palm frame of ``docs/palm-frame.md`` (right arm).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from easybite.hand import hand_mesh, palm_mesh
from easybite.holder.clip import Clip
from easybite.holder.settings import HolderSettings
from easybite.holder.solid import surface_points, thickness, to_manifold, to_trimesh
from easybite.model import SimModel
from easybite.values import ConfigError, load_defaults, mm, number

if TYPE_CHECKING:
    from easybite.holder.hand_mesh import CustomHand

NO_PALM_AT_POSITION = ("No continuous palm cross-section at {x:.0f} mm toward the fingers; move the band position onto "
                       "the palm.")

_SPHERE_SEGMENTS = 32
_THIN_SAMPLES = 1000                 # surface points for the thinnest-wall figure
_THIN_PERCENTILE = 5.0               # single rays at sharp edges read too thin: take the 5th percentile
_RAY_START_MM = 1e-3                 # rays start this far off a face, into the gap


def _band_position_default() -> float:
    """The band's default position toward the fingers (mm): the ``[holder] band_toward_fingers_mm`` setting."""
    return float(load_defaults()["holder"]["band_toward_fingers_mm"].value)


@dataclass(frozen=True)
class BandPlacement:
    scale: float
    closed_end: Literal["thumb", "little_finger"] = "thumb"
    toward_fingers_mm: float = field(default_factory=_band_position_default)


@dataclass(frozen=True)
class BandFit:
    gap_mm: float                    # plate's inner face to the arm, at the band's centre
    palm_thickness_mm: float
    inner_length_mm: float           # inside of the closed end to the plate's far end
    palm_breadth_mm: float
    overlap_mm: float                # deepest band vertex inside the hand; 0 if none
    thinnest_mm: float               # 5th percentile of the band's thickness


@dataclass(frozen=True, eq=False)
class PlacedBand:
    solid: m3.Manifold
    parts: dict[str, m3.Manifold]
    fit: BandFit
    placement: BandPlacement


def prefill_scale(clip: Clip, hand_length_m: float, custom_hand: CustomHand | None = None) -> float:
    """The scale factor that makes the clip suit a hand of this length, rounded to 0.01.

    An uploaded hand is measured by its palm's breadth instead, against the palm of the model hand the clip suits.
    """
    if custom_hand is None:
        return round(mm(hand_length_m) / clip.hand_length_mm, 2)
    share = number(load_defaults(), "hand", "palm_breadth", least="positive")
    return round(custom_hand.palm_breadth_mm / (share * clip.hand_length_mm), 2)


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


def keep_out(sim: SimModel, grown_mm: float, custom_hand: CustomHand | None = None) -> m3.Manifold:
    """The hand and forearm at the neutral posture, every radius increased by ``grown_mm``, as one solid."""
    if custom_hand is not None:
        return custom_hand.keep_out(grown_mm, sim)
    pieces = []
    hand = sim.hand
    radius = mm(hand.palm_sphere_radius) + grown_mm
    pieces.append(m3.Manifold.batch_hull([_ball(np.asarray(c) * 1000.0, radius) for c in hand.palm_spheres]))
    for c in hand.capsules:
        pieces.append(_capsule(np.asarray(c.p0) * 1000.0, np.asarray(c.p1) * 1000.0, mm(c.radius) + grown_mm))

    pieces += forearm_capsules(sim, grown_mm)
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


def forearm_capsules(sim: SimModel, grown_mm: float) -> list[m3.Manifold]:
    """The model's forearm at the neutral posture, every radius increased by ``grown_mm``, a solid for each part."""
    pieces = []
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
    return pieces


def _first_hit(solid: m3.Manifold, start: np.ndarray, direction: np.ndarray, reach: float = 1000.0) -> np.ndarray | None:
    hits = solid.ray_cast(tuple(start), tuple(start + direction * reach))
    return np.asarray(hits[0].position) if hits else None


def _palm_dimensions(sim: SimModel) -> tuple[float, float]:
    """The palm's thickness (y) and breadth (z), mm."""
    h = sim.hand
    extent = np.ptp(np.asarray(h.palm_spheres), axis=0) + 2 * h.palm_sphere_radius
    return mm(extent[1]), mm(extent[2])


_BODY_SAMPLES = 20_000
_DEPTH_POINTS = 2000
_PIECE_MM3 = 1e-3                    # intersections smaller than this are numerical dust, not overlap
_TOUCH_MM = 0.05                     # the closed end may overlap the palm by this much, and is moved by this precision
_CLOSED_END_REACH_MM = 30.0          # least bound on how far the closed end may be moved off the palm's edge
_PALM_STEP_MM = 1.0                  # an uploaded palm's outlines are taken at most this far apart, and followed so loosely


class _Body:
    """A closed mesh (mm) that solids can be measured into: the greatest depth of their intersection."""

    def __init__(self, mesh_mm: trimesh.Trimesh, manifold: m3.Manifold | None = None) -> None:
        self.mesh = mesh_mm
        self.manifold = to_manifold(mesh_mm) if manifold is None else manifold
        # Distance to the triangle holding the nearest surface sample is never less than the exact distance to the
        # mesh (and is exact on flat faces): a tight upper bound that orders the candidates so the all-nearby-triangle
        # check stops after a handful of points.
        samples, self._sample_faces = trimesh.sample.sample_surface(mesh_mm, _BODY_SAMPLES, seed=0)
        self.samples = cKDTree(samples)
        self._triangles = mesh_mm.triangles
        self._centers = self._triangles.mean(axis=1)
        self._radii = np.linalg.norm(self._triangles - self._centers[:, None, :], axis=2).max(axis=1)

    def depth(self, solid: m3.Manifold) -> float:
        """How deep ``solid`` reaches into this body: the greatest distance to the body's surface over the surface
        of their common part (its vertices and ``_DEPTH_POINTS`` points sampled on it), or 0 when they do not meet.
        """
        common = self.manifold ^ solid
        if common.volume() <= _PIECE_MM3:
            return 0.0
        points = np.vstack([np.asarray(to_trimesh(common).vertices), surface_points(common, _DEPTH_POINTS)[0]])
        _, idx = self.samples.query(points)
        nearest_on_tri = trimesh.triangles.closest_point(self._triangles[self._sample_faces[idx]], points)
        bound = np.linalg.norm(nearest_on_tri - points, axis=1)
        depth = 0.0
        for i in np.argsort(-bound):
            if bound[i] <= depth + 1e-9:
                break
            p = points[i]
            near = np.linalg.norm(self._centers - p, axis=1) <= bound[i] + self._radii + 1e-9
            local = self._triangles[near]
            nearest = trimesh.triangles.closest_point(local, np.broadcast_to(p, (len(local), 3)))
            depth = max(depth, float(np.linalg.norm(nearest - p, axis=1).min()))
        return depth


def _mm_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(mesh.vertices) * 1000.0, mesh.faces, process=False)


def model_hand(sim: SimModel, custom_hand: CustomHand | None = None) -> m3.Manifold:
    """The model hand (``hand.hand_mesh``), or the uploaded one, as one solid, palm frame, mm: what the band's overlap
    is measured into."""
    return to_manifold(_mm_mesh(hand_mesh(sim.hand))) if custom_hand is None else custom_hand.solid


def _overlap(solid: m3.Manifold, sim: SimModel) -> float:
    """The deepest a vertex of ``solid`` lies inside the model hand, mm, or 0."""
    return _Body(_mm_mesh(hand_mesh(sim.hand))).depth(solid)


@dataclass(frozen=True, eq=False)
class _Palm:
    """The palm a clip's band is put on: its sizes and edges where the band's centre goes, and its shape there."""

    thickness_mm: float
    breadth_mm: float
    top: float                       # y the plate's inner face rests on
    edge: float                      # z of the palm's edge on the closed end's side
    body: _Body                      # the palm without fingers or thumb, along the band's width


def _model_palm(sim: SimModel, side: float) -> _Palm:
    thickness_mm, breadth_mm = _palm_dimensions(sim)
    return _Palm(thickness_mm, breadth_mm, 0.0, side * breadth_mm / 2, _Body(_mm_mesh(palm_mesh(sim.hand))))


def _uploaded_palm(hand: CustomHand, side: float, centre: float, x0: float, x1: float) -> _Palm:
    """The uploaded hand's own palm from ``x0`` to ``x1``: the hand within the palm's outlines, so without a thumb
    beside it. A flat plate rests on the highest skin under it, not in the palm's hollow."""
    middle = hand.palm_component_slices([centre])[0]
    if middle.is_empty():
        raise ConfigError(NO_PALM_AT_POSITION.format(x=centre))
    count = max(1, math.ceil((x1 - x0) / _PALM_STEP_MM))
    step = (x1 - x0) / count
    starts = x0 + step * np.arange(count)
    slabs, tops = [], [middle.bounds()[2]]
    for start, outline in zip(starts, hand.palm_component_slices(starts + step / 2)):
        if outline.is_empty():
            continue
        tops.append(outline.bounds()[2])
        slab = m3.Manifold.extrude(outline.offset(_PALM_STEP_MM, m3.JoinType.Round, 2.0, _SPHERE_SEGMENTS), step)
        slabs.append(slab.transform([[0.0, 0.0, 1.0, float(start)], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
    body = hand.solid ^ m3.Manifold.batch_boolean(slabs, m3.OpType.Add)
    y0, z0, y1, z1 = middle.bounds()
    return _Palm(y1 - y0, z1 - z0, max(tops), z1 if side > 0 else z0, _Body(to_trimesh(body), body))


def _clear_of_palm(closed_end: m3.Manifold, side: float, palm: _Body) -> float:
    """How far (mm, along ``side`` in z) the closed end must move off the palm's edge to overlap the palm slab by
    no more than ``_TOUCH_MM``: 0 if it already does, else the smallest such shift, found by bisection to ``_TOUCH_MM``.
    """

    def depth(shift: float) -> float:
        return palm.depth(closed_end.translate((0.0, 0.0, side * shift)))

    if depth(0.0) <= _TOUCH_MM:
        return 0.0
    low, high = 0.0, max(_CLOSED_END_REACH_MM, float(np.ptp(closed_end.bounding_box()[1::3])))
    if depth(high) > _TOUCH_MM:
        raise ConfigError("the band's closed end cannot be moved clear of the palm: it still overlaps the palm "
                          f"by more than {_TOUCH_MM:g} mm after moving it {high:g} mm off the palm's edge")
    while high - low > _TOUCH_MM:
        mid = (low + high) / 2
        low, high = (mid, high) if depth(mid) > _TOUCH_MM else (low, mid)
    return high


def _thinnest(solid: m3.Manifold) -> float:
    points, normals = surface_points(solid, _THIN_SAMPLES)
    t = thickness(solid, points, -normals)
    t = t[np.isfinite(t)]
    return float(np.percentile(t, _THIN_PERCENTILE)) if len(t) else 0.0


def place_band(clip: Clip, placement: BandPlacement, sim: SimModel, settings: HolderSettings,
               custom_hand: CustomHand | None = None) -> PlacedBand:
    """The clip's band scaled, turned for the closed end's side and put on the palm.

    The plate's inner face is on the palm skin (y = 0) and the band's centre is ``toward_fingers_mm`` along x. In z
    the inside of the closed end (found by a ray along z at half the palm thickness) first touches the palm's edge,
    at ± breadth / 2. A closed end that is round or slanted still cuts the palm's rounded corners there, so the band
    is then moved along z away from the palm (the closed end's side) by the smallest shift, found by bisection to
    0.05 mm, at which the closed end overlaps the palm slab (``palm_mesh``; not the fingers or thumb) by no more than
    0.05 mm. What overlap is left is then only where the arm or plate meets the hand, which goes to zero once the gap
    exceeds the palm's thickness.

    On an uploaded hand the plate's inner face is on the highest skin of the palm under it, the palm's edge and
    thickness are those of its own outline ``toward_fingers_mm`` along x, and the overlap is measured into the whole
    hand. ``ConfigError`` when the palm does not reach there.
    """
    scale = check_scale(placement.scale, settings)
    if placement.closed_end not in ("thumb", "little_finger"):
        raise ConfigError(f"closed end: must be 'thumb' or 'little_finger', got {placement.closed_end!r}")
    side = 1.0 if placement.closed_end == "thumb" else -1.0            # the closed end's side of the palm, in z

    def turned(solid: m3.Manifold) -> m3.Manifold:
        solid = solid.scale((scale, scale, scale))
        return solid if side > 0 else solid.rotate((0.0, 180.0, 0.0))

    band = turned(clip.band)
    if custom_hand is None:
        palm = _model_palm(sim, side)
    else:
        reach = band.bounding_box()
        palm = _uploaded_palm(custom_hand, side, placement.toward_fingers_mm, placement.toward_fingers_mm + reach[0],
                              placement.toward_fingers_mm + reach[3])
    inside = _first_hit(band, np.array([0.0, -palm.thickness_mm / 2, 0.0]), np.array([0.0, 0.0, side]))
    if inside is None:
        # At small scales the band's opening is narrower than the hand's thickness: shoot across its closed end's own
        # mid-height instead of missing below it.
        cb = turned(clip.parts["closed_end"]).bounding_box()
        inside = _first_hit(band, np.array([0.0, (cb[1] + cb[4]) / 2, 0.0]), np.array([0.0, 0.0, side]))
    if inside is None:
        raise ConfigError("the band has no closed end in its centre plane: nothing to put against the palm's edge")
    shift = (placement.toward_fingers_mm, palm.top, palm.edge - inside[2])
    parts = {name: turned(p).translate(shift) for name, p in clip.parts.items()}
    clear = _clear_of_palm(parts["closed_end"], side, palm.body)
    shift = (shift[0], shift[1], shift[2] + side * clear)
    solid = band.translate(shift)
    parts = {name: turned(p).translate(shift) for name, p in clip.parts.items()}

    centre = np.array([placement.toward_fingers_mm, palm.top - _RAY_START_MM, shift[2]])
    arm = _first_hit(solid, centre, np.array([0.0, -1.0, 0.0]))
    gap = math.inf if arm is None else float(palm.top - arm[1])
    plate = parts["plate"].bounding_box()
    far_end = plate[2] if side > 0 else plate[5]                        # the plate's end away from the closed end
    overlap = (_overlap(solid, sim) if custom_hand is None
               else _Body(custom_hand.mesh_mm, custom_hand.solid).depth(solid))
    fit = BandFit(gap_mm=gap, palm_thickness_mm=palm.thickness_mm,
                  inner_length_mm=float(side * palm.edge + clear - side * far_end),
                  palm_breadth_mm=palm.breadth_mm, overlap_mm=overlap, thinnest_mm=_thinnest(solid))
    return PlacedBand(solid, parts, fit, placement)
