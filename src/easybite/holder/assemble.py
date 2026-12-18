"""The holder at one pose: the band, the pocket and its screw, and the bridge between them, as one solid.

Everything is built in the right-arm palm frame, in millimetres (``docs/palm-frame.md``), at exactly the pose
given; the holder is never moved to make it buildable. A left arm's holder is the right arm's mirrored in z, with
its threaded hole cut afterwards from a right-handed thread (plan decision 4); the screw is never mirrored.

The order of work:

1. The band is placed on the hand and the utensil frame is put at the pose (``T``, mm).
2. **Screw side.** Of the handle's two broad faces, the one whose screw points away from the hand is tried first:
   the side whose point 30 mm out from the pressed face along the screw lies further outside the keep-out. A side
   is usable when its knob room meets neither the keep-out (the hand and forearm grown by the skin clearance) nor
   the band. If neither is, the holder is refused.
3. **Footprint.** Of the band parts a bridge may join, the one nearest the pocket block's centroid; the footprint
   is that part within a ball ``footprint_mm`` across around its point nearest the centroid.
4. **Bridge.** ``hull(block ∪ footprint ∪ boss) − (keep_out − ball) − way_in − knob_room``, where ``ball`` is
   the footprint's ball. Within the ball the keep-out is not removed, so the bridge reaches the band even where the
   band lies inside the model hand (the design takes the band as it is in the file; a real clip springs open by
   that overlap). Bridge material within the footprint may therefore lie inside the model hand by up to the
   band's overlap (``fit.overlap_mm``); everywhere else the bridge keeps the skin clearance.
5. **Solid.** ``(band ∪ ((block ∪ boss) − keep_out) ∪ bridge) − way_in − knob_room``: the right arm's holder
   before its thread is cut. More than one piece is refused.
6. **Thread.** The threaded hole is cut last.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import manifold3d as m3
import numpy as np
import trimesh

from easybite.evaluate import RunConfig, _utensil, build, run_defaults
from easybite.holder.band import BandPlacement, PlacedBand, check_scale, keep_out, place_band, prefill_scale
from easybite.holder.clip import PARTS, Clip, example_clip, load_clip
from easybite.holder.pocket import Pocket, build_pocket
from easybite.holder.screw import ScrewParts, pocket_test_piece, screw_parts
from easybite.holder.settings import HolderSettings, holder_settings
from easybite.holder.solid import canonical, to_trimesh
from easybite.person import body_dims
from easybite.pose import Pose, pose_matrix
from easybite.values import ConfigError

BUILT = "The holder was built."
REFUSED = "refused"                     # placeholder reason; Task 8 gives each refusal its sentence
_PROBE_MM = 30.0                        # how far out along the screw the screw side's test point lies
_MEETS_MM3 = 1e-3                       # two solids sharing less volume than this do not meet
_FOOTPRINT_SEGMENTS = 48
_MIRROR_Z = np.diag([1.0, 1.0, -1.0])
_SIDES = (1, -1)

ScrewSide = Literal["away from the hand", "toward the hand"]


@dataclass(frozen=True)
class HolderRequest:
    """What the holder is built from besides the run and the pose."""

    clip: str = "example"                     # "example", or the path of a clip STL with its .toml beside it
    scale: float | None = None                # None: prefill_scale
    closed_end: Literal["thumb", "little_finger"] = "thumb"
    toward_fingers_mm: float | None = None    # None: settings.band_toward_fingers_mm
    overrides: tuple[tuple[str, float], ...] = ()     # holder.* keys only


@dataclass(frozen=True, eq=False)
class Holder:
    """A holder built at a pose, or the reason it was not."""

    outcome: Literal["built", "refused", "error"]
    reason: str                               # one sentence
    warnings: tuple[str, ...]
    pose: Pose
    cfg: RunConfig
    request: HolderRequest
    settings: HolderSettings
    band: PlacedBand
    holder: trimesh.Trimesh | None            # palm frame mm, mirrored for a left arm, canonical
    screw: trimesh.Trimesh | None             # canonical, the screw's own frame
    test_piece: trimesh.Trimesh | None        # canonical, the utensil frame
    right_solid: m3.Manifold | None           # the holder for the right arm before the thread is cut (replay, drawing)
    mass_g: float | None
    band_to_seat_mm: float | None
    attaches_to: tuple[str, ...]              # band parts the bridge's footprint lies on
    screw_side: ScrewSide | None
    # the centre of the footprint's ball (right-arm palm frame, mm), within which the bridge may enter the keep-out
    footprint_centre: tuple[float, float, float] | None = None


def load_request_clip(request: HolderRequest) -> Clip:
    """The clip ``request`` names: the example band, or a clip STL with its description beside it."""
    return example_clip() if request.clip == "example" else load_clip(Path(request.clip))


def _move(solid: m3.Manifold, T: np.ndarray) -> m3.Manifold:
    return solid.transform(T[:3])


def _inside(solid: m3.Manifold, point: np.ndarray) -> bool:
    return solid.winding_number(np.asarray(point, dtype=float).reshape(1, 3))[0] != 0


def _nearest(solid: m3.Manifold, point: np.ndarray) -> tuple[np.ndarray, float]:
    """The point of ``solid`` nearest ``point`` and the distance to it: ``point`` itself, at 0, when inside."""
    point = np.asarray(point, dtype=float)
    if _inside(solid, point):
        return point, 0.0
    triangles = to_trimesh(solid).triangles
    closest = trimesh.triangles.closest_point(triangles, np.broadcast_to(point, (len(triangles), 3)))
    distances = np.linalg.norm(closest - point, axis=1)
    i = int(np.argmin(distances))
    return closest[i], float(distances[i])


def _signed_distance(solid: m3.Manifold, point: np.ndarray) -> float:
    """The distance from ``point`` to the surface of ``solid``: positive outside, negative inside."""
    point = np.asarray(point, dtype=float)
    triangles = to_trimesh(solid).triangles
    closest = trimesh.triangles.closest_point(triangles, np.broadcast_to(point, (len(triangles), 3)))
    distance = float(np.linalg.norm(closest - point, axis=1).min())
    return -distance if _inside(solid, point) else distance


def _meets(a: m3.Manifold, b: m3.Manifold) -> bool:
    return (a ^ b).volume() > _MEETS_MM3


@dataclass(frozen=True, eq=False)
class _Side:
    """One screw side's pocket and screw parts, moved into the palm frame."""

    pocket: Pocket
    parts: ScrewParts
    block: m3.Manifold
    way_in: m3.Manifold
    boss: m3.Manifold
    knob_room: m3.Manifold


def _thread_placement(parts: ScrewParts, T: np.ndarray, left: bool) -> np.ndarray:
    """Where the hole's thread frame goes in the holder's frame: a proper rigid placement for either arm.

    For a left arm the right arm's thread axis is mirrored in z (its origin and its direction) and a right-handed
    frame is built on it: the mirrored along and tip directions, and across = tip × along.
    """
    placement = T @ parts.placement
    if not left:
        return placement
    along, tip = _MIRROR_Z @ placement[:3, 0], _MIRROR_Z @ placement[:3, 2]
    out = np.eye(4)
    out[:3, :3] = np.column_stack([along, np.cross(tip, along), tip])
    out[:3, 3] = _MIRROR_Z @ placement[:3, 3]
    return out


def _closed(solid: m3.Manifold) -> trimesh.Trimesh | None:
    """``solid`` as a canonical mesh when it is one closed solid, else ``None``."""
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1:
        return None
    mesh = canonical(to_trimesh(solid))
    return mesh if mesh.is_watertight else None


def generate_holder(cfg: RunConfig, pose: Pose, request: HolderRequest = HolderRequest()) -> Holder:
    """The holder for ``cfg``'s person, hand and utensil at ``pose``, built or refused.

    A malformed request (a holder setting, the clip, the scale factor or the band's position) raises
    ``ConfigError`` before anything is built.
    """
    defaults = run_defaults(cfg)
    settings = holder_settings(defaults, dict(request.overrides))
    clip = load_request_clip(request)
    scale = request.scale
    if scale is None:
        scale = prefill_scale(clip, body_dims(cfg.person, defaults).hand_length)
    scale = check_scale(scale, settings)
    toward = settings.band_toward_fingers_mm if request.toward_fingers_mm is None else request.toward_fingers_mm
    if isinstance(toward, bool) or not isinstance(toward, numbers.Real) or not math.isfinite(toward):
        raise ConfigError(f"band position toward the fingers: must be a finite number of millimetres, got {toward!r}")
    utensil = _utensil(cfg.utensil)
    sim = build(cfg)
    band = place_band(clip, BandPlacement(scale, request.closed_end, toward), sim, settings)
    T = pose_matrix(pose)
    T[:3, 3] *= 1000.0
    seat = T[:3, 3]
    left = cfg.person.arm == "left"
    skin = keep_out(sim, settings.skin_clearance_mm)
    band_to_seat = _nearest(band.solid, seat)[1]

    def result(outcome, reason, *, right_solid=None, holder=None, screw=None, test_piece=None, mass=None,
               attaches_to=(), screw_side=None, footprint_centre=None) -> Holder:
        return Holder(outcome=outcome, reason=reason, warnings=(), pose=pose, cfg=cfg, request=request,
                      settings=settings, band=band, holder=holder, screw=screw, test_piece=test_piece,
                      right_solid=right_solid, mass_g=mass, band_to_seat_mm=band_to_seat,
                      attaches_to=attaches_to, screw_side=screw_side, footprint_centre=footprint_centre)

    # 2. The screw side: the side whose screw points away from the hand first.
    pockets = {side: build_pocket(utensil, side, settings) for side in _SIDES}

    def outside(side: int) -> float:
        p = pockets[side]
        direction = T[:3, :3] @ (side * np.asarray(p.axes[:, 2], dtype=float))
        return _signed_distance(skin, T[:3, :3] @ p.pressed_point + seat + _PROBE_MM * direction)

    order = sorted(_SIDES, key=outside, reverse=True)
    chosen = None
    for rank, side in enumerate(order):
        pocket = pockets[side]
        parts = screw_parts(pocket, settings)
        knob_room = _move(parts.knob_room, T)
        if not _meets(knob_room, skin) and not _meets(knob_room, band.solid):
            chosen = _Side(pocket, parts, _move(pocket.block, T), _move(pocket.way_in, T), _move(parts.boss, T),
                           knob_room)
            screw_side: ScrewSide = "away from the hand" if rank == 0 else "toward the hand"
            break
    if chosen is None:
        return result("refused", REFUSED)

    # 3. The footprint on the nearest band part a bridge may join.
    centroid = to_trimesh(chosen.block).center_mass
    nearest = {name: _nearest(band.parts[name], centroid) for name in clip.attach}
    part = min(clip.attach, key=lambda name: nearest[name][1])
    centre = tuple(float(c) for c in nearest[part][0])
    ball = m3.Manifold.sphere(settings.footprint_mm / 2, _FOOTPRINT_SEGMENTS).translate(centre)
    footprint = band.parts[part] ^ ball
    attaches_to = tuple(name for name in PARTS if _meets(band.parts[name], ball))

    # 4–5. The bridge and the holder for the right arm.
    cut = chosen.way_in + chosen.knob_room
    bridge = m3.Manifold.batch_hull([chosen.block, footprint, chosen.boss]) - (skin - ball) - cut
    pocket_side = (chosen.block + chosen.boss) - skin
    right_solid = m3.Manifold.batch_boolean([band.solid, pocket_side, bridge], m3.OpType.Add) - cut
    if right_solid.status() != m3.Error.NoError:
        return result("error", f"error: the library refused the holder ({right_solid.status()})",
                      attaches_to=attaches_to, screw_side=screw_side, footprint_centre=centre)
    if len(right_solid.decompose()) != 1:
        return result("refused", REFUSED, right_solid=right_solid, attaches_to=attaches_to, screw_side=screw_side,
                      footprint_centre=centre)

    # 6. The thread, cut last: after the mirror for a left arm, from a right-handed thread.
    solid = right_solid.mirror((0.0, 0.0, 1.0)) if left else right_solid
    solid = solid - chosen.parts.hole_at(_thread_placement(chosen.parts, T, left))
    holder = _closed(solid)
    screw = _closed(chosen.parts.screw)
    test_piece = _closed(pocket_test_piece(chosen.pocket, chosen.parts))
    if holder is None or screw is None or test_piece is None:
        return result("error", "error: the holder, screw or test piece is not one closed solid",
                      right_solid=right_solid, attaches_to=attaches_to, screw_side=screw_side,
                      footprint_centre=centre)

    # 7–8. Mass, and the parts.
    mass = float(holder.volume) * settings.density_g_cm3 / 1000.0
    return result("built", BUILT, right_solid=right_solid, holder=holder, screw=screw, test_piece=test_piece,
                  mass=mass, attaches_to=attaches_to, screw_side=screw_side, footprint_centre=centre)
