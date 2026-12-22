"""The holder at one pose: the band, the pocket and its screw, and the bridge between them, as one solid.

Everything is built in the right-arm palm frame, in millimetres (``docs/palm-frame.md``), at exactly the pose
given; the holder is never moved to make it buildable. A left arm's holder is the right arm's mirrored in z, with
its threaded hole cut afterwards from a right-handed thread (plan decision 4); the screw is never mirrored.

The order of work:

1. The band is placed on the hand and the utensil frame is put at the pose (``T``, mm). A pose level 1 rejects
   (``evaluate.passes_through_hand``: with ``check_hand``, the utensil overlaps the hand or forearm by more than
   ``[search] hand_overlap_mm``) is refused with level 1's own sentence, ``REJECTED_REASON``, before any other
   check; the band is placed first so that its warnings are still given.
2. **Screw side.** Of the handle's two broad faces, the one whose screw points away from the hand is tried first:
   the side whose point 30 mm out from the pressed face along the screw lies further outside the keep-out. A side
   is usable when its knob room meets neither the keep-out (the hand and forearm grown by the skin clearance) nor
   the band. If neither is, the holder is refused.
3. **Footprint.** Of the band parts a bridge may join, the one nearest the pocket block's centroid; the footprint
   is that part within a ball ``footprint_mm`` across around its point nearest the centroid.
3b. **Strap openings** (``strap.py``): near the free end of the plate and of the arm, unless the clip has its own or the
   request turns them off. Their room (the opening, the strap's way in and out, and its path on the part's outer
   side past the free end) is taken out of the bridge only. If the pocket block or the boss (less the keep-out)
   meets the room, no openings are cut, ``STRAP_IN_THE_WAY`` is warned and nothing is taken out for them: the
   pocket's walls are never cut for the strap. The openings are cut in step 7.
4. **Bridge.** ``hull(block ∪ footprint ∪ boss) − (keep_out − ball) − way_in − knob_room``, where ``ball`` is
   the footprint's ball. Within the ball the keep-out is not removed, so the bridge reaches the band even where the
   band lies inside the model hand (the design takes the band as it is in the file; a real clip springs open by
   that overlap). Bridge material within the footprint may therefore lie inside the model hand by up to the
   band's overlap (``fit.overlap_mm``); everywhere else the bridge keeps the skin clearance.
5. **Solid.** ``(band ∪ ((block ∪ boss) − keep_out) ∪ bridge) − way_in − knob_room``: the right arm's holder
   before its thread is cut.
6. **Checks** (``checks.py``, design section 5.7), in order, the first that applies being the reason: the way in
   cuts the band in two; it leaves the band thinner than the wall; a pocket wall thinner than the wall ends near
   the hand; the solid is more than one piece; the bridge is too narrow; the holder less the band goes deeper into
   the model hand than the band's own overlap (``fit.overlap_mm``, with ``WALL_TOLERANCE_MM``), which within the
   footprint the bridge could otherwise do; with a band shaped to an uploaded hand, the pocket or the bridge is in the
   way of the palm sliding in.
7. **Openings and thread.** The strap openings are cut once the checks pass, then the threaded hole last.
   Anything that is not one closed solid is an error, as is any exception the libraries raise, from building the
   model and placing the band onward; a ``ConfigError`` (the user's input) is raised as it is.

Warnings are given for refused holders too, wherever their numbers exist (none when the band could not be placed).

**An uploaded hand** (``HolderRequest.hand``) takes the model hand's place throughout: the band is put on it, or shaped
to it (``clip`` ``CONTOURED_CLIP``, ``contoured.py``), and the keep-out and the hand the bridge may not enter are its
own, with level 1's forearm behind a scan that ends at the wrist. In step 1 the utensil is then measured into the
uploaded hand (``depth_into``) with level 1's threshold and sentence, not into the capsules. Within the footprint of a
band shaped to the hand, the bridge still keeps ``band_clearance_mm`` off the hand: that band is curved round it, so
the hull over a piece of the band would cut into the hand. The hand's own warnings come first.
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

from easybite.evaluate import REJECTED_REASON, RunConfig, _utensil, build, passes_through_hand, run_defaults
from easybite.holder.band import (BandPlacement, PlacedBand, check_scale, keep_out, model_hand, place_band,
                                  prefill_scale)
from easybite.holder.checks import (  # noqa: F401  (the sentences are part of this module's interface)
    BAND_CUT_IN_TWO, BAND_OVERLAPS, BAND_THIN, BAND_TOO_THIN, BRIDGE_IN_HAND, BRIDGE_TOO_NARROW, LONG_BRIDGE,
    NEAR_HAND_MM, NO_ROOM_FOR_POCKET, NOT_CLOSED, NOT_ONE_PIECE, ON_THE_ARM, ON_THE_ARM_MOVES, SCREW_TOWARD_HAND,
    SCREW_UNREACHABLE, WALL_TOLERANCE_MM, WAY_IN_BLOCKED, WAY_IN_BLOCKED_MM, WAY_IN_BRUSHED, WAY_IN_BRUSHED_MM,
    band_cut, bridge_in_hand, bridge_narrowest, depth_into, pocket_wall, warnings)
from easybite.holder.clip import PARTS, Clip, example_clip, load_clip
from easybite.holder.contoured import MOVED_BACK, build_contoured_band, default_position, way_in
from easybite.holder.hand_mesh import CustomHand, load_hand
from easybite.holder.pocket import Pocket, build_pocket
from easybite.holder.screw import ScrewParts, pocket_test_piece, screw_parts
from easybite.holder.settings import HolderSettings, holder_settings
from easybite.holder.solid import canonical, closed_solid, part_contacts, reads_back_closed, to_trimesh
from easybite.holder.strap import STRAP_IN_THE_WAY, StrapOpenings, strap_openings
from easybite.person import body_dims
from easybite.pose import Pose, pose_matrix
from easybite.utensil import Utensil
from easybite.values import ConfigError, number

BUILT = "The holder was built."
CONTOURED_CLIP = "contoured"            # ``HolderRequest.clip``: a band shaped to the uploaded hand, not a clip file
CONTOURED_NEEDS_HAND = "a contoured band is shaped to an uploaded hand, and no hand was given"
CONTOURED_HAS_NO_SCALE = "a contoured band is built to the uploaded hand's size: it takes no scale factor"
WRONG_HAND = "This hand model is a {hand} hand, but the run is for the {arm} arm."
_PROBE_MM = 30.0                        # how far out along the screw the screw side's test point lies
_MEETS_MM3 = 1e-3                       # two solids sharing less volume than this do not meet
_SLIVER_MM3 = 20.0                      # a loose piece smaller than this is a scrap of the bridge, no pocket or band
_SLIVER_EDGE_MM = 1e-3
_FOOTPRINT_SEGMENTS = 48
_MIRROR_Z = np.diag([1.0, 1.0, -1.0])
_SIDES = (1, -1)

ScrewSide = Literal["away from the hand", "toward the hand"]


@dataclass(frozen=True)
class HolderRequest:
    """What the holder is built from besides the run and the pose."""

    clip: str = "example"                     # "example", the path of a clip STL with its .toml beside it, or
                                              # CONTOURED_CLIP (with ``hand``, without ``scale``)
    scale: float | None = None                # None: prefill_scale
    closed_end: Literal["thumb", "little_finger"] = "thumb"
    toward_fingers_mm: float | None = None    # None: settings.band_toward_fingers_mm, or as near it as a contoured
                                              # band fits on the hand (contoured.default_position)
    overrides: tuple[tuple[str, float], ...] = ()     # holder.* keys only
    strap_openings: bool = True               # cut strap openings, unless the clip has its own (its description)
    hand: str | None = None                   # an uploaded hand's mesh, its .toml beside it; None: the model hand


@dataclass(frozen=True, eq=False)
class Holder:
    """A holder built at a pose, or the reason it was not."""

    outcome: Literal["built", "refused", "error"]
    reason: str                               # one sentence: BUILT, a refusal or an error (checks.py)
    warnings: tuple[str, ...]                 # in the order of checks.py, for refused holders too
    pose: Pose
    cfg: RunConfig
    request: HolderRequest
    settings: HolderSettings
    band: PlacedBand | None                   # None only for an error raised before the band was placed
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
    # the threaded hole's frame in the holder's frame (4x4, a rotation and a shift; on the mirrored axis for a left
    # arm): z = 0 at the boss's outer face, +z along the screw toward the handle
    thread_placement: np.ndarray | None = None
    strap_openings: int = 0                   # how many strap openings were cut: 0 or 2 (strap.StrapOpenings)
    hand_info: dict | None = None             # the uploaded hand's name, side, units and palm; None: the model hand


def load_request_clip(request: HolderRequest) -> Clip:
    """The clip ``request`` names: the example band, or a clip STL with its description beside it."""
    return example_clip() if request.clip == "example" else load_clip(Path(request.clip))


def check_contoured(request: HolderRequest) -> bool:
    """Whether ``request`` asks for a band shaped to its hand; ``ConfigError`` when it then has no hand, or a scale."""
    if request.clip != CONTOURED_CLIP:
        return False
    if request.hand is None:
        raise ConfigError(CONTOURED_NEEDS_HAND)
    if request.scale is not None:
        raise ConfigError(CONTOURED_HAS_NO_SCALE)
    return True


def check_side(hand: CustomHand, arm: str) -> None:
    """``ConfigError`` when an uploaded hand is not the hand of the run's arm."""
    if hand.hand != arm:
        raise ConfigError(WRONG_HAND.format(hand=hand.hand, arm=arm))


def _hand_info(hand: CustomHand) -> dict:
    return {"name": hand.name, "side": hand.hand, "units": hand.units, "palm_breadth_mm": hand.palm_breadth_mm,
            "palm_thickness_mm": hand.palm_thickness_mm, "thickness_scale_ratio": hand.thickness_scale_ratio}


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
    """``solid`` as a canonical mesh, any self-contact parted, when it is one closed solid, else ``None``."""
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1:
        return None
    mesh = canonical(to_trimesh(part_contacts(solid)))
    return mesh if reads_back_closed(mesh) else None


def _without_slivers(solid: m3.Manifold) -> m3.Manifold:
    """``solid`` without the scraps that trimming the bridge round an uploaded hand can leave: loose, or hanging on by
    one edge (which the simplifying, by a thousandth of a millimetre, lets go)."""
    pieces = [p for p in solid.simplify(_SLIVER_EDGE_MM).decompose() if p.volume() > _SLIVER_MM3]
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add)


def _why_not_closed(solid: m3.Manifold, name: str) -> str | None:
    """Why ``solid`` (called ``name``) is not one closed solid, or None if it is."""
    if solid.status() != m3.Error.NoError:
        return f"{name}: manifold3d status {solid.status().name}"
    pieces = len(solid.decompose())
    if pieces != 1:
        return f"{name}: {pieces} pieces"
    return None if _closed(solid) is not None else f"{name}: its mesh is not watertight"


def _knob_room_meets(knob_room: m3.Manifold, skin: m3.Manifold, band: m3.Manifold) -> tuple[bool, bool]:
    """Whether a knob room meets the hand's keep-out, and whether it meets the band."""
    return _meets(knob_room, skin), _meets(knob_room, band)


def _bridge(block: m3.Manifold, footprint: m3.Manifold, boss: m3.Manifold, skin: m3.Manifold, ball: m3.Manifold,
            cut: m3.Manifold) -> m3.Manifold:
    """``hull(block ∪ footprint ∪ boss) − (keep_out − ball) − cut``."""
    return m3.Manifold.batch_hull([block, footprint, boss]) - (skin - ball) - cut


def _through_uploaded_hand(cfg: RunConfig, hand: CustomHand, sim, utensil: Utensil, T: np.ndarray,
                           defaults: dict) -> bool:
    """Level 1's hand check (``passes_through_hand``) with the uploaded hand, and the forearm behind it, in place of
    the model hand."""
    if not cfg.check_hand:
        return False
    allowed_mm = number(defaults, "search", "hand_overlap_mm", least="zero")
    solid = closed_solid(trimesh.Trimesh(utensil.mesh.vertices * 1000.0, utensil.mesh.faces, process=False))
    return depth_into(hand.keep_out(0.0, sim), _move(solid, T)) > allowed_mm


def band_place(hand: CustomHand | None, settings: HolderSettings) -> tuple[float, tuple[str, ...]]:
    """Where the band goes when no position is asked for, and what to say when that is not the default position, which
    only a band shaped to ``hand`` leaves (``None``: any other band)."""
    default = settings.band_toward_fingers_mm
    x = default if hand is None else default_position(hand, settings)
    return x, () if x == default else (MOVED_BACK.format(x=x, default=default),)


def _in_the_way(hand: CustomHand, rest: m3.Manifold, closed_end: str) -> float:
    """How deep the holder less its band reaches into the palm's way into the band (mm)."""
    x0, _, z0, x1, _, z1 = rest.bounding_box()
    return depth_into(way_in(hand, closed_end, x0, x1, (z0 if closed_end == "thumb" else z1)), rest)


def generate_holder(cfg: RunConfig, pose: Pose, request: HolderRequest = HolderRequest()) -> Holder:
    """The holder for ``cfg``'s person, hand and utensil at ``pose``: built, refused with its reason, or an error.

    A malformed request (a holder setting, the clip, the uploaded hand, the scale factor or the band's position) raises
    ``ConfigError`` before anything is built; so does a screw setting that cannot be printed, and any other
    ``ConfigError`` raised later (the utensil's or the clip's files, a band that cannot be placed). Any other
    exception raised while building, from building the model and placing the band onward (from ``manifold3d`` or
    ``trimesh``, say), is the outcome ``"error"``.
    """
    defaults = run_defaults(cfg)
    settings = holder_settings(defaults, dict(request.overrides))
    contoured = check_contoured(request)
    clip = None if contoured else load_request_clip(request)
    custom_hand = None if request.hand is None else load_hand(Path(request.hand), settings=settings)
    if custom_hand is not None:
        check_side(custom_hand, cfg.person.arm)
    scale = request.scale
    if clip is not None:
        if scale is None:
            scale = prefill_scale(clip, body_dims(cfg.person, defaults).hand_length, custom_hand)
        scale = check_scale(scale, settings)
    attach = PARTS if clip is None else clip.attach
    strap_enabled = request.strap_openings and (clip is None or clip.strap_openings)
    toward, moved = request.toward_fingers_mm, ()
    if toward is None:
        toward, moved = band_place(custom_hand if contoured else None, settings)
    if isinstance(toward, bool) or not isinstance(toward, numbers.Real) or not math.isfinite(toward):
        raise ConfigError(f"band position toward the fingers: must be a finite number of millimetres, got {toward!r}")
    T = pose_matrix(pose)
    T[:3, 3] *= 1000.0
    seat = T[:3, 3]
    left = cfg.person.arm == "left"
    s = settings
    band: PlacedBand | None = None          # placed in the ``try`` below, so a fault there is an error too

    # What is known of the holder so far; the warnings use whatever exists.
    known: dict = dict(band_to_seat_mm=None, attaches_to=(), screw_side=None, footprint_centre=None,
                       thread_placement=None)
    slide_notes: list[str] = []             # how the hand slides in, and
    strap_notes: list[str] = []             # the strap openings' warnings, once known

    def result(outcome, reason, *, right_solid=None, holder=None, screw=None, test_piece=None, mass=None,
               openings=0) -> Holder:
        found = () if band is None else warnings(band.fit, s.wall_mm, s.warn_overlap_mm, s.warn_bridge_mm,
                                                 known["band_to_seat_mm"], known["attaches_to"], known["screw_side"],
                                                 (*slide_notes, *strap_notes), uploaded=custom_hand is not None,
                                                 contoured=contoured)
        if custom_hand is not None:
            found = custom_hand.warnings + moved + found
        return Holder(outcome=outcome, reason=reason, warnings=found, pose=pose, cfg=cfg, request=request,
                      settings=settings, band=band, holder=holder, screw=screw, test_piece=test_piece,
                      right_solid=right_solid, mass_g=mass, strap_openings=openings,
                      hand_info=None if custom_hand is None else _hand_info(custom_hand), **known)

    def attempt() -> Holder:
        known["band_to_seat_mm"] = _nearest(band.solid, seat)[1]
        straps = strap_openings(band, s, strap_enabled)
        if straps.warning is not None:
            strap_notes.append(straps.warning)

        # Level 1 rejects the pose: the utensil passes through the hand.
        sim.set_pose(pose)
        if (passes_through_hand(cfg, sim, defaults) if custom_hand is None
                else _through_uploaded_hand(cfg, custom_hand, sim, utensil, T, defaults)):
            return result("refused", REJECTED_REASON)
        skin = keep_out(sim, s.skin_clearance_mm, custom_hand)

        # 2. The screw side: the side whose screw points away from the hand first.
        pockets = {side: build_pocket(utensil, side, s) for side in _SIDES}

        def outside(side: int) -> float:
            p = pockets[side]
            direction = T[:3, :3] @ (side * np.asarray(p.axes[:, 2], dtype=float))
            return _signed_distance(skin, T[:3, :3] @ p.pressed_point + seat + _PROBE_MM * direction)

        chosen, blocked = None, []
        for rank, side in enumerate(sorted(_SIDES, key=outside, reverse=True)):
            pocket = pockets[side]
            parts = screw_parts(pocket, s)
            knob_room = _move(parts.knob_room, T)
            hand_met, band_met = _knob_room_meets(knob_room, skin, band.solid)
            if not hand_met and not band_met:
                chosen = _Side(pocket, parts, _move(pocket.block, T), _move(pocket.way_in, T), _move(parts.boss, T),
                               knob_room)
                known["screw_side"] = "away from the hand" if rank == 0 else "toward the hand"
                break
            blocked.append((knob_room, hand_met, band_met))
        if chosen is None:
            depths = [max(depth_into(skin, room) if hand_met else 0.0,
                          depth_into(band.solid, room) if band_met else 0.0) for room, hand_met, band_met in blocked]
            hand_met, band_met = any(b[1] for b in blocked), any(b[2] for b in blocked)
            what = "the hand and the band" if hand_met and band_met else "the hand" if hand_met else "the band"
            return result("refused", SCREW_UNREACHABLE.format(what=what, mm=min(depths)))
        known["thread_placement"] = _thread_placement(chosen.parts, T, left)

        # 3. The footprint on the nearest band part a bridge may join.
        centroid = to_trimesh(chosen.block).center_mass
        nearest = {name: _nearest(band.parts[name], centroid) for name in attach}
        part = min(attach, key=lambda name: nearest[name][1])
        centre = tuple(float(c) for c in nearest[part][0])
        ball = m3.Manifold.sphere(s.footprint_mm / 2, _FOOTPRINT_SEGMENTS).translate(centre)
        footprint = band.parts[part] ^ ball
        known["attaches_to"] = tuple(name for name in PARTS if _meets(band.parts[name], ball))
        known["footprint_centre"] = centre

        # 3b. The strap openings give way to the pocket, screw and utensil path: none are cut if those meet the
        # strap's room or if cutting the openings alongside the utensil path would split or thin the band.
        pocket_side = (chosen.block + chosen.boss) - skin
        cut = chosen.way_in + chosen.knob_room
        hole = _move(chosen.parts.hole, T)
        if not straps.room.is_empty():
            in_way = _meets(pocket_side + cut, straps.room)
            if not in_way and not straps.openings.is_empty():
                plain_cut = band_cut(band.solid, cut + hole)
                if not plain_cut.in_two and (plain_cut.thinnest_mm is None
                                             or plain_cut.thinnest_mm >= s.wall_mm - WALL_TOLERANCE_MM):
                    with_straps = band_cut(band.solid - straps.openings, cut + hole)
                    in_way = with_straps.in_two or (
                        with_straps.thinnest_mm is not None and with_straps.thinnest_mm < s.wall_mm - WALL_TOLERANCE_MM)
            if in_way:
                straps = StrapOpenings(m3.Manifold(), m3.Manifold(), 0, straps.band_width_mm, False)
                strap_notes.append(STRAP_IN_THE_WAY)

        # 4–5. The bridge and the holder for the right arm.
        bridge = _bridge(chosen.block, footprint, chosen.boss, skin, ball, cut + straps.room)
        if contoured:
            bridge -= custom_hand.keep_out(s.band_clearance_mm, sim)
        right_solid = m3.Manifold.batch_boolean([band.solid, pocket_side, bridge], m3.OpType.Add) - cut
        if right_solid.status() != m3.Error.NoError:
            return result("error", NOT_CLOSED.format(detail=f"manifold3d status {right_solid.status().name}"))
        if contoured and _closed(right_solid) is None:
            right_solid = _without_slivers(right_solid)

        # 6. The checks at the pose, in order.
        def refused(reason: str) -> Holder:
            return result("refused", reason, right_solid=right_solid)

        cut_band = band_cut(band.solid, cut + hole)
        if cut_band.in_two:
            return refused(BAND_CUT_IN_TWO)
        if cut_band.thinnest_mm is not None and cut_band.thinnest_mm < s.wall_mm - WALL_TOLERANCE_MM:
            return refused(BAND_TOO_THIN.format(t=cut_band.thinnest_mm, wall=s.wall_mm))
        wall = pocket_wall(right_solid, chosen.pocket.way_in, T, chosen.pocket.mouth_x,
                           chosen.pocket.pressed_point, chosen.pocket.side * chosen.pocket.axes[:, 2],
                           s.screw_diameter_mm, s.wall_mm,
                           lambda: keep_out(sim, s.skin_clearance_mm + NEAR_HAND_MM, custom_hand))
        if wall is not None:
            return refused(NO_ROOM_FOR_POCKET.format(t=wall, wall=s.wall_mm))
        if len(right_solid.decompose()) != 1:
            return refused(NOT_ONE_PIECE)
        narrowest = bridge_narrowest(right_solid, chosen.block, band.solid, centroid, np.asarray(centre))
        if narrowest is not None and narrowest < s.bridge_min_area_mm2:
            return refused(BRIDGE_TOO_NARROW.format(a=narrowest, min=s.bridge_min_area_mm2))
        into_hand = depth_into(model_hand(sim, custom_hand), right_solid - band.solid)
        if into_hand > band.fit.overlap_mm + WALL_TOLERANCE_MM:
            return refused(bridge_in_hand(into_hand, band.fit.overlap_mm, custom_hand is not None))
        if contoured:
            in_the_way = _in_the_way(custom_hand, right_solid - band.solid, request.closed_end)
            if in_the_way > WAY_IN_BLOCKED_MM:
                return refused(WAY_IN_BLOCKED.format(d=in_the_way))
            if in_the_way > WAY_IN_BRUSHED_MM:
                slide_notes.append(WAY_IN_BRUSHED.format(d=in_the_way))

        # 7. The strap openings, then the thread, cut last: after the mirror for a left arm, from a right-handed thread.
        if not straps.openings.is_empty():
            with_openings = right_solid - straps.openings
            if with_openings.status() != m3.Error.NoError or len(with_openings.decompose()) != 1:
                straps = StrapOpenings(m3.Manifold(), m3.Manifold(), 0, straps.band_width_mm, False)
                strap_notes.append(STRAP_IN_THE_WAY)
            else:
                right_solid = with_openings
        solid = right_solid.mirror((0.0, 0.0, 1.0)) if left else right_solid
        solid = solid - chosen.parts.hole_at(known["thread_placement"])
        test_piece = pocket_test_piece(chosen.pocket, chosen.parts)
        shapes = {"holder": solid, "screw": chosen.parts.screw, "test piece": test_piece}
        closed = {name: _closed(shape) for name, shape in shapes.items()}
        for name, mesh in closed.items():
            if mesh is None:
                detail = _why_not_closed(shapes[name], f"the {name}") or f"the {name}: not closed"
                return result("error", NOT_CLOSED.format(detail=detail))

        # Mass, and the parts.
        holder = closed["holder"]
        mass = float(holder.volume) * s.density_g_cm3 / 1000.0
        return result("built", BUILT, right_solid=right_solid, holder=holder, screw=closed["screw"],
                      test_piece=closed["test piece"], mass=mass, openings=straps.count)

    try:
        utensil = _utensil(cfg.utensil)
        sim = build(cfg)
        if contoured:
            band = build_contoured_band(custom_hand, request.closed_end, toward, settings)
        else:
            band = place_band(clip, BandPlacement(scale, request.closed_end, toward), sim, settings, custom_hand)
        return attempt()
    except ConfigError:
        raise
    except Exception as e:          # a fault in the geometry libraries or in easybite, never a property of the pose
        return result("error", NOT_CLOSED.format(detail=f"{type(e).__name__}: {e}"))
