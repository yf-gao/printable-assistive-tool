"""The printed screw, the boss and threaded hole it turns in, the room its knob needs, and the pocket test piece.

Shapes are in millimetres. The pocket, boss, hole and knob room are in the
utensil frame; the screw is in its own frame: its axis is +z, its knob
stands on z = 0 and fills ``0 <= z <= knob_height``, and its thread runs
from ``z = knob_height`` to the tip (``length_mm`` of thread).

**The thread** is a single-start, coarse, right-handed thread. Its radial
profile (a trapezoid wave, a crest and a root with a flat 1/8 of the pitch
wide each, 0.54 of the pitch deep) is one ``CrossSection`` with 48 points
per turn, extruded with a twist of ``+360° · length / pitch``. A positive
twist turns the section counter-clockwise going up, which is a right-handed
helix; the twist is the same for either arm, and the screw is never mirrored.

**The thread frame** is the axis the screw turns on: its origin is the
centre of the boss's outer face, +z runs toward the handle (the screw's
tip direction), and it is a proper rotation of the utensil frame (never a
mirror). The hole and the screw's thread start with the same phase, one at
the boss's outer face and the other at ``z = knob_height``, so a screw is
exactly as wide as its hole less the thread clearance, all along.

The screw presses on the handle's face at ``pressed_point`` from
``side · axes[:, 2]``. Its threaded length reaches from the boss's outer face
to 2 mm past that face, and the knob room allows ``KNOB_TRAVEL_MM`` more for
backing the screw off.
"""

from __future__ import annotations

from dataclasses import dataclass

import manifold3d as m3
import numpy as np

from easybite.holder.pocket import Pocket
from easybite.holder.settings import HolderSettings
from easybite.values import ConfigError

_DEPTH_RATIO = 0.54             # thread depth as a fraction of the pitch
_FLAT_RATIO = 0.125             # the flat of a crest and of a root, as a fraction of the pitch
_POINTS_PER_TURN = 48
_KNOB_SEGMENTS = 64
_BOSS_SEGMENTS = 64
_PAST_FACE_MM = 2.0             # the screw's thread reaches this far past the handle's pressed face
_MIN_SCREW_DIAMETER_MM = 8.0    # design 5.5: coarse thread, 8 mm or larger
_EMBED_MM = 1.0                 # the boss starts this far inside the block's outer face, so it fuses with it
# How far the knob's underside sits outward of the boss's outer face when the screw is tight (the thread's 2 mm
# past the handle's face) plus the same again for backing it off to let the handle slide.
KNOB_TRAVEL_MM = 2 * _PAST_FACE_MM


@dataclass(frozen=True, eq=False)
class ScrewParts:
    """The screw's pieces. ``placement`` maps the thread frame into the utensil frame (4x4, a proper rotation)."""

    boss: m3.Manifold           # solid boss on the pocket wall, around the screw's axis (utensil frame)
    hole: m3.Manifold           # right-handed threaded hole tool, cut last (utensil frame): hole_at(placement)
    knob_room: m3.Manifold      # where the knob and a finger go, from the boss's outer face outward (utensil frame)
    screw: m3.Manifold          # printable screw, its own frame: axis +z, knob from z = 0
    length_mm: float            # threaded length
    placement: np.ndarray       # thread frame -> utensil frame
    knob_height_mm: float
    hole_local: m3.Manifold     # the hole tool in the thread frame; it ends on the handle's pressed face plane

    def hole_at(self, placement: np.ndarray) -> m3.Manifold:
        """The hole tool (right-handed thread, clipped at the pressed face) placed by a 4x4 rigid ``placement``.

        ``placement`` maps the thread frame to where the hole goes, for a holder that was mirrored (plan decision
        4): it must be a proper rotation plus a shift. A reflection would turn the thread left-handed:
        ``ValueError``.
        """
        placement = np.asarray(placement, dtype=float)
        if placement.shape != (4, 4):
            raise ValueError(f"placement must be 4x4, not {placement.shape}")
        rotation = placement[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0.0:
            raise ValueError("placement must be a rotation and a shift (determinant +1); a mirror would make the "
                             "thread left-handed")
        return self.hole_local.transform(placement[:3])

    def hole_in_screw_frame(self) -> m3.Manifold:
        """The hole tool moved into the screw's frame, where the screw's thread sits in it."""
        return self.hole_local.translate([0.0, 0.0, self.knob_height_mm])


def _profile(major_radius: float, depth: float) -> np.ndarray:
    """The thread's section: crest centred on +x, ``_POINTS_PER_TURN`` points counter-clockwise, (n, 2)."""
    turn = np.arange(_POINTS_PER_TURN) / _POINTS_PER_TURN                   # the fraction of a turn = of a pitch
    from_crest = np.abs((turn + 0.5) % 1.0 - 0.5)                           # 0 at the crest's centre, 0.5 at the root's
    flank = (_FLAT_RATIO / 2, 0.5 - _FLAT_RATIO / 2)
    fraction = np.clip((from_crest - flank[0]) / (flank[1] - flank[0]), 0.0, 1.0)
    radius = major_radius - depth * fraction
    angle = 2 * np.pi * turn
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def thread_rod(diameter_mm: float, pitch_mm: float, length_mm: float) -> m3.Manifold:
    """A right-handed threaded rod of major ``diameter_mm`` and ``pitch_mm``, axis +z, from z = 0 to ``length_mm``.

    The crest is on +x at z = 0 and turns counter-clockwise (seen from +z) as z rises.
    """
    section = m3.CrossSection([_profile(diameter_mm / 2, _DEPTH_RATIO * pitch_mm)])
    turns = length_mm / pitch_mm
    return section.extrude(length_mm, n_divisions=int(np.ceil(_POINTS_PER_TURN * turns)),
                           twist_degrees=360.0 * turns)


def _cylinder(radius: float, z_low: float, z_high: float, segments: int) -> m3.Manifold:
    return m3.Manifold.cylinder(z_high - z_low, radius, quality=segments).translate([0.0, 0.0, z_low])


def _distance_to_outer_face(pocket: Pocket, toward: np.ndarray) -> float:
    """How far from the pressed point, along ``toward``, the block's outer face lies (the first face it leaves)."""
    reach = float(np.linalg.norm(np.asarray(pocket.block.bounding_box()[3:]) -
                                 np.asarray(pocket.block.bounding_box()[:3]))) + 1.0
    start = np.asarray(pocket.pressed_point, dtype=float)
    hits = sorted((float(np.dot(np.asarray(h.position) - start, toward)) for h in
                   pocket.block.ray_cast(start, start + toward * reach) if float(np.dot(h.normal, toward)) > 0))
    hits = [h for h in hits if h > 0.0]
    if not hits:
        raise ConfigError("the pocket's wall on the screw's side cannot be found")
    return hits[0]


def check_screw_settings(s: HolderSettings) -> None:
    """Refuse (``ConfigError``, naming the ``holder.*`` setting) a screw that cannot be printed or turned."""
    if s.screw_diameter_mm < _MIN_SCREW_DIAMETER_MM:
        raise ConfigError(f"holder.screw_diameter_mm: {s.screw_diameter_mm:g} mm is too thin for a printed coarse "
                          f"thread; use {_MIN_SCREW_DIAMETER_MM:g} mm or more")
    if _DEPTH_RATIO * s.screw_pitch_mm >= s.screw_diameter_mm / 2:
        raise ConfigError(f"holder.screw_pitch_mm: a pitch of {s.screw_pitch_mm:g} mm cuts a thread "
                          f"{_DEPTH_RATIO * s.screw_pitch_mm:g} mm deep, as deep as the screw's radius "
                          f"({s.screw_diameter_mm / 2:g} mm); use a finer pitch or a thicker screw")
    if s.thread_clearance_mm >= _DEPTH_RATIO * s.screw_pitch_mm:
        raise ConfigError(f"holder.thread_clearance_mm: {s.thread_clearance_mm:g} mm is at least the thread depth "
                          f"({_DEPTH_RATIO * s.screw_pitch_mm:g} mm), so the threads would not engage")
    if s.knob_diameter_mm <= s.screw_diameter_mm + 2 * s.thread_clearance_mm:
        raise ConfigError(f"holder.knob_diameter_mm: the knob ({s.knob_diameter_mm:g} mm) must be wider than the "
                          f"screw and its hole ({s.screw_diameter_mm + 2 * s.thread_clearance_mm:g} mm)")
    if s.knob_height_mm < s.screw_pitch_mm:
        raise ConfigError("holder.knob_height_mm: the knob must be at least one thread pitch tall "
                          f"({s.screw_pitch_mm:g} mm)")


def screw_parts(pocket: Pocket, settings: HolderSettings) -> ScrewParts:
    """The boss, hole, knob room and screw for ``pocket``, the screw's axis through its pressed point."""
    s = settings
    check_screw_settings(s)
    outward = pocket.side * np.asarray(pocket.axes[:, 2], dtype=float)        # from the handle toward the screw's knob
    to_block_face = _distance_to_outer_face(pocket, outward)
    to_boss_face = to_block_face + s.boss_length_mm

    # The thread frame: origin on the axis at the boss's outer face, +z toward the handle.
    tip = -outward
    along = np.asarray(pocket.axes[:, 0], dtype=float)
    across = np.cross(tip, along)                                             # along × across = tip: a rotation
    placement = np.eye(4)
    placement[:3, :3] = np.column_stack([along, across, tip])
    placement[:3, 3] = np.asarray(pocket.pressed_point, dtype=float) + outward * to_boss_face

    def placed(solid: m3.Manifold) -> m3.Manifold:
        return solid.transform(placement[:3])

    radius = s.screw_diameter_mm / 2
    # z = 0 is the boss's outer face; the boss keeps a full wall_mm outside the threaded hole's major diameter and
    # runs all the way to the handle's pressed face so the hole never breaks out of a narrow handle's side walls.
    boss = placed(_cylinder(radius + s.thread_clearance_mm + s.wall_mm, 0.0, to_boss_face, _BOSS_SEGMENTS))

    # The hole starts one pitch outside the boss's outer face (whole pitches keep the thread's phase) and ends
    # exactly on the handle's pressed face plane: it only has to pass the screw side's wall, and must not cut
    # the handle's space beyond (the opposite wall sits on the handle there).
    hole_local = thread_rod(s.screw_diameter_mm + 2 * s.thread_clearance_mm, s.screw_pitch_mm,
                            to_boss_face + s.screw_pitch_mm).translate([0.0, 0.0, -s.screw_pitch_mm])
    hole = placed(hole_local)

    travel = s.knob_height_mm + s.knob_room_mm + KNOB_TRAVEL_MM
    knob_room = placed(_cylinder(s.knob_diameter_mm / 2 + s.knob_room_mm, -travel, 0.0, _KNOB_SEGMENTS))

    length = to_boss_face + _PAST_FACE_MM
    # The thread starts one pitch below the knob's top, inside the knob, so that it fuses with it.
    rod = thread_rod(s.screw_diameter_mm, s.screw_pitch_mm, length + s.screw_pitch_mm)
    screw = (_cylinder(s.knob_diameter_mm / 2, 0.0, s.knob_height_mm, _KNOB_SEGMENTS)
             + rod.translate([0.0, 0.0, s.knob_height_mm - s.screw_pitch_mm]))
    return ScrewParts(boss=boss, hole=hole, knob_room=knob_room, screw=screw, length_mm=length,
                      placement=placement, knob_height_mm=s.knob_height_mm, hole_local=hole_local)


def pocket_test_piece(pocket: Pocket, parts: ScrewParts) -> m3.Manifold:
    """The pocket and its threaded boss alone: ``(block ∪ boss) − way_in − hole``."""
    return (pocket.block + parts.boss) - pocket.way_in - parts.hole
