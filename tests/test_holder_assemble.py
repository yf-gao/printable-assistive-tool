"""The holder generated at a pose: one closed solid, the utensil seated exactly, clear of the hand but for the band."""

from __future__ import annotations

import shutil
from types import SimpleNamespace
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.evaluate import REJECTED_REASON, RunConfig, _utensil, build, passes_through_hand, run_defaults
from easybite.hand import hand_mesh
from easybite.holder import assemble
from easybite.holder.assemble import (
    BAND_CUT_IN_TWO, BAND_OVERLAPS, BUILT, NOT_ONE_PIECE, ON_THE_ARM, ON_THE_ARM_MOVES, SCREW_TOWARD_HAND,
    HolderRequest, generate_holder, load_request_clip)
from easybite.holder.band import _Body, keep_out
from easybite.holder.pocket import handle_axes
from easybite.holder.settings import holder_settings
from easybite.holder.checks import WALL_TOLERANCE_MM
from easybite.holder.strap import STRAP_IN_THE_WAY, strap_openings
from easybite.holder.solid import closed_solid, to_manifold, to_trimesh
from easybite.person import Person
from easybite.pose import Pose, pose_matrix
from easybite.values import ConfigError, load_defaults

import holder_poses
from holder_poses import BACK_OF_HAND, BUILDS, NARROW_BRIDGE, ON_SKIN, POSE_A, THROUGH_BAND, THROUGH_PLATE
from test_holder_screw import _turn, crest_angle_deg
from test_holder_strap import strap_clip

S = holder_settings(load_defaults())


def _pose_mm(pose: Pose) -> np.ndarray:
    T = pose_matrix(pose)
    T[:3, 3] *= 1000.0
    return T


def placed_utensil_mm(cfg: RunConfig, pose: Pose) -> m3.Manifold:
    """The run's utensil as one closed solid at ``pose``: palm frame, millimetres."""
    u = _utensil(cfg.utensil)
    solid = closed_solid(trimesh.Trimesh(np.asarray(u.mesh.vertices) * 1000.0, u.mesh.faces, process=False))
    return solid.transform(_pose_mm(pose)[:3])


def handle_direction_mm(pose: Pose) -> np.ndarray:
    """The handle's direction toward the working end (the utensil frame's x) in the palm frame: the way out."""
    return pose_matrix(pose)[:3, 0]


def _first(solid: m3.Manifold, start: np.ndarray, direction: np.ndarray, entering: bool) -> float:
    """How far along ``direction`` from ``start`` the ray first enters (or leaves) ``solid``; inf if never."""
    for hit in solid.ray_cast(tuple(start), tuple(start + direction * 500.0)):
        if (float(np.dot(hit.normal, direction)) < 0) == entering:
            return float(np.dot(np.asarray(hit.position) - start, direction))
    return float("inf")


def exact_wall_gap(built, u: m3.Manifold, cfg: RunConfig = RunConfig(), pose: Pose = BUILDS) -> float:
    """The gap between the handle's face and the holder's nearer wall, along the handle's thickness at the seat.

    Rays go both ways through the handle's thickness from the handle seat. On the screw's side the hole and
    twice the clearance lie between them, so the smaller gap is the exact wall's.
    """
    T = _pose_mm(pose)
    thick = T[:3, :3] @ handle_axes(_utensil(cfg.utensil))[:, 2]
    seat = T[:3, 3]
    h = to_manifold(built.holder)
    gaps = []
    for d in (thick, -thick):
        gaps.append(_first(h, seat, d, entering=True) - _first(u, seat, d, entering=False))
    return min(gaps)


def copy_example_clip(folder: Path) -> None:
    """The example band's STL and description, as ``band.stl`` and ``band.toml`` in ``folder``."""
    clips = resources.files("easybite").joinpath("data/clips")
    for suffix in ("stl", "toml"):
        with resources.as_file(clips.joinpath(f"example-band.{suffix}")) as source:
            shutil.copy(source, folder / f"band.{suffix}")


@pytest.fixture(scope="module")
def built():
    return generate_holder(RunConfig(), BUILDS)


def test_built_is_one_closed_solid(built):
    assert built.outcome == "built" and built.reason == BUILT and built.holder.is_watertight
    solid = to_manifold(built.holder)
    assert solid.status() == m3.Error.NoError and len(solid.decompose()) == 1
    assert built.screw.is_watertight and built.test_piece.is_watertight
    assert built.right_solid is not None


def test_utensil_at_the_pose(built):                         # acceptance check 3
    u = placed_utensil_mm(RunConfig(), BUILDS)
    h = to_manifold(built.holder)
    assert (h ^ u).volume() < 1e-3
    assert exact_wall_gap(built, u) == pytest.approx(0, abs=0.05)
    along = handle_direction_mm(BUILDS)
    for s in np.arange(1.0, 80.0, 1.0):
        assert (h ^ u.translate((s * along).tolist())).volume() < 1e-3


def footprint_ball(h) -> m3.Manifold:
    """The ball ``footprint_mm`` across around the bridge's attach point (right-arm palm frame), where the bridge
    may reach into the hand's keep-out to meet the band."""
    return m3.Manifold.sphere(S.footprint_mm / 2, 48).translate(h.footprint_centre)


def test_holder_keeps_clear_of_the_hand_except_the_band(built):
    k = keep_out(build(RunConfig()), S.skin_clearance_mm)
    rest = to_manifold(built.holder) - built.band.solid - footprint_ball(built)
    assert (rest ^ k).volume() == pytest.approx(0, abs=1e-2)


def test_back_of_the_hand_reaches_the_arm_inside_the_hand():
    # At scale 1.00 the example band's arm lies inside the model hand (and its keep-out); within the footprint the
    # bridge still reaches it.
    h = generate_holder(RunConfig(), BACK_OF_HAND)
    assert h.band.placement.scale == 1.0 and h.band.fit.overlap_mm > S.skin_clearance_mm
    assert h.outcome == "built" and "arm" in h.attaches_to
    k = keep_out(build(RunConfig()), S.skin_clearance_mm)
    rest = to_manifold(h.holder) - h.band.solid - footprint_ball(h)
    assert (rest ^ k).volume() == pytest.approx(0, abs=1e-2)
    # what lies inside the model hand, besides the band, is no deeper than the band's own overlap
    sim = build(RunConfig())
    hand = _Body(trimesh.Trimesh(np.asarray(hand_mesh(sim.hand).vertices) * 1000.0, hand_mesh(sim.hand).faces,
                                 process=False))
    assert hand.depth(to_manifold(h.holder) - h.band.solid) <= h.band.fit.overlap_mm + 0.05
    # ... as the holder's own check measures it (the bridge-in-hand refusal), and here the bridge does reach that deep
    into = assemble.depth_into(assemble.model_hand(sim), h.right_solid - h.band.solid)
    assert h.band.fit.overlap_mm - 0.5 < into <= h.band.fit.overlap_mm + assemble.WALL_TOLERANCE_MM


def test_report_numbers(built):
    assert built.mass_g > 0 and built.band_to_seat_mm > 0 and built.attaches_to
    assert built.screw_side == "away from the hand"
    assert set(built.attaches_to) <= {"plate", "closed_end", "arm"}
    # the mass is the holder's volume at the density
    assert built.mass_g == pytest.approx(to_manifold(built.holder).volume() * S.density_g_cm3 / 1000.0, rel=1e-6)


def test_holder_lies_on_the_band_and_holds_the_seat(built):
    h = to_manifold(built.holder)
    assert (h ^ built.band.solid).volume() == pytest.approx(built.band.solid.volume(), rel=0.05)
    lo, hi = np.array(h.bounding_box()[:3]), np.array(h.bounding_box()[3:])
    seat = _pose_mm(BUILDS)[:3, 3]
    assert np.all(lo < seat) and np.all(seat < hi)


def test_fork_builds_too():
    # recorded, never an error
    assert generate_holder(RunConfig(utensil="fork"), BUILDS).outcome in ("built", "refused")


def test_clip_by_path(tmp_path):
    copy_example_clip(tmp_path)
    request = HolderRequest(clip=str(tmp_path / "band.stl"))
    assert load_request_clip(request).name == "band"
    assert generate_holder(RunConfig(), BUILDS, request).outcome == "built"


def test_request_scale_out_of_bounds_is_refused_before_building():
    with pytest.raises(ConfigError, match="scale factor"):
        generate_holder(RunConfig(), BUILDS, HolderRequest(scale=2.5))


def test_run_overrides_are_refused():
    with pytest.raises(ConfigError, match="holder"):
        generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("joint.elbow", 1.0),)))


def test_screw_with_no_room_is_refused():
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.knob_room_mm", 60.0),)))
    assert h.outcome == "refused" and h.screw_side is None and h.attaches_to == ()
    assert h.holder is None and h.screw is None and h.test_piece is None and h.mass_g is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "35", True])
def test_band_position_must_be_a_finite_number(bad):
    with pytest.raises(ConfigError, match="band position toward the fingers"):
        generate_holder(RunConfig(), BUILDS, HolderRequest(toward_fingers_mm=bad))


# --- Refusals, warnings, left arm and repeatability (design section 5.7) -------------------------------------------


def stl(mesh: trimesh.Trimesh) -> bytes:
    return mesh.export(file_type="stl")


def mirror_z(solid: m3.Manifold) -> m3.Manifold:
    return solid.mirror((0.0, 0.0, 1.0))


def _on_axis(h, radius: float, z_low: float, z_high: float) -> m3.Manifold:
    """A plain cylinder on the screw's axis, in the thread frame's heights (0 at the boss's outer face, + toward the
    handle), placed in the holder's frame."""
    cylinder = m3.Manifold.cylinder(z_high - z_low, radius, quality=96).translate([0.0, 0.0, z_low])
    return cylinder.transform(np.asarray(h.thread_placement)[:3])


def _hole_radius() -> float:
    return S.screw_diameter_mm / 2 + S.thread_clearance_mm


def filled(h) -> m3.Manifold:
    """The holder with its threaded hole filled by a plain cylinder, so the thread's handedness does not count."""
    return to_manifold(h.holder) + _on_axis(h, _hole_radius() + 0.01, -S.screw_pitch_mm - 1.0, 40.0)


def thread_handedness(h) -> str:
    """The helix direction of the threaded hole's crest, measured in the thread frame as in Task 5."""
    void = _on_axis(h, _hole_radius() + 0.01, 1.0, S.boss_length_mm - 1.0) - to_manifold(h.holder)
    local = void.transform(np.linalg.inv(np.asarray(h.thread_placement))[:3])
    # The hole's thread starts one pitch outside the boss's face, with 48 rings of points a pitch: slice on rings.
    z0 = S.screw_pitch_mm
    turn = _turn(crest_angle_deg(local, z0 + S.screw_pitch_mm / 4) - crest_angle_deg(local, z0))
    assert abs(abs(turn) - 90.0) < 8.0, turn          # a quarter pitch turns the crest a quarter turn
    return "right" if turn > 0 else "left"


# BUILDS before Task 8b: level 1 rejects it (the spoon passes 4.5 mm through the curled fingers of the model hand).
LEVEL_1_REJECTS = Pose(40.0, 14.0, 0.0, 70.0, 0.0, 0.0)
SHARED_POSES = sorted(name for name, value in vars(holder_poses).items() if isinstance(value, Pose))


def test_a_pose_level_1_rejects_is_refused():
    h = generate_holder(RunConfig(), LEVEL_1_REJECTS)
    assert h.outcome == "refused" and h.reason == REJECTED_REASON
    assert h.holder is None and h.screw is None and h.test_piece is None and h.mass_g is None
    # the band is placed first, so its warnings are still given
    assert BAND_OVERLAPS.format(o=h.band.fit.overlap_mm) in h.warnings
    # level 1's hand check off: not refused for passing through the hand
    assert generate_holder(RunConfig(check_hand=False), LEVEL_1_REJECTS).reason != REJECTED_REASON


@pytest.fixture(scope="module")
def level_1_sim():
    return build(RunConfig())


def test_every_shared_pose_is_checked():
    assert {"BUILDS", "BACK_OF_HAND", "ON_SKIN", "THROUGH_BAND", "THROUGH_PLATE", "NARROW_BRIDGE",
            "POSE_A"} <= set(SHARED_POSES)


@pytest.mark.parametrize("name", SHARED_POSES)
def test_shared_pose_is_accepted_by_level_1(name, level_1_sim):
    # Level 1's own test (evaluate.evaluate_pose): no more than [search] hand_overlap_mm of overlap with the hand.
    level_1_sim.set_pose(getattr(holder_poses, name))
    assert not passes_through_hand(RunConfig(), level_1_sim, run_defaults(RunConfig()))


def test_handle_on_the_skin_is_refused():
    h = generate_holder(RunConfig(), ON_SKIN)
    assert h.outcome == "refused"
    assert h.reason.startswith("No room for the pocket between the utensil and the hand: its wall is ")
    assert h.reason.endswith(f" mm thick there, where {S.wall_mm:g} mm is needed.")
    assert h.holder is None and h.screw is None


def test_utensil_through_the_band_is_refused():
    h = generate_holder(RunConfig(), THROUGH_BAND)
    assert h.outcome == "refused" and h.reason.startswith("The utensil passes through the clip's band")
    assert h.reason == BAND_CUT_IN_TWO
    assert h.holder is None and h.screw is None


def test_utensil_through_the_plate_is_refused_with_the_band_left_thin():
    h = generate_holder(RunConfig(), THROUGH_PLATE)
    assert h.outcome == "refused" and h.holder is None
    head = "The utensil passes through the clip's band: the band is left "
    assert h.reason.startswith(head) and h.reason.endswith(f" mm thick where {S.wall_mm:g} mm is needed.")
    assert float(h.reason[len(head):].split(" mm")[0]) == pytest.approx(1.75, abs=0.06)   # 3.5 mm plate, half cut


def test_screw_unreachable_is_refused():
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.knob_room_mm", 60.0),)))
    assert h.outcome == "refused" and h.reason.startswith("The screw cannot be reached: on both sides of the handle")
    head = "The screw cannot be reached: on both sides of the handle the knob's room meets "
    what, rest = h.reason[len(head):].split(" (by ")
    assert what in ("the hand", "the band", "the hand and the band")
    assert rest.endswith(" mm on the nearer side).") and float(rest.split(" mm")[0]) > 0
    # warnings are given for refused holders too, wherever the numbers exist
    assert BAND_OVERLAPS.format(o=h.band.fit.overlap_mm) in h.warnings


def test_back_of_the_hand_builds_on_the_arm():      # acceptance check 5
    h = generate_holder(RunConfig(), BACK_OF_HAND)
    assert h.outcome == "built" and "arm" in h.attaches_to
    assert any(w.startswith("The pocket is fused to the clip's springy arm") for w in h.warnings)
    # the arm springs open by the band's overlap, which is not zero at scale 1.00
    assert ON_THE_ARM + ON_THE_ARM_MOVES.format(o=h.band.fit.overlap_mm) in h.warnings


def test_overlap_warning_at_scale_one(built):
    h = built
    assert any(w.startswith("The band overlaps the model hand by ") for w in h.warnings) == \
        (h.band.fit.overlap_mm > S.warn_overlap_mm)
    assert h.band.fit.overlap_mm > S.warn_overlap_mm          # the example band at scale 1.00: 3.5 mm


def test_no_overlap_warning_when_raised(built):
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.warn_overlap_mm", 10.0),)))
    assert not any(w.startswith("The band overlaps the model hand by ") for w in h.warnings)


def test_left_arm_is_the_mirror_with_a_right_handed_thread():     # Review Focus 5 and acceptance check 7
    for closed_end in ("thumb", "little_finger"):
        r = generate_holder(RunConfig(), BUILDS, HolderRequest(closed_end=closed_end))
        l = generate_holder(RunConfig(person=Person(arm="left")), BUILDS, HolderRequest(closed_end=closed_end))
        assert r.outcome == "built" and l.outcome == "built", (closed_end, r.reason, l.reason)
        a, b = filled(l), mirror_z(filled(r))
        assert ((a - b) + (b - a)).volume() < 1e-3 * a.volume()
        assert thread_handedness(l) == "right" and thread_handedness(r) == "right"
        # the helper tells them apart: the right arm's holder mirrored, threaded hole and all, is left-handed
        mirrored = SimpleNamespace(holder=to_trimesh(mirror_z(to_manifold(r.holder))),
                                   thread_placement=l.thread_placement)
        assert thread_handedness(mirrored) == "left"
        assert stl(l.screw) == stl(r.screw)
        assert l.warnings == r.warnings


def test_repeatable_bytes(built):                   # acceptance check 8
    b = generate_holder(RunConfig(), BUILDS)
    assert stl(built.holder) == stl(b.holder) and stl(built.screw) == stl(b.screw)
    assert built.warnings == b.warnings and built.reason == b.reason


def test_narrow_bridge_is_refused_at_the_defaults():
    h = generate_holder(RunConfig(), NARROW_BRIDGE)
    assert h.outcome == "refused" and h.holder is None
    head = "No solid path from the clip to the pocket: the bridge is "
    assert h.reason.startswith(head)
    assert h.reason.endswith(f" mm² at its narrowest, where {S.bridge_min_area_mm2:g} mm² is needed.")
    assert float(h.reason[len(head):].split(" mm²")[0]) < S.bridge_min_area_mm2


def test_narrow_bridge_is_refused():
    # BUILDS's pocket stands 10.5 mm off the plate: planes between the block and the band cut only the bridge
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.bridge_min_area_mm2", 1e6),)))
    assert h.outcome == "refused" and h.holder is None
    head = "No solid path from the clip to the pocket: the bridge is "
    assert h.reason.startswith(head) and h.reason.endswith(" mm² at its narrowest, where 1e+06 mm² is needed.")
    area = float(h.reason[len(head):].split(" mm²")[0])
    assert S.bridge_min_area_mm2 < area < 1e6           # at the default minimum the same pose builds (the fixture)


def test_pocket_and_band_apart_is_refused(monkeypatch):
    # Constructed: no pose has been found where the bridge fails to join (inside the footprint it may reach the
    # band even within the hand), so the bridge is taken away.
    monkeypatch.setattr(assemble, "_bridge", lambda *args, **kwargs: m3.Manifold())
    h = generate_holder(RunConfig(), BUILDS)            # the pocket stands off the plate
    assert h.outcome == "refused" and h.reason == NOT_ONE_PIECE and h.holder is None


def test_screw_toward_the_hand_is_warned(monkeypatch):
    # Constructed: no pose has been found where only the side toward the hand has room (a scan of 96 poses found
    # none), so the side away from the hand is reported as meeting the hand and the other side as clear. At pose A
    # the knob room toward the hand meets only the hand, which is not part of the holder, so the holder still builds.
    calls = []

    def first_side_blocked(knob_room, skin, band):
        calls.append(knob_room)
        return (True, False) if len(calls) == 1 else (False, False)

    monkeypatch.setattr(assemble, "_knob_room_meets", first_side_blocked)
    h = generate_holder(RunConfig(), POSE_A)
    assert len(calls) == 2
    assert h.outcome == "built" and h.screw_side == "toward the hand"
    assert h.warnings[-1] == SCREW_TOWARD_HAND


def test_library_fault_is_an_error(monkeypatch):
    def fault(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(assemble, "_bridge", fault)
    h = generate_holder(RunConfig(), BUILDS)
    assert h.outcome == "error" and h.holder is None
    assert h.reason == ("Error: the holder is not one closed solid (RuntimeError: boom). This is a fault in easybite, "
                        "not a property of the pose.")
    assert BAND_OVERLAPS.format(o=h.band.fit.overlap_mm) in h.warnings


@pytest.mark.parametrize("where", ["build", "place_band"])
def test_a_fault_while_building_the_model_or_placing_the_band_is_an_error(monkeypatch, where):
    def fault(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(assemble, where, fault)
    h = generate_holder(RunConfig(), BUILDS)
    assert h.outcome == "error" and h.holder is None and h.right_solid is None
    assert h.reason == ("Error: the holder is not one closed solid (RuntimeError: boom). This is a fault in easybite, "
                        "not a property of the pose.")


def test_a_mistake_found_while_placing_the_band_still_raises(monkeypatch):
    def mistake(*args, **kwargs):
        raise ConfigError("the band's closed end cannot be moved clear of the palm")

    monkeypatch.setattr(assemble, "place_band", mistake)
    with pytest.raises(ConfigError, match="closed end"):
        generate_holder(RunConfig(), BUILDS)


def test_pose_a_at_scale_1_25_is_refused_for_its_bridge_in_the_hand():
    # A real case, found when the check was added (final review, 2026-12-19): at scale 1.25 the example band barely
    # overlaps the model hand (0.05 mm), but at pose A the bridge's hull within the footprint goes about 1.1 mm into
    # it. At scale 1.00 (overlap 3.5 mm) and 1.5 (2.5 mm) the same pose builds.
    h = generate_holder(RunConfig(), POSE_A, HolderRequest(scale=1.25))
    assert h.outcome == "refused" and h.holder is None
    o = h.band.fit.overlap_mm
    head = "The bridge goes "
    assert h.reason.startswith(head)
    d = float(h.reason[len(head):].split(" mm")[0])
    assert h.reason == assemble.BRIDGE_IN_HAND.format(d=d, o=o) and d > o + assemble.WALL_TOLERANCE_MM


def test_a_bridge_deeper_in_the_hand_than_the_band_is_refused(monkeypatch):
    # Constructed, beside the real case above: at BUILDS (scale 1.00), which builds, the whole footprint ball is
    # added to the bridge; it reaches into the palm well past the band's 3.5 mm overlap.
    real = assemble._bridge
    monkeypatch.setattr(assemble, "_bridge", lambda block, footprint, boss, skin, ball, cut:
                        real(block, footprint, boss, skin, ball, cut) + (ball - cut))
    h = generate_holder(RunConfig(), BUILDS)
    assert h.outcome == "refused" and h.holder is None and h.right_solid is not None
    head = "The bridge goes "
    o = h.band.fit.overlap_mm
    assert h.reason.startswith(head)
    assert h.reason.endswith(f" mm into the model hand, deeper than the band's own overlap ({o:.1f} mm).")
    assert float(h.reason[len(head):].split(" mm")[0]) > o + 0.05
    assert h.reason == assemble.BRIDGE_IN_HAND.format(d=float(h.reason[len(head):].split(" mm")[0]), o=o)
    # warnings are given as for the other refusals
    assert BAND_OVERLAPS.format(o=o) in h.warnings


def test_open_solid_is_an_error(monkeypatch):
    monkeypatch.setattr(assemble, "_closed", lambda solid: None)
    h = generate_holder(RunConfig(), BUILDS)
    assert h.outcome == "error" and h.holder is None
    assert h.reason.startswith("Error: the holder is not one closed solid (")
    assert h.reason.endswith("). This is a fault in easybite, not a property of the pose.")


def test_config_error_inside_the_geometry_still_raises():
    with pytest.raises(ConfigError, match="holder.screw_diameter_mm"):
        generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.screw_diameter_mm", 5.0),)))


# --- The owner's clips (Task 13b) ----------------------------------------------------------------------------------

MODELS = Path(__file__).resolve().parent.parent / "models"
OWNER_CLIPS = pytest.mark.skipif(not (MODELS / "hand-support-for-fork-and-spoon.toml").exists(),
                                 reason="the owner's clip files are not in this checkout")
_REFUSALS = (REJECTED_REASON, assemble.SCREW_UNREACHABLE, BAND_CUT_IN_TWO, assemble.BAND_TOO_THIN,
             assemble.NO_ROOM_FOR_POCKET, NOT_ONE_PIECE, assemble.BRIDGE_TOO_NARROW, assemble.BRIDGE_IN_HAND)


@OWNER_CLIPS
@pytest.mark.parametrize("name", ["hand-support-for-fork-and-spoon.stl", "hand-support-for-fork-and-spoon-toast.stl"])
def test_a_holder_on_the_owners_clip_is_built_or_refused_never_an_error(name):
    """Their repaired bands have bodies that touch themselves; the holder is still one closed solid that reads back."""
    request = HolderRequest(clip=str(MODELS / name))
    h = generate_holder(RunConfig(), POSE_A, request)
    assert h.outcome in ("built", "refused"), h.reason
    if h.outcome == "refused":
        assert any(h.reason.startswith(r.split("{")[0]) for r in _REFUSALS), h.reason
        return
    assert h.holder.is_watertight and len(to_manifold(h.holder).decompose()) == 1
    again = trimesh.load_mesh(trimesh.util.wrap_as_stream(stl(h.holder)), file_type="stl")
    assert again.is_watertight and len(again.faces) == len(h.holder.faces)
    twice = generate_holder(RunConfig(), POSE_A, request)
    assert stl(twice.holder) == stl(h.holder)
    assert stl(twice.screw) == stl(h.screw) and stl(twice.test_piece) == stl(h.test_piece)


def _one_piece_touching_itself() -> m3.Manifold:
    """Two 10 × 10 × 20 mm boxes meeting along the edge x = y = 10, joined above by a bar: one piece that touches
    itself along that edge below the bar."""
    first = m3.Manifold.cube((10.0, 10.0, 20.0))
    second = m3.Manifold.cube((10.0, 10.0, 20.0)).translate((10.0, 10.0, 0.0))
    bar = m3.Manifold.cube((10.0, 10.0, 5.0)).translate((5.0, 5.0, 15.0))
    return m3.Manifold.batch_boolean([first, second, bar], m3.OpType.Add)


def test_written_meshes_part_a_solid_that_touches_itself():
    """The holder's and the output's last step parts self-contacts, so what is written reads back closed."""
    from easybite.holder.output import _closed_mesh
    from easybite.holder.solid import reads_back_closed
    solid = _one_piece_touching_itself()
    raw = to_trimesh(solid)
    assert len(solid.decompose()) == 1 and len(np.unique(raw.vertices, axis=0)) < len(raw.vertices)
    for mesh in (assemble._closed(solid), _closed_mesh(solid, "test solid")):
        assert mesh is not None and reads_back_closed(mesh)
        again = trimesh.load_mesh(trimesh.util.wrap_as_stream(stl(mesh)), file_type="stl")
        assert again.is_watertight and len(again.faces) == len(mesh.faces)
        assert mesh.volume == pytest.approx(solid.volume(), rel=1e-4)


# --- Strap openings (Task 2) ---------------------------------------------------------------------------------------

def strap_space_filled(h) -> float:
    """The volume (mm³) of a right arm's holder in its strap room outside the band, and in the openings themselves."""
    straps, holder = strap_openings(h.band, h.settings, True), to_manifold(h.holder)
    return (holder ^ (straps.room - h.band.solid)).volume() + (holder ^ straps.openings).volume()


@OWNER_CLIPS
def test_plain_clip_holder_has_two_strap_openings():
    request = HolderRequest(clip=str(MODELS / "hand-support-for-fork-and-spoon.stl"))
    h = generate_holder(RunConfig(), POSE_A, request)
    assert h.outcome == "built" and h.strap_openings == 2 and STRAP_IN_THE_WAY not in h.warnings
    straps = strap_openings(h.band, h.settings, True)
    # Review Focus 2: nothing but the band in the strap space (the strap's path lies over the part's own material)
    assert strap_space_filled(h) < 1e-3
    assert stl(h.holder) == stl(generate_holder(RunConfig(), POSE_A, h.request).holder)


def test_a_clip_with_its_own_openings_gets_none_and_ignores_the_request():     # Review Focus 4
    on = generate_holder(RunConfig(), BUILDS)
    off = generate_holder(RunConfig(), BUILDS, HolderRequest(strap_openings=False))
    assert on.strap_openings == off.strap_openings == 0 and stl(on.holder) == stl(off.holder)


def test_forced_openings_on_the_example_band(tmp_path):
    clip = strap_clip(tmp_path, plain=True, strap_openings=True)
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip)))
    assert h.outcome == "built" and h.strap_openings == 2 and len(to_manifold(h.holder).decompose()) == 1
    assert strap_space_filled(h) < 1e-3


def test_left_arm_mirrors_the_openings(tmp_path):                              # Review Focus 3
    req = HolderRequest(clip=str(strap_clip(tmp_path, plain=True, strap_openings=True)))
    r = generate_holder(RunConfig(), BUILDS, req)
    l = generate_holder(RunConfig(person=Person(arm="left")), BUILDS, req)
    assert r.strap_openings == l.strap_openings == 2
    a, b = filled(l), mirror_z(filled(r))
    assert ((a - b) + (b - a)).volume() < 1e-3 * a.volume() and thread_handedness(l) == "right"


def test_too_narrow_band_warns(tmp_path):
    clip = strap_clip(tmp_path, plain=True, strap_openings=True)
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip), scale=0.6))
    assert any(w.startswith("The band is too narrow for the strap openings (") for w in h.warnings)
    assert h.strap_openings == 0
    assert h.warnings[-1].startswith("The band is too narrow")


def test_the_request_can_turn_openings_off(tmp_path):
    clip = strap_clip(tmp_path, plain=True, strap_openings=True)
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip), strap_openings=False))
    assert h.strap_openings == 0 and not any("strap openings" in w for w in h.warnings)


# Pose B of the worn test (results/forward-holds/wrist-fixed-spoon, label B), as its holder.json gives it.
WORN_B = Pose(-20.20123, 49.7312, 46.530498, 22.057501, -30.519362, 5.410551)


@OWNER_CLIPS
@pytest.mark.parametrize("arm", ["right", "left"])
def test_plain_clip_little_finger_side_builds_with_openings(arm):
    """The little-finger side end to end, with openings, for either arm. Pose B at scale 1.1 there was an error when
    the openings were 6 mm in and cut from the part's own material (final review); at 10.5 mm that cut no longer
    fails here, so this guards the path rather than the sliver itself. Pose A there, the other such case, now gets no
    openings: its pocket is in the strap's way (tested below)."""
    request = HolderRequest(clip=str(MODELS / "hand-support-for-fork-and-spoon.stl"), closed_end="little_finger",
                            scale=1.1)
    h = generate_holder(RunConfig(person=Person(arm=arm)), WORN_B, request)
    assert (h.outcome, h.reason, h.strap_openings) == ("built", BUILT, 2)
    assert len(to_manifold(h.holder).decompose()) == 1


# A pose on the plain clip (thumb side) whose bridge, before the strap's path was kept clear, filled 80-87% of the
# plate opening's footprint 4-10 mm beyond the plate's outer face, just outside the opening's 4 mm room (final review).
STRAP_PATH_BLOCKED = Pose(45.0, 14.0, -15.0, 30.0, 0.0, 0.0)


@OWNER_CLIPS
def test_the_strap_path_past_the_free_end_is_kept_clear():
    h = generate_holder(RunConfig(), STRAP_PATH_BLOCKED, HolderRequest(clip=str(MODELS / "hand-support-for-fork-and-spoon.stl")))
    if h.outcome == "refused":           # keeping the path clear may cut the bridge off or thin it: an existing refusal
        assert h.reason != BUILT and h.right_solid is not None
        return
    assert h.outcome == "built" and h.strap_openings == 2
    solid = to_manifold(h.holder)
    for part, outward in (("plate", 1.0), ("arm", -1.0)):
        pb = h.band.parts[part].bounding_box()
        opening = [p for p in strap_openings(h.band, h.settings, True).openings.decompose()
                   if (p ^ h.band.parts[part]).volume() > 1.0][0].bounding_box()
        # the strap's path: the opening's width, from the opening past the free end (thumb side: toward -z), 0.1 to
        # 2.9 mm above the part's outer face
        outer = pb[4] if outward > 0 else pb[1]
        y0, y1 = sorted((outer + outward * 0.1, outer + outward * 2.9))
        path = m3.Manifold.cube((opening[3] - opening[0], y1 - y0, opening[5] - pb[2] + 2.0)).translate(
            (opening[0], y0, pb[2] - 2.0))
        assert (solid ^ path).volume() < 1e-3, part


def thinnest_pocket_wall(monkeypatch, cfg: RunConfig, pose: Pose, request: HolderRequest):
    """The holder, and the thinnest wall of its pocket anywhere over the pocket's surface (mm; None if every wall is at
    least 50 mm): ``pocket_wall`` run on the same solid with a 50 mm wall and the whole of space as the hand."""
    everywhere, found = m3.Manifold.cube((5000.0, 5000.0, 5000.0), center=True), {}
    check = assemble.pocket_wall

    def spy(solid, way_in, T, mouth_x, point, axis, diameter, wall, near_hand):
        found["t"] = check(solid, way_in, T, mouth_x, point, axis, diameter, 50.0, lambda: everywhere)
        return check(solid, way_in, T, mouth_x, point, axis, diameter, wall, near_hand)

    monkeypatch.setattr(assemble, "pocket_wall", spy)
    return generate_holder(cfg, pose, request), found.get("t")


@OWNER_CLIPS
@pytest.mark.parametrize("arm", ["right", "left"])
def test_a_pocket_in_the_strap_way_gets_no_openings_and_keeps_its_walls(monkeypatch, arm):
    """Plain clip, pose A, little-finger side: the pocket lies in the strap's path. Its walls are never cut for the
    strap; no openings are cut and a warning says so (re-review, 2026-12-19)."""
    request = HolderRequest(clip=str(MODELS / "hand-support-for-fork-and-spoon.stl"), closed_end="little_finger")
    h, wall = thinnest_pocket_wall(monkeypatch, RunConfig(person=Person(arm=arm)), POSE_A, request)
    assert (h.outcome, h.strap_openings) == ("built", 0)
    assert h.warnings[-1] == STRAP_IN_THE_WAY
    assert wall is None or wall >= h.settings.wall_mm - WALL_TOLERANCE_MM


def test_the_pocket_meeting_the_strap_room_cuts_no_openings(tmp_path):
    """The example band with forced openings put under the pocket (inset 39 mm) and a 12 mm room: none are cut."""
    clip = strap_clip(tmp_path, plain=True, strap_openings=True)
    overrides = (("holder.strap_opening_inset_mm", 39.0), ("holder.strap_room_mm", 12.0))
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip), overrides=overrides))
    assert (h.outcome, h.strap_openings) == ("built", 0)
    assert h.warnings[-1] == STRAP_IN_THE_WAY and h.warnings.count(STRAP_IN_THE_WAY) == 1
    # the bridge is not narrowed for openings that are not cut: the same holder as with the openings turned off
    off = generate_holder(RunConfig(), BUILDS, HolderRequest(clip=str(clip), overrides=overrides, strap_openings=False))
    assert stl(h.holder) == stl(off.holder)
