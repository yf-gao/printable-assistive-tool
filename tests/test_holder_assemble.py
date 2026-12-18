"""The holder generated at a pose: one closed solid, the utensil seated exactly, clear of the hand but for the band."""

from __future__ import annotations

import shutil
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.evaluate import RunConfig, _utensil, build
from easybite.holder.assemble import BUILT, HolderRequest, generate_holder, load_request_clip
from easybite.hand import hand_mesh
from easybite.holder.band import _Body, keep_out
from easybite.holder.pocket import handle_axes
from easybite.holder.settings import holder_settings
from easybite.holder.solid import closed_solid, to_manifold
from easybite.person import Person
from easybite.pose import Pose, pose_matrix
from easybite.values import ConfigError, load_defaults

from holder_poses import BACK_OF_HAND, BUILDS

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


def test_left_arm_is_the_right_mirrored_with_the_hole_cut_after():
    r = generate_holder(RunConfig(), BUILDS)
    left = generate_holder(RunConfig(person=Person(arm="left")), BUILDS)
    assert left.outcome == "built" and left.screw_side == r.screw_side
    same = (left.right_solid - r.right_solid) + (r.right_solid - left.right_solid)
    assert same.volume() == pytest.approx(0, abs=1e-6)
    a, b = to_manifold(left.holder), to_manifold(r.holder).mirror((0.0, 0.0, 1.0))
    hole = r.right_solid.volume() - to_manifold(r.holder).volume()
    assert hole > 100.0
    # Only the thread's handedness differs: the left holder's thread is right-handed, the mirror's left-handed.
    # A hole on the wrong axis would differ by twice the hole.
    assert ((a - b) + (b - a)).volume() < 0.5 * hole
    assert left.screw.export(file_type="stl") == r.screw.export(file_type="stl")


def test_screw_with_no_room_is_refused():
    h = generate_holder(RunConfig(), BUILDS, HolderRequest(overrides=(("holder.knob_room_mm", 60.0),)))
    assert h.outcome == "refused" and h.screw_side is None and h.attaches_to == ()
    assert h.holder is None and h.screw is None and h.test_piece is None and h.mass_g is None




@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "35", True])
def test_band_position_must_be_a_finite_number(bad):
    with pytest.raises(ConfigError, match="band position toward the fingers"):
        generate_holder(RunConfig(), BUILDS, HolderRequest(toward_fingers_mm=bad))
