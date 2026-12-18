"""The screw, its thread, the boss and threaded hole on the pocket wall, and the pocket test piece."""

from __future__ import annotations

from functools import cache

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.holder.output import write_pocket_test
from easybite.holder.pocket import Pocket, build_pocket
from easybite.holder.screw import KNOB_TRAVEL_MM, ScrewParts, pocket_test_piece, screw_parts, thread_rod
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_manifold
from easybite.utensil import example_utensil
from easybite.values import load_defaults

S = holder_settings(load_defaults())


def mm_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(mesh.vertices) * 1000.0, mesh.faces, process=False)


@cache
def _pocket() -> Pocket:
    return build_pocket(example_utensil("spoon"), 1, S)


@cache
def _parts() -> ScrewParts:
    return screw_parts(_pocket(), S)


def crest_angle_deg(rod: m3.Manifold, z: float) -> float:
    """The angle (degrees, counter-clockwise from +x) of the rod's section at height ``z``, taken at its crest."""
    section = rod.slice(z)
    points = np.vstack([np.asarray(p, dtype=float) for p in section.to_polygons()])
    radius = np.hypot(points[:, 0], points[:, 1])
    crest = points[radius > radius.max() - 1e-6]
    return float(np.degrees(np.angle(np.exp(1j * np.arctan2(crest[:, 1], crest[:, 0])).mean())))


def _turn(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def test_thread_is_right_handed():
    rod = thread_rod(10, 2.5, 10)
    # A quarter pitch up, a right-handed thread's crest has turned a quarter turn counter-clockwise.
    assert _turn(crest_angle_deg(rod, 0.625) - crest_angle_deg(rod, 0.0)) == pytest.approx(90, abs=8)
    assert _turn(crest_angle_deg(rod, 2.5) - crest_angle_deg(rod, 0.0)) == pytest.approx(0, abs=8)


def test_thread_size():
    rod = thread_rod(10, 2.5, 10)
    box = rod.bounding_box()
    assert box[2] == pytest.approx(0.0, abs=1e-6) and box[5] == pytest.approx(10.0, abs=1e-6)
    assert max(abs(box[3]), abs(box[4])) <= 5.0 + 1e-6 and max(abs(box[0]), abs(box[1])) <= 5.0 + 1e-6
    radius = np.hypot(*np.asarray(rod.slice(5.0).to_polygons()[0]).T)
    assert radius.max() == pytest.approx(5.0, abs=0.01)
    assert radius.min() == pytest.approx(5.0 - 0.54 * 2.5, abs=0.01)
    assert rod.status() == m3.Error.NoError


def test_screw_goes_into_its_hole():
    sp = _parts()
    # the threaded part only: the screw above its knob (the screw's own frame, knob on 0 <= z <= knob_height)
    # and short of its tip, which reaches 2 mm past the handle's face, where the hole stops
    threaded = sp.screw ^ m3.Manifold.cube([200, 200, sp.length_mm - 2.0]).translate([-100, -100, S.knob_height_mm])
    assert threaded.volume() > 100.0
    assert (threaded - sp.hole_in_screw_frame()).volume() == pytest.approx(0, abs=1e-2)


def test_screw_size():
    p, sp = _pocket(), _parts()
    box = sp.screw.bounding_box()
    assert box[2] == pytest.approx(0.0, abs=1e-6)
    assert box[5] == pytest.approx(S.knob_height_mm + sp.length_mm, abs=1e-6)
    assert box[3] - box[0] == pytest.approx(S.knob_diameter_mm, abs=0.5)
    assert sp.screw.status() == m3.Error.NoError and len(sp.screw.decompose()) == 1
    # The threaded length reaches from the boss's outer face to 2 mm past the handle's pressed face.
    to_face = np.linalg.norm(p.pressed_point - _boss_outer_face_centre(p, sp))
    assert sp.length_mm == pytest.approx(to_face + 2.0, abs=1e-6)


def _boss_outer_face_centre(p: Pocket, sp: ScrewParts) -> np.ndarray:
    return (sp.placement @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]


def test_screw_axis_and_boss_sit_on_the_screws_side():
    p, sp = _pocket(), _parts()
    toward_screw = p.side * p.axes[:, 2]
    origin = _boss_outer_face_centre(p, sp)
    assert np.dot(origin - p.pressed_point, toward_screw) == pytest.approx(np.linalg.norm(origin - p.pressed_point))
    # the screw's tip direction (thread frame +z) points toward the handle
    assert np.dot(sp.placement[:3, 2], toward_screw) == pytest.approx(-1.0)
    assert np.linalg.det(sp.placement[:3, :3]) == pytest.approx(1.0)       # a rotation, never a mirror
    assert sp.boss.volume() > 0 and len(sp.boss.decompose()) == 1
    box = sp.boss.bounding_box()
    assert np.dot(origin - p.pressed_point, toward_screw) > S.boss_length_mm
    # the boss is S.boss_length_mm long beyond the block's outer face and S.screw_diameter_mm + 2 wall across
    assert (np.asarray(box[3:]) - np.asarray(box[:3])).max() >= S.screw_diameter_mm + 2 * S.wall_mm - 1e-6


def test_knob_room_holds_the_knob_and_a_finger():
    sp = _parts()
    # In the thread frame (+z toward the handle, z = 0 at the boss's outer face) the knob sits outward of z = 0, at
    # most KNOB_TRAVEL_MM out when the screw is backed off.
    knob = m3.Manifold.cylinder(S.knob_height_mm, S.knob_diameter_mm / 2, quality=64).translate(
        [0, 0, -(S.knob_height_mm + KNOB_TRAVEL_MM)]).transform(sp.placement[:3])
    assert (knob - sp.knob_room).volume() == pytest.approx(0, abs=1e-2)
    finger = m3.Manifold.cylinder(1.0, S.knob_diameter_mm / 2 + S.knob_room_mm - 0.1, quality=64).translate(
        [0, 0, -(S.knob_height_mm + KNOB_TRAVEL_MM + S.knob_room_mm)]).transform(sp.placement[:3])
    assert (finger - sp.knob_room).volume() < 1.0
    assert sp.knob_room.status() == m3.Error.NoError


def test_test_piece_is_one_closed_solid_and_holds_the_utensil():
    p = _pocket()
    piece = pocket_test_piece(p, _parts())
    assert len(piece.decompose()) == 1 and piece.status() == m3.Error.NoError
    utensil = to_manifold(mm_mesh(example_utensil("spoon").mesh))
    assert (piece ^ utensil).volume() < 1e-3


def test_test_piece_has_a_threaded_hole_through_the_boss_and_wall():
    p, sp = _pocket(), _parts()
    piece = pocket_test_piece(p, sp)
    # an unthreaded probe of the screw's minor diameter passes through the boss and the wall without touching them
    minor = S.screw_diameter_mm - 2 * 0.54 * S.screw_pitch_mm
    probe = m3.Manifold.cylinder(sp.length_mm, minor / 2 - 0.2, quality=48).transform(sp.placement[:3])
    assert (piece ^ probe).volume() < 1e-2
    # and the hole removed material the plain boss had
    assert (piece ^ m3.Manifold.cylinder(sp.length_mm, S.screw_diameter_mm / 2 + S.thread_clearance_mm + 0.5,
                                         quality=48).transform(sp.placement[:3])).volume() < \
           (pocket_test_piece_without_hole(p, sp) ^ m3.Manifold.cylinder(
               sp.length_mm, S.screw_diameter_mm / 2 + S.thread_clearance_mm + 0.5,
               quality=48).transform(sp.placement[:3])).volume()


def pocket_test_piece_without_hole(p: Pocket, sp: ScrewParts) -> m3.Manifold:
    return (p.block + sp.boss) - p.way_in


def test_pocket_test_files(tmp_path):
    paths = write_pocket_test(tmp_path, "spoon")
    assert [p.name for p in paths] == ["pocket-test.stl", "screw.stl", "utensil.stl"]
    assert all(trimesh.load(p).is_watertight for p in paths)
    assert [p.read_bytes() for p in paths] == [p.read_bytes() for p in write_pocket_test(tmp_path / "again", "spoon")]


def test_pocket_test_utensil_file_is_the_utensil_in_millimetres(tmp_path):
    paths = write_pocket_test(tmp_path, "spoon")
    written = trimesh.load(paths[2])
    spoon = mm_mesh(example_utensil("spoon").mesh)
    assert written.bounds == pytest.approx(spoon.bounds, abs=1e-3)


def test_pocket_test_refuses_other_settings(tmp_path):
    from easybite.values import ConfigError
    with pytest.raises(ConfigError, match="only holder settings"):
        write_pocket_test(tmp_path, "spoon", {"bite.food_mass_g": 20})


def _beyond_pressed_face(parts: ScrewParts, margin: float = 1e-3) -> m3.Manifold:
    """The half-space past the handle's pressed face plane (thread frame z > face), in the utensil frame."""
    face = parts.length_mm - 2.0
    return m3.Manifold.cube([400, 400, 100]).translate([-200, -200, face + margin]).transform(parts.placement[:3])


def test_hole_removes_nothing_beyond_the_pressed_face():
    p, sp = _pocket(), _parts()
    far = _beyond_pressed_face(sp)
    assert (pocket_test_piece(p, sp) ^ far).volume() == pytest.approx(
        (pocket_test_piece_without_hole(p, sp) ^ far).volume(), abs=1e-6)
    assert (sp.hole ^ far).volume() == pytest.approx(0, abs=1e-6)


def _thin_spoon():
    import dataclasses
    spoon = example_utensil("spoon")
    squashed = trimesh.Trimesh(np.asarray(spoon.mesh.vertices) * [1.0, 1.0, 0.5], spoon.mesh.faces, process=False)
    return dataclasses.replace(spoon, mesh=squashed)


def test_a_thin_handle_keeps_its_opposite_wall_intact():
    thin = _thin_spoon()
    p = build_pocket(thin, 1, S)
    handle = np.asarray(thin.mesh.vertices)[np.asarray(thin.mesh.vertices)[:, 0] < -0.039] * 1000.0
    assert np.ptp(handle[:, 2]) <= 1.5                                # the handle at its free end is 1.25 mm thick
    sp = screw_parts(p, S)
    piece = pocket_test_piece(p, sp)
    plain = (p.block + sp.boss) - p.way_in
    # the wall on the far side of the handle: everything beyond the pressed face plane is untouched by the hole
    far = _beyond_pressed_face(sp)
    assert (piece ^ far).volume() > 0
    assert (plain - piece).volume() > 0
    assert ((plain ^ far) - piece).volume() == pytest.approx(0, abs=1e-6)


def test_hole_at_places_the_hole_and_refuses_a_mirror():
    sp = _parts()
    assert (sp.hole_at(sp.placement) ^ sp.hole).volume() == pytest.approx(sp.hole.volume(), rel=1e-9)
    assert (sp.hole_at(sp.placement) - sp.hole).volume() == pytest.approx(0, abs=1e-9)
    mirror = np.diag([1.0, 1.0, -1.0, 1.0]) @ sp.placement          # a reflection in z: det -1
    with pytest.raises(ValueError, match="determinant"):
        sp.hole_at(mirror)
    # a proper rotation (the mirrored holder's axis, turned half a turn about x) is accepted and stays a thread
    turned = np.diag([1.0, -1.0, -1.0, 1.0]) @ sp.placement
    assert sp.hole_at(turned).volume() == pytest.approx(sp.hole.volume(), rel=1e-6)


@pytest.mark.parametrize("change, setting", [
    ({"screw_diameter_mm": 6.0}, "holder.screw_diameter_mm"),
    ({"screw_pitch_mm": 10.0}, "holder.screw_pitch_mm"),
    ({"knob_diameter_mm": 10.5}, "holder.knob_diameter_mm"),
])
def test_screw_settings_that_cannot_work_are_refused(change, setting):
    import dataclasses
    from easybite.values import ConfigError
    with pytest.raises(ConfigError, match=setting):
        screw_parts(_pocket(), dataclasses.replace(S, **change))
