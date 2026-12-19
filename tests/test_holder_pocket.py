"""The pocket and the utensil's way in, in the utensil's own frame (mm)."""

from __future__ import annotations

import shutil
from functools import cache
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.holder.pocket import Pocket, build_pocket, handle_axes
from easybite.holder.settings import holder_settings
from easybite.holder.solid import to_manifold
from easybite.utensil import example_utensil, load_utensil
from easybite.values import ConfigError, load_defaults

S = holder_settings(load_defaults())
_BACK_MM = 0.1        # gap rays start this far inside the handle, so a wall on the handle's face is still hit


def mm_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(mesh.vertices) * 1000.0, mesh.faces, process=False)


@cache
def _pocket(name: str, side: int) -> Pocket:
    return build_pocket(example_utensil(name), side, S)


def _first_hit(solid: m3.Manifold, start: np.ndarray, d: np.ndarray, entering: bool, reach: float = 20.0) -> float:
    """The distance from ``start`` along ``d`` to the first surface of ``solid`` the ray enters (or leaves)."""
    hits = sorted(solid.ray_cast(start, start + d * reach), key=lambda h: float(np.dot(np.asarray(h.position) - start, d)))
    for h in hits:
        if (float(np.dot(h.normal, d)) < 0) == entering:
            return float(np.dot(np.asarray(h.position) - start, d))
    return np.inf


def face_gaps(inside: m3.Manifold, handle: m3.Manifold, axes: np.ndarray, side: int, x: float = -20.0) -> dict:
    """The gap between the handle and the pocket's material, from the handle's faces at ``x``, along each axis."""
    centre = np.array([x, 0.0, 0.0])
    out = {}
    for name, d in (("toward_screw", side * axes[:, 2]), ("away_from_screw", -side * axes[:, 2]),
                    ("edge_plus", axes[:, 1]), ("edge_minus", -axes[:, 1])):
        face = centre + d * _first_hit(handle, centre, d, entering=False)
        start = face - d * _BACK_MM
        out[name] = _first_hit(inside, start, d, entering=True) - _BACK_MM
    out["edges"] = (out.pop("edge_plus") + out.pop("edge_minus")) / 2
    return out


def utensil_with_seat_at(tmp_path: Path, x_mm: float):
    """The example spoon with its handle seat at ``x_mm`` along the handle (STL coordinates, free end at 0)."""
    folder = resources.files("easybite").joinpath("data/utensils")
    with resources.as_file(folder.joinpath("spoon.stl")) as stl:
        shutil.copy(stl, tmp_path / "spoon.stl")
    (tmp_path / "spoon.toml").write_text(
        'kind = "spoon"\nunits = "mm"\n'
        f"handle_seat = [{x_mm}, 0, 1.25]\n"
        "handle_direction = [1, 0, 0]\nworking_end = [152.3, 0, 5.562]\nup = [-0.2079, 0, 0.9781]\nmass_g = 35\n")
    return load_utensil(tmp_path / "spoon.stl")


def test_example_handle_axes():
    a = handle_axes(example_utensil("spoon"))
    assert abs(a[:, 1] @ [0, 1, 0]) == pytest.approx(1, abs=1e-6) and abs(a[:, 2] @ [0, 0, 1]) == pytest.approx(1, abs=1e-6)
    assert np.allclose(a[:, 0], [1, 0, 0]) and np.allclose(np.cross(a[:, 0], a[:, 1]), a[:, 2])


@pytest.mark.parametrize("side", [1, -1])
def test_exact_wall_and_clearances(side):
    u = example_utensil("spoon"); p = _pocket("spoon", side); handle = to_manifold(mm_mesh(u.mesh))
    inside = p.block - p.way_in                              # the pocket's material
    assert (inside ^ handle).volume() == pytest.approx(0, abs=1e-3)
    gaps = face_gaps(inside, handle, p.axes, side)           # rays from the handle's faces at x = -20 mm
    assert gaps["away_from_screw"] == pytest.approx(0, abs=0.05)
    assert gaps["toward_screw"] == pytest.approx(0.6, abs=0.05) and gaps["edges"] == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize("side", [1, -1])
def test_pocket_reports_its_ends_and_pressed_point(side):
    p = _pocket("spoon", side)
    assert p.side == side and p.free_end_x == pytest.approx(-40, abs=1e-3) and p.mouth_x == pytest.approx(15)
    assert np.allclose(p.pressed_point, side * 1.25 * p.axes[:, 2], atol=1e-3)   # on the face toward the screw
    lo, hi = np.array(p.block.bounding_box()[:3]), np.array(p.block.bounding_box()[3:])
    assert lo[0] == pytest.approx(-40 - S.wall_mm, abs=1e-3) and hi[0] == pytest.approx(15, abs=1e-3)


def test_pocket_never_narrows_toward_its_mouth():
    u = example_utensil("spoon"); p = _pocket("spoon", 1); handle = to_manifold(mm_mesh(u.mesh))
    for s in np.arange(0, 60, 1.0):
        assert ((p.block - p.way_in) ^ handle.translate([s, 0, 0])).volume() < 1e-3


def _tapered_utensil(tmp_path: Path):
    """A spoon-like bar whose handle narrows from 12 mm wide at its free end to 8 mm at 60 mm, then runs on to 180 mm."""
    ends = [trimesh.creation.box(extents=(0.01, w, 2.5), transform=trimesh.transformations.translation_matrix((x, 0, 1.25)))
            for x, w in ((0.005, 12.0), (60.0, 8.0))]
    taper = trimesh.convex.convex_hull(np.vstack([e.vertices for e in ends]))
    bar = trimesh.creation.box(extents=(120.0, 8.0, 2.5), transform=trimesh.transformations.translation_matrix((119.0, 0, 1.25)))
    trimesh.boolean.union([taper, bar], engine="manifold").export(tmp_path / "tapered.stl")
    (tmp_path / "tapered.toml").write_text('kind = "spoon"\nunits = "mm"\nhandle_seat = [40, 0, 1.25]\n'
                                           "handle_direction = [1, 0, 0]\nworking_end = [175, 0, 1.25]\n"
                                           "up = [0, 0, 1]\nmass_g = 30\n")
    return load_utensil(tmp_path / "tapered.stl")


def test_a_handle_widest_at_its_free_end_slides_out_free(tmp_path):
    u = _tapered_utensil(tmp_path); p = build_pocket(u, 1, S); handle = to_manifold(mm_mesh(u.mesh))
    inside = p.block - p.way_in
    for s in np.arange(0, 60, 1.0):                          # the wide free end passes the narrow part of the pocket
        assert (inside ^ handle.translate([s, 0, 0])).volume() < 1e-3
    gaps = face_gaps(inside, handle, p.axes, 1, x=-20.0)     # 20 mm from the free end the handle is 10.67 mm wide,
    assert gaps["edges"] == pytest.approx(0.3 + (12.0 - 10.667) / 2, abs=0.05)   # the pocket the free end's 12 mm


def test_closed_at_the_free_end():
    u = example_utensil("spoon"); p = _pocket("spoon", 1)
    assert ((p.block - p.way_in) ^ to_manifold(mm_mesh(u.mesh)).translate([-1.0, 0, 0])).volume() > 1.0


@pytest.mark.parametrize("side", [1, -1])
def test_the_closed_end_is_an_exact_stop_on_the_free_end(side):
    u = example_utensil("spoon"); p = _pocket("spoon", side); handle = to_manifold(mm_mesh(u.mesh))
    inside = p.block - p.way_in
    assert (inside ^ handle.translate([-0.05, 0, 0])).volume() > 0.1       # 0.05 mm deeper already meets the end wall
    start, d = np.array([p.free_end_x + _BACK_MM, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])
    assert _first_hit(inside, start, d, entering=True) - _BACK_MM == pytest.approx(0, abs=0.05)
    assert _first_hit(inside, start, d, entering=False) - _BACK_MM == pytest.approx(S.wall_mm, abs=0.05)


@pytest.mark.parametrize("side", [1, -1])
def test_fork_pocket_holds_its_handle(side):
    u = example_utensil("fork"); p = _pocket("fork", side); handle = to_manifold(mm_mesh(u.mesh))
    inside = p.block - p.way_in
    assert inside.volume() > 100 and (inside ^ handle).volume() == pytest.approx(0, abs=1e-3)
    gaps = face_gaps(inside, handle, p.axes, side)
    assert gaps["away_from_screw"] == pytest.approx(0, abs=0.05) and gaps["toward_screw"] == pytest.approx(0.6, abs=0.05)


def test_seat_too_far_from_the_free_end_is_refused(tmp_path):
    u = utensil_with_seat_at(tmp_path, x_mm=130)             # the example spoon, seat moved toward the bowl
    with pytest.raises(ConfigError) as e:
        build_pocket(u, 1, S)
    # both causes are named: the seat's distance from the free end and how far the pocket runs past the seat
    assert str(e.value) == ("the pocket would reach the bowl: the handle seat is 130 mm from the handle's free end "
                            "and the pocket runs holder.depth_beyond_seat_mm (15 mm) past the seat. Put handle_seat "
                            "nearer the handle's free end, or lower holder.depth_beyond_seat_mm.")


def test_side_must_be_plus_or_minus_one():
    with pytest.raises(ValueError, match="side"):
        build_pocket(example_utensil("spoon"), 0, S)
