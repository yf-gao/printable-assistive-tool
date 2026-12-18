"""Solid helpers: crack repair, canonical order, thickness by rays, surface samples."""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import pytest
import trimesh

from easybite.values import ConfigError
from easybite.holder.solid import canonical, closed_solid, surface_points, thickness


def test_closed_solid_fills_cracks():
    box = trimesh.creation.box((10, 10, 10))
    cracked = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)
    assert closed_solid(cracked).volume() == pytest.approx(1000.0, rel=1e-6)


def test_closed_solid_unions_overlapping_shells_and_drops_flat_bits():
    a = trimesh.creation.box((10, 10, 10))
    b = a.copy()
    b.apply_translation((5, 0, 0))
    flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
                           [[0, 1, 2], [1, 3, 2], [2, 1, 0], [2, 3, 1]])
    s = closed_solid(trimesh.util.concatenate([a, b, flat]))
    assert s.volume() == pytest.approx(1500.0, rel=1e-6) and len(s.decompose()) == 1


def test_closed_solid_unions_overlapping_bodies_of_one_shell():
    a = trimesh.creation.box((10, 10, 10))
    a.apply_translation((5, 5, 5))                      # [0, 10]^3
    b = trimesh.creation.box((5, 5, 5))
    b.apply_translation((7.5, 7.5, 7.5))                # [5, 10]^3: inside a, sharing the corner (10, 10, 10)
    shell = trimesh.util.concatenate([a, b])
    shell.merge_vertices()
    s = closed_solid(shell)
    assert s.volume() == pytest.approx(1000.0, rel=1e-6) and len(s.decompose()) == 1


def test_canonical_is_order_independent():
    m = trimesh.creation.icosphere()
    shuffled = trimesh.Trimesh(m.vertices, m.faces[::-1], process=False)
    assert trimesh.exchange.stl.export_stl(canonical(m)) == trimesh.exchange.stl.export_stl(canonical(shuffled))


def test_thickness_through_a_slab():
    slab = m3.Manifold.cube([20, 20, 3]).translate([-10, -10, 0])
    t = thickness(slab, np.array([[0, 0, 3.0]]), np.array([[0, 0, -1.0]]))
    assert t[0] == pytest.approx(3.0, abs=1e-6)


def test_surface_points_are_repeatable_and_outward():
    s = m3.Manifold.sphere(10, 64)
    p, n = surface_points(s, 200)
    assert np.array_equal(p, surface_points(s, 200)[0]) and np.all(np.einsum("ij,ij->i", p, n) > 0)


def test_closed_solid_turns_an_inside_out_shell():
    box = trimesh.creation.box((10, 10, 10))
    inside_out = trimesh.Trimesh(box.vertices, box.faces[:, ::-1], process=False)
    assert closed_solid(inside_out).volume() == pytest.approx(1000.0, rel=1e-6)


def test_closed_solid_refuses_a_shell_that_cannot_be_closed():
    box = trimesh.creation.box((10, 10, 10))
    faces = box.faces.copy()
    faces[0] = faces[0][::-1]                      # one face wound the other way: its edges are used twice the same way
    with pytest.raises(ConfigError, match="the mesh cannot be made into a closed solid: Not manifold"):
        closed_solid(trimesh.Trimesh(box.vertices, faces, process=False))


def test_closed_solid_refuses_a_mesh_with_no_shell_with_volume():
    flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]],
                           [[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3], [2, 1, 0], [2, 3, 1], [3, 4, 1], [3, 5, 4]])
    with pytest.raises(ConfigError, match="no shell with volume"):
        closed_solid(flat)
