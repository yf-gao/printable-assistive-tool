"""The holder's output files. This task writes the pocket test: the test piece, the screw and the utensil."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import manifold3d as m3
import trimesh

from easybite.evaluate import _utensil
from easybite.holder.pocket import build_pocket
from easybite.holder.screw import pocket_test_piece, screw_parts
from easybite.holder.settings import holder_settings
from easybite.holder.solid import canonical, closed_solid, to_trimesh
from easybite.values import ConfigError, load_defaults

TEST_FILE, SCREW_FILE, UTENSIL_FILE = "pocket-test.stl", "screw.stl", "utensil.stl"
_SIDE = 1                      # the screw presses from the utensil's up side


def _closed_mesh(solid: m3.Manifold, what: str) -> trimesh.Trimesh:
    """``solid`` as a mesh in canonical order, or ``ConfigError`` unless it is one closed solid."""
    if solid.status() != m3.Error.NoError or len(solid.decompose()) != 1:
        raise ConfigError(f"the {what} is not one closed solid, so nothing is written")
    mesh = canonical(to_trimesh(solid))
    if not mesh.is_watertight:
        raise ConfigError(f"the {what} is not one closed solid, so nothing is written")
    return mesh


def write_pocket_test(folder: Path, utensil: str, overrides: Mapping[str, float] = {}) -> list[Path]:
    """Write the pocket test piece, the screw and the utensil (in mm, utensil frame) into ``folder``.

    ``utensil`` is ``"spoon"``, ``"fork"`` or the path of an STL. ``overrides`` are holder settings
    (``"holder.<name>"``). Returns the three paths, in that order.
    """
    settings = holder_settings(load_defaults(), overrides)
    chosen = _utensil(utensil)
    pocket = build_pocket(chosen, _SIDE, settings)
    parts = screw_parts(pocket, settings)
    millimetres = trimesh.Trimesh(chosen.mesh.vertices * 1000.0, chosen.mesh.faces, process=False)
    folder = Path(folder)
    pieces = [(TEST_FILE, pocket_test_piece(pocket, parts), "pocket test piece"),
              (SCREW_FILE, parts.screw, "screw"),
              (UTENSIL_FILE, closed_solid(millimetres), "utensil")]
    meshes = [(folder / name, _closed_mesh(solid, what)) for name, solid, what in pieces]   # all checked first
    folder.mkdir(parents=True, exist_ok=True)
    for path, mesh in meshes:
        mesh.export(path, file_type="stl")
    return [path for path, _ in meshes]
