"""Shared test helpers. Each is added by the task that first needs it."""

from __future__ import annotations

import tomllib
from importlib import resources
from pathlib import Path

import numpy as np
import trimesh


def _toml_value(v) -> str:
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple, np.ndarray)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(float(v)) if isinstance(v, float) else repr(v)


def variant(tmp_path: Path, **changes) -> tuple[Path, Path]:
    """The example spoon's STL and description copied into ``tmp_path`` with changes.

    A change named after a description field sets it (``None`` removes it).
    ``scale_mesh=f`` scales the mesh vertices, ``scale_points=f`` scales
    ``handle_seat`` and ``working_end``, ``remove_face=i`` deletes face ``i``
    so the mesh is no longer closed. Returns ``(stl_path, description_path)``.
    """
    folder = resources.files("easybite").joinpath("data/utensils")
    mesh = trimesh.load_mesh(trimesh.util.wrap_as_stream(folder.joinpath("spoon.stl").read_bytes()),
                             file_type="stl")
    desc = tomllib.loads(folder.joinpath("spoon.toml").read_text(encoding="utf-8"))

    scale_mesh = changes.pop("scale_mesh", None)
    scale_points = changes.pop("scale_points", None)
    remove_face = changes.pop("remove_face", None)
    if scale_mesh is not None:
        mesh.apply_scale(scale_mesh)
    if remove_face is not None:
        keep = np.ones(len(mesh.faces), dtype=bool)
        keep[remove_face] = False
        mesh.update_faces(keep)
    if scale_points is not None:
        for key in ("handle_seat", "working_end"):
            desc[key] = [x * scale_points for x in desc[key]]
    for key, value in changes.items():
        if value is None:
            desc.pop(key, None)
        else:
            desc[key] = value

    stl_path = tmp_path / "spoon.stl"
    description_path = tmp_path / "spoon.toml"
    mesh.export(stl_path, file_type="stl")
    description_path.write_text(
        "".join(f"{k} = {_toml_value(v)}\n" for k, v in desc.items()), encoding="utf-8")
    return stl_path, description_path
