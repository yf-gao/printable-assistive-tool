"""Loading a utensil from an STL file and its description, in the utensil frame.

The description is a TOML file beside the STL (same name, ``.toml``) with:
``kind`` (``"spoon"`` or ``"fork"``), ``units`` (``"mm"``, ``"cm"``, ``"m"`` or
``"inch"``, for the STL and every point below), ``handle_seat = [x, y, z]``
(the point on the handle a holder grips), ``handle_direction`` (toward the
working end), ``working_end`` (the centre of the spoon bowl or of the fork's
tine tips), ``up`` (the side that carries food), ``press_direction`` (fork
only: the way the tines push into food) and either ``mass_g`` or
``density_g_cm3``. These are the user's own statements about their utensil,
so they carry no ``source``.

**Utensil frame:** origin at ``handle_seat``; x along ``handle_direction``;
z is ``up`` made perpendicular to x; y = z × x. Everything returned is in
this frame, in metres and kilograms.

**Working end's axes** (``working_axes``): z is ``up`` exactly; x is
``handle_direction`` minus its part along z (the forward direction in the
plane of a spoon's bowl); y = z × x. A real spoon's bowl is tilted from its
handle, so its ``up`` is not perpendicular to the handle; for a utensil
whose ``up`` is, these axes are the utensil frame's.
"""

from __future__ import annotations

import math
import numbers
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh

from easybite.values import ConfigError

UNITS_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "inch": 0.0254}
KINDS = ("spoon", "fork")
_FIELDS = {"kind", "units", "handle_seat", "handle_direction", "working_end", "up",
           "press_direction", "mass_g", "density_g_cm3"}
# Unit sanity check: a utensil's longest side, in millimetres, after conversion.
_LENGTH_RANGE_MM = (50.0, 400.0)
_SEAT_MAX_DISTANCE_MM = 5.0
# The working end is the centre of a spoon's bowl (above the bowl's floor) or of the tine tips: further from the
# utensil's surface than this, it is taken for a typing mistake.
_WORKING_END_MAX_DISTANCE_MM = 15.0
_UP_MIN_ANGLE_DEG = 5.0
_HULL_SLICES = 4


@dataclass(frozen=True, eq=False)
class Utensil:
    name: str
    kind: Literal["spoon", "fork"]
    mesh: trimesh.Trimesh                 # utensil frame, metres
    working_point: np.ndarray             # (3,) utensil frame
    working_axes: np.ndarray              # (3, 3) the working end's axes as columns, utensil frame
    press_direction: np.ndarray | None    # unit, utensil frame; fork only
    mass_kg: float
    com: np.ndarray                       # (3,) utensil frame
    hulls: list[trimesh.Trimesh]          # 4 convex slices along the handle axis


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=float)
    a.setflags(write=False)
    return a


def _positive_number(desc: dict, key: str) -> float:
    value = desc[key]
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ConfigError(f"{key}: must be a finite number, got {value!r}")
    if value <= 0:
        raise ConfigError(f"{key}: must be greater than zero, got {value!r}")
    return float(value)


def _vector(desc: dict, key: str) -> np.ndarray:
    if key not in desc:
        raise ConfigError(f"{key}: missing from the description file")
    value = desc[key]
    if (not isinstance(value, list) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x)
                   for x in value)):
        raise ConfigError(f"{key}: must be three finite numbers [x, y, z], got {value!r}")
    return np.array(value, dtype=float)


def _unit(desc: dict, key: str) -> np.ndarray:
    v = _vector(desc, key)
    n = np.linalg.norm(v)
    if n == 0:
        raise ConfigError(f"{key}: must not be [0, 0, 0]")
    return v / n


def _choice(desc: dict, key: str, options) -> str:
    if key not in desc:
        raise ConfigError(f"{key}: missing from the description file")
    value = desc[key]
    if value not in options:
        raise ConfigError(f"{key}: must be one of {', '.join(repr(o) for o in options)}, got {value!r}")
    return value


def _read_description(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"description file {path} not found; put a .toml description "
                          "beside the STL with the same name")
    try:
        desc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"description file {path}: {e}") from e
    extra = set(desc) - _FIELDS
    if extra:
        raise ConfigError(f"description file {path}: unexpected fields {sorted(extra)}")
    return desc


def _read_mesh(path: Path) -> trimesh.Trimesh:
    if not path.is_file():
        raise ConfigError(f"STL file {path} not found")
    try:
        mesh = trimesh.load_mesh(path, file_type="stl")
    except Exception as e:  # trimesh raises many kinds of error for a bad file
        raise ConfigError(f"STL file {path} could not be read: {e}") from e
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ConfigError(f"STL file {path} holds no triangles")
    return mesh


def _distance_to_surface(mesh: trimesh.Trimesh, point: np.ndarray) -> float:
    triangles = mesh.triangles
    closest = trimesh.triangles.closest_point(triangles, np.tile(point, (len(triangles), 1)))
    return float(np.min(np.linalg.norm(closest - point, axis=1)))


def _axes(along: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Rotation with columns x = ``along``, z = ``normal`` (both unit, at right angles) and y = z × x."""
    return np.column_stack([along, np.cross(normal, along), normal])


def _frames(desc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rotations whose columns are the utensil axes and the working end's axes, in the file's coordinates."""
    x = _unit(desc, "handle_direction")
    up = _unit(desc, "up")
    angle = math.degrees(math.acos(min(1.0, abs(float(up @ x)))))
    if angle <= _UP_MIN_ANGLE_DEG:
        raise ConfigError(
            f"up {desc['up']} is {angle:.1f}° from handle_direction {desc['handle_direction']}; "
            f"it must be more than {_UP_MIN_ANGLE_DEG:g}° from the handle's line")
    z = up - (up @ x) * x
    forward = x - (x @ up) * up
    return _axes(x, z / np.linalg.norm(z)), _axes(forward / np.linalg.norm(forward), up)


def _mass(desc: dict, mesh: trimesh.Trimesh) -> float:
    has_mass, has_density = "mass_g" in desc, "density_g_cm3" in desc
    if has_mass == has_density:
        raise ConfigError("give exactly one of mass_g or density_g_cm3 in the description file")
    if has_mass:
        return _positive_number(desc, "mass_g") / 1000.0
    density = _positive_number(desc, "density_g_cm3")
    if not mesh.is_watertight:
        raise ConfigError("the mesh is not closed, so its volume and a mass from density_g_cm3 "
                          "cannot be computed; give mass_g instead")
    volume_cm3 = mesh.volume * 1e6
    if volume_cm3 <= 0:
        raise ConfigError("the mesh's faces point inward, so a mass from density_g_cm3 "
                          "cannot be computed; fix the mesh or give mass_g instead")
    return density * volume_cm3 / 1000.0


def _hulls(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Convex hulls of ``_HULL_SLICES`` equal lengths of the mesh along x.

    Uses ``slice_faces_plane``, the uncapped core of ``slice_mesh_plane``:
    a cap adds no points to a hull, and ``slice_mesh_plane`` imports shapely,
    which easybite does not depend on.
    """
    x0, x1 = mesh.bounds[:, 0]
    step = (x1 - x0) / _HULL_SLICES
    hulls = []
    for k in range(_HULL_SLICES):
        a, b = x0 + k * step, x0 + (k + 1) * step
        vertices, faces = mesh.vertices, mesh.faces
        if k > 0:
            vertices, faces, _ = trimesh.intersections.slice_faces_plane(
                vertices, faces, plane_normal=[1.0, 0.0, 0.0], plane_origin=[a, 0.0, 0.0])
        if k < _HULL_SLICES - 1:
            vertices, faces, _ = trimesh.intersections.slice_faces_plane(
                vertices, faces, plane_normal=[-1.0, 0.0, 0.0], plane_origin=[b, 0.0, 0.0])
        if len(faces) == 0:
            raise ConfigError(f"the mesh has no material between x = {a * 1000:.1f} and "
                              f"{b * 1000:.1f} mm along the handle")
        hulls.append(trimesh.Trimesh(vertices, faces, process=False).convex_hull)
    return hulls


def load_utensil(stl_path: Path, description_path: Path | None = None) -> Utensil:
    """Load a utensil from its STL and description (default: the ``.toml`` beside the STL)."""
    stl_path = Path(stl_path)
    description_path = stl_path.with_suffix(".toml") if description_path is None else Path(description_path)
    desc = _read_description(description_path)
    kind = _choice(desc, "kind", KINDS)
    units = _choice(desc, "units", tuple(UNITS_TO_M))
    scale = UNITS_TO_M[units]

    if kind == "fork" and "press_direction" not in desc:
        raise ConfigError("press_direction: a fork's description must give the direction "
                          "its tines push into food")
    if kind == "spoon" and "press_direction" in desc:
        raise ConfigError("press_direction: applies only to a fork; remove it or set kind = \"fork\"")

    raw = _read_mesh(stl_path)
    mesh = raw.copy()
    mesh.apply_scale(scale)
    longest_mm = float(mesh.extents.max()) * 1000.0
    lo, hi = _LENGTH_RANGE_MM
    if not lo <= longest_mm <= hi:
        raise ConfigError(f'units = "{units}" makes the utensil {longest_mm:.4g} mm long, but a spoon '
                          f"or fork is {lo:g} to {hi:g} mm long; check units")

    seat = _vector(desc, "handle_seat") * scale
    seat_mm = _distance_to_surface(mesh, seat) * 1000.0
    if seat_mm > _SEAT_MAX_DISTANCE_MM:
        raise ConfigError(f"handle_seat is {seat_mm:.1f} mm from the mesh; it must lie within "
                          f"{_SEAT_MAX_DISTANCE_MM:g} mm of the utensil's surface")
    R, W = _frames(desc)
    working_end = _vector(desc, "working_end") * scale
    end_mm = _distance_to_surface(mesh, working_end) * 1000.0
    if end_mm > _WORKING_END_MAX_DISTANCE_MM:
        raise ConfigError(f"working_end is {end_mm:.1f} mm from the mesh; it must lie within "
                          f"{_WORKING_END_MAX_DISTANCE_MM:g} mm of the utensil's surface (the centre of the "
                          "spoon's bowl or of the fork's tine tips)")
    press = _unit(desc, "press_direction") @ R if kind == "fork" else None

    to_utensil = np.eye(4)
    to_utensil[:3, :3] = R.T
    to_utensil[:3, 3] = -R.T @ seat
    mesh.apply_transform(to_utensil)

    mass_kg = _mass(desc, mesh)
    com = mesh.center_mass if mesh.is_watertight else mesh.centroid  # open mesh: surface centroid
    return Utensil(
        name=stl_path.stem,
        kind=kind,
        mesh=mesh,
        working_point=_readonly((working_end - seat) @ R),
        working_axes=_readonly(R.T @ W),
        press_direction=None if press is None else _readonly(press),
        mass_kg=mass_kg,
        com=_readonly(com),
        hulls=_hulls(mesh),
    )


def example_utensil(name: Literal["spoon", "fork"]) -> Utensil:
    """One of the example utensils shipped with easybite."""
    if name not in KINDS:
        raise ConfigError(f"no example utensil {name!r}; expected one of {', '.join(KINDS)}")
    folder = resources.files("easybite").joinpath("data/utensils")
    with resources.as_file(folder.joinpath(f"{name}.stl")) as stl, \
            resources.as_file(folder.joinpath(f"{name}.toml")) as description:
        return load_utensil(Path(stl), Path(description))
