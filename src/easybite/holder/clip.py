"""A palm clip: its STL and description, repaired, with its utensil holder cut away and split into parts.

The description is a TOML file beside the STL (same name, ``.toml``). Every point and length in it is in
``units`` (``"mm"``, ``"cm"``, ``"m"`` or ``"inch"``); it is the user's own statement about their clip, so it
carries no ``source``. Fields:

``units``, ``hand_length`` (the hand length the clip suits)
``palm_point`` (on the plate's inner face, at the band's centre)
``out_of_palm`` (the plate's inner face's normal, pointing away from the hand)
``toward_closed_end``
``cut`` (a list of ``{ min = [x, y, z], max = [x, y, z] }`` boxes removed from the clip: its utensil holder; may be empty)
``attach`` (the parts a bridge may join)
``strap_openings`` (optional, default true: false when the clip already has openings for a strap)
``[parts]`` (``plate``, ``closed_end`` and ``arm``, each a box in the file's coordinates; together they split the band)

**Clip frame:** origin at ``palm_point``; y = ``out_of_palm`` (the plate is at y >= 0, the arm at y < 0);
z = ``toward_closed_end`` made perpendicular to y; x = y × z, toward the fingers. Everything returned is in
this frame, in millimetres, not scaled.
"""

from __future__ import annotations

import math
import numbers
import tomllib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh

from easybite.holder.solid import closed_solid
from easybite.utensil import UNITS_TO_M
from easybite.values import ConfigError

PARTS = ("plate", "closed_end", "arm")
_FIELDS = {"units", "hand_length", "palm_point", "out_of_palm", "toward_closed_end", "cut", "attach", "parts", "strap_openings"}
# Unit sanity check: a clip's longest side, in millimetres, after conversion.
_LENGTH_RANGE_MM = (30.0, 300.0)
_PERPENDICULAR_TOLERANCE_DEG = 1.0
_PARTS_TOLERANCE = 1e-3                 # of the band's volume
_SAME_VOLUME = 1e-6                     # relative: a cut that changes the volume less than this removed nothing
_EMPTY_VOLUME_MM3 = 1e-6


@dataclass(frozen=True, eq=False)
class Clip:
    name: str
    band: m3.Manifold                   # clip frame, mm, unscaled, holder cut away
    parts: dict[str, m3.Manifold]       # band split into PARTS, clip frame
    attach: tuple[str, ...]             # parts a bridge may join
    hand_length_mm: float
    strap_openings: bool = True         # the description's strap_openings; false: the clip has its own openings


def _vector(desc: dict, key: str) -> np.ndarray:
    if key not in desc:
        raise ConfigError(f"{key}: missing from the description file")
    return _triple(key, desc[key])


def _triple(label: str, value) -> np.ndarray:
    if (not isinstance(value, list) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x) for x in value)):
        raise ConfigError(f"{label}: must be three finite numbers [x, y, z], got {value!r}")
    return np.array(value, dtype=float)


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


def _box(label: str, value, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """The ``(low, high)`` corners of a ``{ min, max }`` box, in millimetres."""
    if not isinstance(value, dict) or set(value) != {"min", "max"}:
        raise ConfigError(f"{label}: must be a table with min = [x, y, z] and max = [x, y, z], got {value!r}")
    low, high = _triple(f"{label} min", value["min"]) * scale, _triple(f"{label} max", value["max"]) * scale
    if np.any(low >= high):
        raise ConfigError(f"{label} has min not below max in every axis: min {value['min']}, max {value['max']}")
    return low, high


def _cut_boxes(desc: dict, scale: float) -> list[tuple[np.ndarray, np.ndarray]]:
    if "cut" not in desc:
        raise ConfigError("cut: missing from the description file; give cut = [] for a clip with no utensil holder")
    cut = desc["cut"]
    if not isinstance(cut, list):
        raise ConfigError(f"cut: must be a list of boxes {{ min = [x, y, z], max = [x, y, z] }}, got {cut!r}")
    out = []
    for i, box in enumerate(cut, start=1):
        try:
            out.append(_box(f"cut: box {i}", box, scale))
        except ConfigError as e:
            raise ConfigError(str(e).replace("has min not below max in every axis", "has min not below max")) from e
    return out


def _part_boxes(desc: dict, scale: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if "parts" not in desc:
        raise ConfigError("parts: missing from the description file")
    parts = desc["parts"]
    if not isinstance(parts, dict):
        raise ConfigError(f"parts: must be a table of boxes, got {parts!r}")
    missing = [p for p in PARTS if p not in parts]
    if missing:
        raise ConfigError(f"parts: missing {', '.join(repr(m) for m in missing)}; the parts are {', '.join(PARTS)}")
    extra = [p for p in parts if p not in PARTS]
    if extra:
        raise ConfigError(f"parts: unknown part {extra[0]!r}; the parts are {', '.join(PARTS)}")
    return {p: _box(f"parts: {p}", parts[p], scale) for p in PARTS}


def _attach(desc: dict) -> tuple[str, ...]:
    if "attach" not in desc:
        raise ConfigError("attach: missing from the description file")
    attach = desc["attach"]
    if not isinstance(attach, list) or any(not isinstance(a, str) for a in attach):
        raise ConfigError(f"attach: must be a list of part names, got {attach!r}")
    if not attach:
        raise ConfigError(f"attach: must name at least one part of {', '.join(PARTS)}")
    for name in attach:
        if name not in PARTS:
            raise ConfigError(f"attach: unknown part {name!r}; the parts are {', '.join(PARTS)}")
    return tuple(dict.fromkeys(attach))


def _axes(desc: dict) -> np.ndarray:
    """Rotation whose rows are the clip frame's x, y and z axes in the file's coordinates."""
    out = _vector(desc, "out_of_palm")
    toward = _vector(desc, "toward_closed_end")
    for key, v in (("out_of_palm", out), ("toward_closed_end", toward)):
        if np.linalg.norm(v) == 0:
            raise ConfigError(f"{key}: must not be [0, 0, 0]")
    y = out / np.linalg.norm(out)
    z = toward / np.linalg.norm(toward)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(y @ z)))))
    if abs(angle - 90.0) > _PERPENDICULAR_TOLERANCE_DEG:
        raise ConfigError(f"out_of_palm {desc['out_of_palm']} and toward_closed_end {desc['toward_closed_end']} are "
                          f"{angle:.1f}° apart; they must be at right angles (within {_PERPENDICULAR_TOLERANCE_DEG:g}°)")
    z = z - (z @ y) * y
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z])


def _cube(low: np.ndarray, high: np.ndarray, matrix: np.ndarray) -> m3.Manifold:
    return m3.Manifold.cube(tuple(high - low)).translate(tuple(low)).transform(matrix)


def load_clip(stl_path: Path, description_path: Path | None = None) -> Clip:
    """Load a clip from its STL and description (default: the ``.toml`` beside the STL)."""
    stl_path = Path(stl_path)
    description_path = stl_path.with_suffix(".toml") if description_path is None else Path(description_path)
    desc = _read_description(description_path)

    units = desc.get("units")
    if units not in UNITS_TO_M:
        raise ConfigError(f"units: must be one of {', '.join(repr(u) for u in UNITS_TO_M)}, got {units!r}")
    scale = UNITS_TO_M[units] * 1000.0                    # file units to mm
    hand_length = desc.get("hand_length")
    if (isinstance(hand_length, bool) or not isinstance(hand_length, numbers.Real) or not math.isfinite(hand_length)):
        raise ConfigError(f"hand_length: must be a finite number, got {hand_length!r}")
    if hand_length <= 0:
        raise ConfigError(f"hand_length: must be greater than zero, got {hand_length!r}")
    palm_point = _vector(desc, "palm_point") * scale
    rotation = _axes(desc)
    attach = _attach(desc)
    strap_openings = desc.get("strap_openings", True)
    if not isinstance(strap_openings, bool):
        raise ConfigError(f"strap_openings: must be true or false, got {strap_openings!r}")
    cut_boxes = _cut_boxes(desc, scale)
    part_boxes = _part_boxes(desc, scale)

    mesh = _read_mesh(stl_path)
    mesh = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=float) * scale, mesh.faces, process=False)
    longest_mm = float(mesh.extents.max())
    lo, hi = _LENGTH_RANGE_MM
    if not lo <= longest_mm <= hi:
        raise ConfigError(f'units = "{units}" makes the clip {longest_mm:.4g} mm long, but a palm clip is '
                          f"{lo:g} to {hi:g} mm long; check units")

    solid = closed_solid(mesh)
    whole = solid.volume()
    for i, (low, high) in enumerate(cut_boxes, start=1):
        solid = solid - m3.Manifold.cube(tuple(high - low)).translate(tuple(low))
        if solid.volume() <= _EMPTY_VOLUME_MM3:
            raise ConfigError(f"cut: removes the whole clip (box {i} leaves nothing); check the boxes' coordinates and units")
    if cut_boxes and abs(solid.volume() - whole) <= _SAME_VOLUME * whole:
        raise ConfigError("cut: removes nothing from the clip; check the boxes' coordinates and units")
    pieces = len(solid.decompose())
    if pieces != 1:
        raise ConfigError(f"cut: leaves the clip in {pieces} separate pieces; the boxes must leave one band")

    matrix = np.hstack([rotation, (-rotation @ palm_point)[:, None]])
    band = solid.transform(matrix)
    parts = {name: band ^ _cube(low, high, matrix) for name, (low, high) in part_boxes.items()}
    off = abs(sum(p.volume() for p in parts.values()) - band.volume())
    if off > _PARTS_TOLERANCE * band.volume():
        raise ConfigError(f"parts: the boxes leave {off:.0f} mm³ of the band in no part or in two")
    for name, part in parts.items():
        if part.volume() <= _EMPTY_VOLUME_MM3:
            raise ConfigError(f"parts: the box for {name!r} holds no band")
    return Clip(name=stl_path.stem, band=band, parts=parts, attach=attach, hand_length_mm=float(hand_length) * scale,
                strap_openings=strap_openings)


def example_clip() -> Clip:
    """The example band shipped with easybite: a plain band with no utensil holder."""
    folder = resources.files("easybite").joinpath("data/clips")
    with resources.as_file(folder.joinpath("example-band.stl")) as stl, \
            resources.as_file(folder.joinpath("example-band.toml")) as description:
        return load_clip(stl, description)
