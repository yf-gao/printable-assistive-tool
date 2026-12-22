"""An uploaded hand: a mesh of the person's own hand, put into the palm frame and made one smooth closed solid.

The mesh (``.stl``, ``.obj`` or ``.glb``) comes from a phone scan or an AI mesh generator, in any position, size and
state. Beside it lies a TOML description (same name, ``.toml``), the user's own statement about it, with no
``source``. Its fields:

``hand`` (``"right"`` or ``"left"``)
``units`` (``"mm"``, ``"cm"``, ``"m"``, ``"inch"``, or ``"unknown"`` for a mesh with no real size)
``palm_point`` (the centre of the palm's skin, in the file's coordinates)
``out_of_palm`` (the palm skin's outward normal)
``toward_fingers`` (from the wrist to the fingers; made square to ``out_of_palm``)
``palm_breadth_mm`` (the palm's breadth at the band, by ruler: scales the whole hand; needed when ``units`` is unknown.
The band's default position is meant, wherever a holder's band is put, so one file is always one size of hand)
``palm_thickness_mm`` (optional: the palm's thickness there, by ruler: scales only along ``out_of_palm``)

**Palm frame** (``docs/palm-frame.md``): the origin at ``palm_point``, x toward the fingers, y out of the palm, z
toward the thumb, millimetres. A left hand comes out mirrored, as a right one, because every holder is built for the
right arm and a left arm's is mirrored at the end.

The hand's surface is smoothed as a signed distance field on a grid, over in and under 0 out, so the solids taken from
it are closed whatever the mesh was like, and the hand grown by any distance is one more level of the same field.
"""

from __future__ import annotations

import math
import numbers
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import manifold3d as m3
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

from easybite.holder.band import band_position_default, forearm_capsules
from easybite.holder.settings import HolderSettings, holder_settings
from easybite.holder.solid import to_manifold, to_trimesh
from easybite.utensil import UNITS_TO_M
from easybite.values import ConfigError, load_defaults, mm

if TYPE_CHECKING:
    from easybite.model import SimModel

HAND_EXTENSIONS = (".stl", ".obj", ".glb")
HAND_UNITS = (*UNITS_TO_M, "unknown")
HANDS = ("right", "left")
_FIELDS = {"hand", "units", "palm_point", "out_of_palm", "toward_fingers", "palm_breadth_mm", "palm_thickness_mm"}

CUT_OFF = ("The hand mesh's open wrist reaches so far into the palm that closing it would cut off the thumb or another "
           "part of the hand; capture more of the wrist.")
OPEN_MESH = ("The hand mesh is open and cannot be closed into a solid hand; capture both the palm and the back of the "
             "hand.")
BAD_NORMAL = ("out_of_palm does not point out of the hand surface at palm_point (flip palm/back or re-pick palm "
              "centre).")

BREADTH_RANGE_MM = (40.0, 140.0)
THICKNESS_RANGE_MM = (10.0, 60.0)
THICKNESS_RATIO_RANGE = (0.5, 2.0)
_ORDINARY_BREADTH_MM = 80.0      # where the band's ring is drawn before the hand's size is known
_RING = 0.012                    # the drawn ring's wall, as a share of the hand's longest side

# Shares of the mesh's longest side.
_WELD = 1e-5                     # vertices this close are one vertex
_WRIST_LOOP = 0.1                # an opening behind the palm's centre larger than this may be the scan's open wrist
_ROUND_WRIST = 0.5               # ... and is, when seen along x it covers this share of the hand's cross-section there
_LARGE_HOLE = 0.2                # an opening anywhere else larger than this cannot be filled
_SEEN_HOLE = 0.08                # ... and one larger than this is filled, and said
_PAST_CUT = 1e-3                 # the wrist is cut this far past the opening's edge
_CUT_OFF = 0.01                  # a cut that parts more than this share of the hand from the palm is refused
_NEAR_POINT = 0.05               # palm_point must be this near the skin; the skin around it gives its normal

_DEBRIS_WARN = 0.05              # a warning when the pieces dropped are more than this share of the surface
_INTO_PALM_MM = -20.0            # a wrist cut nearer the palm's centre than this is warned about
_NORMAL_AGREES = 0.3             # least cosine between out_of_palm and the skin's normal at palm_point
_TOWARD_LEAST_DEG = 45.0         # toward_fingers must be at least this far from out_of_palm's line
_PATCH = 0.2                     # the skin a clicked point's normal is taken from reaches at most this far
_PATCH_DEG = 60.0                # skin counted for a clicked point's normal faces within this of the clicked face
_PALM_SHARE = 0.5                # a cross-section piece smaller than this share of the palm's own is not the palm

_NECK = 0.22                     # a neck between palm and thumb thinner than twice this share of the palm's thickness is cut
_CORE = 0.01                     # ... when more than this share of the palm hangs on it (not a sliver from rounding)

_GRID_MM = 1.2                   # the distance field's spacing
_GRID_CELLS = 4_000_000          # ... coarser for a mesh so large (a whole arm) that it would need more points
_PAD_MM = 6.0                    # the field reaches this far past the skin clearance
_SAMPLES_PER_MM2 = 4.0
_SAMPLES = (50_000, 600_000)
_EDGE_MM = 1.8                   # the triangles taken from the field
_SIMPLIFY_MM = 0.05

_FOREARM_BEHIND_WRIST_MM = 30.0  # a scan reaching this far behind the model's wrist has its own forearm
_FOREARM_OVERLAP_MM = 5.0


@dataclass(frozen=True)
class HandFrame:
    """Where the palm is in the file's coordinates; ``toward_fingers`` is square to ``out_of_palm``, both unit."""

    hand: Literal["right", "left"]
    palm_point: np.ndarray
    out_of_palm: np.ndarray
    toward_fingers: np.ndarray


# --- reading a mesh ----------------------------------------------------------------------------------

def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() not in HAND_EXTENSIONS:
        raise ConfigError(f"hand mesh {path.name}: must be a .stl, .obj or .glb file")
    if not path.is_file():
        raise ConfigError(f"hand mesh {path} not found")
    try:
        scene = trimesh.load_scene(path, file_type=path.suffix.lower()[1:], process=False, skip_materials=True)
        mesh = scene.to_mesh()
        vertices, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    except Exception as e:  # trimesh raises many kinds of error for a bad file
        raise ConfigError(f"hand mesh {path.name} could not be read: {e}") from e
    if len(faces) == 0:
        raise ConfigError(f"hand mesh {path.name} holds no triangles")
    return vertices, faces


def _welded(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertices at one place joined (a file may keep three for every triangle), and faces with no area dropped."""
    faces = faces[np.isfinite(vertices[faces]).all(axis=(1, 2))]
    if len(faces) == 0:
        return vertices, faces
    used, faces = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], faces.reshape(-1, 3)
    low = vertices.min(axis=0)
    step = max(float((vertices.max(axis=0) - low).max()) * _WELD, 1e-300)
    _, first, inverse = np.unique(np.round((vertices - low) / step).astype(np.int64), axis=0, return_index=True,
                                  return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    apart = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    return vertices[first], faces[apart]


def _edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mesh's edges: each once as (low, high) vertex, the edge of every face corner k -> k+1, and +1 where the
    face runs it from low to high, else -1. The last two have the shape of ``faces``."""
    a, b = faces, np.roll(faces, -1, axis=1)
    low, high = np.minimum(a, b), np.maximum(a, b)
    size = int(faces.max()) + 1
    keys, index = np.unique(low * size + high, return_inverse=True)
    return np.stack([keys // size, keys % size], axis=1), index.reshape(-1, 3), np.where(a < b, 1, -1)


def _pieces(faces: np.ndarray) -> np.ndarray:
    """A number for each face: the same for faces joined through shared edges."""
    edges, index, _ = _edges(faces)
    n = len(faces)
    links = coo_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), n + index.ravel())), shape=(n + len(edges),) * 2)
    return connected_components(links, directed=False)[1][:n]


def _one_way(faces: np.ndarray) -> np.ndarray:
    """``faces`` turned so that neighbours run their shared edge in opposite directions, where they do not yet."""
    _, index, way = _edges(faces)
    order = np.argsort(index, axis=None, kind="stable")
    edge, face, turn = index.ravel()[order], np.repeat(np.arange(len(faces)), 3)[order], way.ravel()[order]
    count = np.bincount(edge)
    first = np.concatenate([[0], np.cumsum(count)[:-1]])[count == 2]       # edges between just two faces
    one, other, clash = face[first], face[first + 1], turn[first] == turn[first + 1]
    if not clash.any():
        return faces
    n = len(faces)
    graph = coo_matrix((np.ones(len(one)), (one, other)), shape=(n, n)).tocsr()
    clashes = {(int(a), int(b)) for a, b in zip(one[clash], other[clash])}
    turned = np.zeros(n, dtype=bool)
    _, piece = connected_components(graph, directed=False)
    for root in np.unique(piece, return_index=True)[1]:
        found, before = breadth_first_order(graph, root, directed=False)
        for f in found[1:]:
            p = int(before[f])
            turned[f] = turned[p] ^ ((p, int(f)) in clashes or (int(f), p) in clashes)
    out = faces.copy()
    out[turned] = out[turned][:, ::-1]
    return out


def _volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    tri = (vertices - vertices.mean(axis=0))[faces]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def load_raw_hand(path: Path) -> tuple[trimesh.Trimesh, tuple[str, ...]]:
    """The hand of a mesh file in the file's coordinates, and what was wrong with it.

    Only the largest piece by surface is kept (a scan has floating bits), its faces turned to face outward.
    It may still be open: ``load_hand`` closes it once the wrist's direction is known.
    """
    path = Path(path)
    vertices, faces = _welded(*_read(path))
    if len(faces) == 0:
        raise ConfigError(f"hand mesh {path.name} holds no triangles")
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    piece = _pieces(faces)
    areas = np.bincount(piece, weights=area)
    if areas.sum() <= 0:
        raise ConfigError(f"hand mesh {path.name} holds no triangles with an area")
    dropped = 1.0 - float(areas.max() / areas.sum())
    warnings = (() if dropped <= _DEBRIS_WARN else
                (f"Loose pieces of the hand mesh were dropped ({dropped * 100:.0f}% of its surface).",))
    faces = _one_way(faces[piece == int(np.argmax(areas))])
    used, faces = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], faces.reshape(-1, 3)
    if _volume(vertices, faces) < 0:
        faces = faces[:, ::-1]
    return trimesh.Trimesh(vertices, faces, process=False), warnings


# --- the description ---------------------------------------------------------------------------------

def _description(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"description file {path} not found; put a .toml description beside the hand mesh with the "
                          "same name (the interface's \"Add a hand\" writes one)")
    try:
        desc = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"description file {path}: {e}") from e
    extra = set(desc) - _FIELDS
    if extra:
        raise ConfigError(f"description file {path}: unexpected fields {sorted(extra)}")
    return desc


def _triple(desc: dict, key: str) -> np.ndarray:
    if key not in desc:
        raise ConfigError(f"{key}: missing from the hand's description file")
    value = desc[key]
    if (not isinstance(value, list) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x) for x in value)):
        raise ConfigError(f"{key}: must be three finite numbers [x, y, z], got {value!r}")
    return np.array(value, dtype=float)


def _measure(key: str, value: object, bounds: tuple[float, float]) -> float | None:
    if value is None:
        return None
    lo, hi = bounds
    if (isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value)
            or not lo <= value <= hi):
        raise ConfigError(f"{key}: must be {lo:g} to {hi:g} mm, got {value!r}")
    return float(value)


def _sizes(units: object, breadth: object, thickness: object) -> tuple[float | None, float | None]:
    """The two ruler measurements, checked, with the units they go with."""
    if units not in HAND_UNITS:
        raise ConfigError(f"units: must be one of {', '.join(repr(u) for u in HAND_UNITS)}, got {units!r}")
    breadth = _measure("palm_breadth_mm", breadth, BREADTH_RANGE_MM)
    if units == "unknown" and breadth is None:
        raise ConfigError('palm_breadth_mm: must be given when units = "unknown"; measure across the palm where the '
                          "band sits")
    return breadth, _measure("palm_thickness_mm", thickness, THICKNESS_RANGE_MM)


def palm_axes(frame: HandFrame) -> np.ndarray:
    """The palm frame's x, y and z axes in the file's coordinates, as rows. A left hand's mirror them (det -1)."""
    if frame.hand not in HANDS:
        raise ConfigError(f"hand: must be 'right' or 'left', got {frame.hand!r}")
    out, toward = np.asarray(frame.out_of_palm, dtype=float), np.asarray(frame.toward_fingers, dtype=float)
    for key, v in (("out_of_palm", out), ("toward_fingers", toward)):
        if np.linalg.norm(v) == 0:
            raise ConfigError(f"{key}: must not be [0, 0, 0]")
    y, toward = out / np.linalg.norm(out), toward / np.linalg.norm(toward)
    if abs(float(y @ toward)) > math.cos(math.radians(_TOWARD_LEAST_DEG)):
        raise ConfigError(f"toward_fingers {np.round(toward, 3).tolist()} is within {_TOWARD_LEAST_DEG:g}° of "
                          f"out_of_palm's line; it must point from the wrist to the fingers")
    x = toward - (toward @ y) * y
    x /= np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y) if frame.hand == "right" else np.cross(y, x)])


def format_hand_toml(frame: HandFrame, units: str, palm_breadth_mm: float | None = None,
                     palm_thickness_mm: float | None = None) -> str:
    """The description file of a hand aligned as ``frame``. Every number reads back exactly."""
    def triple(v) -> str:
        return "[" + ", ".join(repr(float(x)) for x in v) + "]"

    lines = [f'hand = "{frame.hand}"', f'units = "{units}"', f"palm_point = {triple(frame.palm_point)}",
             f"out_of_palm = {triple(frame.out_of_palm)}", f"toward_fingers = {triple(frame.toward_fingers)}"]
    lines += [f"{key} = {float(value)!r}" for key, value in (("palm_breadth_mm", palm_breadth_mm),
                                                             ("palm_thickness_mm", palm_thickness_mm)) if value is not None]
    return "\n".join(lines) + "\n"


# --- the skin near a point ---------------------------------------------------------------------------

def _longest(mesh: trimesh.Trimesh) -> float:
    return float(np.ptp(np.asarray(mesh.vertices), axis=0).max())


def _distances(mesh: trimesh.Trimesh, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest point of every triangle to ``point``, and how far it is."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    nearest = trimesh.triangles.closest_point(tri, np.broadcast_to(np.asarray(point, dtype=float), (len(tri), 3)))
    return nearest, np.linalg.norm(nearest - point, axis=1)


def _area_normals(mesh: trimesh.Trimesh) -> np.ndarray:
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2


def _unit(v: np.ndarray) -> np.ndarray:
    size = np.linalg.norm(v)
    return v / size if size > 0 else v


def _crossings(mesh: trimesh.Trimesh, start: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the endless line through ``start`` crosses the mesh: how far along it (sorted), and whether it leaves
    the hand there."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = start - tri[:, 0]
        u = np.einsum("ij,ij->i", s, p) / det
        q = np.cross(s, e1)
        v = (q @ direction) / det
        t = np.einsum("ij,ij->i", e2, q) / det
        hit = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1)     # a triangle along the line (det 0) never counts
    order = np.argsort(t[hit], kind="stable")
    return t[hit][order], (det[hit] < 0)[order]                  # det < 0: the face's normal runs along the line


def _check_frame(mesh: trimesh.Trimesh, frame: HandFrame) -> np.ndarray:
    """The frame's axes, once its palm point is found on the skin and its normal pointing out of it."""
    axes = palm_axes(frame)
    near = _NEAR_POINT * _longest(mesh)
    away = _distances(mesh, np.asarray(frame.palm_point, dtype=float))[1]
    if away.min() > near:
        raise ConfigError(f"palm_point: {np.asarray(frame.palm_point).tolist()} is {away.min():.3g} from the hand's "
                          f"surface, in the file's units; it must be on the palm's skin")
    if float(_unit(_area_normals(mesh)[away <= near].sum(axis=0)) @ axes[1]) < _NORMAL_AGREES:
        raise ConfigError(BAD_NORMAL)
    return axes


# --- closing -----------------------------------------------------------------------------------------

def _openings(faces: np.ndarray) -> list[list[int]]:
    """The mesh's openings: closed loops of vertices, each along its faces' own direction, passing none twice."""
    edges, index, way = _edges(faces)
    net = np.bincount(index.ravel(), weights=way.ravel(), minlength=len(edges)).astype(int)
    out: dict[int, list[int]] = {}
    for e in np.flatnonzero(net):
        a, b = map(int, edges[e] if net[e] > 0 else edges[e][::-1])
        out.setdefault(a, []).extend([b] * abs(int(net[e])))
    loops = []
    for start in sorted(out):
        while out[start]:
            path, place = [start], {start: 0}
            while path != [start] or len(place) != 1 or out[start]:
                step = out[path[-1]].pop()
                if step not in place:
                    place[step] = len(path)
                    path.append(step)
                    continue
                at = place[step]                       # back at a vertex passed before: one loop is done
                loops.append(path[at:])
                for v in path[at + 1:]:
                    del place[v]
                path = path[:at + 1]
    return loops


def _filled(vertices: np.ndarray, faces: np.ndarray, loops: list[list[int]]) -> trimesh.Trimesh:
    """The mesh with every opening closed by a cone to its middle: a new vertex, so no edge is used twice."""
    new_faces, middles = [faces], []
    for loop in loops:
        a = np.asarray(loop)
        middles.append(vertices[a].mean(axis=0))
        new_faces.append(np.stack([np.roll(a, -1), a, np.full(len(a), len(vertices) + len(middles) - 1)], axis=1))
    return trimesh.Trimesh(np.vstack([vertices, *middles]), np.vstack(new_faces), process=False)


@dataclass(frozen=True, eq=False)
class _Closed:
    """A closed hand in the palm frame, still in the file's units."""

    solid: m3.Manifold
    longest: float
    wrist_cut: float | None          # x of the flat cut that closed an open wrist
    hole: float                      # how far across the largest other opening was, which was filled


def _largest(solid: m3.Manifold) -> m3.Manifold:
    pieces = solid.decompose()
    return solid if len(pieces) == 1 else max(pieces, key=lambda p: p.volume(), default=solid)


def _goes_round(opening: np.ndarray, solid: m3.Manifold, x: float) -> bool:
    """Whether an opening goes round the hand, as an open wrist does and a hole in the skin does not: seen along x it
    covers most of the hand's cross-section at ``x``."""
    hand = max(solid.transform(_ACROSS_X).slice(x).decompose(), key=lambda piece: piece.area(), default=None)
    return hand is not None and (hand ^ m3.CrossSection.hull_points(opening[:, 1:])).area() > _ROUND_WRIST * hand.area()


def _closed(mesh: trimesh.Trimesh, frame: HandFrame) -> _Closed:
    """The mesh put into the palm frame and closed: holes in the skin filled, an open wrist cut flat, or
    ``ConfigError``.

    The wrist is an opening behind the palm's centre that goes round the hand. One too large to fill counts as the
    wrist too when all of it lies behind the palm, where no part of the holder is.
    """
    axes = _check_frame(mesh, frame)
    vertices = (np.asarray(mesh.vertices) - np.asarray(frame.palm_point)) @ axes.T
    faces = np.asarray(mesh.faces)[:, ::-1] if frame.hand == "left" else np.asarray(mesh.faces)
    longest = _longest(mesh)
    loops, cut, hole = _openings(faces), None, 0.0
    try:
        solid = to_manifold(_filled(vertices, faces, loops))
    except m3.ManifoldError as e:
        raise ConfigError(OPEN_MESH) from e
    for loop in loops:
        points = vertices[loop]
        size = 2 * float(np.linalg.norm(points - points.mean(axis=0), axis=1).max())
        past = float(points[:, 0].max()) + _PAST_CUT * longest
        behind = past < 0 and size > _WRIST_LOOP * longest
        if behind and (_goes_round(points, solid, past) or size > _LARGE_HOLE * longest and past < -_half_palm(solid)):
            cut = max(past, -math.inf if cut is None else cut)
        elif size > _LARGE_HOLE * longest:
            raise ConfigError(OPEN_MESH)
        elif size > _SEEN_HOLE * longest:
            hole = max(hole, size)
    if cut is not None:
        solid = solid.trim_by_plane((1.0, 0.0, 0.0), cut)
    whole, solid = solid.volume(), _largest(solid)
    if solid.is_empty() or solid.volume() <= 0:
        raise ConfigError(OPEN_MESH)
    if cut is not None and whole - solid.volume() > _CUT_OFF * whole:
        raise ConfigError(CUT_OFF)
    return _Closed(solid, longest, cut, hole)


# --- the palm's cross-sections and the hand's size ---------------------------------------------------

_ACROSS_X = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])    # (x, y, z) -> (y, z, x)


def _along_edges(section: m3.CrossSection, count: int = 400) -> np.ndarray:
    """Points evenly round an outline."""
    points = []
    for p in section.to_polygons():
        ends = np.vstack([p, p[:1]])
        far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ends, axis=0), axis=1))])
        at = np.linspace(0.0, far[-1], count, endpoint=False)
        points.append(np.stack([np.interp(at, far, ends[:, k]) for k in (0, 1)], axis=1))
    return np.vstack(points)


def _parted(palm: m3.CrossSection, body: m3.CrossSection, other: m3.CrossSection) -> m3.CrossSection:
    """``palm`` without what hangs on it at ``other``, cut straight across halfway between there and its ``body``."""
    a, b = _along_edges(body), _along_edges(other)
    away, nearest = cKDTree(a).query(b)
    i = int(np.argmin(away))
    start, way = a[nearest[i]], b[i] - a[nearest[i]]
    size = 4 * float(np.ptp(np.array(palm.bounds()).reshape(2, 2), axis=0).max())
    beyond = m3.CrossSection.square((size, 2 * size)).translate((0.0, -size)).rotate(
        math.degrees(math.atan2(way[1], way[0]))).translate(tuple(map(float, start + way / 2)))
    for piece in (palm ^ beyond).decompose():
        if (piece ^ other).area() > 0:
            palm = palm - piece
    return max(palm.decompose(), key=lambda p: p.area())


class PalmSections:
    """The palm's own part of a hand's cross-sections square to x, as (y, z) outlines: a thumb beside it left out."""

    def __init__(self, solid: m3.Manifold) -> None:
        self._turned = solid.transform(_ACROSS_X)
        box = solid.bounding_box()
        self._x_range = (box[0], box[3])
        # the hand's body through the origin: the stretch of the line along y that starts nearest the palm's skin
        hits = solid.ray_cast((0.0, box[4] + 1.0, 0.0), (0.0, box[1] - 1.0, 0.0))
        ways = [(float(h.position[1]), float(h.normal[1])) for h in hits]
        bodies = [(top, low) for (top, n), (low, m) in zip(ways, ways[1:]) if n > 0 > m]
        self._middle_y = float(np.mean(min(bodies, key=lambda b: abs(b[0])))) if bodies else (box[1] + min(box[4], 0.0)) / 2
        self._least_area, self._neck = 0.0, 0.0
        middle = self.at(0.0)
        if middle is None:
            self._least_area = math.inf
        else:
            self._neck = _NECK * _thickness(middle)
            self._least_area = _PALM_SHARE * middle.area()

    def at(self, x: float) -> m3.CrossSection | None:
        """The palm at ``x``, or ``None`` where there is none (across the fingers, off the hand)."""
        if not self._x_range[0] < x < self._x_range[1]:
            return None
        pieces = [p for p in self._turned.slice(x).decompose() if p.area() > max(self._least_area, 0.0)]
        if not pieces:
            return None
        spot = m3.CrossSection.circle(1e-3).translate((self._middle_y, 0.0))

        def away(piece: m3.CrossSection) -> float:
            if (piece ^ spot).area() > 0:
                return 0.0
            return min(float(np.hypot(p[:, 0] - self._middle_y, p[:, 1]).min()) for p in piece.to_polygons())

        palm = min(pieces, key=away)
        if self._neck == 0:
            return palm
        # a thumb or finger that only touches the palm in the scan hangs on it by a thin neck: part them there
        cores = palm.offset(-self._neck, m3.JoinType.Round).decompose()
        body = min((c for c in cores if c.area() > self._least_area / 2), key=away, default=None)
        for other in cores if body is not None else ():
            if other is not body and other.area() > _CORE * body.area():
                palm = _parted(palm, body, other)
        return palm

    def toward(self, x: float) -> tuple[float, m3.CrossSection]:
        """The palm at ``x``, or where it ends if ``x`` is past it, with that x."""
        section = self.at(x)
        if section is not None:
            return x, section
        good, bad = 0.0, x
        for share in np.linspace(1.0, 0.0, 60, endpoint=False)[1:]:
            if self.at(share * x) is not None:
                good = share * x
                break
            bad = share * x
        for _ in range(12):
            middle = (good + bad) / 2
            good, bad = (middle, bad) if self.at(middle) is not None else (good, middle)
        section = self.at(good)
        if section is None:
            raise ConfigError("palm_point: there is no palm at this point; put it at the centre of the palm's skin")
        return good, section


def _breadth(section: m3.CrossSection) -> float:
    box = section.bounds()
    return float(box[3] - box[1])


def _thickness(section: m3.CrossSection) -> float:
    box = section.bounds()
    return float(box[2] - box[0])


def _half_palm(solid: m3.Manifold) -> float:
    return _breadth(PalmSections(solid).toward(0.0)[1]) / 2


@dataclass(frozen=True)
class _Size:
    scale: float                     # file units to millimetres
    ratio: float                     # what y is stretched by beyond that
    breadth_mm: float
    thickness_mm: float
    warnings: tuple[str, ...]


def _scale_to(sections: PalmSections, breadth_mm: float, band_x_mm: float) -> float:
    """The scale at which the palm is ``breadth_mm`` across at ``band_x_mm``, both after scaling."""
    scale = breadth_mm / _breadth(sections.toward(0.0)[1])
    for i in range(60):
        new = breadth_mm / _breadth(sections.toward(band_x_mm / scale)[1])
        if abs(new / scale - 1.0) < 1e-9:
            return new
        scale = new if i < 20 else (new + scale) / 2
    return scale


def _sized(closed: _Closed, units: str, breadth_mm: float | None, thickness_mm: float | None,
           settings: HolderSettings) -> _Size:
    sections, band_x = PalmSections(closed.solid), band_position_default()
    scale = UNITS_TO_M[units] * 1000.0 if breadth_mm is None else _scale_to(sections, breadth_mm, band_x)
    section = sections.toward(band_x / scale)[1]
    breadth, thickness = _breadth(section) * scale, _thickness(section) * scale
    for value, (lo, hi), words in ((breadth, BREADTH_RANGE_MM, "across"), (thickness, THICKNESS_RANGE_MM, "thick")):
        if not lo - 1e-6 <= value <= hi + 1e-6:
            raise ConfigError(f"The uploaded hand's palm is {value:.4g} mm {words} at the band, but it must be {lo:g} "
                              f"to {hi:g} mm; check units or palm_breadth_mm.")
    warnings = []
    if closed.wrist_cut is not None:
        at = closed.wrist_cut * scale
        if at > _INTO_PALM_MM:
            warnings.append(f"The hand mesh's open wrist reaches into the palm: it was closed with a flat cut only "
                            f"{-at:.0f} mm behind the palm's centre. Capture more of the wrist.")
        else:
            warnings.append(f"The hand mesh is open at the wrist: it was closed with a flat cut {-at:.0f} mm behind "
                            f"the palm's centre.")
    if closed.hole > 0:
        warnings.append(f"A hole about {closed.hole * scale:.0f} mm across in the hand mesh was filled; check the "
                        f"hand's shape there.")
    ratio = 1.0
    if thickness_mm is not None:
        ratio = thickness_mm / thickness
        lo, hi = THICKNESS_RATIO_RANGE
        if not lo <= ratio <= hi:
            raise ConfigError(f"palm_thickness_mm: {thickness_mm:g} mm is {ratio:.2f} times the hand mesh's own "
                              f"{thickness:.1f} mm; it must be {lo:g} to {hi:g} times")
        if abs(ratio - 1.0) > settings.warn_thickness_scale:
            warnings.append(f"Palm thickness calibration {'stretched' if ratio > 1 else 'compressed'} the hand mesh by "
                            f"{abs(ratio - 1.0) * 100:.0f}% along the palm normal; check that the hand mesh's shape is "
                            f"still realistic.")
        thickness *= ratio
    return _Size(scale, ratio, breadth, thickness, tuple(warnings))


class AlignedPalm:
    """A hand closed in its palm frame, to be measured and drawn over and over while its size is being typed."""

    def __init__(self, mesh: trimesh.Trimesh, frame: HandFrame) -> None:
        self._frame, self._closed = frame, _closed(mesh, frame)

    def measure(self, units: str, palm_breadth_mm: float | None, palm_thickness_mm: float | None,
                settings: HolderSettings) -> tuple[float, float, float, tuple[str, ...]]:
        """``measure_palm_at_band`` for this hand."""
        breadth, thickness = _sizes(units, palm_breadth_mm, palm_thickness_mm)
        size = _sized(self._closed, units, breadth, thickness, settings)
        return size.breadth_mm, size.thickness_mm, size.ratio, size.warnings

    def ring(self, units: str, palm_breadth_mm: float | None) -> trimesh.Trimesh:
        """A thin ring round the palm where the band sits and the palm is measured, in the file's coordinates. While the
        hand's size is not known (or not a hand's), it is where the band would sit on a palm of ordinary breadth."""
        sections, band_x = PalmSections(self._closed.solid), band_position_default()
        try:
            breadth = _sizes(units, palm_breadth_mm, None)[0]
        except ConfigError:
            units, breadth = "unknown", _ORDINARY_BREADTH_MM
        scale = _scale_to(sections, breadth, band_x) if breadth is not None else UNITS_TO_M[units] * 1000.0
        x, palm = sections.toward(band_x / scale)
        wall = _RING * self._closed.longest
        # the outline alone: growing a bumpy one leaves specks of holes beside it
        outer, inner = (max((m3.CrossSection([line]) for line in palm.offset(by, m3.JoinType.Round).to_polygons()),
                            key=lambda c: c.area()) for by in (wall, wall / 4))
        ring = (outer - inner).extrude(1.5 * wall)
        mesh = to_trimesh(ring)
        points = np.roll(np.asarray(mesh.vertices), 1, axis=1)                        # (y, z, x) -> (x, y, z)
        points = points + [x - 0.75 * wall, 0.0, 0.0]
        faces = mesh.faces[:, ::-1] if self._frame.hand == "left" else mesh.faces
        return trimesh.Trimesh(points @ palm_axes(self._frame) + self._frame.palm_point, faces, process=False)


def measure_palm_at_band(mesh: trimesh.Trimesh, frame: HandFrame, units: str, palm_breadth_mm: float | None,
                         palm_thickness_mm: float | None,
                         settings: HolderSettings) -> tuple[float, float, float, tuple[str, ...]]:
    """The palm's breadth and thickness (mm) where the band sits, what its thickness was stretched by, and warnings:
    what ``load_hand`` would find for a hand saved with these values, without its smoothing."""
    return AlignedPalm(mesh, frame).measure(units, palm_breadth_mm, palm_thickness_mm, settings)


# --- the smoothed distance field ---------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class _Field:
    """The smoothed distance to the hand's surface on a grid, over 0 inside it, right to ``reach`` away from it."""

    origin: np.ndarray
    spacing: float
    values: np.ndarray
    reach: float

    @classmethod
    def of(cls, solid: m3.Manifold, reach: float, smooth_mm: float) -> _Field:
        """Distances to points sampled on the surface, made exact beside it, where the surface is taken from."""
        box = np.asarray(solid.bounding_box())
        low, size = box[:3] - reach, np.ptp(box.reshape(2, 3), axis=0) + 2 * reach
        spacing = max(_GRID_MM, float((np.prod(size) / _GRID_CELLS) ** (1 / 3)))
        shape = tuple(int(n) for n in np.ceil(size / spacing) + 1)
        points = np.stack(np.meshgrid(*(low[k] + spacing * np.arange(shape[k]) for k in range(3)), indexing="ij"),
                          axis=-1).reshape(-1, 3)
        mesh = to_trimesh(solid)
        count = int(np.clip(mesh.area * _SAMPLES_PER_MM2, *_SAMPLES))
        samples, face = trimesh.sample.sample_surface(mesh, count, seed=0)
        away, nearest = cKDTree(samples).query(points, distance_upper_bound=reach, workers=-1)
        beside = np.flatnonzero(away < 2 * spacing)
        on_face = trimesh.triangles.closest_point(mesh.triangles[face[nearest[beside]]], points[beside])
        away[beside] = np.linalg.norm(on_face - points[beside], axis=1)
        away = np.minimum(away, reach)
        inside = np.asarray(solid.winding_number(points)) != 0
        values = np.where(inside, away, -away).reshape(shape)
        return cls(low, spacing, gaussian_filter(values, smooth_mm / spacing, mode="nearest").astype(np.float32), reach)

    def solid(self, grown_mm: float) -> m3.Manifold:
        """The hand grown by ``grown_mm`` (within ``reach``), its largest piece."""
        nx, ny, nz = self.values.shape
        values, step = self.values.ravel().tolist(), self.spacing
        ox, oy, oz = map(float, self.origin)
        plane = ny * nz

        def at(x: float, y: float, z: float) -> float:
            x, y, z = (x - ox) / step, (y - oy) / step, (z - oz) / step
            i, j, k = min(max(int(x), 0), nx - 2), min(max(int(y), 0), ny - 2), min(max(int(z), 0), nz - 2)
            x, y, z = x - i, y - j, z - k
            a = i * plane + j * nz + k
            b, c = a + nz, a + plane
            d = c + nz
            low = values[a] + (values[a + 1] - values[a]) * z
            low += (values[b] + (values[b + 1] - values[b]) * z - low) * y
            high = values[c] + (values[c + 1] - values[c]) * z
            high += (values[d] + (values[d + 1] - values[d]) * z - high) * y
            return low + (high - low) * x

        low, high = self.origin, self.origin + step * (np.array(self.values.shape) - 1)
        level = m3.Manifold.level_set(at, [*map(float, low), *map(float, high)], _EDGE_MM, -float(grown_mm))
        return _largest(level).simplify(_SIMPLIFY_MM)


# --- a loaded hand -----------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class CustomHand:
    """An uploaded hand, ready for a holder: smooth, closed, in the palm frame of the right arm, mm."""

    name: str                        # the file's name without its ending: no folder of the user's
    hand: Literal["right", "left"]   # the person's own hand; ``solid`` is always as a right one
    units: str
    solid: m3.Manifold
    mesh_mm: trimesh.Trimesh         # ``solid`` as a mesh
    palm_breadth_mm: float           # where the band sits by default, before smoothing
    palm_thickness_mm: float
    thickness_scale_ratio: float     # 1.0 unless palm_thickness_mm was given
    wrist_x_mm: float                # where the hand ends behind the palm
    warnings: tuple[str, ...]
    _unsmoothed: m3.Manifold = field(repr=False)
    _smooth_mm: float = field(repr=False)
    _sdf_grid: _Field = field(repr=False)
    _sections: PalmSections = field(repr=False)
    _grown: dict[float, m3.Manifold] = field(default_factory=dict, repr=False)

    def keep_out(self, grown_mm: float, sim: SimModel | None = None) -> m3.Manifold:
        """The hand grown by ``grown_mm``. With ``sim``, a scan that stops at the wrist gets the model's forearm
        behind it, grown as much and ending just inside the scan."""
        grown_mm = float(grown_mm)
        if grown_mm not in self._grown:
            grid = self._sdf_grid
            if grown_mm > grid.reach - 2 * grid.spacing:
                grid = _Field.of(self._unsmoothed, grown_mm + _PAD_MM, self._smooth_mm)
            self._grown[grown_mm] = self.solid if grown_mm == 0 else grid.solid(grown_mm)
        hand = self._grown[grown_mm]
        if sim is None or self.wrist_x_mm <= mm(sim.hand.wrist_in_palm[0]) - _FOREARM_BEHIND_WRIST_MM:
            return hand
        forearm = m3.Manifold.batch_boolean(forearm_capsules(sim, grown_mm), m3.OpType.Add)
        return hand + forearm.trim_by_plane((-1.0, 0.0, 0.0), -(self.wrist_x_mm + _FOREARM_OVERLAP_MM))

    def palm_component_slices(self, x_values: Sequence[float]) -> list[m3.CrossSection]:
        """The palm's own outline, as (y, z), at each x: empty where there is no palm."""
        found = [self._sections.at(float(x)) for x in x_values]
        return [m3.CrossSection() if s is None else s for s in found]


def load_hand(mesh_path: Path, description_path: Path | None = None,
              settings: HolderSettings | None = None) -> CustomHand:
    """Load a hand from its mesh and description (default: the ``.toml`` beside the mesh).

    Raises ``ConfigError`` for a file or a value that cannot be used, a palm frame that does not fit the mesh, a mesh
    that cannot be closed, or a size no adult or child hand has. What was mended or looks doubtful is in ``warnings``.
    """
    mesh_path = Path(mesh_path)
    settings = holder_settings(load_defaults()) if settings is None else settings
    if not mesh_path.is_file():
        raise ConfigError(f"hand mesh {mesh_path} not found")
    desc = _description(mesh_path.with_suffix(".toml") if description_path is None else Path(description_path))
    frame = HandFrame(desc.get("hand"), _triple(desc, "palm_point"), _triple(desc, "out_of_palm"),
                      _triple(desc, "toward_fingers"))
    palm_axes(frame)
    units = desc.get("units")
    breadth, thickness = _sizes(units, desc.get("palm_breadth_mm"), desc.get("palm_thickness_mm"))
    mesh, warnings = load_raw_hand(mesh_path)
    closed = _closed(mesh, frame)
    size = _sized(closed, units, breadth, thickness, settings)
    unsmoothed = closed.solid.scale((size.scale, size.scale * size.ratio, size.scale))
    grid = _Field.of(unsmoothed, settings.skin_clearance_mm + _PAD_MM, settings.band_hand_smooth_mm)
    solid = grid.solid(0.0)
    return CustomHand(name=mesh_path.stem, hand=frame.hand, units=units, solid=solid, mesh_mm=to_trimesh(solid),
                      palm_breadth_mm=size.breadth_mm, palm_thickness_mm=size.thickness_mm,
                      thickness_scale_ratio=size.ratio, wrist_x_mm=float(solid.bounding_box()[0]),
                      warnings=warnings + size.warnings, _unsmoothed=unsmoothed,
                      _smooth_mm=settings.band_hand_smooth_mm, _sdf_grid=grid, _sections=PalmSections(solid))


# --- aligning a hand by its shape --------------------------------------------------------------------

_ALIGN_SAMPLES = 20_000
_STATIONS = 80
_FINGERS_LEAST = 3                   # this many separate cross-section pieces are fingers, not a palm and a thumb
_FINGER_SHARE = 0.6                  # a cross-section under this share of the palm's is across the fingers
_ISLAND = 0.03                       # smaller pieces (share of the longest side) are tears in the mesh
_PALM_LENGTH = 0.56 / 0.44           # the model hand's palm: its length for its breadth
_CURL = 0.25                         # fingers this far (share of the breadth) off the palm's plane curl to that side
_THUMB = 0.12                        # one side reaching this much further than the other has the thumb


class _Slices:
    """The mesh's cross-sections along x in given axes: the outline of each separate piece as (y0, z0, y1, z1)."""

    def __init__(self, mesh: trimesh.Trimesh, centre: np.ndarray, axes: np.ndarray) -> None:
        self.points = (np.asarray(mesh.vertices) - centre) @ axes.T
        self.faces = np.asarray(mesh.faces)
        _, self._edge, _ = _edges(self.faces)
        x = self.points[self.faces, 0]
        self._low, self._high = x.min(axis=1), x.max(axis=1)
        self._least = _ISLAND * float(np.ptp(self.points, axis=0).max())

    def at(self, x: float) -> np.ndarray:
        crossing = np.flatnonzero((self._low < x) & (self._high >= x))
        if len(crossing) == 0:
            return np.empty((0, 4))
        a = self.points[self.faces[crossing]]
        b = np.roll(a, -1, axis=1)
        cut = (a[:, :, 0] < x) != (b[:, :, 0] < x)               # two edges of every crossing face
        face = np.repeat(np.arange(len(crossing)), 3)[cut.ravel()]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x - a[:, :, 0]) / (b[:, :, 0] - a[:, :, 0]))[cut][:, None]
        spots = a[cut][:, 1:] + t * (b[cut][:, 1:] - a[cut][:, 1:])
        _, edge = np.unique(self._edge[crossing][cut], return_inverse=True)
        n = len(crossing)
        size = n + int(edge.max()) + 1
        piece = connected_components(coo_matrix((np.ones(len(face)), (face, n + edge)), shape=(size, size)),
                                     directed=False)[1][:n][face]
        boxes = [np.concatenate([spots[piece == k].min(axis=0), spots[piece == k].max(axis=0)]) for k in np.unique(piece)]
        boxes = [box for box in boxes if max(box[2] - box[0], box[3] - box[1]) > self._least]
        return np.array(boxes).reshape(-1, 4)


def _widest(boxes: np.ndarray) -> np.ndarray:
    return boxes[int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))]


@dataclass(frozen=True, eq=False)
class _Look:
    """A hand's parts along x, seen in the axes given."""

    slices: _Slices
    stations: np.ndarray
    boxes: list[np.ndarray]

    @classmethod
    def at(cls, mesh: trimesh.Trimesh, centre: np.ndarray, axes: np.ndarray) -> _Look:
        slices = _Slices(mesh, centre, axes)
        low, high = slices.points[:, 0].min(), slices.points[:, 0].max()
        stations = low + (high - low) * (np.arange(_STATIONS) + 0.5) / _STATIONS
        return cls(slices, stations, [slices.at(x) for x in stations])

    @property
    def counts(self) -> np.ndarray:
        return np.array([len(b) for b in self.boxes])

    def fingers_at_high_end(self, mesh: trimesh.Trimesh) -> bool:
        half = _STATIONS // 2
        many = self.counts >= _FINGERS_LEAST
        if many[half:].sum() != many[:half].sum():
            return bool(many[half:].sum() > many[:half].sum())
        loops = _openings(self.slices.faces)                      # a scan is open at the wrist
        if loops:
            points = [self.slices.points[loop] for loop in loops]
            widest = max(points, key=lambda p: float(np.linalg.norm(np.ptp(p, axis=0))))
            if np.linalg.norm(np.ptp(widest, axis=0)) > _WRIST_LOOP * _longest(mesh):
                return bool(widest[:, 0].mean() < self.stations.mean())
        breadths = [float(b[:, 3].max() - b[:, 1].min()) if len(b) else 0.0 for b in self.boxes]
        tenth = _STATIONS // 5
        return sum(breadths[-tenth:]) >= sum(breadths[:tenth])    # a fist is broader than a wrist

    def between(self, low: float, high: float) -> tuple[list[float], list[np.ndarray]]:
        """The stations from ``low`` to ``high`` that cross the hand, and their boxes: the nearest one if none does."""
        crossing = [i for i in range(_STATIONS) if len(self.boxes[i])]
        found = ([i for i in crossing if low <= self.stations[i] <= high]
                 or [min(crossing, key=lambda i: abs(self.stations[i] - (low + high) / 2))])
        return [float(self.stations[i]) for i in found], [self.boxes[i] for i in found]

    def split(self) -> float:
        """Where the palm ends and the fingers begin (x): past it no piece is nearly as large as the palm."""
        sizes = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in (_widest(c) if len(c) else np.zeros(4) for c in self.boxes)])
        last = int(np.flatnonzero(sizes >= _FINGER_SHARE * np.percentile(sizes, 90))[-1])
        return float(self.stations[min(last + 1, _STATIONS - 1)])


def auto_align_hand(mesh: trimesh.Trimesh, hand: Literal["right", "left"]) -> HandFrame:
    """A first guess at the palm frame from the hand's shape alone; the user checks it, flips it or picks points.

    The longest axis runs from the wrist to the fingers, toward the end whose cross-section falls apart into
    fingers. The palm lies just behind where they part; its flat faces give the normal. Fingers that curl well off its
    plane curl toward the palm's side; when they are about straight, the side the thumb is on says which way a
    ``hand`` hand faces.
    """
    if hand not in HANDS:
        raise ConfigError(f"hand: must be 'right' or 'left', got {hand!r}")
    samples = np.asarray(trimesh.sample.sample_surface(mesh, _ALIGN_SAMPLES, seed=0)[0])
    centre = samples.mean(axis=0)
    _, _, axes = np.linalg.svd(samples - centre, full_matrices=False)
    x, z = axes[0], axes[1]
    if not _Look.at(mesh, centre, np.stack([x, np.cross(z, x), z])).fingers_at_high_end(mesh):
        x = -x
    normals, centres = _area_normals(mesh), np.asarray(mesh.vertices)[np.asarray(mesh.faces)].mean(axis=1)
    y = np.cross(z, x)
    for _ in range(4):
        z = np.cross(x, y)
        look = _Look.at(mesh, centre, np.stack([x, y, z]))
        tip = float(look.stations[-1])
        split = look.split()
        near = _widest(look.between(split - 0.06 * (tip - look.stations[0]), split)[1][0])
        rough = float(near[3] - near[1])
        palm_at, palm = look.between(split - 0.45 * rough, split - 0.05 * rough)
        palm = [_widest(b) for b in palm]
        breadth = float(np.median([b[3] - b[1] for b in palm]))
        middle_y, middle_z = (float(np.median([(b[k] + b[k + 2]) / 2 for b in palm])) for k in (0, 1))
        palm_x = split - _PALM_LENGTH * breadth / 2
        at = (centres - centre) @ np.stack([x, y, z]).T
        flat = ((at[:, 0] > palm_x - 0.25 * breadth) & (at[:, 0] < split - 0.05 * breadth)
                & (np.abs(at[:, 2] - middle_z) < 0.35 * breadth))
        if flat.any():
            n = normals[flat]
            sizes = np.linalg.norm(n, axis=1)
            _, _, main = np.linalg.svd(n / np.sqrt(np.maximum(sizes, 1e-300))[:, None], full_matrices=False)
            if abs(main[0] @ x) < 0.7:
                y = main[0] * (1.0 if main[0] @ y >= 0 else -1.0)
        # toward the fingers: from the palm's middle to the middle of the fingers' bases, or, where these do not span
        # the palm (an outer finger is missing), the way the palm's own middle runs
        along = float(np.polyfit(palm_at, [(b[1] + b[3]) / 2 for b in palm], 1)[0]) if len(palm) > 2 else 0.0
        bases = np.vstack(look.between(split, split + 0.35 * breadth)[1])
        bases = bases[np.abs((bases[:, 1] + bases[:, 3]) / 2 - middle_z) < 0.55 * breadth]
        if len(bases):
            low, high = float(bases[:, 1].min()), float(bases[:, 3].max())
            whole = float(np.clip(((high - low) / breadth - 0.75) / 0.12, 0.0, 1.0))
            aside = ((low + high) / 2 - middle_z) / (split + 0.17 * breadth - palm_x)
            along = whole * aside + (1.0 - whole) * along
        x = _unit(x + along * z)
        x = _unit(x - (x @ y) * y)
    z = np.cross(x, y)
    look = _Look.at(mesh, centre, np.stack([x, y, z]))

    def toward(v: np.ndarray, axis: np.ndarray) -> float:
        return float((v - centre) @ axis)

    origin = centre + palm_x * x + middle_z * z
    body = _widest(look.between(palm_x - 0.02 * breadth, palm_x + 0.02 * breadth)[1][0])
    middle_y, middle_z = float(body[0] + body[2]) / 2, toward(origin, z)
    fingers = np.vstack(look.between(split + 0.5 * breadth, tip)[1])
    fingers = fingers[np.abs((fingers[:, 1] + fingers[:, 3]) / 2 - middle_z) < 0.55 * breadth]
    curl = float(np.mean((fingers[:, 0] + fingers[:, 2]) / 2)) - middle_y if len(fingers) else 0.0
    beside = np.vstack(look.between(palm_x - 0.6 * breadth, split)[1])
    reach = float(beside[:, 3].max() - middle_z) - float(middle_z - beside[:, 1].min())
    if abs(curl) > _CURL * breadth or abs(reach) <= _THUMB * breadth:
        turn = math.copysign(1.0, curl)
    else:
        thumb = z * math.copysign(1.0, reach)
        turn = math.copysign(1.0, float((np.cross(thumb, x) if hand == "right" else np.cross(x, thumb)) @ y))
    out = turn * y
    start = origin + (middle_y - toward(origin, y)) * y            # inside the palm, at its middle
    t, leaves = _crossings(mesh, start, out)
    ahead = t[(t > 0) & leaves]
    point = start + ahead[0] * out if len(ahead) else None
    if point is None:                                              # a hole there: the nearest skin on that side
        nearest, away = _distances(mesh, start + breadth / 4 * out)
        point = nearest[int(np.argmin(away))]
    return HandFrame(hand, point, out, x)


def flip_palm(mesh: trimesh.Trimesh, frame: HandFrame) -> HandFrame:
    """The frame on the other side of the hand: ``out_of_palm`` reversed and ``palm_point`` moved through the hand
    along it to the skin there."""
    into = -np.asarray(frame.out_of_palm, dtype=float)
    t, leaves = _crossings(mesh, np.asarray(frame.palm_point, dtype=float), into)
    through = t[leaves & (t > 0.01 * _longest(mesh))]
    point = frame.palm_point + through[0] * into if len(through) else frame.palm_point
    return HandFrame(frame.hand, point, into, frame.toward_fingers)


def reverse_fingers(mesh: trimesh.Trimesh, frame: HandFrame) -> HandFrame:
    """The frame with wrist and fingers changed over: only ``toward_fingers`` turns."""
    return HandFrame(frame.hand, frame.palm_point, frame.out_of_palm, -np.asarray(frame.toward_fingers, dtype=float))


def align_from_two_points(mesh: trimesh.Trimesh, palm_point: Sequence[float], toward_point: Sequence[float],
                          hand: Literal["right", "left"], clicked_face: int | None = None) -> HandFrame:
    """The palm frame from two clicks: the palm's centre and any point toward the middle finger.

    ``out_of_palm`` is the mean normal of the skin around the first point (faces within 60° of the clicked one), so
    a second point off the palm's plane, such as a curled fingertip, does not tilt it. The skin counted reaches as far
    as the hand is thick there: a smaller patch would follow the slope of the palm's hollow, or of a wrinkle.
    """
    if hand not in HANDS:
        raise ConfigError(f"hand: must be 'right' or 'left', got {hand!r}")
    nearest, away = _distances(mesh, np.asarray(palm_point, dtype=float))
    face = int(np.argmin(away)) if clicked_face is None else int(clicked_face)
    point, normals = nearest[face], _area_normals(mesh)
    clicked = _unit(normals[face])
    away = _distances(mesh, point)[1]
    alike = normals @ clicked >= math.cos(math.radians(_PATCH_DEG)) * np.linalg.norm(normals, axis=1)
    least = _NEAR_POINT * _longest(mesh)
    out = _unit(normals[(away <= least) & alike].sum(axis=0))
    t, leaves = _crossings(mesh, point, -out)
    through = t[leaves & (t > least)]
    if len(through):
        out = _unit(normals[(away <= min(through[0], _PATCH * _longest(mesh))) & alike].sum(axis=0))
    toward = np.asarray(toward_point, dtype=float) - point
    toward = toward - (toward @ out) * out
    if np.linalg.norm(toward) < least:
        raise ConfigError("The second point is at the palm's centre; pick one toward the middle finger.")
    return HandFrame(hand, point, out, _unit(toward))
