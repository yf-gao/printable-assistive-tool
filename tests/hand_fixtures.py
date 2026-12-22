"""Synthetic hand meshes for the uploaded-hand tests: a palm, four fingers and a thumb, in millimetres.

``right_hand`` is built in the palm frame of ``docs/palm-frame.md`` (x toward the fingers, y out of the palm, z toward
the thumb) with the palm's skin at y = 0 at the origin, so a test knows every number it should read back.
``HandFile`` writes one as a phone scan or an AI mesh would come: turned, moved, in another unit, with an open wrist,
bumps or floating debris, and with the description that says where its palm is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import manifold3d as m3
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from easybite.holder.solid import to_trimesh

WRIST_X = -62.0                     # where the synthetic hand ends, unless it has a forearm
HOLLOW_DEPTH = 5.0                  # the palm hollow's depth under the mounds around it
_SEGMENTS = 32
# A rotation with no axis lined up with the file's, and a shift: how the test files are turned and moved.
TURN = trimesh.transformations.euler_matrix(0.7, -1.1, 2.3)[:3, :3]
SHIFT = np.array([130.0, -45.0, 310.0])


def _ball(centre, radius) -> m3.Manifold:
    return m3.Manifold.sphere(radius, _SEGMENTS).translate(tuple(float(c) for c in centre))


def _chain(points, radius) -> m3.Manifold:
    balls = [_ball(p, radius) for p in points]
    return m3.Manifold.batch_boolean([m3.Manifold.batch_hull([a, b]) for a, b in zip(balls, balls[1:])],
                                     m3.OpType.Add)


def _finger(base, length, curl_deg, radius) -> m3.Manifold:
    """Three segments from ``base`` toward +x, each bent ``curl_deg`` further toward +y."""
    points, bend = [np.asarray(base, dtype=float)], 0.0
    for share in (0.45, 0.32, 0.23):
        bend += np.radians(curl_deg)
        points.append(points[-1] + share * length * np.array([np.cos(bend), np.sin(bend), 0.0]))
    return _chain(points, radius)


def right_hand(*, hollow: bool = True, curl_deg: float = 12.0, thumb: str = "out", forearm: bool = False,
               missing_fingers: tuple[int, ...] = ()) -> m3.Manifold:
    """A right hand in the palm frame, mm. The skin at the origin is at y = 0.

    ``hollow`` cuts a concave hollow into the palm between its mounds. ``thumb`` is ``"out"`` (beside the palm, clear
    of it), ``"beside"`` (resting against the palm's edge and just touching it), ``"across"`` (held over the palm where
    the band's plate goes), ``"pressed"`` (the same, but on the skin) or ``"none"``. ``missing_fingers`` leaves
    fingers out by number (0 the index).
    """
    # the palm: a rounded slab, narrower at the wrist, 82 mm broad and 27 mm thick where the band sits
    knuckles = [_ball((50.0, y, z), 9.0) for y in (-18.0, -9.0) for z in (-32.0, 32.0)]
    middle = [_ball((5.0, y, z), 9.0) for y in (-18.0, -9.0) for z in (-32.0, 32.0)]
    wrist = [_ball((WRIST_X + 14.0, y, z), 14.0) for y in (-14.0,) for z in (-15.0, 15.0)]
    solid = m3.Manifold.batch_hull(knuckles + middle + wrist)
    if forearm:
        solid += m3.Manifold.batch_hull([_ball((x, -14.0, z), 14.0 + g) for x, g in ((WRIST_X + 14.0, 0.0), (-240.0, 10.0))
                                         for z in (-13.0, 13.0)])
    else:
        solid = solid.trim_by_plane((1.0, 0.0, 0.0), WRIST_X)
    if hollow:
        # a shallow dish pressed into the palm's skin, running on toward the wrist and the fingers
        dish = m3.Manifold.sphere(1.0, 96).scale((60.0, HOLLOW_DEPTH, 24.0))
        solid -= dish
    fingers = [((50.0, -13.5, 30.0), 72.0), ((52.0, -13.5, 10.0), 80.0), ((50.0, -13.5, -10.0), 74.0),
               ((47.0, -13.5, -30.0), 58.0)]
    pieces = [solid] + [_finger(base, length, curl_deg, 8.0) for i, (base, length) in enumerate(fingers)
                        if i not in missing_fingers]
    if thumb == "out":
        pieces.append(_chain([(-35.0, -13.0, 24.0), (-8.0, -11.0, 50.0), (22.0, -9.0, 68.0), (45.0, -7.0, 74.0)], 9.5))
    elif thumb == "beside":
        pieces.append(_chain([(-35.0, -13.0, 24.0), (0.0, -11.0, 49.7), (45.0, -9.0, 49.7)], 9.5))
    elif thumb in ("across", "pressed"):
        y = 12.5 if thumb == "across" else 8.0
        pieces.append(_chain([(-35.0, -13.0, 24.0), (-10.0, 0.0, 46.0), (8.0, y, 38.0), (38.0, y, 8.0)], 9.5))
    hand = m3.Manifold.batch_boolean(pieces, m3.OpType.Add)
    return hand.translate((0.0, HOLLOW_DEPTH, 0.0)) if hollow else hand


def refined(solid: m3.Manifold, edge_mm: float = 4.0) -> trimesh.Trimesh:
    """``solid`` as a mesh with no edge longer than ``edge_mm``, as a scan has."""
    return to_trimesh(solid.refine_to_length(edge_mm))


def open_wrist(mesh: trimesh.Trimesh, at_x: float, ragged_mm: float = 4.0, seed: int = 0) -> trimesh.Trimesh:
    """``mesh`` with every face toward the wrist from ``at_x`` gone, its new edge ragged by ``ragged_mm``."""
    rng = np.random.default_rng(seed)
    centres = mesh.triangles_center
    return trimesh.Trimesh(mesh.vertices, mesh.faces[centres[:, 0] > at_x + rng.uniform(-ragged_mm, 0.0, len(centres))],
                           process=True)


def holed(mesh: trimesh.Trimesh, centre, across_mm: float) -> trimesh.Trimesh:
    """``mesh`` with a round hole about ``across_mm`` across in its skin at ``centre``."""
    away = np.linalg.norm(mesh.triangles_center - np.asarray(centre, dtype=float), axis=1)
    return trimesh.Trimesh(mesh.vertices, mesh.faces[away > across_mm / 2], process=True)


def bumpy(mesh: trimesh.Trimesh, by_mm: float = 0.3, seed: int = 0) -> trimesh.Trimesh:
    """``mesh`` with every vertex moved along its normal by up to ``by_mm``: scan noise."""
    rng = np.random.default_rng(seed)
    moved = np.asarray(mesh.vertices) + rng.uniform(-by_mm, by_mm, (len(mesh.vertices), 1)) * mesh.vertex_normals
    return trimesh.Trimesh(moved, mesh.faces, process=False)


def with_debris(mesh: trimesh.Trimesh, radius_mm: float) -> trimesh.Trimesh:
    """``mesh`` with a floating ball beside it."""
    ball = trimesh.creation.icosphere(subdivisions=2, radius=radius_mm)
    ball.apply_translation([0.0, 90.0, 0.0])
    return trimesh.util.concatenate([mesh, ball])


def palm_only_sheet() -> trimesh.Trimesh:
    """Only the palm side of a hand, as a scan of one side gives: an open sheet."""
    mesh = refined(right_hand(hollow=False))
    return trimesh.Trimesh(mesh.vertices, mesh.faces[mesh.face_normals[:, 1] > 0.2], process=True)


def distance_to(solid: m3.Manifold, points) -> np.ndarray:
    """How far each point is from the surface of ``solid``, mm: over 0 outside it, under 0 inside."""
    points, mesh = np.asarray(points, dtype=float), to_trimesh(solid)
    samples, face = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
    nearest = trimesh.triangles.closest_point(mesh.triangles[face[cKDTree(samples).query(points)[1]]], points)
    away = np.linalg.norm(nearest - points, axis=1)
    return np.where(np.asarray(solid.winding_number(points)) != 0, -away, away)


def _numbers(v) -> str:
    return "[" + ", ".join(repr(float(x)) for x in v) + "]"


@dataclass
class HandFile:
    """A synthetic hand as a file: ``mesh`` (palm frame, mm) turned, moved and put into ``mm_per_unit`` units.

    ``write`` saves it with its description; ``fields`` replaces or, with ``None``, leaves out description fields.
    """

    mesh: trimesh.Trimesh
    hand: str = "right"
    units: str = "mm"
    mm_per_unit: float = 1.0
    turn: np.ndarray = field(default_factory=lambda: TURN)
    shift: np.ndarray = field(default_factory=lambda: SHIFT)

    def _to_file(self, points, direction: bool = False) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if self.hand == "left":
            points = points * np.array([1.0, 1.0, -1.0])
        turned = points @ self.turn.T
        return turned if direction else (turned + self.shift) / self.mm_per_unit

    @property
    def file_mesh(self) -> trimesh.Trimesh:
        faces = self.mesh.faces[:, ::-1] if self.hand == "left" else self.mesh.faces
        return trimesh.Trimesh(self._to_file(self.mesh.vertices), faces, process=False)

    @property
    def palm_point(self) -> np.ndarray:
        return self._to_file([0.0, 0.0, 0.0])

    @property
    def out_of_palm(self) -> np.ndarray:
        return self._to_file([0.0, 1.0, 0.0], direction=True)

    @property
    def toward_fingers(self) -> np.ndarray:
        return self._to_file([1.0, 0.0, 0.0], direction=True)

    def description(self, **fields) -> str:
        desc = {"hand": f'"{self.hand}"', "units": f'"{self.units}"', "palm_point": _numbers(self.palm_point),
                "out_of_palm": _numbers(self.out_of_palm), "toward_fingers": _numbers(self.toward_fingers)}
        desc.update({k: None if v is None else f'"{v}"' if isinstance(v, str) else
                     _numbers(v) if isinstance(v, (list, tuple, np.ndarray)) else repr(v) for k, v in fields.items()})
        return "".join(f"{k} = {v}\n" for k, v in desc.items() if v is not None)

    def write(self, folder: Path, name: str = "my-hand", suffix: str = ".stl", **fields) -> Path:
        path = Path(folder) / f"{name}{suffix}"
        self.file_mesh.export(path)
        path.with_suffix(".toml").write_text(self.description(**fields), encoding="utf-8")
        return path
