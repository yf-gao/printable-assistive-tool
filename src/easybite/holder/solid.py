"""Meshes as closed solids: crack repair, canonical order, thickness by rays, surface samples.

Shapes are in millimetres. ``manifold3d`` does the Boolean work; ``trimesh``
reads and writes the meshes.
"""

from __future__ import annotations

import manifold3d as m3
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from easybite.values import ConfigError

_MIN_FACES = 5                 # a closed shell needs more than 4 faces to enclose a volume
_ZERO_VOLUME_MM3 = 1e-9
_INSIDE_MM = 1e-4              # thickness rays start this far inside the surface


def to_manifold(mesh: trimesh.Trimesh) -> m3.Manifold:
    """``mesh`` as a manifold. ``manifold3d.ManifoldError`` is raised when it is not closed."""
    return m3.Manifold(m3.Mesh(vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                               tri_verts=np.asarray(mesh.faces, dtype=np.uint32)))


def to_trimesh(solid: m3.Manifold) -> trimesh.Trimesh:
    """``solid`` as a triangle mesh (float64 vertices)."""
    mesh = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                           np.asarray(mesh.tri_verts, dtype=np.int64), process=False)


def _fill_cracks(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with a fan over each loop of boundary edges, its faces running opposite to the loop's half-edges."""
    faces = np.asarray(mesh.faces)
    half_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    seen = {(int(a), int(b)) for a, b in half_edges}
    outgoing: dict[int, list[int]] = {}
    for a, b in sorted(seen):
        if (b, a) not in seen:                       # used once: a boundary half-edge a -> b
            outgoing.setdefault(a, []).append(b)
    fans: list[list[int]] = []
    while outgoing:
        start = min(outgoing)
        loop = [start]
        while True:
            nxt = outgoing[loop[-1]].pop()
            if not outgoing[loop[-1]]:
                del outgoing[loop[-1]]
            if nxt == start:
                break
            loop.append(nxt)
            if nxt not in outgoing:                  # an open chain that never returns: leave it to the solid check
                break
        for i in range(1, len(loop) - 1):
            fans.append([loop[0], loop[i + 1], loop[i]])
    if not fans:
        return mesh
    return trimesh.Trimesh(mesh.vertices, np.vstack([faces, np.asarray(fans, dtype=faces.dtype)]), process=False)


def _components(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """The connected pieces of ``mesh`` (faces sharing a vertex), each with its own vertices."""
    faces = np.asarray(mesh.faces)
    n = len(mesh.vertices)
    links = coo_matrix((np.ones(3 * len(faces)), (faces.ravel(), np.roll(faces, -1, axis=1).ravel())), shape=(n, n))
    _, label = connected_components(links, directed=False)
    parts = []
    for k in np.unique(label[faces[:, 0]]):
        part = faces[label[faces[:, 0]] == k]
        used, local = np.unique(part, return_inverse=True)
        parts.append(trimesh.Trimesh(np.asarray(mesh.vertices)[used], local.reshape(-1, 3), process=False))
    return parts


def _signed_volume(mesh: trimesh.Trimesh) -> float:
    """The volume ``mesh`` encloses, negative when its faces run inside-out (0 for a flat shell)."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def closed_solid(mesh: trimesh.Trimesh) -> m3.Manifold:
    """One closed solid from ``mesh``: vertices merged, cracks filled, shells unioned.

    Components with 4 or fewer faces or no volume are dropped; one wound inside-out is turned. A component
    that still cannot be a solid raises ``ConfigError``.
    """
    merged = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    solids = []
    for part in _components(merged):
        if len(part.faces) < _MIN_FACES:
            continue
        filled = _fill_cracks(part)
        volume = _signed_volume(filled)
        if abs(volume) < _ZERO_VOLUME_MM3:
            continue
        if volume < 0:                        # a shell wound inside-out: turn it the right way
            filled = trimesh.Trimesh(filled.vertices, np.asarray(filled.faces)[:, ::-1], process=False)
        try:
            solids.append(to_manifold(filled))
        except m3.ManifoldError as e:
            raise ConfigError(f"the mesh cannot be made into a closed solid: {e}") from e
    if not solids:
        raise ConfigError("the mesh cannot be made into a closed solid: it holds no shell with volume")
    union = m3.Manifold.batch_boolean(solids, m3.OpType.Add)
    # A shell whose bodies overlap (two bodies joined at a vertex, say) comes through as overlapping pieces, with
    # zero-volume dust beside them: union the pieces again.
    everything = union.decompose()
    pieces = [p for p in everything if p.volume() > _ZERO_VOLUME_MM3]
    return m3.Manifold.batch_boolean(pieces, m3.OpType.Add) if len(everything) > 1 else union


def canonical(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with vertices sorted, duplicates merged and faces sorted, so equal shapes give equal bytes.

    Each face keeps its orientation; it starts at its lowest vertex.
    """
    vertices, inverse = np.unique(np.asarray(mesh.vertices, dtype=np.float64), axis=0, return_inverse=True)
    faces = np.asarray(inverse).reshape(-1)[np.asarray(mesh.faces)]
    first = np.argmin(faces, axis=1)
    rows = np.arange(len(faces))
    faces = np.stack([faces[rows, first], faces[rows, (first + 1) % 3], faces[rows, (first + 2) % 3]], axis=1)
    order = np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return trimesh.Trimesh(vertices[used], remap[faces[order]], process=False)


def thickness(solid: m3.Manifold, points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The distance from each surface point along its direction (into the solid) to where the ray leaves it.

    ``inf`` where it does not leave. Rays start 1e-4 mm inside the point.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    directions = np.asarray(directions, dtype=float).reshape(-1, 3)
    box_min, box_max = solid.bounding_box()[:3], solid.bounding_box()[3:]
    reach = float(np.linalg.norm(np.maximum(np.abs(points - box_min), np.abs(points - box_max)).max(axis=0))) * 2 + 1.0
    out = np.full(len(points), np.inf)
    for i, (p, d) in enumerate(zip(points, directions)):
        d = d / np.linalg.norm(d)
        for hit in solid.ray_cast(p + d * _INSIDE_MM, p + d * reach):
            if float(np.dot(hit.normal, d)) > 0:               # the first hit that leaves the solid
                out[i] = float(np.linalg.norm(np.asarray(hit.position) - p))
                break
    return out


def surface_points(solid: m3.Manifold, count: int) -> tuple[np.ndarray, np.ndarray]:
    """``count`` points on the surface of ``solid`` and their outward normals. Seed 0: the same each time."""
    mesh = to_trimesh(solid)
    points, face = trimesh.sample.sample_surface(mesh, count, seed=0)
    return np.asarray(points), np.asarray(mesh.face_normals[face])
