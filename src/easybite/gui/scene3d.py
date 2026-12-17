"""The 3D view: the model's own geoms drawn with ``ui.scene``, a ghost copy, the draggable dishes, the tested points.

``SceneView.rebuild`` creates one scene object per geom that
``SimModel.visual_geoms`` lists (capsules, spheres and boxes as such, every
mesh as an STL file written once to a temporary folder served at
``MESH_URL``), a faint ghost copy of every moving geom, and one draggable
group per ticked dish. ``show`` moves the body and utensil to a frame of
``SimModel.frame``; ``show_dish`` places the dishes; ``show_points`` draws
the tested dish positions as dots. A dish dropped after dragging is reported
through ``on_dish_moved`` as a position on the table (from the table edge
and sideways, in metres), before any correction.

The model is always of a right arm; for a left arm everything is drawn
mirrored in y (``state.view_transform``). Positions are in metres in the
world frame: x forward, y to the person's left, z up.
"""

from __future__ import annotations

import atexit
import hashlib
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import trimesh
from nicegui import events, ui

from easybite.gui.state import view_transform
from easybite.model import SimModel, VisualGeom
from easybite.scene import dish_origin

MESH_URL = "/easybite-meshes"
# Geom groups that never move during a bite: they get no ghost copy.
_STILL = ("chair", "table", "rim", "dish_floor")
_DISH_GROUPS = ("rim", "dish_floor")
GHOST_OPACITY = 0.3
# The table top is drawn see-through, so that a hand or utensil below or inside it can be seen.
TABLE_OPACITY = 0.7
DOT_RADIUS_M = 0.006
DOT_COLOURS = {"untested": "#9e9e9e", "found": "#2e7d32", "not_found": "#e65100", "error": "#6a1b9a"}
# Three.js draws a capsule along its own y axis, MuJoCo along z: turn y onto z.
_CAPSULE_TO_Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_MIRROR_Y = np.diag([1.0, -1.0, 1.0, 1.0])

_mesh_folder: Path | None = None


def mesh_folder() -> Path:
    """The temporary folder the drawn meshes are written to, made on first use and removed at exit."""
    global _mesh_folder
    if _mesh_folder is None:
        _mesh_folder = Path(tempfile.mkdtemp(prefix="easybite-meshes-"))
        atexit.register(shutil.rmtree, _mesh_folder, ignore_errors=True)
    return _mesh_folder


def mesh_url(mesh: trimesh.Trimesh, mirrored: bool) -> str:
    """The URL of ``mesh`` (mirrored in y if asked) as an STL file, written once under a name from its content."""
    if mirrored:
        mesh = mesh.copy()
        mesh.apply_transform(_MIRROR_Y)        # trimesh reverses the faces of a reflection
    data = trimesh.exchange.stl.export_stl(mesh)
    name = f"{hashlib.sha256(data).hexdigest()[:24]}.stl"
    path = mesh_folder() / name
    if not path.exists():
        path.write_bytes(data)
    return f"{MESH_URL}/{name}"


def _colour(rgba: tuple) -> tuple[str, float]:
    r, g, b, a = (min(max(float(x), 0.0), 1.0) for x in rgba)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}", a


def _group(name: str) -> str:
    return name.split("/", 1)[0]


class SceneView:
    """The 3D view of one page."""

    def __init__(self, on_dish_moved: Callable[[float, float], None]) -> None:
        self._on_dish_moved = on_dish_moved
        self.scene = ui.scene(width=900, height=560, grid=(4, 40), background_color="#f5f5f5",
                              on_drag_end=self._dropped).classes("w-full")
        self._sim: SimModel | None = None
        self._arm = "right"
        self._signature: tuple | None = None
        self._objects: dict[str, object] = {}
        self._ghosts: dict[str, object] = {}
        self._kinds: dict[str, VisualGeom] = {}
        self._dishes: dict[str, object] = {}         # kind -> group
        self._dots: list = []
        self._camera_arm: str | None = None

    # --- building -----------------------------------------------------------------------------------

    def rebuild(self, sim: SimModel, arm: str) -> None:
        """Make the drawing match ``sim`` and ``arm``: one object per visual geom, a ghost copy, one group per ticked dish.

        Call it after the model or the ticked dishes change. Nothing is
        recreated when what would be drawn is the same as before.
        """
        geoms = [g for g in sim.visual_geoms() if _group(g.name) not in _DISH_GROUPS]
        dishes = self._dish_geoms(sim)
        mirrored = arm == "left"
        urls = {g.name: mesh_url(g.mesh, mirrored) for g in geoms if g.kind == "mesh"}
        dish_urls = {g.name: mesh_url(g.mesh, mirrored) for parts in dishes.values() for g, _, _ in parts
                     if g.kind == "mesh"}
        signature = (arm, sim.setup.table_height_cm,
                     tuple((g.name, g.kind, g.size, urls.get(g.name), g.rgba) for g in geoms),
                     tuple((kind, tuple((g.name, g.size, dish_urls.get(g.name), tuple(p))
                                        for g, p, _ in parts)) for kind, parts in dishes.items()))
        self._sim, self._arm = sim, arm
        if signature == self._signature:
            return
        self._signature = signature
        self.scene.delete_objects()
        self._objects, self._ghosts, self._dishes, self._dots = {}, {}, {}, []
        self._kinds = {g.name: g for g in geoms}
        with self.scene:
            for g in geoms:
                self._objects[g.name] = self._create(g, urls.get(g.name))
                if _group(g.name) not in _STILL:
                    self._ghosts[g.name] = self._create(g, urls.get(g.name), ghost=True).visible(False)
            for kind, parts in dishes.items():
                with self.scene.group() as group:
                    for g, p, R in parts:
                        self._place(self._create(g, dish_urls.get(g.name)), g, p, R)
                self._dishes[kind] = group.with_name(kind).draggable()
        table_z = sim.setup.table_height_cm / 100.0
        self.scene.props["drag-constraints"] = f"z = {table_z:.6f}"
        if arm == self._camera_arm:
            return                            # keep the view the user has turned to
        self._camera_arm = arm
        side = 1.0 if mirrored else -1.0      # look from the eating arm's side, a little in front
        self.scene.move_camera(x=0.8, y=1.0 * side, z=1.25, look_at_x=0.3, look_at_y=0.1 * side,
                               look_at_z=0.8, duration=0)

    def _dish_geoms(self, sim: SimModel) -> dict[str, list[tuple[VisualGeom, np.ndarray, np.ndarray]]]:
        """Each ticked dish's geoms with their positions and rotations relative to the dish's centre on the table."""
        active, centre = sim.active_dish, sim.dish_centre()
        edge = dish_origin(sim.setup, sim.dims, 0.0, 0.0)
        out = {}
        try:
            for kind in sim.setup.dishes:
                sim.set_dish(kind, 0.0, 0.0)
                frame = sim.frame(sim.neutral_q())
                out[kind] = [(g, frame[g.name][0] - np.array(edge), frame[g.name][1])
                             for g in sim.visual_geoms() if _group(g.name) in _DISH_GROUPS]
        finally:
            sim.set_dish(active, centre[0] - edge[0], -centre[1])
        return out

    def _create(self, g: VisualGeom, url: str | None, ghost: bool = False):
        if g.kind == "capsule":
            obj = self.scene.capsule(g.size[0], 2.0 * g.size[1], 6, 16)
        elif g.kind == "sphere":
            obj = self.scene.sphere(g.size[0], 24, 16)
        elif g.kind == "box":
            obj = self.scene.box(*(2.0 * s for s in g.size))
        else:
            obj = self.scene.stl(url)
        colour, alpha = _colour(g.rgba)
        if _group(g.name) == "table":
            alpha = min(alpha, TABLE_OPACITY)
        return obj.with_name(f"ghost/{g.name}" if ghost else g.name).material(colour, GHOST_OPACITY if ghost else alpha)

    def _place(self, obj, g: VisualGeom, pos, R) -> None:
        p, rot = view_transform(self._arm, pos, R)
        if g.kind == "capsule":
            rot = (np.asarray(rot) @ _CAPSULE_TO_Z).tolist()
        obj.move(*p)
        obj.rotate_R(rot)

    # --- showing ------------------------------------------------------------------------------------

    def show(self, frame: dict, ghost: dict | None = None) -> None:
        """Move the body and utensil to ``frame`` (``SimModel.frame``); draw ``ghost``, another frame, faintly, or hide it."""
        for name, (pos, R) in frame.items():
            if name in self._objects:
                self._place(self._objects[name], self._kinds[name], pos, R)
        for name, obj in self._ghosts.items():
            if ghost is not None and name in ghost:
                self._place(obj, self._kinds[name], *ghost[name])
            obj.visible(ghost is not None and name in ghost)

    def show_dish(self, kind_positions: dict[str, tuple[float, float]]) -> None:
        """Put each drawn dish at its ``(from_edge_m, sideways_m)``; a drawn dish not named is hidden."""
        assert self._sim is not None, "rebuild first"
        for kind, group in self._dishes.items():
            if kind in kind_positions:
                p, _ = view_transform(self._arm, np.array(dish_origin(self._sim.setup, self._sim.dims,
                                                                      *kind_positions[kind])), np.eye(3))
                group.move(*p)
            group.visible(kind in kind_positions)

    def show_points(self, points: list[tuple[float, float]], states: list[str] | None = None) -> None:
        """Draw a dot at each tested dish position ``(from_edge_m, sideways_m)``, coloured by its state.

        A state is ``"untested"`` (the default), ``"found"``, ``"not_found"``
        or ``"error"``. The dots sit at the food surface of the first ticked dish.
        """
        assert self._sim is not None, "rebuild first"
        states = states or ["untested"] * len(points)
        if len(states) != len(points):
            raise ValueError(f"{len(points)} points but {len(states)} states")
        for dot in self._dots:
            dot.delete()
        self._dots = []
        food_z = self._sim.dish_shape().food_surface_m + DOT_RADIUS_M
        with self.scene:
            for (from_edge_m, sideways_m), state in zip(points, states):
                x, y, z = dish_origin(self._sim.setup, self._sim.dims, from_edge_m, sideways_m)
                p, _ = view_transform(self._arm, np.array([x, y, z + food_z]), np.eye(3))
                self._dots.append(self.scene.sphere(DOT_RADIUS_M, 12, 8).with_name(f"point/{len(self._dots)}")
                                  .material(DOT_COLOURS[state]).move(*p))

    # --- dragging -----------------------------------------------------------------------------------

    def _dropped(self, e: events.SceneDragEventArguments) -> None:
        if self._sim is None or e.object_id not in {g.id for g in self._dishes.values()}:
            return
        y = -e.y if self._arm == "left" else e.y
        edge_x = dish_origin(self._sim.setup, self._sim.dims, 0.0, 0.0)[0]
        self._on_dish_moved(e.x - edge_x, -y)
