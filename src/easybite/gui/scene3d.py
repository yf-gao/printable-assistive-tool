"""The 3D view: the model's geoms drawn with ``ui.scene``, a ghost copy, the draggable dishes, the dots; playback.

``SceneView.rebuild`` creates one scene object per geom that
``SimModel.visual_geoms`` lists (capsules, spheres and boxes as such, every
mesh as an STL file written once to a temporary folder served at
``MESH_URL``), a faint ghost copy of every moving geom, and one draggable
group per ticked dish. ``show`` moves the body and utensil to a frame of
``SimModel.frame``; ``show_dish`` places the dishes; ``show_points`` draws
the tested dish positions as dots. A dish dropped after dragging is reported
through ``on_dish_moved`` as a position on the table (from the table edge
and sideways, in metres), before any correction; a click on a dot through
``on_point_clicked`` with the dot's index.

``Playback`` is the row of controls under the view: it steps through the
frames of a bite at ``PLAYBACK_FPS`` frames a second, at the chosen speed
(1× plays the bite in its own time), draws a second pose's frames as a
ghost at the same instant, and names the phase and the scoop style. It can
start paused at a chosen frame, and can offer a switch between two
movements of the same bite (``variants``).

The palm reference is drawn too (spec 5.3): three short labelled arrows
at the palm frame's origin, toward the fingers, out of the palm and toward
the thumb (``docs/palm-frame.md``), placed from the model's own palm frame
(``SimModel.palm_pose``) in every frame shown. A tick box under the view
hides them.

The holder's band is drawn too (``set_holder_shape``): one STL object in the
palm frame, in metres, placed at ``SimModel.palm_pose`` in every frame shown
and kept across rebuilds, so it follows the hand through a bite.

An uploaded hand is drawn in the same way (``set_custom_hand_shape``), and the
model hand's own shapes are hidden while it is; the rest of the body, the
forearm included, and the ghost stay the model's.

A model whose setup has no dish (a movement taken from a clip) is drawn
with its table and no dish. The scoop point of such a movement is drawn as
one small sphere (``show_marker``), kept across rebuilds as the holder is.

The model is always of a right arm; for a left arm everything is drawn
mirrored in y (``state.view_transform``), the palm arrows included.
Positions are in metres in the world frame: x forward, y to the person's
left, z up.
"""

from __future__ import annotations

import atexit
import hashlib
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import trimesh
from nicegui import events, ui

from easybite.gui.state import PLAYBACK_FPS, view_transform
from easybite.model import SimModel, VisualGeom
from easybite.scene import dish_origin

MESH_URL = "/easybite-meshes"
VIEW = "page-view"                      # marker, for tests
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
# The palm arrows: (label, the palm frame axis it points along, colour), and their size in metres.
PALM_AXES = (("toward fingers", 0, "#c62828"), ("out of palm", 1, "#2e7d32"), ("toward thumb", 2, "#1565c0"))
PALM_AXES_BOX = "palm axes"
HOLDER_NAME = "holder"
HOLDER_COLOUR, HOLDER_OPACITY = "#ef6c00", 0.85
CUSTOM_HAND_NAME = "custom_hand"
CUSTOM_HAND_COLOUR = "#e0b898"
MARKER_RADIUS_M = 0.008
MARKER_COLOUR = "#1565c0"
MARKER_NAME = "scoop point"
_ARROW_LENGTH_M, _ARROW_RADIUS_M, _HEAD_LENGTH_M, _HEAD_RADIUS_M = 0.06, 0.0015, 0.01, 0.004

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


def _turn_y_to(d: np.ndarray) -> list[list[float]]:
    """A rotation that turns the y axis (along which three.js draws cylinders and cones) onto the unit vector ``d``."""
    d = np.asarray(d, dtype=float)
    side = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    return np.column_stack([side, d, np.cross(side, d)]).tolist()


def palm_arrow(scene: ui.scene, label: str, d: np.ndarray, colour: str, size: float = 1.0) -> list:
    """An arrow from the origin of the group being built along the unit vector ``d``: its shaft, head and label."""
    turn = _turn_y_to(d)
    length, head_length = _ARROW_LENGTH_M * size, _HEAD_LENGTH_M * size
    shaft = scene.cylinder(_ARROW_RADIUS_M * size, _ARROW_RADIUS_M * size, length, 8)
    head = scene.cone(_HEAD_RADIUS_M * size, head_length, 12)
    text = scene.text(label, f"color: {colour}; font-size: 11px; font-weight: 600")
    shaft.with_name(f"palm_axes/{label}/shaft").material(colour).move(*(d * length / 2))
    head.with_name(f"palm_axes/{label}/head").material(colour).move(*(d * (length + head_length / 2)))
    text.with_name(f"palm_axes/{label}/label").move(*(d * (length + 2.5 * head_length)))
    shaft.rotate_R(turn)
    head.rotate_R(turn)
    return [shaft, head, text]


class SceneView:
    """The 3D view of one page."""

    def __init__(self, on_dish_moved: Callable[[float, float], None],
                 on_point_clicked: Callable[[int], None] | None = None) -> None:
        self._on_dish_moved = on_dish_moved
        self._on_point_clicked = on_point_clicked
        self.scene = ui.scene(width=900, height=560, grid=(4, 40), background_color="#f5f5f5",
                              on_drag_end=self._dropped, on_click=self._clicked).classes("w-full").mark(VIEW)
        self.axes_box = ui.checkbox(PALM_AXES_BOX, value=True, on_change=lambda e: self._show_axes()) \
            .props("dense").classes("px-2")
        self._axes: list = []                        # the palm arrows' group, then each of its parts
        self._sim: SimModel | None = None
        self._arm = "right"
        self._signature: tuple | None = None
        self._objects: dict[str, object] = {}
        self._ghosts: dict[str, object] = {}
        self._kinds: dict[str, VisualGeom] = {}
        self._dishes: dict[str, object] = {}         # kind -> group
        self._dots: list = []
        self._camera_arm: str | None = None
        self._holder_mesh: trimesh.Trimesh | None = None      # the band, palm frame, metres
        self._holder = None                                   # its scene object
        self._hand_mesh: trimesh.Trimesh | None = None        # an uploaded hand, palm frame, metres
        self._hand = None                                     # its scene object
        self._palm: tuple | None = None                       # the palm frame as last shown: (position, rotation)
        self._marker_position: np.ndarray | None = None       # the scoop point, world frame of the right-arm model
        self._marker = None                                   # its scene object

    # --- building -----------------------------------------------------------------------------------

    def rebuild(self, sim: SimModel, arm: str) -> None:
        """Make the drawing match ``sim`` and ``arm``: one object per visual geom, a ghost copy, one group per ticked dish.

        Call it after the model or the ticked dishes change. Nothing is
        recreated when what would be drawn is the same as before.
        """
        geoms = [g for g in sim.visual_geoms() if _group(g.name) not in _DISH_GROUPS]
        dishes = {} if sim.setup.no_dish else self._dish_geoms(sim)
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
        self._holder = self._hand = self._marker = None        # deleted with the rest
        self._kinds = {g.name: g for g in geoms}
        with self.scene:
            for g in geoms:
                self._objects[g.name] = self._create(g, urls.get(g.name))
                if _group(g.name) not in _STILL:
                    self._ghosts[g.name] = self._create(g, urls.get(g.name), ghost=True).visible(False)
            self._axes = self._palm_arrows(mirrored) if "hand/palm" in self._kinds else []
            self._draw_holder()
            self._draw_custom_hand()
            self._draw_marker()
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

    def _palm_arrows(self, mirrored: bool) -> list:
        """The palm arrows as one group in palm-frame coordinates, and its parts; ``show`` places the group.

        The group is turned as every other object is (``view_transform``), so
        for a left arm each arrow is built along its axis mirrored in y: the
        drawn arrow then points along the mirrored hand's own axis.
        """
        parts = []
        with self.scene.group().with_name("palm_axes") as group:
            for label, axis, colour in PALM_AXES:
                d = np.eye(3)[axis] * (-1.0 if mirrored and axis == 1 else 1.0)
                parts += palm_arrow(self.scene, label, d, colour)
        return [group, *parts]

    def set_holder_shape(self, mesh: trimesh.Trimesh | None) -> None:
        """Draw ``mesh`` (the band: palm frame, metres) with the hand, replacing the one drawn; ``None`` draws none.

        It is placed at the palm in the frame shown last and in every later
        one, mirrored for a left arm like everything else.
        """
        if mesh is self._holder_mesh:
            return
        self._holder_mesh = mesh
        if self._holder is not None:
            self._holder.delete()
            self._holder = None
        if self._sim is not None:
            with self.scene:
                self._draw_holder()

    def _draw_holder(self) -> None:
        if self._holder_mesh is None or self._holder is not None:
            return
        url = mesh_url(self._holder_mesh, self._arm == "left")
        self._holder = self.scene.stl(url).with_name(HOLDER_NAME).material(HOLDER_COLOUR, HOLDER_OPACITY)
        self._place_holder()

    def _place_holder(self) -> None:
        self._at_palm(self._holder)

    def _at_palm(self, obj) -> None:
        """Put a scene object made in the palm frame at the palm in the frame shown last."""
        if obj is not None and self._palm is not None:
            p, rot = view_transform(self._arm, *self._palm)
            obj.move(*p)
            obj.rotate_R(rot)

    def set_custom_hand_shape(self, mesh: trimesh.Trimesh | None) -> None:
        """Draw ``mesh`` (an uploaded hand: palm frame, metres) in place of the model hand; ``None`` draws that again.

        Placed, mirrored and kept across rebuilds as the holder's shape is.
        """
        if mesh is self._hand_mesh:
            return
        self._hand_mesh = mesh
        if self._hand is not None:
            self._hand.delete()
            self._hand = None
        if self._sim is not None:
            with self.scene:
                self._draw_custom_hand()

    def _draw_custom_hand(self) -> None:
        for name, obj in self._objects.items():
            if _group(name) == "hand":
                obj.visible(self._hand_mesh is None)
        if self._hand_mesh is None or self._hand is not None:
            return
        url = mesh_url(self._hand_mesh, self._arm == "left")
        self._hand = self.scene.stl(url).with_name(CUSTOM_HAND_NAME).material(CUSTOM_HAND_COLOUR)
        self._at_palm(self._hand)

    def show_marker(self, position_m: Sequence[float] | None) -> None:
        """Draw the scoop point as a small sphere at ``position_m`` (world frame, metres), replacing the one drawn.

        ``None`` draws none. The position is of the right-arm model; for a
        left arm it is drawn mirrored like everything else, and it is kept
        across rebuilds.
        """
        self._marker_position = None if position_m is None else np.array(position_m, dtype=float)
        if self._marker is not None:
            self._marker.delete()
            self._marker = None
        if self._sim is not None:
            with self.scene:
                self._draw_marker()

    def _draw_marker(self) -> None:
        if self._marker_position is None or self._marker is not None:
            return
        p, _ = view_transform(self._arm, self._marker_position, np.eye(3))
        self._marker = self.scene.sphere(MARKER_RADIUS_M, 16, 12).with_name(MARKER_NAME) \
            .material(MARKER_COLOUR).move(*p)

    def _show_axes(self) -> None:
        for obj in self._axes:
            obj.visible(bool(self.axes_box.value))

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
        if self._sim is not None and "hand/palm" in frame:
            self._palm = self._sim.palm_pose(frame)
            self._place_holder()
            self._at_palm(self._hand)
            if self._axes:
                p, rot = view_transform(self._arm, *self._palm)
                self._axes[0].move(*p)
                self._axes[0].rotate_R(rot)
                self._show_axes()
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

    def move_dishes(self, from_edge_m: float, sideways_m: float) -> None:
        """Put every drawn dish that is shown at ``(from_edge_m, sideways_m)``, leaving hidden ones hidden."""
        if self._sim is not None:
            self.show_dish({kind: (from_edge_m, sideways_m) for kind, group in self._dishes.items() if group.visible_})

    def show_points(self, points: list[tuple[float, float]], states: list[str] | None = None) -> None:
        """Draw a dot at each tested dish position ``(from_edge_m, sideways_m)``, coloured by its state.

        A state is ``"untested"`` (the default), ``"found"``, ``"not_found"``
        or ``"error"``. The dots sit at the food surface of the first ticked dish.
        No points clears the dots, on a scene without a dish too.
        """
        assert self._sim is not None, "rebuild first"
        states = states or ["untested"] * len(points)
        if len(states) != len(points):
            raise ValueError(f"{len(points)} points but {len(states)} states")
        for dot in self._dots:
            dot.delete()
        self._dots = []
        if not points:
            return                            # nothing to draw: the dish is not asked for (a scene may have none)
        food_z = self._sim.dish_shape().food_surface_m + DOT_RADIUS_M
        with self.scene:
            for (from_edge_m, sideways_m), state in zip(points, states):
                x, y, z = dish_origin(self._sim.setup, self._sim.dims, from_edge_m, sideways_m)
                p, _ = view_transform(self._arm, np.array([x, y, z + food_z]), np.eye(3))
                self._dots.append(self.scene.sphere(DOT_RADIUS_M, 12, 8).with_name(f"point/{len(self._dots)}")
                                  .material(DOT_COLOURS[state]).move(*p))

    # --- dragging and clicking ----------------------------------------------------------------------

    def _clicked(self, e: events.SceneClickEventArguments) -> None:
        if self._on_point_clicked is None or e.click_type != "click":
            return
        dot = next((hit.object_name for hit in e.hits if (hit.object_name or "").startswith("point/")), None)
        if dot is not None:
            self._on_point_clicked(int(dot.split("/", 1)[1]))

    def _dropped(self, e: events.SceneDragEventArguments) -> None:
        if self._sim is None or e.object_id not in {g.id for g in self._dishes.values()}:
            return
        y = -e.y if self._arm == "left" else e.y
        edge_x = dish_origin(self._sim.setup, self._sim.dims, 0.0, 0.0)[0]
        self._on_dish_moved(e.x - edge_x, -y)


# --- playback -----------------------------------------------------------------------------------------------

SPEEDS = {"0.25×": 0.25, "0.5×": 0.5, "1×": 1.0, "2×": 2.0}
IDLE_CAPTION = "A starting posture, not a result: score a pose or pick a row to watch its bite."


class Playback:
    """The controls under the 3D view: play and pause, a scrub slider, the speed, the tested point, what is playing.

    ``load`` gives it a bite's frames (and optionally a ghost's); ``nothing``
    shows why there is nothing to play and disables the controls; ``idle``
    goes back to the setup's starting posture. ``on_point_chosen`` is called
    with a point's index when one is picked from the menu;
    ``on_variant_chosen`` with a movement's key when one is picked from the
    switch that ``variants`` shows.
    """

    def __init__(self, view: SceneView, on_point_chosen: Callable[[int], None],
                 on_variant_chosen: Callable[[str], None] | None = None) -> None:
        self.view = view
        self._on_point_chosen = on_point_chosen
        self._on_variant_chosen = on_variant_chosen
        self._frames: list[dict] = []
        self._ghost: list[dict] | None = None
        self._times: list[float] = []
        self._phases: list[str] = []
        self._scoop = ""
        self._title = ""
        self._position = 0.0
        self._quiet = False
        with ui.row().classes("w-full items-center no-wrap gap-2 px-2"):
            self.play_button = ui.button(icon="play_arrow", on_click=self.toggle).props("flat round dense")
            self.slider = ui.slider(min=0, max=0, value=0, on_change=self._scrubbed).classes("grow")
            self.speed = ui.select(list(SPEEDS), value="1×", label="speed").props("dense").classes("w-24")
            self.variant = ui.toggle({}, on_change=self._variant_chosen).props("dense no-caps")
            self.points = ui.select({}, label="Food position", on_change=self._point_chosen) \
                .props("dense").classes("w-80")
        self.caption = ui.label(IDLE_CAPTION).classes("text-sm text-grey-8 px-2")
        self.pose_line = ui.label().classes("text-xs text-grey-8 px-2")     # the caption's second line
        self.reason = ui.label().classes("text-sm text-negative px-2")
        self.timer = ui.timer(1.0 / PLAYBACK_FPS, self._tick, active=False)
        self.idle()

    @property
    def playing(self) -> bool:
        return self.timer.active

    def _enable(self, on: bool) -> None:
        for control in (self.play_button, self.slider, self.speed):
            control.set_enabled(on)

    def idle(self) -> None:
        """Nothing is being watched: the setup's starting posture is drawn."""
        self.stop()
        self._frames, self._ghost = [], None
        self._enable(False)
        self.points.set_visibility(False)
        self.variant.set_visibility(False)
        self.reason.set_visibility(False)
        self.caption.set_text(IDLE_CAPTION)
        self._pose("")

    def choices(self, options: dict[int, str], chosen: int) -> None:
        """The tested points of the watched pose, by index, and the one chosen; no points hides the menu."""
        self._quiet = True
        try:
            self.points.set_options(options, value=chosen if options else None)
        finally:
            self._quiet = False
        self.points.set_visibility(bool(options))

    def variants(self, options: dict[str, str] | None, chosen: str | None = None) -> None:
        """The movements that can be played, by key with their names, and the one chosen; none hides the switch.

        Setting the switch here does not call ``on_variant_chosen``; the
        user choosing another does.
        """
        self._quiet = True
        try:
            self.variant.set_options(options or {}, value=chosen if options else None)
        finally:
            self._quiet = False
        self.variant.set_visibility(bool(options))

    def _pose(self, words: str) -> None:
        self.pose_line.set_text(f"Pose (palm frame): {words}" if words else "")
        self.pose_line.set_visibility(bool(words))

    def load(self, title: str, frames: list[dict], times: list[float], phases: list[str], scoop: str,
             ghost: list[dict] | None = None, pose: str = "", start_at: int = 0, autoplay: bool = True) -> None:
        """Show ``frames`` (with ``ghost``'s at the same instants) from frame ``start_at``, playing if ``autoplay``.

        ``times`` and ``phases`` give each frame's instant (s) and phase;
        ``scoop`` names the scoop style ("" for a fork); ``pose`` is the
        watched pose's six numbers in words, shown under the caption.
        Without ``autoplay`` the frame is shown paused.
        """
        self._pose(pose)
        self._frames, self._ghost, self._title = frames, ghost, title
        self._times, self._phases, self._scoop = list(times), list(phases), scoop
        start = min(max(int(start_at), 0), len(frames) - 1)
        self._position = float(start)
        self._quiet = True
        try:
            self.slider.value = start
            self.slider.max = len(frames) - 1
        finally:
            self._quiet = False
        self._enable(True)
        self.reason.set_visibility(False)
        self._show(start)
        if autoplay:
            self.play()
        else:
            self.stop()

    def nothing(self, title: str, reason: str, pose: str = "") -> None:
        """There is no movement to play for what is watched: say why, disable the controls."""
        self._pose(pose)
        self.stop()
        self._frames, self._ghost = [], None
        self._enable(False)
        self.caption.set_text(title)
        self.reason.set_text(reason)
        self.reason.set_visibility(True)

    def play(self) -> None:
        if self._frames:
            self.timer.activate()
            self.play_button.props("icon=pause")

    def stop(self) -> None:
        self.timer.deactivate()
        self.play_button.props("icon=play_arrow")

    def toggle(self) -> None:
        self.stop() if self.playing else self.play()

    def _tick(self) -> None:
        if not self._frames:
            return
        self._position = (self._position + SPEEDS.get(self.speed.value, 1.0)) % len(self._frames)
        self._show(int(self._position))

    def _scrubbed(self, e) -> None:
        if self._quiet or not self._frames or e.value is None:
            return
        self._position = float(e.value)
        self._show(int(e.value))

    def _point_chosen(self, e) -> None:
        if not self._quiet and e.value is not None:
            self._on_point_chosen(int(e.value))

    def _variant_chosen(self, e) -> None:
        if not self._quiet and e.value is not None and self._on_variant_chosen is not None:
            self._on_variant_chosen(str(e.value))

    def _show(self, i: int) -> None:
        i = min(max(i, 0), len(self._frames) - 1)
        ghost = None if not self._ghost else self._ghost[min(i, len(self._ghost) - 1)]
        self.view.show(self._frames[i], ghost=ghost)
        if int(self.slider.value or 0) != i:
            self._quiet = True
            try:
                self.slider.value = i
            finally:
                self._quiet = False
        scoop = f", {self._scoop}" if self._scoop else ""
        self.caption.set_text(f"{self._title}: {self._phases[i]}{scoop}, {self._times[i]:.2f} s")
