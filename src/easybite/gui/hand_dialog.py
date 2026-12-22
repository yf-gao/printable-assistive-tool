"""The "Add a hand" dialog: upload a mesh of a hand, say where its palm is, give its size, and keep it.

The mesh is aligned by its shape as soon as it is uploaded (``auto_align_hand``) and drawn with the three palm
arrows and a ring where the band will sit, so what is wrong can be seen. The user corrects it with "Flip palm / back",
"Reverse wrist / fingers" or two clicks on the palm, and "Reset to auto" undoes that. The size comes from the file's
unit or from a ruler: the palm's breadth, which scales the whole hand, and if wanted its thickness, which corrects
what a scan or an AI-made mesh gets wrong most. The palm's breadth and thickness at the band are measured after
every change by the functions that load a kept hand (``holder.hand_mesh``), so the dialog shows what the holder will
be built on, and the same messages.

"Save hand" keeps the mesh, in its file's own coordinates, and its description in the user's ``hands`` folder
(``save_uploaded_hand``). A hand is the user's body: the dialog keeps nothing else, reads the upload in a temporary
folder that is removed at once, and forgets the mesh when it closes. The view's copy goes where every drawn mesh goes
(``scene3d.mesh_url``: a temporary folder served to the page and removed at exit).

The view shows the hand upright: turned once, by its first alignment, so that the fingers point up and the palm faces
the user, centred and scaled to ``_VIEW_SIZE``. It is not turned again when the frame changes; the arrows are.
Reading, aligning, measuring and saving take up to a few seconds for a large scan and run in threads; what comes back
for a hand that is no longer the one shown is dropped.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import trimesh
from nicegui import background_tasks, events, ui
from nicegui import run as threads

from easybite.gui.scene3d import (CUSTOM_HAND_COLOUR, HOLDER_COLOUR, MARKER_COLOUR, PALM_AXES, mesh_url, palm_arrow)
from easybite.gui.state import MAX_NAME_CHARS, MAX_UPLOAD_BYTES, check_hand_size, kept_hand, save_uploaded_hand
from easybite.holder.hand_mesh import (HAND_EXTENSIONS, HANDS, AlignedPalm, HandFrame, align_from_two_points,
                                       auto_align_hand, flip_palm, format_hand_toml, load_raw_hand, palm_axes,
                                       reverse_fingers)
from easybite.holder.settings import holder_settings
from easybite.utensil import UNITS_TO_M
from easybite.values import ConfigError, hands_folder, load_defaults

HAND_UPLOAD, HAND_VIEW = "hand-upload", "hand-view"              # markers, for tests
HAND_MESH, BAND_RING = "hand mesh", "band ring"                  # names in the dialog's view
PALM_CENTRE, TOWARD_FINGER = "palm centre", "toward middle finger"
FILE_UNITS = "Use file units"
TO_BREADTH = "Scale to palm breadth (recommended for Meshy / unscaled meshes)"
SIDES = {side: f"{side} hand" for side in HANDS}
CHECK = ("Check: green points out of the palm, red to the fingers, blue to the thumb. If blue points away from the "
         "thumb, flip the palm or choose the other hand.")
PICK_CENTRE = "1. Click the palm's centre"
PICK_TOWARD = "2. Click toward the middle finger"
MEASURE_FIRST = "Measure across the palm where the ring is, without the thumb, and type it above."
READING, SAVING = "Reading and aligning the hand…", "Checking and keeping the hand…"

_VIEW_SIZE = 2.0                 # the hand's longest side in the view, in scene units
_CAMERA_AWAY = 1.9
_ARROWS = 9.0                    # how much larger the palm arrows are than those on the model, which is in metres
_MARKER = 0.03
_STILL = 0.02                    # a click this near (scene units) where the button went down is no turn of the view
_HAND_MM = (90.0, 600.0)         # the longest side of a file in a real unit: a child's hand to a hand with a forearm


def _guessed_units(mesh: trimesh.Trimesh) -> str | None:
    """The unit in which the mesh is as large as a hand, or ``None``: its size means nothing (an AI-made mesh)."""
    longest = float(np.ptp(np.asarray(mesh.vertices), axis=0).max())
    return next((u for u in ("mm", "cm", "m") if _HAND_MM[0] <= longest * UNITS_TO_M[u] * 1000.0 <= _HAND_MM[1]), None)


def _read(name: str, data: bytes) -> tuple[trimesh.Trimesh, tuple[str, ...]]:
    """The hand of an uploaded file, read in a temporary folder of its own."""
    path = Path(name)
    try:
        with tempfile.TemporaryDirectory(prefix="easybite-hand-") as folder:
            file = Path(folder) / f"{path.stem[:MAX_NAME_CHARS]}{path.suffix.lower()}"
            file.write_bytes(data)
            mesh, warnings = load_raw_hand(file)
    except OSError as e:
        raise ConfigError(f"cannot read {path.name}: {e.strerror or e}") from None
    check_hand_size(mesh)
    return mesh, warnings


class _Shown:
    """How the hand is put into the view: fingers up, palm toward the user, centred, ``_VIEW_SIZE`` long."""

    def __init__(self, mesh: trimesh.Trimesh, frame: HandFrame) -> None:
        up, out = (palm_axes(frame)[axis] for axis in (0, 1))
        self.turn = np.stack([np.cross(up, out), -out, up])
        turned = np.asarray(mesh.vertices) @ self.turn.T
        low, high = turned.min(axis=0), turned.max(axis=0)
        self.scale = _VIEW_SIZE / float((high - low).max())
        self.centre = (low + high) / 2 @ self.turn

    def to_view(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.centre) @ self.turn.T * self.scale

    def to_file(self, points) -> np.ndarray:
        return np.asarray(points, dtype=float) / self.scale @ self.turn + self.centre

    def url(self, mesh: trimesh.Trimesh) -> str:
        return mesh_url(trimesh.Trimesh(self.to_view(mesh.vertices), mesh.faces, process=False), False)


@dataclass(frozen=True, eq=False)
class _Seen:
    """What was measured for one frame and one set of sizes."""

    frame: HandFrame
    palm: AlignedPalm | None = None          # kept: only a new frame closes the hand again
    ring: str | None = None                  # its URL
    size: tuple[float, float, float, tuple[str, ...]] | None = None
    error: str = ""


def _look(mesh: trimesh.Trimesh, shown: _Shown, frame: HandFrame, before: _Seen | None, units: str,
          breadth: float | None, thickness: float | None) -> _Seen:
    settings, palm, ring = holder_settings(load_defaults()), None, None
    try:
        palm = before.palm if before is not None and before.frame is frame and before.palm else AlignedPalm(mesh, frame)
        ring = shown.url(palm.ring(units, breadth, settings))
        if units == "unknown" and breadth is None:
            return _Seen(frame, palm, ring)
        return _Seen(frame, palm, ring, palm.measure(units, breadth, thickness, settings))
    except ConfigError as e:
        return _Seen(frame, palm, ring, error=str(e))


class HandDialog:
    """The dialog of one page. ``on_saved`` gets the path of a hand that was kept; ``arm`` gives the setup's arm."""

    def __init__(self, on_saved: Callable[[Path], None], arm: Callable[[], str] = lambda: "right") -> None:
        self._on_saved, self._arm = on_saved, arm
        self._job = self._upload = 0                         # which hand is in the dialog, and which file is read last
        self._dialog = ui.dialog().props("persistent")       # a click beside it must not lose an alignment
        self._forget()

    def _forget(self) -> None:
        self._job += 1
        self._upload += 1
        self.mesh: trimesh.Trimesh | None = None             # in the file's coordinates
        self.frame: HandFrame | None = None
        self.shown: _Shown | None = None
        self._autos: dict[str, HandFrame] = {}               # the frame found by shape, for a right and a left hand
        self._by_hand = False                                # the user has set the frame shown
        self._read_warnings: tuple[str, ...] = ()
        self._file_name = ""
        self._seen: _Seen | None = None
        self._reading = self._aligning = self._saving = False
        self._measuring = self._stale = False
        self._picking: str | None = None                     # what the next click on the hand is
        self._palm_point = self._pressed = None
        self._arrows = self._ring = None
        self._markers: list = []

    # --- opening and closing ------------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        return bool(self._dialog.value)

    @property
    def settled(self) -> bool:
        """Whether nothing is being read, aligned, measured or saved."""
        return not (self._reading or self._aligning or self._measuring or self._saving)

    def open(self) -> None:
        """Open the dialog with nothing in it yet. It is built only now: a page has no second view until then."""
        self._forget()
        self.hand, self.use_units, self.units = self._arm(), True, "mm"
        self._dialog.clear()
        with self._dialog, ui.card().style("width: min(58rem, 95vw); max-width: none"):
            self._build()
        self._show_state()
        self._dialog.open()

    def close(self) -> None:
        """Close the dialog and forget the hand in it."""
        self._forget()
        self._dialog.close()
        self._dialog.clear()

    def _build(self) -> None:
        ui.label("Add a hand").classes("text-base font-medium")
        with ui.row().classes("w-full no-wrap items-start gap-4"):
            with ui.column().classes("grow min-w-0 gap-2"):
                # a press and a click are both sent: a click also ends a turn of the view (see _clicked)
                self._scene = ui.scene(width=560, height=460, grid=False, background_color="#f5f5f5",
                                       on_click=self._clicked, click_events=["mousedown", "click"]) \
                    .classes("w-full").mark(HAND_VIEW)
                self._hint = ui.label().classes("text-sm")
                with ui.row().classes("gap-2"):
                    self._frame_buttons = [
                        ui.button(text, on_click=step).props("outline dense no-caps").classes("px-2")
                        for text, step in (("Flip palm / back", self._flip), ("Reverse wrist / fingers", self._reverse),
                                           ("Pick 2 points on palm", self._pick), ("Reset to auto", self._reset))]
            with ui.column().classes("w-80 shrink-0 gap-1"):
                ui.label(f"Choose a closed or nearly closed mesh of the whole hand: STL, OBJ or GLB, at most "
                         f"{MAX_UPLOAD_BYTES // 1_000_000} MB. It stays on this computer.") \
                    .classes("text-sm text-grey-8")
                ui.upload(auto_upload=True, max_file_size=MAX_UPLOAD_BYTES, max_files=1, on_upload=self._uploaded,
                          on_rejected=lambda: self._say(self._limits())) \
                    .props(f"flat bordered accept={','.join(HAND_EXTENSIONS)}").classes("w-full").mark(HAND_UPLOAD)
                self._name = ui.input("Name", on_change=lambda: self._show_replaced()).props("dense").classes("w-full")
                self._replaced = ui.label().classes("text-xs text-orange-10")
                ui.radio(SIDES, value=self.hand, on_change=lambda e: self._side_chosen(e.value)).props("inline dense")
                self._basis = ui.radio([FILE_UNITS, TO_BREADTH], value=FILE_UNITS,
                                       on_change=lambda e: self._basis_chosen(e.value)).props("dense")
                self._units = ui.radio([*UNITS_TO_M], value=self.units,
                                       on_change=lambda e: self._units_chosen(e.value)).props("inline dense")
                self._breadth = self._size_field("Palm breadth")
                self._thickness = self._size_field("Palm thickness (optional)")
                self._thickness.props("stack-label")
                self._measured = ui.column().classes("w-full gap-0")
                self._message = ui.label().classes("text-negative text-sm")
        with ui.row().classes("w-full items-center justify-end gap-2"):
            self._status = ui.label().classes("text-sm text-grey-8 grow")
            self._cancel = ui.button("Cancel", on_click=self.close).props("flat")
            self._save_button = ui.button("Save hand", on_click=self._save)
        self._say("")
        self._show_replaced()

    def _size_field(self, label: str) -> ui.number:
        return ui.number(label, suffix="mm", on_change=lambda: self._measure()) \
            .props("dense debounce=300").without_auto_validation().classes("w-full")

    @staticmethod
    def _limits() -> str:
        return f"The file must be at most {MAX_UPLOAD_BYTES // 1_000_000} MB."

    def _say(self, text: str) -> None:
        self._message.set_text(text)
        self._message.set_visibility(bool(text))

    def _show_replaced(self) -> None:
        kept = kept_hand(self._name.value or "")
        self._replaced.set_text(f"The hand kept as {kept.stem} is replaced when you save." if kept else "")
        self._replaced.set_visibility(kept is not None)

    def _show_state(self) -> None:
        """What can be used now, and what is being waited for or asked for."""
        for button in (*self._frame_buttons, self._save_button):
            button.set_enabled(self._ready())
        self._cancel.set_enabled(not self._saving)
        self._status.set_text(SAVING if self._saving else READING if self._reading or self._aligning else "")
        self._hint.set_text({PALM_CENTRE: PICK_CENTRE, TOWARD_FINGER: PICK_TOWARD}.get(
            self._picking, CHECK if self.frame is not None else ""))
        self._units.set_visibility(self.use_units)
        self._breadth.set_visibility(not self.use_units)

    def _here(self, job: int) -> bool:
        """Whether the hand of ``job`` is still the one in the dialog."""
        return job == self._job and not self._scene.is_deleted

    # --- the file -----------------------------------------------------------------------------------

    async def _uploaded(self, e: events.UploadEventArguments) -> None:
        file, suffix = e.file, Path(e.file.name).suffix.lower()
        self._say("")
        if suffix not in HAND_EXTENSIONS or file.size() > MAX_UPLOAD_BYTES:
            self._say(self._limits() if suffix in HAND_EXTENSIONS else "Choose an STL, OBJ or GLB file.")
            e.sender.reset()
            return
        self._upload += 1                                    # an earlier file still being read is dropped
        upload = self._upload
        self._reading = True
        self._show_state()
        try:
            data = await file.read()
            mesh, warnings = await threads.io_bound(_read, file.name, data)
            error = ""
        except ConfigError as refused:
            error = str(refused)
        except Exception as broken:  # noqa: BLE001 - shown in the dialog rather than lost in the handler
            error = f"The file could not be read: {type(broken).__name__}: {broken}"
        if upload != self._upload or self._scene.is_deleted:
            return
        self._reading = False
        e.sender.reset()
        if error:
            self._say(error)                                 # a hand already in the dialog stays
            self._show_state()
            return
        self._job += 1
        self._aligning = self._measuring = self._stale = False
        self.mesh, self.frame, self.shown, self._seen, self._autos = mesh, None, None, None, {}
        self._read_warnings, self._by_hand, self._picking = warnings, False, None
        self._scene.delete_objects()
        self._arrows, self._ring, self._markers = None, None, []
        guess = _guessed_units(mesh)
        self.units = guess or ("m" if suffix == ".glb" else "mm")
        self.use_units = suffix == ".stl" and guess is not None
        self._units.value = self.units
        self._basis.value = FILE_UNITS if self.use_units else TO_BREADTH
        self._breadth.value = self._thickness.value = None
        if self._name.value in (None, "", self._file_name):  # not over a name the user has typed
            self._name.value = Path(file.name).stem
        self._file_name = Path(file.name).stem
        self._align()

    # --- the palm frame -----------------------------------------------------------------------------

    def _align(self) -> None:
        """Show the frame found by the mesh's shape for the hand chosen, finding it in a thread the first time."""
        if self.hand in self._autos:
            self._by_hand = False
            self._set_frame(self._autos[self.hand], face=True)
            return
        self._aligning = True
        self._show_state()
        background_tasks.create(self._find_frame(self._job), name="easybite hand", context=ui.context.client)

    async def _find_frame(self, job: int) -> None:
        mesh, error = self.mesh, ""
        while self.hand not in self._autos:                  # the other hand may be chosen meanwhile
            hand = self.hand
            try:
                frame = await threads.io_bound(auto_align_hand, mesh, hand)
                shown = self.shown or _Shown(mesh, frame)
                url = await threads.io_bound(shown.url, mesh) if self.shown is None else None
            except Exception as e:  # noqa: BLE001 - shown in the dialog rather than lost in a background task
                error = str(e) if isinstance(e, ConfigError) else (
                    f"The hand could not be aligned: {type(e).__name__}: {e}")
            if not self._here(job):
                return
            if error:
                break
            self._autos[hand] = frame
            if self.shown is None:
                self.shown = shown
                with self._scene:
                    self._scene.stl(url).with_name(HAND_MESH).material(CUSTOM_HAND_COLOUR)
        self._aligning = False
        if error:
            self._say(error)
            self._show_state()
            return
        self._align()

    def _set_frame(self, frame: HandFrame, face: bool = False) -> None:
        """Draw and measure ``frame``; ``face`` also turns the view to look at the palm."""
        self.frame, self._picking = frame, None
        self._clear_markers()
        axes, view = palm_axes(frame), self.shown
        if self._arrows is not None:
            self._arrows.delete()
        with self._scene, self._scene.group().with_name("palm_axes") as self._arrows:
            for label, axis, colour in PALM_AXES:
                palm_arrow(self._scene, label, view.turn @ axes[axis], colour, _ARROWS)
        self._arrows.move(*(float(c) for c in view.to_view(frame.palm_point)))
        out = view.turn @ axes[1]
        if face and abs(out[2]) < 0.9:                       # never straight from above: the view would have no up
            x, y, z = (float(c) for c in _CAMERA_AWAY * out)
            self._scene.move_camera(x=x, y=y, z=z, look_at_x=0, look_at_y=0, look_at_z=0, duration=0.4)
        self._show_state()
        self._measure()

    def _ready(self) -> bool:
        return self.frame is not None and not (self._reading or self._aligning or self._saving)

    def _flip(self) -> None:
        if self._ready():
            self._by_hand = True
            self._set_frame(flip_palm(self.mesh, self.frame), face=True)

    def _reverse(self) -> None:
        if self._ready():
            self._by_hand = True
            self._set_frame(reverse_fingers(self.mesh, self.frame))

    def _reset(self) -> None:
        if self._ready():
            self._align()

    def _side_chosen(self, hand: str) -> None:
        self.hand = hand
        if not self._ready():
            return                                           # what is being aligned is aligned for this hand
        if self._by_hand:
            self._set_frame(replace(self.frame, hand=hand))
        else:
            self._align()

    # --- two points ---------------------------------------------------------------------------------

    def _pick(self) -> None:
        if self._ready():
            self._picking = PALM_CENTRE
            self._clear_markers()
            self._show_state()

    def _clicked(self, e: events.SceneClickEventArguments) -> None:
        hit = next((h for h in e.hits if h.object_name == HAND_MESH), None)
        point = None if hit is None else np.array([hit.x, hit.y, hit.z])
        if e.click_type != "click":
            self._pressed = point
            return
        pressed, self._pressed = self._pressed, None
        if self._picking is None or not self._ready() or point is None or pressed is None:
            return
        if np.linalg.norm(point - pressed) > _STILL:
            return                                           # the view was turned: the browser calls that a click too
        spot = self.shown.to_file(point)
        self._say("")
        if self._picking == PALM_CENTRE:
            self._palm_point, self._picking = spot, TOWARD_FINGER
            self._mark(PALM_CENTRE, point)
            self._show_state()
            return
        try:
            frame = align_from_two_points(self.mesh, self._palm_point, spot, self.hand)
        except ConfigError as error:
            self._say(str(error))                            # the second point is still asked for
            return
        self._by_hand = True
        self._set_frame(frame)
        self._mark(PALM_CENTRE, self.shown.to_view(self._palm_point))
        self._mark(TOWARD_FINGER, point)

    def _mark(self, name: str, at: np.ndarray) -> None:
        x, y, z = (float(c) for c in at)
        with self._scene:
            dot = self._scene.sphere(_MARKER).with_name(name).material(MARKER_COLOUR).move(x, y, z)
            text = self._scene.text(name, f"color: {MARKER_COLOUR}; font-size: 12px; font-weight: 600") \
                .with_name(f"{name}/label").move(x, y, z + 3 * _MARKER)
        self._markers += [dot, text]

    def _clear_markers(self) -> None:
        for marker in self._markers:
            marker.delete()
        self._markers = []

    # --- the size -----------------------------------------------------------------------------------

    def _basis_chosen(self, basis: str) -> None:
        self.use_units = basis == FILE_UNITS
        self._show_state()
        self._measure()

    def _units_chosen(self, units: str) -> None:
        self.units = units
        self._measure()

    def _sizes(self) -> tuple[str, float | None, float | None]:
        """The unit, the palm's breadth and its thickness as the description file will hold them."""
        return ((self.units, None) if self.use_units else ("unknown", self._breadth.value)) + (self._thickness.value,)

    def _measure(self) -> None:
        """Measure the palm again, in a thread; a change that arrives meanwhile is measured after it."""
        if self.frame is None:
            return
        self._stale = True
        if not self._measuring:
            self._measuring = True
            background_tasks.create(self._keep_measuring(self._job), name="easybite hand", context=ui.context.client)

    async def _keep_measuring(self, job: int) -> None:
        while self._stale:
            self._stale = False
            frame = self.frame
            try:
                seen = await threads.io_bound(_look, self.mesh, self.shown, frame, self._seen, *self._sizes())
            except Exception as e:  # noqa: BLE001 - shown in the dialog rather than lost in a background task
                seen = _Seen(frame, error=f"The palm could not be measured: {type(e).__name__}: {e}")
            if not self._here(job):
                return                                       # another hand has its own measuring
            if self.frame is frame:
                self._seen = seen
            if not self._stale:
                self._show_seen(seen)
        self._measuring = False

    def _show_seen(self, seen: _Seen) -> None:
        if self._ring is not None:
            self._ring.delete()
            self._ring = None
        if seen.ring is not None:
            with self._scene:
                self._ring = self._scene.stl(seen.ring).with_name(BAND_RING).material(HOLDER_COLOUR)
        self._say(seen.error)
        self._thickness.props(remove="placeholder")
        warnings = self._read_warnings
        self._measured.clear()
        with self._measured:
            if seen.size is not None:
                breadth, thickness, ratio, found = seen.size
                self._thickness.props(f"placeholder={thickness / ratio:.1f}")
                ui.label(f"Measured palm breadth: {breadth:.1f} mm").classes("text-sm")
                ui.label(f"Measured palm thickness: {thickness:.1f} mm").classes("text-sm")
                warnings += found
            elif not seen.error:
                ui.label(MEASURE_FIRST).classes("text-sm text-grey-8")
            for warning in warnings:
                ui.label(warning).classes("text-xs text-orange-10")

    # --- keeping it ---------------------------------------------------------------------------------

    async def _save(self) -> None:
        if not self._ready():
            return
        self._saving = True
        self._show_state()
        job, text = self._job, format_hand_toml(self.frame, *self._sizes())
        path, error = None, ""
        try:
            path = await threads.io_bound(save_uploaded_hand, self._name.value or "", self.mesh, text, hands_folder())
        except ConfigError as e:
            error = str(e)
        except Exception as e:  # noqa: BLE001 - shown in the dialog rather than lost in the handler
            error = f"The hand could not be kept: {type(e).__name__}: {e}"
        if not self._here(job):
            return
        self._saving = False
        if path is None:
            self._say(error)
            self._show_state()
            return
        self._on_saved(path)
        self.close()
