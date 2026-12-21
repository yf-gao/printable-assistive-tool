"""The VIDEO group of the setup column: open a track file, the badge of video mode, the hand posture, the time line.

``VideoGroup`` is built by the page where ``SetupPanel`` places it,
directly under CONDITIONS. It holds no run of its own: it writes the hand
posture chosen into its ``VideoSetup`` and calls ``on_change``, hands the
path of an opened track file to ``on_track_file`` and asks for video mode
to end through ``on_clear``. ``render`` shows what a loaded track adds:
the badge, the file's name, the hand posture selection, the time line and
"Clear video".

The time line spans the movement, from its first tracked instant to its
last, in steps of its grid. Its lower thumb is the bite's load instant and
its upper thumb the mouth instant. Letting go of a thumb (Quasar's
``change``, not every step of a drag) types that instant into the setup and
calls ``on_change``; a thumb that was not moved keeps its instant as it was
(``None``, the clip's own, stays ``None``). "Use the clip's own instants"
sets both back to ``None``. The thumbs show the bite the page drew; while
the instants typed are refused they stay where the user put them, and the
refusal is shown under the time line (``show_timeline_error``).

An opened track file is written, under its own name made safe
(``video.safe_name``), into a new folder inside the server's temporary
folder (``upload_folder``), which is removed when the server stops.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from nicegui import events, ui

from easybite.gui.panels import heading
from easybite.gui.state import MAX_UPLOAD_BYTES
from easybite.gui.video import HAND_POSTURES, TRACK_TYPES, VideoSetup, safe_name, timeline
from easybite.values import ConfigError
from easybite.video.optimize import Prepared

HEADING = "VIDEO"
OPEN_TRACK = "Open a track file"
CLEAR_VIDEO = "Clear video"
BADGE = "VIDEO MODE"
HAND_POSTURE = "Hand posture"
TRACK_FILE_UPLOAD = "video-track-upload"        # a marker, for tests
TIMELINE = "video-timeline"                     # a marker, for tests
RESET_INSTANTS = "Use the clip's own instants"
TOO_LARGE = f"The file must be at most {MAX_UPLOAD_BYTES // 1_000_000} MB."

_upload_folder: Path | None = None


def upload_folder() -> Path:
    """The temporary folder opened track files are written to, made on first use and removed at exit."""
    global _upload_folder
    if _upload_folder is None:
        _upload_folder = Path(tempfile.mkdtemp(prefix="easybite-video-"))
        atexit.register(shutil.rmtree, _upload_folder, ignore_errors=True)
    return _upload_folder


class VideoGroup:
    """The VIDEO group of one page, for ``setup`` (which the page may replace by assigning ``setup``)."""

    def __init__(self, setup: VideoSetup, *, on_change: Callable[[], None], on_track_file: Callable[[Path], None],
                 on_clear: Callable[[], None]) -> None:
        self.setup = setup
        self._on_change = on_change
        self._on_track_file = on_track_file
        self._on_clear = on_clear
        self._quiet = False
        self._timeline_of: Prepared | None = None   # the run whose bite the time line was drawn from
        self._thumbs = (0.0, 0.0)                   # the load and mouth instants the thumbs show (s)
        self._step_s = 0.0                          # the movement's grid step (s)
        heading(HEADING)
        ui.upload(label=OPEN_TRACK, auto_upload=True, max_file_size=MAX_UPLOAD_BYTES, max_files=1,
                  on_upload=self._uploaded, on_rejected=lambda: self.show_error(TOO_LARGE)) \
            .props("flat bordered accept=.json").classes("w-full").mark(TRACK_FILE_UPLOAD)
        self._message = ui.label().classes("text-negative text-sm")
        self._message.set_visibility(False)
        self._loaded = ui.column().classes("w-full gap-1")
        with self._loaded:
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.badge(BADGE)
                self._file = ui.label().classes("text-sm text-grey-8 truncate")
            ui.label(HAND_POSTURE).classes("text-xs text-grey-7")
            self._hand = ui.radio(HAND_POSTURES, value=setup.hand_posture, on_change=self._hand_chosen) \
                .props("inline dense")
            self._timeline = ui.column().classes("w-full gap-0")
            with self._timeline:
                self._range = ui.range(min=0.0, max=1.0, step=0.1, value={"min": 0.0, "max": 1.0}) \
                    .props("label-always").classes("w-full px-4 pt-8").mark(TIMELINE)
                self._range.on("change", self._released)
                self._timeline_message = ui.label().classes("text-negative text-sm")
                self._timeline_message.set_visibility(False)
                ui.button(RESET_INSTANTS, on_click=self._reset).props("flat dense no-caps")
            ui.button(CLEAR_VIDEO, on_click=self._on_clear).props("flat dense no-caps")
        self._loaded.set_visibility(False)

    def render(self, prepared: Prepared | None) -> None:
        """Show the setup's track, if one is loaded: the badge, its file's name, its hand posture, the time line.

        ``prepared`` is the run drawn for it, or ``None`` when there is none.
        The time line is drawn from a run it was not drawn from before: its
        span and step, and its thumbs at the bite's instants. Given the run it
        was drawn from (nothing new was drawn: the setup was refused), it is
        left as it is. With no run it is hidden.
        """
        loaded = self.setup.track is not None
        self._loaded.set_visibility(loaded)
        self._file.set_text(self.setup.track_path.name if loaded and self.setup.track_path is not None else "")
        self._quiet = True
        try:
            self._hand.value = self.setup.hand_posture
        finally:
            self._quiet = False
        if prepared is None:
            self._timeline_of = None
        elif prepared is not self._timeline_of:
            self._timeline_of = prepared
            line = timeline(prepared)
            self._step_s = line.step_s
            self._range.min, self._range.max = line.start_s, line.end_s
            self._range.step = line.step_s
            self._show_thumbs(line.load_s, line.mouth_s)
        self._timeline.set_visibility(self._timeline_of is not None)

    def show_error(self, message: str) -> None:
        """Show ``message`` under the group."""
        self._message.set_text(message)
        self._message.set_visibility(True)

    def show_timeline_error(self, message: str) -> None:
        """Show ``message`` under the time line: why the instants typed on it are refused."""
        self._timeline_message.set_text(message)
        self._timeline_message.set_visibility(True)

    def clear_error(self) -> None:
        """Take away the group's messages: its own and the time line's."""
        self._message.set_visibility(False)
        self._timeline_message.set_visibility(False)

    def _show_thumbs(self, load_s: float, mouth_s: float) -> None:
        self._thumbs = (load_s, mouth_s)
        self._range.value = {"min": load_s, "max": mouth_s}
        self._range.props(f'left-label-value="load {load_s:.2f} s" right-label-value="mouth {mouth_s:.2f} s"')

    def _released(self, e: events.GenericEventArguments) -> None:
        """A thumb was let go: type the instant of each thumb that moved (by half a step or more), then redraw."""
        load_s, mouth_s = float(e.args["min"]), float(e.args["max"])
        shown_load, shown_mouth = self._thumbs
        moved = False
        if abs(load_s - shown_load) >= self._step_s / 2:
            self.setup.load_time_s, moved = load_s, True
        if abs(mouth_s - shown_mouth) >= self._step_s / 2:
            self.setup.mouth_time_s, moved = mouth_s, True
        if not moved:
            return
        self._show_thumbs(load_s, mouth_s)
        self._on_change()

    def _reset(self) -> None:
        self.setup.load_time_s = self.setup.mouth_time_s = None
        self._on_change()

    def _hand_chosen(self, e: events.ValueChangeEventArguments) -> None:
        if self._quiet or e.value is None:
            return
        self.setup.hand_posture = e.value
        self._on_change()

    async def _uploaded(self, e: events.UploadEventArguments) -> None:
        self._message.set_visibility(False)     # the time line's message stays: the setup's instants are unchanged
        try:
            if e.file.size() > MAX_UPLOAD_BYTES:
                self.show_error(TOO_LARGE)
                return
            try:
                name = safe_name(e.file.name, TRACK_TYPES, "track")
            except ConfigError as error:
                self.show_error(str(error))
                return
            path = Path(tempfile.mkdtemp(dir=upload_folder())) / name
            path.write_bytes(await e.file.read())
        finally:
            e.sender.reset()
        self._on_track_file(path)
