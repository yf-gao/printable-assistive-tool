"""The VIDEO group of the setup column: open a track file, the badge of video mode, the hand posture, "Clear video".

``VideoGroup`` is built by the page where ``SetupPanel`` places it,
directly under CONDITIONS. It holds no run of its own: it writes the hand
posture chosen into its ``VideoSetup`` and calls ``on_change``, hands the
path of an opened track file to ``on_track_file`` and asks for video mode
to end through ``on_clear``. ``render`` shows what a loaded track adds:
the badge, the file's name, the hand posture selection and "Clear video".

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

from easybite.gui.panels import _heading
from easybite.gui.state import MAX_UPLOAD_BYTES
from easybite.gui.video import HAND_POSTURES, TRACK_TYPES, VideoSetup, safe_name
from easybite.values import ConfigError
from easybite.video.optimize import Prepared

HEADING = "VIDEO"
OPEN_TRACK = "Open a track file"
CLEAR_VIDEO = "Clear video"
BADGE = "VIDEO MODE"
HAND_POSTURE = "Hand posture"
TRACK_FILE_UPLOAD = "video-track-upload"        # a marker, for tests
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
        _heading(HEADING)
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
            ui.button(CLEAR_VIDEO, on_click=self._on_clear).props("flat dense no-caps")
        self._loaded.set_visibility(False)

    def render(self, prepared: Prepared | None) -> None:
        """Show the setup's track, if one is loaded: the badge, its file's name, its hand posture, "Clear video".

        ``prepared`` is the run drawn for it, or ``None`` when there is none.
        """
        loaded = self.setup.track is not None
        self._loaded.set_visibility(loaded)
        self._file.set_text(self.setup.track_path.name if loaded and self.setup.track_path is not None else "")
        self._quiet = True
        try:
            self._hand.value = self.setup.hand_posture
        finally:
            self._quiet = False

    def show_error(self, message: str) -> None:
        """Show ``message`` under the group."""
        self._message.set_text(message)
        self._message.set_visibility(True)

    def clear_error(self) -> None:
        """Take away the group's message."""
        self._message.set_visibility(False)

    def _hand_chosen(self, e: events.ValueChangeEventArguments) -> None:
        if self._quiet or e.value is None:
            return
        self.setup.hand_posture = e.value
        self._on_change()

    async def _uploaded(self, e: events.UploadEventArguments) -> None:
        self.clear_error()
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
