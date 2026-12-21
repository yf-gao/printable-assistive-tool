"""The VIDEO group of the setup column: a clip or a track file, tracking, the badge, the hand posture, the time line.

``VideoGroup`` is built by the page where ``SetupPanel`` places it,
directly under CONDITIONS. It holds no run and no job of its own: it writes
the hand posture chosen into its ``VideoSetup`` and calls ``on_change``,
hands the path of an opened track file to ``on_track_file`` and asks for
video mode to end through ``on_clear``. ``render`` shows what a loaded track
adds: the badge, the file's name, "Download track file", the hand posture
selection, the time line and "Clear video".

"Upload a clip" takes a ``.mp4`` or ``.mov`` file of at most
``MAX_CLIP_BYTES``; without the ``video`` extra it is disabled and a standing
notice gives the two commands (``NEEDS_EXTRA``). An uploaded clip, or a
landmarks file the page is asked to fit (``ask_landmarks``), opens a dialog
for the person's height, the arm and, optionally, the start and end in the
clip; "Track" hands them to ``on_clip`` or ``on_landmarks``, which answer
whether the job started and, if not, why (shown in the dialog); a height
the program refuses (``person.body_dims``) starts nothing. A file the
dialog was closed on without a job is deleted, and so is one the dialog was
asking about when the page goes for good (NiceGUI deletes its client). A
clip whose saving fails partway is deleted, and the dialog says why
(``CLIP_NOT_SAVED``). ``render_job`` shows the
server's tracking job: its progress, "Cancel tracking" in the tracking
stage, why it ended without a track, and "Download the tracker's landmarks"
when it wrote them.

The time line spans the movement, from its first tracked instant to its
last, in steps of its grid. Its lower thumb is the bite's load instant and
its upper thumb the mouth instant. Letting go of a thumb (Quasar's
``change``, not every step of a drag) types that instant into the setup and
calls ``on_change``; a thumb that was not moved keeps its instant as it was
(``None``, the clip's own, stays ``None``). "Use the clip's own instants"
sets both back to ``None``. The thumbs show the bite the page drew; while
the instants typed are refused they stay where the user put them, and the
refusal is shown under the time line (``show_timeline_error``).

An uploaded file is written, under its own name made safe
(``video.safe_name``; a landmarks file keeps its ``.landmarks``, a track
file its ``.track``), into a new
folder inside the server's temporary folder (``new_folder``, which
``tracking.Tracking`` gives), removed when the server stops.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nicegui import events, ui

from easybite.gui.panels import heading
from easybite.gui.state import MAX_UPLOAD_BYTES
from easybite.gui.tracking import TrackJob
from easybite.gui.video import (CLIP_TYPES, HAND_POSTURES, MAX_CLIP_BYTES, TRACK_TYPES, VideoSetup, names_only,
                                safe_name, timeline)
from easybite.person import Person, body_dims
from easybite.values import ConfigError, load_defaults
from easybite.video import backend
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
UPLOAD_CLIP = "Upload a clip"
TRACK = "Track"
CANCEL_TRACKING = "Cancel tracking"
DOWNLOAD_TRACK = "Download track file"
DOWNLOAD_LANDMARKS = "Download the tracker's landmarks"
CLIP_FILE_UPLOAD = "video-clip-upload"          # a marker, for tests
CLIP_TOO_LARGE = f"The clip must be at most {MAX_CLIP_BYTES // 1_000_000} MB."
HEIGHT_FIRST = "Type the person's height in centimetres first."
CLIP_NOT_SAVED = "The clip could not be saved: {reason}"
# The dialog that asks what a clip or a landmarks file cannot say.
TRACK_DIALOG = "video-track-dialog"             # a marker, for tests
TRACK_HEIGHT = "Height of the person"
TRACK_ARMS = {"right": "Right arm", "left": "Left arm"}
TRACK_START = "Start"
TRACK_END = "End"
# The endings an opened file keeps: the names the page's own jobs give their landmarks and their tracks.
_KEPT_SUFFIXES = (".landmarks.json", ".track.json")


def _kept_name(filename: str) -> str:
    """An opened ``.json`` file's name made safe (``safe_name``), keeping a trailing ``.landmarks`` or ``.track``.

    The page's own ``dinner.track.json``, downloaded and opened again, stays
    ``dinner.track.json``: the name its badge and a holder's score command give.
    """
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    for kept in _KEPT_SUFFIXES:
        if name.lower().endswith(kept):
            return safe_name(name[:-len(kept)] + ".json", TRACK_TYPES, "track")[:-len(".json")] + kept
    return safe_name(name, TRACK_TYPES, "track")


class VideoGroup:
    """The VIDEO group of one page, for ``setup`` (which the page may replace by assigning ``setup``)."""

    def __init__(self, setup: VideoSetup, *, on_change: Callable[[], None], on_track_file: Callable[[Path], None],
                 on_clear: Callable[[], None], new_folder: Callable[[], Path],
                 on_clip: Callable[[Path, float, str, float | None, float | None], tuple[bool, str]],
                 on_landmarks: Callable[[Path, float, str, float | None, float | None], tuple[bool, str]],
                 on_cancel_tracking: Callable[[], None], on_download_track: Callable[[], None],
                 on_download_landmarks: Callable[[], None]) -> None:
        self.setup = setup
        self._on_change = on_change
        self._on_track_file = on_track_file
        self._on_clear = on_clear
        self._new_folder = new_folder
        self._on_clip = on_clip
        self._on_landmarks = on_landmarks
        self._quiet = False
        self._timeline_of: Prepared | None = None   # the run whose bite the time line was drawn from
        self._thumbs = (0.0, 0.0)                   # the load and mouth instants the thumbs show (s)
        self._step_s = 0.0                          # the movement's grid step (s)
        self._pending: Path | None = None           # the file the dialog asks about
        self._pending_landmarks = False             # whether it is a landmarks file (else a clip)
        heading(HEADING)
        self._clip_upload = ui.upload(label=UPLOAD_CLIP, auto_upload=True, max_file_size=MAX_CLIP_BYTES, max_files=1,
                                      on_upload=self._clip_uploaded,
                                      on_rejected=lambda: self.show_error(CLIP_TOO_LARGE)) \
            .props(f"flat bordered accept={','.join(CLIP_TYPES)}").classes("w-full").mark(CLIP_FILE_UPLOAD)
        if not backend.extra_installed():
            self._clip_upload.disable()
            ui.label(backend.NEEDS_EXTRA).classes("text-sm text-grey-8")
        ui.upload(label=OPEN_TRACK, auto_upload=True, max_file_size=MAX_UPLOAD_BYTES, max_files=1,
                  on_upload=self._uploaded, on_rejected=lambda: self.show_error(TOO_LARGE)) \
            .props("flat bordered accept=.json").classes("w-full").mark(TRACK_FILE_UPLOAD)
        self._message = ui.label().classes("text-negative text-sm")
        self._message.set_visibility(False)
        self._job = ui.column().classes("w-full gap-1")
        with self._job:
            self._job_words = ui.label().classes("text-sm")
            self._job_bar = ui.linear_progress(value=0.0, show_value=False)
            self._cancel_tracking = ui.button(CANCEL_TRACKING, on_click=on_cancel_tracking) \
                .props("flat dense no-caps")
        self._job.set_visibility(False)
        self._job_message = ui.label().classes("text-negative text-sm")
        self._job_message.set_visibility(False)
        self._download_landmarks = ui.button(DOWNLOAD_LANDMARKS, on_click=on_download_landmarks) \
            .props("flat dense no-caps")
        self._download_landmarks.set_visibility(False)
        self._build_dialog()
        ui.context.client.on_delete(self._drop_pending)    # the page has gone for good: so has the file it asked about
        self._loaded = ui.column().classes("w-full gap-1")
        with self._loaded:
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.badge(BADGE)
                self._file = ui.label().classes("text-sm text-grey-8 truncate")
            ui.button(DOWNLOAD_TRACK, on_click=on_download_track).props("flat dense no-caps")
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

    def render_job(self, job: TrackJob) -> None:
        """Show the server's tracking job: its progress while it runs, else why it ended without a track.

        "Cancel tracking" is offered only in the tracking stage, and the
        tracker's landmarks once the job has ended with them written.
        """
        self._job.set_visibility(job.running)
        self._job_words.set_text(job.words)
        done, total = job.progress
        if job.running and job.stage == "tracking" and total:
            self._job_bar.props(remove="indeterminate")
            self._job_bar.value = done / total
        else:
            self._job_bar.props("indeterminate")
        self._cancel_tracking.set_visibility(job.running and job.stage == "tracking")
        self._job_message.set_text(job.message)
        self._job_message.set_visibility(not job.running and bool(job.message))
        self._download_landmarks.set_visibility(not job.running and job.landmarks_path is not None)

    def ask_landmarks(self, path: Path) -> None:
        """Ask for the person's height and arm, and the frames to use, to fit the landmarks file at ``path``."""
        self._ask(path, landmarks=True)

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
                name = _kept_name(e.file.name)
            except ConfigError as error:
                self.show_error(str(error))
                return
            path = self._new_folder() / name
            path.write_bytes(await e.file.read())
        finally:
            e.sender.reset()
        self._on_track_file(path)

    # --- tracking ------------------------------------------------------------------------------------

    def _build_dialog(self) -> None:
        with ui.dialog().mark(TRACK_DIALOG) as self._dialog, ui.card().classes("w-80"):
            self._dialog_file = ui.label().classes("text-sm font-bold break-all")
            self._height = ui.number(TRACK_HEIGHT, value=None, suffix="cm").classes("w-full")
            self._arm = ui.radio(TRACK_ARMS, value="right").props("inline dense")
            with ui.row().classes("w-full no-wrap gap-2"):
                self._start = ui.number(TRACK_START, value=None, suffix="s").classes("grow")
                self._end = ui.number(TRACK_END, value=None, suffix="s").classes("grow")
            self._dialog_message = ui.label().classes("text-negative text-sm")
            self._dialog_message.set_visibility(False)
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Close", on_click=self._dialog.close).props("flat")
                ui.button(TRACK, on_click=self._track)
        self._dialog.on_value_change(self._dialog_changed)

    async def _clip_uploaded(self, e: events.UploadEventArguments) -> None:
        self._message.set_visibility(False)
        try:
            if e.file.size() > MAX_CLIP_BYTES:
                self.show_error(CLIP_TOO_LARGE)
                return
            try:
                name = safe_name(e.file.name, CLIP_TYPES, "clip")
            except ConfigError as error:
                self.show_error(str(error))
                return
            path = self._new_folder() / name
            try:
                await e.file.save(path)         # written as it comes, not read into memory
            except Exception as error:  # noqa: BLE001 - whatever stopped it, the part written is not kept
                path.unlink(missing_ok=True)
                reason = names_only(str(error), path.parent) or type(error).__name__
                self._ask(path, landmarks=False, message=CLIP_NOT_SAVED.format(reason=reason))
                return
        finally:
            e.sender.reset()
        self._ask(path, landmarks=False)

    def _ask(self, path: Path, *, landmarks: bool, message: str = "") -> None:
        """Open the dialog for the file at ``path``, in place of any file it was asking about.

        With ``message`` (why the file could not be kept) the dialog says it
        and asks about no file: "Track" then does nothing.
        """
        self._drop_pending()
        if not message:
            self._pending, self._pending_landmarks = path, landmarks
        self._dialog_file.set_text(path.name)
        self._dialog_message.set_text(message)
        self._dialog_message.set_visibility(bool(message))
        self._dialog.open()

    def _track(self) -> None:
        """Hand the file and what was typed to the page ("Track"); close the dialog if the job started.

        The height is checked first, as the rest of the program checks a
        person's height: a height it refuses starts nothing.
        """
        if self._pending is None:
            return
        if self._height.value is None:
            self._dialog_error(HEIGHT_FIRST)
            return
        height_cm = float(self._height.value)
        try:
            body_dims(Person(height_cm=height_cm), load_defaults())
        except ConfigError as error:
            self._dialog_error(str(error))
            return
        start_s, end_s = (None if field.value is None else float(field.value) for field in (self._start, self._end))
        start = self._on_landmarks if self._pending_landmarks else self._on_clip
        started, message = start(self._pending, height_cm, self._arm.value, start_s, end_s)
        if not started:
            self._dialog_error(message)
            return
        self._pending = None                    # the job has it now
        self._dialog.close()

    def _dialog_error(self, message: str) -> None:
        self._dialog_message.set_text(message)
        self._dialog_message.set_visibility(True)

    def _dialog_changed(self, e: events.ValueChangeEventArguments) -> None:
        if not e.value:
            self._drop_pending()

    def _drop_pending(self) -> None:
        """Delete the file the dialog was asking about, if no job took it: an uploaded clip is not kept for nothing."""
        if self._pending is not None:
            self._pending.unlink(missing_ok=True)
            self._pending = None
