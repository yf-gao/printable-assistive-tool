"""The page: the setup column left, the 3D view and its playback top right, the results below, the notice at the foot.

``run`` starts the interface; it is called only by the command line's
``gui`` command. Nothing starts at import: the search's worker processes
are started with ``spawn`` and import modules again, so ``ui.run`` is
called nowhere else and no page is registered until ``run`` is called (the
page is ``ui.run``'s root function).

Any change in the setup column rebuilds the model through ``to_config``
and ``build`` and redraws the body in its starting posture
(``state.idle_posture``) with the utensil at the typed pose, the dishes and
the tested dish positions. A mistake is shown beside the field that caused
it, and nothing is redrawn. A dish dropped after dragging is pulled back
onto the table (``clamp_dish``), and the two position fields follow it.

**Runs.** "Score this pose" and "Search for best poses" hand the setup to
``Runs``, the server's one run at a time, which works it in a thread
(``run.io_bound``) through ``evaluate_pose`` or ``search`` (reached
through this module's names, so tests can put stand-ins there). The thread
touches nothing on the page: the search's progress goes onto a queue, and
each page's timer drains it on the page's own loop. Because ``Runs`` lives
on the server, a page opened during a run shows the run. When the server
stops, a running search is cancelled and waited for, so no worker process
is left behind. A single pose being scored cannot be cancelled: it runs to
its end (minutes at most), and the server waits up to ``STOP_WAIT_S`` for it.

**Watching.** When a run ends, ``first_to_watch`` (or else the first row
with a movement) plays; picking a row (a click on it or its watch button),
a tested point (menu, dot or expanded row) or a ghost plays that instead.
Playback draws the run's own model, built from the setup the run was
started with, and names the watched pose's six numbers under the caption.
"Use this pose" in an opened row copies its six numbers into the POSE
fields.

**The band.** The model hand wears the holder's clip band, drawn from the
HOLDER group of the setup as it is typed. Placing it takes a few tenths of a
second, so ``band_view`` runs in a thread (``run.io_bound``; it reads only the
hand's shape, never the model's moving state) and only the newest request is
drawn: a change that arrives while one is placing is worked after it, and the
older answer is dropped. A change to a holder field draws the band and nothing
else (the model, the dishes and the playing bite are left alone). A change to the
person or conditions places it again (the hand it sits on may differ) unless the
band's key, which holds them, is unchanged. With an uploaded hand chosen (the
Hand selector; ``gui.hand_dialog`` adds one) the band is placed on that hand,
and the hand is drawn in place of the model's, in the idle view and in a run's.

**The holder.** "Generate holder" (beside "Export reference file") builds the
holder for the watched pose: ``generate_holder`` with the setup the run was
started with (``RunState.cfg``, never the setup shown now) and the HOLDER
fields as they are typed, then ``replay`` of the pose's found movements, both
in a thread (``run.io_bound``); the replay reads the pose's movements as
``result.json`` keeps them, as ``easybite holder --result`` does, so both give
the same files. The outcome lines (``holder_words``) appear
under the buttons. A built holder is drawn on the hand in place of the band
while a run is played (not on the idle view of the setup, whose hand may
differ), with the uploaded hand it was built on if there was one, and
"Download holder files" gives its zip (only while that pose is still the one
watched). Watching another pose, or starting a run, clears it and the band is
drawn again. What a page holds of it is its ``HolderState``.

**Video mode.** "Open a track file" in the VIDEO group (under CONDITIONS)
puts the page in video mode until "Clear video": ``refresh`` then hands over
to the page's ``VideoPage``, which draws the track's recorded bite with the
PERSON, CONDITIONS and DISH groups showing, read-only, what the track gives.
In video mode the two run buttons start a video run (``Runs.start_video``):
the track's ``score_pose`` or video ``search`` (reached through this
module's names ``score_pose`` and ``tracked_search``) on a ``Prepared`` of
its own. Whichever page shows a video run's results, ``VideoPage.play``
draws its watched row, and its notes and report are the video ones
(``video_notes``, ``video_report_files``); a video run has no tested points,
no ghost and no reference file. "Generate holder" for a video row builds it
as ``easybite holder --track`` does (``video_generate``, reached through
this module's name ``_video_generate``) in a thread, on a ``Prepared`` of its
own, and replays it on the pose's adjusted movement; its download holds the
command line's files, the holder's notes included.

**Tracking.** "Upload a clip" (or a landmarks file opened with "Open a track
file") hands a job to ``Tracking``, the server's one tracking job at a time
(``gui.tracking``), which tracks and fits it in a thread. As with a run, each
page's timer takes its news (``Tracking.drain``) and the VIDEO group shows it
(``render_job``). When a job finishes with a track, the page that started it
(by the job's number, ``Tracking.job``) opens it, whatever it has loaded;
any other page opens it only if it has no track loaded; a page opened after
the job finished does not. When the server
stops, the job is cancelled and waited for, and the folder of clips,
landmarks and tracks is removed.
"""

from __future__ import annotations

import asyncio
import ipaddress
import queue
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from nicegui import app as nicegui_app
from nicegui import background_tasks, ui
from nicegui import run as threads

from easybite.evaluate import PoseResult, RunConfig, build, evaluate_pose, run_defaults, run_files, run_settings
from easybite.gui.panels import SetupPanel
from easybite.gui.results import ResultsPanel
from easybite.gui.scene3d import MESH_URL, Playback, SceneView, mesh_folder
from easybite.gui.state import (REFERENCE_ZIP, STOP_WAIT_S, BandView, FieldError, GuiState, HolderState, RunState,
                                band_view, can_generate, can_play, can_start, clamp_dish, first_to_watch, frames_for,
                                hand_shape, holder_shape, idle_posture, is_playable, playback_times, point_label,
                                reference_zip, report_files, run_pose, to_config, to_holder_request)
from easybite.gui.tracking import Tracking
from easybite.gui.video import (CANCELLED, MAX_CLIP_BYTES, VideoProgress, VideoRun, video_first_to_watch, video_generate,
                                video_notes, video_playable, video_report_files)
from easybite.gui.videopage import SEARCH_HINT_VIDEO, VideoPage
from easybite.holder.assemble import CONTOURED_CLIP, Holder, generate_holder
from easybite.holder.output import HOLDER_ZIP, holder_zip
from easybite.holder.replay import Replay, movements_from_file, replay
from easybite.model import SimModel
from easybite.pose import Pose
from easybite.report import YOUR_POSE, notices, pose_entry, pose_words, search_extra, search_rows
from easybite.scene import dish_points
from easybite.search import SearchProgress, SearchResult, nondominated, search
from easybite.solver import phase_at
from easybite.utensil import KINDS
from easybite.values import NOTICE, ConfigError, load_defaults
from easybite.video.optimize import TrackedPoseResult, score_pose
from easybite.video.report import tracked_rows
from easybite.video.search import TrackedSearchResult
from easybite.video.search import search as tracked_search

TITLE = "easybite"
OPEN_ADDRESS_WARNING = ("easybite: warning: the interface has no login; anyone who can reach {host}:{port} "
                        "can use it and upload files to this computer")
POLL_S = 0.25                   # how often a page looks for news of the run
# Server-side cap on multipart upload bodies (the clip limit plus overhead for multipart framing).
_MAX_UPLOAD_BODY_BYTES = MAX_CLIP_BYTES + 2_000_000


class _UploadLimitMiddleware:
    """Reject oversized HTTP POST bodies to NiceGUI upload routes with 413 before Starlette buffers them."""

    def __init__(self, app, max_bytes: int = _MAX_UPLOAD_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST" or "/upload/" not in scope.get("path", ""):
            await self.app(scope, receive, send)
            return
        for key, value in scope.get("headers", ()):
            if key.lower() == b"content-length":
                try:
                    if int(value) > self.max_bytes:
                        await self._too_large(send)
                        return
                except ValueError:
                    pass
                break
        received = 0
        exceeded = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _PayloadTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _PayloadTooLarge:
            if exceeded:
                await self._too_large(send)

    @staticmethod
    async def _too_large(send) -> None:
        body = b"Upload exceeds the server's maximum file size."
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _PayloadTooLarge(Exception):
    pass


class _HolderJobs:
    """Server-side concurrency gate and shutdown tracker for holder generation jobs."""

    def __init__(self) -> None:
        self._lock: asyncio.Lock | None = None
        self._tasks: set[asyncio.Task] = set()
        self._busy = threading.Event()

    def _gate(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def run(self, work, *args):
        """Run ``work(*args)`` in a worker thread, at most one holder build at a time on the server."""
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            async with self._gate():
                def tracked():
                    self._busy.set()
                    try:
                        return work(*args)
                    finally:
                        self._busy.clear()

                return await threads.io_bound(tracked)
        finally:
            if task is not None:
                self._tasks.discard(task)

    async def stop(self) -> None:
        """Cancel queued holder builds and wait for any active thread to finish (the server is stopping)."""
        for task in list(self._tasks):
            task.cancel()
        deadline = time.monotonic() + STOP_WAIT_S
        while self._busy.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)


_runs: Runs | None = None       # the server's run; made by ``run``
_tracking: Tracking | None = None   # the server's tracking job; made by ``run``
_holders: _HolderJobs | None = None  # the server's holder-generation gate; made by ``run``


def is_loopback(host: str) -> bool:
    """Whether ``host`` is reachable from this computer only."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run(host: str = "127.0.0.1", port: int = 8080, show: bool = True) -> None:
    """Start the interface at ``host:port``; with ``show``, open it in the browser. Returns when the server stops.

    For an address other than a loopback one, a one-line warning goes to
    standard error first.
    """
    global _runs, _tracking, _holders
    if not is_loopback(host):
        print(OPEN_ADDRESS_WARNING.format(host=host, port=port), file=sys.stderr)
    _runs, _tracking, _holders = Runs(), Tracking(), _HolderJobs()
    if not any(m.cls is _UploadLimitMiddleware for m in nicegui_app.user_middleware):
        nicegui_app.add_middleware(_UploadLimitMiddleware)
    nicegui_app.add_static_files(MESH_URL, mesh_folder())
    nicegui_app.on_shutdown(_runs.stop)
    nicegui_app.on_shutdown(_tracking.stop)
    nicegui_app.on_shutdown(_holders.stop)
    ui.run(_page, host=host, port=port, show=show, reload=False, title=TITLE, show_welcome_message=show)


def _page() -> None:
    assert _runs is not None and _tracking is not None and _holders is not None, "the page is served only after run()"
    _Page(GuiState(), _runs, _tracking, _holders)


# --- the run (one at a time, for the whole server) -------------------------------------------------------

def _score(cfg: RunConfig, pose: Pose) -> PoseResult:
    """Score ``pose`` as the command line does: the model built once and handed to ``evaluate_pose``."""
    return evaluate_pose(cfg, pose, build(cfg))


def _search(cfg: RunConfig, pose: Pose, progress, cancel: threading.Event) -> SearchResult:
    """Search with the typed pose as the baseline, as ``easybite search --baseline`` does."""
    return search(cfg, baseline=pose, progress=progress, cancel=cancel)


def _video_score(run: VideoRun, pose: Pose) -> TrackedPoseResult:
    """Score ``pose`` on ``run``'s track as ``easybite score --track`` does, on the run's own ``Prepared``."""
    return score_pose(run.prepared, pose)


def _video_search(run: VideoRun, pose: Pose, progress, cancel: threading.Event) -> TrackedSearchResult | None:
    """Search ``run``'s track with the typed pose as the baseline, as ``easybite search --track`` does.

    Each step of progress is handed to ``progress`` as a ``VideoProgress``. ``None`` when cancelled.
    """
    return tracked_search(run.prepared, baseline=pose, cancel=cancel,
                          progress=lambda done, total, words: progress(VideoProgress(done, total, words)))


def _generate(cfg: RunConfig, label: str, r: PoseResult, request) -> tuple[Holder, Replay | None, object]:
    """Build the holder for ``r``'s pose with ``cfg`` and, if built, replay ``r``'s movements with it attached.

    The movements are the ones ``result.json`` keeps for the pose (``report.pose_entry``, one sample every 0.1 s),
    read back as ``easybite holder --result`` reads them (``movements_from_file``), so the page and the command
    line give the same replay and the same ``holder.json`` for the same run and pose. Also the mesh the 3D view
    draws for it (``holder_shape``): all of it is slow work, done in a thread.
    """
    holder = generate_holder(cfg, r.pose, request)
    if holder.outcome != "built":
        return holder, None, None
    return holder, replay(cfg, holder, movements_from_file(pose_entry(cfg, label, r))), holder_shape(holder)


def _video_generate(run: VideoRun, pose: Pose, request) -> tuple[Holder, Replay | None, object, dict]:
    """Build the holder for ``pose`` on ``run``'s track as ``easybite holder --track`` does (``video_generate``).

    It works on a ``Prepared`` of its own, never on ``run.prepared``; also the mesh to draw and the holder's notes.
    """
    return video_generate(run, pose, request)


class Runs:
    """The server's run: at most one at a time, started from any page, read by every page.

    ``state`` is only changed on the event loop; ``version`` goes up with
    every change, so a page knows when to draw again.
    """

    def __init__(self) -> None:
        self.state = RunState()
        self.version = 0
        self.serial = 0                         # bumps whenever a run starts or finishes (for per-page selection sync)
        self._events: queue.Queue[SearchProgress | VideoProgress] = queue.Queue()
        self._cancel = threading.Event()
        self._idle = threading.Event()          # set while no worker thread is running
        self._idle.set()
        self._rounds = 0                        # how many poses the search's rounds score (before the checks)
        self._pose: Pose | None = None          # the typed pose: a search's baseline
        self._baseline: PoseResult | None = None
        self._tried: list[PoseResult] = []

    def start(self, kind: str, cfg: RunConfig, pose: Pose) -> tuple[bool, str]:
        """Start a ``"score"`` or a ``"search"`` of ``pose`` with ``cfg``; ``(False, why)`` while another runs.

        The files a saved result keeps (``run_files``) are checked first, so a
        refusal there comes before the run rather than when its report is saved.
        """
        allowed, message = can_start(self.state)
        if not allowed:
            return allowed, message
        try:
            run_files(cfg)
        except ConfigError as e:
            return False, f"Fix the setup first: {e}"
        self._begin(kind, cfg, pose, None)
        return True, ""

    def start_video(self, kind: str, run: VideoRun, pose: Pose) -> tuple[bool, str]:
        """Start a ``"score"`` or a ``"search"`` of ``pose`` on ``run``'s track; ``(False, why)`` while another runs.

        ``video_run`` has already checked the files a saved result keeps.
        """
        allowed, message = can_start(self.state)
        if not allowed:
            return allowed, message
        self._begin(kind, run.prepared.cfg, pose, run)
        return True, ""

    def _begin(self, kind: str, cfg: RunConfig, pose: Pose, video: VideoRun | None) -> None:
        self.state = RunState(running=True, kind=kind, cfg=cfg, started_at=time.monotonic(),
                              progress=(0, 1 if kind == "score" else 0), video=video)
        self._events, self._cancel = queue.Queue(), threading.Event()
        self._rounds, self._baseline, self._tried = 0, None, []
        self._pose = pose
        self._idle.clear()
        self.version += 1
        self.serial += 1
        background_tasks.create(self._work(kind, cfg, pose, video), name="easybite run")

    def cancel(self) -> None:
        """Stop a search early; its result is built from the poses that finished (a video search keeps none)."""
        self._cancel.set()

    async def stop(self) -> None:
        """Cancel a running search and wait for it to end (the server is stopping)."""
        self._cancel.set()
        deadline = time.monotonic() + STOP_WAIT_S
        while not self._idle.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    def _in_thread(self, work, *args):
        try:
            return work(*args)
        finally:
            self._idle.set()

    async def _work(self, kind: str, cfg: RunConfig, pose: Pose, video: VideoRun | None) -> None:
        try:
            try:
                if video is not None and kind == "score":
                    result = await threads.io_bound(self._in_thread, _video_score, video, pose)
                elif video is not None:
                    result = await threads.io_bound(self._in_thread, _video_search, video, pose, self._events.put,
                                                    self._cancel)
                elif kind == "score":
                    result = await threads.io_bound(self._in_thread, _score, cfg, pose)
                else:
                    result = await threads.io_bound(self._in_thread, _search, cfg, pose, self._events.put,
                                                    self._cancel)
            except ConfigError as e:
                self._finish(None, f"The run stopped at a mistake in the setup: {e}")
            except Exception as e:  # noqa: BLE001 - shown on the page rather than lost in a background task
                self._finish(None, f"The run failed: {type(e).__name__}: {e}")
            else:
                self._finish(result, "")
        except Exception as e:      # noqa: BLE001 - _finish itself failed: the run must still end
            self.state = RunState(kind=kind, cfg=cfg, video=video,
                                  message=f"The run failed while its results were taken: {type(e).__name__}: {e}")
            self.version += 1
            self.serial += 1

    def drain(self) -> None:
        """Take the search's progress off the queue: the counts, and the rows found so far (a video search's words)."""
        changed = False
        while True:
            try:
                p = self._events.get_nowait()
            except queue.Empty:
                break
            changed = True
            if isinstance(p, VideoProgress):
                self.state.progress, self.state.progress_words = (p.done, p.total), p.words
                continue
            self._rounds = self._rounds or p.total
            self.state.progress = (p.done, p.total)
            r = p.latest
            if r is None or p.done > self._rounds:
                continue                                  # a pose-error check, not a row
            if self._baseline is None and r.pose == self._pose:
                self._baseline = r
            else:
                self._tried.append(r)
        if changed and self.state.running:
            if self.state.video is None:            # a video search shows no rows before its end
                front = {id(r) for r in nondominated(self._tried)}
                self.state.rows = ([(YOUR_POSE, self._baseline)] if self._baseline is not None else []) + \
                    [(f"tried {i + 1}", r) for i, r in enumerate(self._tried) if id(r) in front]
            self.version += 1

    def _finish(self, result: PoseResult | SearchResult | TrackedPoseResult | TrackedSearchResult | None,
                message: str) -> None:
        self.drain()
        state = self.state
        state.running, state.message = False, message
        if state.video is not None:
            _finish_video(state, result)
            self.version += 1
            self.serial += 1
            return
        if isinstance(result, SearchResult):
            labeled = search_rows(result)
            state.rows = [(label, r) for label, r, _ in labeled]
            state.extra = search_extra(result, labeled)
            state.caveat = result.caveat if result.shortlist else \
                f"No pose was feasible, so the short list is empty. {result.caveat}"
        elif result is not None:
            state.rows, state.progress = [(YOUR_POSE, result)], (1, 1)
        else:
            state.rows = []
        state.watching = first_to_watch(state.rows) or next((label for label, r in state.rows if is_playable(r)),
                                                            None)
        state.ghost, state.point_index = None, _first_playable_point(dict(state.rows).get(state.watching))
        self.version += 1
        self.serial += 1


def _finish_video(state: RunState, result: TrackedPoseResult | TrackedSearchResult | None) -> None:
    """Take a video run's result into ``state``: its rows, the search's message, the row to watch first.

    A search's rows are the command line's (``tracked_rows``), in its own
    order; a score's is the typed pose's, and its reason is the caveat when
    it was rejected (such a row cannot be watched). No result is a failure (its
    message already set) or, for a search, a cancel, which keeps nothing.
    """
    if isinstance(result, TrackedSearchResult):
        state.rows, state.caveat = tracked_rows(result), result.message
    elif isinstance(result, TrackedPoseResult):
        state.rows, state.progress = [(YOUR_POSE, result)], (1, 1)
        if result.status == "rejected":
            state.caveat = result.reason        # it is never watched: say why under the table
    else:
        state.rows = []
        if state.kind == "search" and not state.message:
            state.message = CANCELLED
    state.watching = video_first_to_watch(state.rows)
    state.ghost, state.point_index = None, 0


def _first_playable_point(r: PoseResult | None) -> int:
    if r is None:
        return 0
    return next((i for i, p in enumerate(r.points) if can_play(p)), 0)


# --- the page ------------------------------------------------------------------------------------------

SEARCH_HINT = ("A search can take hours: the default search took about 2 hours on a 24-core computer. "
               "Cancel keeps the results found so far.")


class _Page:
    """One open page: its setup column, 3D view and playback, and results area."""

    def __init__(self, state: GuiState, runs: Runs, tracking: Tracking, holders: _HolderJobs | None = None) -> None:
        self.state = state
        self.runs = runs
        self.tracking = tracking
        self._holders = holders if holders is not None else _HolderJobs()
        self._closed = False
        self._band_task: asyncio.Task | None = None
        self._job_seen = -1                     # the tracking job's version last drawn
        self._job_serial = tracking.state.serial    # the last finished job's track this page has seen
        self.cfg: RunConfig | None = None
        self.sim: SimModel | None = None
        self._seen = -1                         # the run's version last drawn
        self._run_serial = -1                   # the run's start/finish serial last synced to this page
        self._was_running = runs.state.running
        self.watching: str | None = None        # this page's watched pose (never shared across tabs)
        self.ghost: str | None = None           # this page's ghost pose
        self.point_index: int = 0               # this page's selected food position
        self._run_model: tuple[RunConfig, SimModel] | None = None
        self._band_key: tuple | None = None     # what the band last placed (or refused) was placed for
        self._band_result: BandView | None = None
        self._band_busy = False                 # a thread is placing a band
        self._band_dirty = False                # the setup changed since the band being placed was asked for
        self.hs = HolderState()                 # the holder generated for the watched pose (or being generated)
        self._generated = None                  # its mesh to draw (palm frame, metres), if built
        self._generated_hand = None             # the uploaded hand it was built on, drawn with it
        self._in_run_view = False               # the view shows a run's model (not the setup's idle one)
        self.video = VideoPage(self)            # video mode: built first, its group is built inside the setup column
        ui.context.client.on_delete(self._on_delete)
        with ui.row().classes("w-full no-wrap items-start gap-4"):
            with ui.card().classes("w-96 shrink-0"):
                self.panel = SetupPanel(state, on_change=self.refresh, on_holder_change=self.update_band,
                                        video=self.video.build_group)
                self.panel.search_hint.set_text(SEARCH_HINT)
            with ui.column().classes("grow min-w-0 gap-4"):
                with ui.card().classes("w-full p-1"):
                    self.view = SceneView(on_dish_moved=self.dish_moved, on_point_clicked=self.dot_clicked)
                    self.playback = Playback(self.view, on_point_chosen=self.point_chosen,
                                             on_variant_chosen=self.video.variant_chosen)
                with ui.card().classes("w-full"):
                    ui.label("RESULTS").classes("text-xs font-bold tracking-wider text-grey-8")
                    self.results = ResultsPanel(on_watch=self.watch, on_point=self.watch_point,
                                                on_cancel=runs.cancel, on_ghost=self.ghost_chosen,
                                                on_export=self.export, on_save=self.save, on_use=self.use_pose,
                                                on_generate=self.generate,
                                                on_download_holder=self.download_holder)
        ui.separator().classes("mt-4")
        ui.label(NOTICE).classes("text-sm text-grey-8")
        self.panel.score_button.on_click(lambda: self.start("score"))
        self.panel.search_button.on_click(lambda: self.start("search"))
        for button in (self.panel.score_button, self.panel.search_button):
            button.enable()
        self.refresh()
        self.poll()
        if not runs.state.running and self.watching is not None:
            self.play()                         # a page opened after a run: show what was being watched
        ui.timer(POLL_S, self.poll)

    def _on_delete(self) -> None:
        self._closed = True
        if self._band_task is not None and not self._band_task.done():
            self._band_task.cancel()

    def _alive(self) -> bool:
        return not self._closed and not self.view.scene.is_deleted

    # --- the setup -----------------------------------------------------------------------------------

    def refresh(self) -> bool:
        """Rebuild the model from the setup and draw it in its starting posture; on a mistake, show it and stop.

        While a track is loaded, the track's run is drawn instead (``VideoPage.refresh``).
        Returns whether the setup was drawn.
        """
        self.panel.search_hint.set_text(SEARCH_HINT_VIDEO if self.video.active else SEARCH_HINT)
        if self.video.active:
            return self.video.refresh()
        self.panel.lock(None)
        self.view.show_marker(None)
        try:
            cfg = to_config(self.state)
            try:
                sim = build(cfg)
            except FieldError:
                raise
            except ConfigError as e:          # left for building: the utensil's own file, the hand posture
                raise FieldError(str(e), "conditions" if cfg.utensil in KINDS else "utensil") from None
        except ConfigError as e:
            self.panel.show_error(e)
            return False
        self.panel.clear_errors()
        sim.set_pose(self.state.pose)
        self.cfg, self.sim = cfg, sim
        self.setup_drawn()
        self.playback.idle()
        self.view.rebuild(sim, cfg.person.arm)
        self.view.show(sim.frame(idle_posture(sim, run_defaults(cfg))))
        position = (cfg.scene.from_edge_cm / 100.0, cfg.scene.sideways_cm / 100.0)
        self.view.show_dish({kind: position for kind in cfg.scene.dishes})
        self.view.show_points(dish_points(cfg.scene, run_defaults(cfg)))
        self.update_band()
        return True

    def setup_drawn(self) -> None:
        """The setup (or a loaded track) is drawn: a run's holder is not for this hand, so the band is drawn on it."""
        self._in_run_view = False
        self._set_shape(self._band_mesh())

    # --- the band ------------------------------------------------------------------------------------

    def _band_key_of(self) -> tuple:
        """Everything the band depends on: the holder fields, the clip's files, and the hand it sits on."""
        s, cfg = self.state, self.cfg

        def stamp(name: str) -> tuple:
            path = Path(name)
            return tuple(p.stat().st_mtime_ns if p.exists() else None for p in (path, path.with_suffix(".toml")))

        clip = () if s.holder_clip in ("example", CONTOURED_CLIP) else stamp(s.holder_clip)
        # an uploaded hand is of one side: the arm matters to it, and not to the model hand
        hand = () if s.holder_hand is None else (s.holder_hand, stamp(s.holder_hand), cfg.person.arm)
        return (hand, s.holder_clip, clip, s.holder_scale, s.holder_closed_end, s.holder_toward_fingers_mm,
                tuple(s.holder_edits.items()), cfg.person.height_cm, cfg.person.weight_kg, cfg.conditions,
                cfg.overrides)

    def update_band(self) -> None:
        """Draw the band for the holder fields and the model shown, placing it in a thread if it is not drawn yet."""
        if self.sim is None or self.cfg is None:
            return
        if self._band_busy:
            self._band_dirty = True                     # whatever is being placed is stale, even if this matches what is shown
            return
        if self._band_result is not None and self._band_key == self._band_key_of():
            self._show_band(self._band_result)          # the same band: only the message may have been cleared
            return
        if self.state.holder_hand is not None:
            self.panel.band_pending()
        self._band_busy = True                          # now, not when the task first runs: no second loop may start
        self._band_dirty = True
        self._band_task = background_tasks.create(self._place_band(), name="easybite band", context=ui.context.client)

    async def _place_band(self) -> None:
        try:
            while self._band_dirty and self._alive():
                self._band_dirty = False
                sim, key = self.sim, self._band_key_of()
                if self._band_result is not None and key == self._band_key:
                    self._show_band(self._band_result)  # typed back to what is shown: nothing to place
                    continue
                snapshot = self._holder_state(self.cfg)
                try:
                    result = await threads.io_bound(band_view, snapshot, sim)
                except Exception as e:  # noqa: BLE001 - shown beside the clip rather than lost in a background task
                    result = BandView(None, error=FieldError(f"the band could not be placed: {type(e).__name__}: {e}",
                                                             "holder_clip"))
                if not self._alive():
                    return
                if self._band_dirty:
                    continue                            # something changed meanwhile: place that instead
                self._band_key, self._band_result = key, result
                self._show_band(result)
        finally:
            self._band_busy = False

    def _holder_state(self, cfg: RunConfig) -> GuiState:
        """The HOLDER fields as they are now, for a thread, with the arm of ``cfg`` (a track's, or a run's)."""
        return replace(self.state, arm=cfg.person.arm, holder_edits=dict(self.state.holder_edits))

    def _show_band(self, result: BandView) -> None:
        self.panel.clear_holder_errors()
        self.panel.show_band(result.fit, result.warnings, result.prefill)
        if result.error is not None:
            self.panel.show_error(result.error)
        self._set_shape(result.mesh)

    def _band_mesh(self):
        return self._band_result.mesh if self._band_result is not None else None

    def _set_shape(self, band_mesh) -> None:
        """Draw the generated holder while a run is shown and there is one, else the band, on the hand it is made for:
        the uploaded one, or the model's."""
        if self._in_run_view and self._generated is not None:
            hand, shape = self._generated_hand, self._generated
        else:
            hand, shape = self._band_result.hand_mesh if self._band_result is not None else None, band_mesh
        self.view.set_custom_hand_shape(hand)
        self.view.set_holder_shape(shape)

    def dish_moved(self, from_edge_m: float, sideways_m: float) -> None:
        """A dish was dropped at ``(from_edge_m, sideways_m)``: keep it on the table, show the numbers, redraw."""
        defaults = run_defaults(self.cfg) if self.cfg is not None else load_defaults()
        position = clamp_dish(self.state, round(from_edge_m * 100.0, 1), round(sideways_m * 100.0, 1), defaults)
        self.panel.set_dish_position(*position)
        if not self.refresh():
            # The setup has a mistake, so nothing was redrawn: the dropped dish goes where the fields say.
            self.view.move_dishes(position[0] / 100.0, position[1] / 100.0)

    # --- runs ----------------------------------------------------------------------------------------

    def start(self, kind: str) -> None:
        """Start a ``"score"`` or ``"search"`` of the setup and pose shown; say why not when it cannot start.

        While a track is loaded, the track's run is started instead (``VideoPage.start``).
        """
        if self.video.active:
            return self.video.start(kind)
        allowed, message = can_start(self.runs.state)
        if allowed:
            try:
                cfg = to_config(self.state, search=kind == "search")
            except ConfigError as e:
                self.panel.show_error(e)
                allowed, message = False, f"Fix the setup first: {e}"
            else:
                allowed, message = self.runs.start(kind, cfg, run_pose(self.state.pose))
        if not allowed:
            self.refuse(message)
            return
        self.poll()

    def refuse(self, message: str) -> None:
        """Say why a run did not start: as a warning, and in the results area."""
        ui.notify(message, type="warning")
        self.results.show_message(message)

    def poll(self) -> None:
        """Take news of the run and of the tracking job and draw them; play what a run that just ended picked."""
        if not self._alive():
            return
        self._poll_tracking()
        self.runs.drain()
        run_state = self.runs.state
        if self.runs.version != self._seen:
            self._seen = self.runs.version
            prev_serial = self._run_serial
            if self.runs.serial != self._run_serial:
                self._run_serial = self.runs.serial
                self.watching = run_state.watching
                self.ghost = run_state.ghost
                self.point_index = run_state.point_index
            self._render(run_state)
            if prev_serial != -1 and prev_serial != self._run_serial and not run_state.running \
                    and self.watching is not None:
                self.play()
            self._was_running = run_state.running
        else:
            self.results.tick(run_state)

    def _poll_tracking(self) -> None:
        """Draw the tracking job if it changed; open the track of a job that just finished, if this page should.

        The page that started the job (its number is the one the page
        remembers) opens its track whatever it has loaded; another page only
        if it has no track loaded.
        """
        tracking, video = self.tracking, self.video
        tracking.drain()
        job = tracking.state
        if tracking.version != self._job_seen:
            self._job_seen = tracking.version
            video.group.render_job(job)
        if job.serial != self._job_serial:
            self._job_serial = job.serial
            mine = video.waiting is not None and job.job == video.waiting
            if job.track_path is not None and (mine or not video.active):
                video.open(job.track_path)
        if video.waiting is not None and (job.job != video.waiting or not job.running):
            video.waiting = None                # the job this page started has ended

    def _render(self, run_state: RunState) -> None:
        """Draw the results, first dropping a holder that is not for the pose watched now."""
        hs = self.hs
        r = dict(run_state.rows).get(self.watching)
        if not hs.running and hs.label is not None and (run_state.running or r is not hs.result):
            self.hs, self._generated, self._generated_hand = HolderState(), None, None
            self._set_shape(self._band_mesh())
        self.results.render(run_state, self._notes(run_state), self.hs,
                            watching=self.watching, ghost=self.ghost, _use_page_view=True)

    def _notes(self, run_state: RunState) -> list[str]:
        if run_state.video is not None:
            return video_notes(run_state.video, run_state.kind == "search")
        if run_state.cfg is None:
            return []
        try:
            return notices(run_settings(run_state.cfg))[1:]     # the notice itself is at the foot of the page
        except ConfigError:
            return []

    async def export(self) -> None:
        """Download the reference files of the watched pose, as one zip archive."""
        await self._download(self._reference)

    async def generate(self) -> None:
        """Build the holder for the watched pose (with the run's own setup), replay it, and show the outcome.

        A video run's holder is built on its track (``_video_generate``) and replayed on the pose's adjusted
        movement; what its files and the page say of it is kept in ``HolderState.notes``.
        """
        run_state = self.runs.state
        label = self.watching
        r = dict(run_state.rows).get(label)
        if r is None or run_state.cfg is None or not can_generate(run_state, self.hs, watching=label):
            return
        try:
            request = to_holder_request(self.state)
        except ConfigError as e:
            self.panel.show_error(e)
            ui.notify(f"Fix the holder settings first: {e}", type="warning")
            return
        self.hs = HolderState(label=label, result=r, running=True)
        self._generated = self._generated_hand = None
        setup = self._holder_state(run_state.cfg)
        self._set_shape(self._band_mesh())
        self.results.show_holder(self.hs)
        holder = rep = shape = notes = hand = None
        error = ""
        try:
            if run_state.video is not None:
                holder, rep, shape, notes = await self._holders.run(_video_generate, run_state.video, r.pose, request)
            else:
                holder, rep, shape = await self._holders.run(_generate, run_state.cfg, label, r, request)
            if request.hand is not None:
                hand = await threads.io_bound(hand_shape, setup)
        except asyncio.CancelledError:
            return
        except ConfigError as e:
            error = f"The holder could not be generated: {e}"
        except Exception as e:  # noqa: BLE001 - shown on the page rather than lost in the handler
            error = f"The holder could not be generated: {type(e).__name__}: {e}"
        if not self._alive():
            return
        now = self.runs.state
        if now.running or dict(now.rows).get(self.watching) is not r:
            self.hs = HolderState()             # another pose is watched, or a run started, meanwhile
        else:
            self.hs = HolderState(label, holder, rep, False, r, error, notes)
            self._generated, self._generated_hand = shape, hand
        self._set_shape(self._band_mesh())
        self.results.show_holder(self.hs)

    async def download_holder(self) -> None:
        """Download the files of the built holder of the watched pose, as one zip archive."""
        await self._download(self._holder_files)

    async def save(self) -> None:
        """Download ``result.json`` and ``report.html`` of the rows shown, as the command line writes them."""
        await self._download(self._report)

    async def _download(self, make) -> None:
        try:
            files = await make()
        except ConfigError as e:
            if self._alive():
                ui.notify(str(e), type="warning")
            return
        if not self._alive():
            return
        for name, data in files.items():
            ui.download.content(data, name)

    async def _reference(self) -> dict[str, bytes]:
        run_state = self.runs.state
        if run_state.video is not None:
            raise ConfigError("a video run has no reference file to export")
        label = self.watching
        r = dict(run_state.rows).get(label)
        if r is None or r.status != "feasible" or run_state.cfg is None:
            raise ConfigError("watch a pose for which a movement was found at every point to export it")
        return {REFERENCE_ZIP: await threads.io_bound(reference_zip, run_state.cfg, r.pose, label)}

    async def _holder_files(self) -> dict[str, bytes]:
        hs, run_state = self.hs, self.runs.state
        watched = dict(run_state.rows).get(self.watching)
        if (hs.holder is None or hs.holder.outcome != "built" or hs.running or run_state.running
                or watched is None or hs.result is not watched):
            raise ConfigError("generate a holder for the watched pose to download its files")
        data = await threads.io_bound(holder_zip, hs.holder, hs.replay, hs.notes)
        if not data:
            raise ConfigError("generate a holder for the watched pose to download its files")
        return {HOLDER_ZIP: data}

    async def _report(self) -> dict[str, bytes]:
        run_state = self.runs.state
        if not run_state.rows or run_state.cfg is None:
            raise ConfigError("there is nothing to save yet")
        if run_state.video is not None:
            return await threads.io_bound(video_report_files, run_state.video, list(run_state.rows),
                                          run_state.kind == "search")
        return await threads.io_bound(report_files, run_state.cfg, list(run_state.rows), run_state.extra)

    def use_pose(self, label: str) -> None:
        """Copy the six numbers of the row ``label`` into the POSE fields, exactly, and draw the setup with them."""
        r = dict(self.runs.state.rows).get(label)
        if r is None:
            return
        self.panel.set_pose(run_pose(r.pose))
        self.refresh()
        ui.notify(f"The pose of {label} is now in the POSE fields.")

    # --- watching ------------------------------------------------------------------------------------

    def watch(self, label: str) -> None:
        """Play the row ``label`` (a row with nothing to play is never watched)."""
        run_state = self.runs.state
        video = run_state.video is not None
        r = dict(run_state.rows).get(label)
        if r is None or not (video_playable(r) if video else is_playable(r)):
            return
        if label != self.watching:
            self.watching = label
            self.point_index = 0 if video else _first_playable_point(r)     # a video run has no tested points
            if self.ghost == label:
                self.ghost = None
        self._render(run_state)
        self.play()

    def watch_point(self, label: str, index: int) -> None:
        """Play tested point ``index`` of the row ``label``."""
        run_state = self.runs.state
        if run_state.video is not None:
            return                              # a video run has no tested points
        r = dict(run_state.rows).get(label)
        if r is None or not is_playable(r) or not 0 <= index < len(r.points):
            return
        if label != self.watching:
            self.watching = label
            if self.ghost == label:
                self.ghost = None
        self.point_index = index
        self._render(run_state)
        self.play()

    def point_chosen(self, index: int) -> None:
        if self.watching is not None:
            self.watch_point(self.watching, index)

    def dot_clicked(self, dot: int) -> None:
        """A dot was clicked while a pose is watched: play that position with the dish being played."""
        run_state = self.runs.state
        if run_state.video is not None:
            return                              # a video run draws no dots
        r = dict(run_state.rows).get(self.watching)
        if r is None or not r.points:
            return
        dish = r.points[min(self.point_index, len(r.points) - 1)].dish
        index = next((i for i, p in enumerate(r.points) if p.dish == dish and self._dot_of(r, p) == dot), None)
        if index is not None:
            self.watch_point(self.watching, index)

    def ghost_chosen(self, label: str | None) -> None:
        self.ghost = label
        if self.watching is not None:
            self.play()

    def _model(self, cfg: RunConfig) -> SimModel:
        """The model of the run's own setup (not the setup shown now), built once per run."""
        if self._run_model is None or self._run_model[0] is not cfg:
            self._run_model = (cfg, build(cfg))
        return self._run_model[1]

    def _dot_of(self, r: PoseResult, point) -> int:
        """Which dot (tested position) ``point`` is, counted within its dish."""
        return [p for p in r.points if p.dish == point.dish].index(point)

    def play(self) -> None:
        """Draw the watched pose's chosen point, playing its bite, with the ghost if one is chosen.

        A video run's watched row is drawn by ``VideoPage.play``.
        """
        run_state = self.runs.state
        if run_state.video is not None:
            return self.video.play()
        rows = dict(run_state.rows)
        r = rows.get(self.watching)
        if r is None or run_state.cfg is None or not r.points:
            return
        index = min(max(self.point_index, 0), len(r.points) - 1)
        point = r.points[index]
        cfg = run_state.cfg
        sim = self._model(cfg)
        sim.set_pose(r.pose)
        self.view.show_marker(None)
        self.view.rebuild(sim, cfg.person.arm)
        self._in_run_view = True
        self._set_shape(self._band_mesh())
        self.view.show_dish({point.dish: (point.from_edge_m, point.sideways_m)})
        positions = dish_points(cfg.scene, run_defaults(cfg))
        outcomes = {self._dot_of(r, p): p.bite.outcome for p in r.points if p.dish == point.dish}
        self.view.show_points(positions, [outcomes.get(k, "untested") for k in range(len(positions))])
        self.playback.choices({i: point_label(p, r.points) for i, p in enumerate(r.points)}, index)
        self.playback.variants(None)            # one movement per point: no recorded or adjusted to choose
        title = f"{self.watching}, {point_label(point, r.points)}"
        if not can_play(point):
            self.view.show(sim.frame(idle_posture(sim, run_defaults(cfg))))
            self.playback.nothing(title, point.bite.message, pose_words(r.pose))
            return
        frames = frames_for(sim, point)
        ghost_frames = None
        ghost = rows.get(self.ghost) if self.ghost is not None else None
        if ghost is not None and index < len(ghost.points) and can_play(ghost.points[index]):
            sim.set_pose(ghost.pose)
            ghost_frames = frames_for(sim, ghost.points[index])
            sim.set_pose(r.pose)
            title += f", ghost: {self.ghost}"
        times = playback_times(point.bite.curve.T)
        phases = [phase_at(point.bite, float(t)) for t in times]
        scoop = f"{point.bite.scoop_style} scoop" if point.bite.kind == "spoon" and point.bite.scoop_style else ""
        self.playback.load(title, frames, list(times), phases, scoop, ghost=ghost_frames, pose=pose_words(r.pose))
