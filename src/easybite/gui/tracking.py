"""The server's tracking job: a clip or a landmarks file made into a track file, one at a time, in a thread.

``Tracking`` belongs to the server, as ``app.Runs`` does: a job is started
from any page and read by every page, so a page opened during tracking shows
its progress. The work is done in a thread (``run.io_bound``); it touches
nothing on the page, and its progress goes onto a queue that each page's
timer takes off (``drain``) on the event loop. ``state`` is only changed on
the event loop, and ``version`` goes up with every change.

A clip's job (``start_clip``) has two stages. In ``"tracking"`` the tracker
follows the person (``_track_clip``, the only place the tracker is reached:
``video.backend.get_backend`` imports its module when it is called, in the
job's thread, so the page never loads PyTorch); its landmarks are written
first (``<name>.landmarks.json``), so a refusal later loses nothing, and the
clip is deleted, whatever the outcome. In ``"fitting"`` the landmarks are
made into a track (``_fit``, as ``easybite track`` does) and written as
``<name>.track.json``. A landmarks file's job (``start_landmarks``) is the
fitting stage alone, with no tracker. Only the tracking stage can be
cancelled; the fitting runs to its end (seconds).

Every file of the server's jobs is kept in ``folder``, a temporary folder
with a fresh folder (``new_folder``) for each uploaded file and each job,
so a file keeps the user's own name and no job writes over another's. Clips,
landmarks and tracks are personal: ``stop`` removes the folder when the
server stops, after cancelling the job and waiting for it (and, should the
server not stop cleanly, it is removed when the process exits). A message
a job gives names each of these files by its name, never by the folder.

Each job started gets a number (``job``, read on the event loop right after
a start that succeeded, and kept in its ``TrackJob``): a page opens the
track of the job whose number it remembers, not of whichever job finished.
"""

from __future__ import annotations

import asyncio
import atexit
import queue
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from nicegui import background_tasks
from nicegui import run as threads

from easybite.gui.state import STOP_WAIT_S
from easybite.gui.video import VideoProgress, names_only
from easybite.values import ConfigError, load_defaults, number
from easybite.video import backend
from easybite.video.io import read_landmarks, write_landmarks, write_track
from easybite.video.track import frames_between, make_track
from easybite.video.types import RawTrack, Track

FITTING = "Fitting the movement"
TRACKING_CANCELLED = "Tracking was cancelled."
TRACKING_IN_PROGRESS = "A clip is already being tracked. Cancel it or wait."
TRACKING_FAILED = "Tracking failed: {error}"
_LANDMARKS_STEM = ".landmarks"          # dropped from a landmarks file's stem to name its track


@dataclass
class TrackJob:
    """The server's tracking job: its stage, progress and outcome, and the files it wrote."""

    running: bool = False
    stage: str = ""                         # "tracking" or "fitting" while running
    progress: tuple[int, int] = (0, 0)      # the tracker's steps done, of how many
    words: str = ""                         # what the job is doing, in words
    message: str = ""                       # why it ended without a track (a refusal, a cancel, a failure)
    name: str = ""                          # the name of the clip or landmarks file being made into a track
    track_path: Path | None = None
    landmarks_path: Path | None = None      # the tracker's landmarks, once written
    serial: int = 0                         # goes up each time a job finishes with a track
    job: int = 0                            # the job's number (``Tracking.job`` when it was started)


def _track_clip(clip: Path, sample_fps: float, start_s: float | None, end_s: float | None, progress,
                cancel: threading.Event) -> RawTrack:
    """The landmarks of the person in ``clip``, from the tracker; ``progress(done, total, words)`` as it goes.

    The tracker is asked for here and only here, in the job's thread. Its
    missing files are a ``ConfigError`` with its own sentence; a set
    ``cancel`` ends it with ``backend.Cancelled``.
    """
    tracker = backend.get_backend()
    tracker.check_ready(backend.models_dir())
    return tracker.track_video(clip, sample_fps=sample_fps, start_s=start_s, end_s=end_s, progress=progress,
                               cancel=cancel)


def _fit(raw: RawTrack, height_cm: float, arm: str) -> Track:
    """The track of ``raw`` for a person ``height_cm`` tall eating with ``arm``, as ``easybite track`` makes it."""
    return make_track(raw, height_cm, arm, load_defaults())


def _stem(path: Path) -> str:
    """The name a job's files are given: the file's stem, without a trailing ``.landmarks``."""
    return path.stem.removesuffix(_LANDMARKS_STEM)


def _fit_job(events: queue.Queue, cancel: threading.Event, raw: RawTrack, folder: Path, stem: str, height_cm: float,
             arm: str) -> Path:
    """The fitting stage, in the job's thread: the track of ``raw`` written into ``folder``; returns its path.

    It cannot be cancelled: ``cancel`` is not looked at.
    """
    events.put(("fitting",))
    path = folder / f"{stem}.track.json"
    write_track(path, _fit(raw, height_cm, arm))
    return path


def _clip_job(events: queue.Queue, cancel: threading.Event, clip: Path, folder: Path, height_cm: float, arm: str,
              start_s: float | None, end_s: float | None) -> Path:
    """A clip's whole job, in its thread: track, write the landmarks, delete the clip, fit; returns the track's path."""
    stem = _stem(clip)
    landmarks = folder / f"{stem}.landmarks.json"
    try:
        sample_fps = number(load_defaults(), "video", "sample_fps", least="positive")
        raw = _track_clip(clip, sample_fps, start_s, end_s,
                          lambda done, total, words: events.put(VideoProgress(done, total, words)), cancel)
        if cancel.is_set():                 # cancelled as the tracker finished: nothing is kept
            raise backend.Cancelled()
        write_landmarks(landmarks, raw)
    finally:
        clip.unlink(missing_ok=True)
    events.put(("landmarks", landmarks))
    return _fit_job(events, cancel, raw, folder, stem, height_cm, arm)


class Tracking:
    """The server's tracking: at most one job at a time, started from any page, read by every page."""

    def __init__(self) -> None:
        self.state = TrackJob()
        self.version = 0
        self.job = 0                            # the number of the last job started: it goes up with each
        self._folder: Path | None = None
        self._events: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._idle = threading.Event()          # set while no job's thread is running
        self._idle.set()

    @property
    def folder(self) -> Path:
        """The server's temporary folder for clips, landmarks and tracks, made when it is first needed."""
        if self._folder is None:
            self._folder = Path(tempfile.mkdtemp(prefix="easybite-video-"))
            atexit.register(shutil.rmtree, self._folder, ignore_errors=True)   # should the server not stop cleanly
        return self._folder

    def new_folder(self) -> Path:
        """A fresh folder inside ``folder``: for one uploaded file, or for one job's files."""
        return Path(tempfile.mkdtemp(dir=self.folder))

    def start_clip(self, clip: Path, height_cm: float, arm: str, start_s: float | None,
                   end_s: float | None) -> tuple[bool, str]:
        """Track ``clip`` from ``start_s`` to ``end_s`` and fit it for ``height_cm`` and ``arm``.

        ``(False, why)`` while a job is running; once started, ``job`` is its number.
        """
        if self.state.running:
            return False, TRACKING_IN_PROGRESS
        clip = Path(clip)
        self._begin(TrackJob(running=True, stage="tracking", words=f"Tracking {clip.name}", name=clip.name), clip,
                    _clip_job, clip, self.new_folder(), height_cm, arm, start_s, end_s)
        return True, ""

    def start_landmarks(self, path: Path, height_cm: float, arm: str, start_s: float | None,
                        end_s: float | None) -> tuple[bool, str]:
        """Fit the landmarks file at ``path`` from ``start_s`` to ``end_s`` for ``height_cm`` and ``arm``.

        The file is read, and its frames chosen, before the job starts: a
        refusal there is ``(False, why)``, the file named by its name. So is
        a job already running. Once started, ``job`` is its number.
        """
        if self.state.running:
            return False, TRACKING_IN_PROGRESS
        path = Path(path)
        try:
            raw = read_landmarks(path)
            if start_s is not None or end_s is not None:
                raw = frames_between(raw, start_s, end_s)
        except ConfigError as e:
            return False, self._named(str(e).replace(str(path), path.name))
        self._begin(TrackJob(running=True, stage="fitting", words=FITTING, name=path.name), path,
                    _fit_job, raw, self.new_folder(), _stem(path), height_cm, arm)
        return True, ""

    def _begin(self, job: TrackJob, source: Path, work, *args) -> None:
        self.job += 1
        job.serial, job.job = self.state.serial, self.job
        self.state = job
        self._events, self._cancel = queue.Queue(), threading.Event()
        self._idle.clear()
        self.version += 1
        background_tasks.create(self._work(source, work, self._events, self._cancel, *args), name="easybite tracking")

    def cancel(self) -> None:
        """Stop the tracking stage; its clip is deleted and nothing is kept. The fitting stage runs to its end."""
        self._cancel.set()

    async def stop(self) -> None:
        """Cancel the job, wait for it to end as ``Runs.stop`` waits, and remove ``folder`` (the server is stopping)."""
        self._cancel.set()
        deadline = time.monotonic() + STOP_WAIT_S
        while not self._idle.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)

    def _in_thread(self, work, *args):
        try:
            return work(*args)
        finally:
            self._idle.set()

    async def _work(self, source: Path, work, *args) -> None:
        try:
            try:
                path = await threads.io_bound(self._in_thread, work, *args)
            except backend.Cancelled:
                self._finish(None, TRACKING_CANCELLED)
            except ConfigError as e:
                self._finish(None, self._named(str(e).replace(str(source), source.name)))
            except Exception as e:  # noqa: BLE001 - shown on the page rather than lost in a background task
                self._finish(None, self._named(TRACKING_FAILED.format(error=f"{type(e).__name__}: {e}")))
            else:
                self._finish(path, "")
        except Exception as e:      # noqa: BLE001 - _finish itself failed: the job must still end
            self.state.running = False
            self.state.message = self._named(TRACKING_FAILED.format(error=f"{type(e).__name__}: {e}"))
            self.version += 1

    def _named(self, message: str) -> str:
        """``message`` naming each file of the server's folder by its name, and never the folder itself."""
        return message if self._folder is None else names_only(message, self._folder)

    def drain(self) -> None:
        """Take the job's news off the queue: the tracker's progress, its landmarks written, the fitting begun."""
        changed = False
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            changed = True
            if isinstance(event, VideoProgress):
                self.state.progress, self.state.words = (event.done, event.total), event.words
            elif event[0] == "landmarks":
                self.state.landmarks_path = event[1]
            elif event[0] == "fitting":
                self.state.stage, self.state.progress, self.state.words = "fitting", (0, 0), FITTING
        if changed:
            self.version += 1

    def _finish(self, track_path: Path | None, message: str) -> None:
        self.drain()
        state = self.state
        state.running, state.message = False, message
        if track_path is not None:
            state.track_path, state.serial = track_path, state.serial + 1
        self.version += 1
