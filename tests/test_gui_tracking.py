"""Tracking a clip from the page, through NiceGUI's simulated ``user``: the upload, the dialog, the job, its outcome.

The tracker is never run. The ``tracker`` fixture puts a stand-in at
``gui.tracking._track_clip`` (the only place the page reaches the tracker):
it reports five frames of progress, raises ``Cancelled`` when its cancel
event is set, and returns the synthetic clip's landmarks
(``video_standins.standard_raw``). It can be held after its fifth frame
(``release``) so a test sees the job running. The fitting is the real one
(``gui.tracking._fit``); ``held_fit`` holds it, still real, until released.
A clip is uploaded as ``tests/test_gui_scene.py`` uploads a file.

The last test, marked ``gpu`` (left out unless ``-m gpu`` names it), tracks
the real test clip through the page with the real tracker: it needs the
video extra, the models (``EASYBITE_MODELS_DIR``) and the clip, which is
not in the repository (it is looked for in ``external/motion-spike/videos``), as ``tests/test_video_backend.py``'s last
test does.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from nicegui import background_tasks, ui
from nicegui.elements.upload_files import SmallFileUpload
from nicegui.testing.user_simulation import user_simulation

from conftest import (TEST_CLIP_LANDMARKS, button, choose, click, downloaded_names, open_track_file, runs,  # noqa: F401
                      set_number, table)
from easybite.gui import app as gui_app
from easybite.gui import tracking, videopanel
from easybite.gui.state import GuiState, run_pose
from easybite.gui.tracking import FITTING, TRACKING_CANCELLED, TRACKING_FAILED, TRACKING_IN_PROGRESS
from easybite.gui.video import CLIP_TYPES, safe_name
from easybite.gui.videopanel import (BADGE, CANCEL_TRACKING, CLIP_FILE_UPLOAD, CLIP_TOO_LARGE, DOWNLOAD_LANDMARKS,
                                     DOWNLOAD_TRACK, HEIGHT_FIRST, TRACK, TRACK_ARMS, TRACK_DIALOG, TRACK_END,
                                     TRACK_HEIGHT, TRACK_START)
from easybite.person import Person, body_dims
from easybite.values import ConfigError, load_defaults, number
from easybite.video import backend
from easybite.video.backend import NEEDS_EXTRA, Cancelled
from easybite.video.bite import NO_BITE
from easybite.video.io import read_landmarks, read_track, write_landmarks
from easybite.video.report import row_cells, tracked_rows
from easybite.video.run import tracked_prepared
from easybite.video.search import search as tracked_search
from video_fixtures import synthetic_track_file  # noqa: F401  (a fixture)
from video_standins import parts_of_resting_arm, standard_raw, standard_sim

ROOT = Path(__file__).resolve().parents[1]
TEST_CLIP = ROOT / "external" / "motion-spike" / "videos" / "Eating-test.mp4"
MISSING = ("The tracker's files are missing from /nowhere/models: sam-3d-body-dinov3/model.ckpt. "
           "Run 'easybite track-setup'.")


class StandInTracker:
    """A stand-in for ``tracking._track_clip``: five frames of progress, then (once released) ``raw()``."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.release = threading.Event()        # cleared by a test that wants the job held after the fifth frame
        self.release.set()
        self.waiting = threading.Event()        # set once the fifth frame is reported
        self.raw = standard_raw

    def __call__(self, clip, sample_fps, start_s, end_s, progress, cancel):
        self.calls.append({"clip": clip, "existed": clip.is_file(), "sample_fps": sample_fps, "start_s": start_s,
                           "end_s": end_s})
        for i in range(1, 6):
            if cancel.is_set():
                raise Cancelled()
            progress(i, 5, f"Tracking frame {i} of 5")
        self.waiting.set()
        while not self.release.wait(0.02):
            if cancel.is_set():
                raise Cancelled()
        if cancel.is_set():
            raise Cancelled()
        return self.raw()


@pytest.fixture
def tracker(monkeypatch) -> StandInTracker:
    stand_in = StandInTracker()
    monkeypatch.setattr(tracking, "_track_clip", stand_in)
    monkeypatch.setattr(backend, "extra_installed", lambda: True)
    yield stand_in
    stand_in.release.set()


@pytest.fixture
def held_fit(monkeypatch) -> threading.Event:
    """The real fitting, held until the returned event is set."""
    release = threading.Event()
    real = tracking._fit

    def held(raw, height_cm, arm):
        release.wait(60)
        return real(raw, height_cm, arm)

    monkeypatch.setattr(tracking, "_fit", held)
    yield release
    release.set()


@pytest.fixture
def pages(monkeypatch) -> list:
    """The pages opened in the test, in order."""
    opened = []

    class Recording(gui_app._Page):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(gui_app, "_Page", Recording)
    return opened


async def until(condition, timeout: float = 60.0, what: str = "the condition") -> None:
    """Let the page run until ``condition()`` holds, and then until each open page has drawn it."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"{what} did not happen within {timeout:g} s"
        await asyncio.sleep(0.05)
    await asyncio.sleep(2 * gui_app.POLL_S)                 # each page draws it at its next look


def server() -> tracking.Tracking:
    assert gui_app._tracking is not None
    return gui_app._tracking


def job() -> tracking.TrackJob:
    return server().state


def ended() -> bool:
    return not job().running


def clip_upload(user) -> ui.upload:
    (upload,) = user.find(kind=ui.upload, marker=CLIP_FILE_UPLOAD).elements
    return upload


def dialog(user) -> ui.dialog:
    (found,) = user.find(kind=ui.dialog, marker=TRACK_DIALOG).elements
    return found


async def upload_clip(user, name: str = "dinner.mp4", data: bytes = b"not a real clip") -> None:
    """Upload ``data`` as the clip ``name``, as the browser does, and wait until it is handled."""
    upload = clip_upload(user)
    before = set(background_tasks.running_tasks)
    with user:
        await upload.handle_uploads([SmallFileUpload(name, "video/mp4", data)])
    await asyncio.gather(*(background_tasks.running_tasks - before))


async def track(user, height=170, arm: str | None = None, start=None, end=None) -> None:
    """Type into the dialog and press "Track"."""
    set_number(user, TRACK_HEIGHT, height)
    if arm is not None:
        choose(user, TRACK_ARMS[arm])
    if start is not None:
        set_number(user, TRACK_START, start)
    if end is not None:
        set_number(user, TRACK_END, end)
    click(user, TRACK)


def files_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file())


# --- the basic cases ------------------------------------------------------------------------------------

async def test_without_the_extra_the_notice_gives_the_two_commands_and_a_track_file_still_opens(
        user, monkeypatch, synthetic_track_file):
    monkeypatch.setattr(backend, "extra_installed", lambda: False)
    await user.open("/")
    await user.should_see(NEEDS_EXTRA)
    assert not clip_upload(user).enabled
    await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)


async def test_a_clip_is_tracked_fitted_and_opened(user, tracker, held_fit, pages, downloaded_names, tmp_path):
    tracker.release.clear()
    await user.open("/")
    assert clip_upload(user).enabled
    await user.should_not_see(NEEDS_EXTRA)
    await upload_clip(user, "dinner.mp4")
    assert dialog(user).value
    await track(user, 170, "right")
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await user.should_see("Tracking frame 5 of 5")
    assert button(user, CANCEL_TRACKING).visible
    (call,) = tracker.calls
    clip = call["clip"]
    assert call["existed"] and clip.name == "dinner.mp4" and clip.read_bytes() == b"not a real clip"
    assert not dialog(user).value
    tracker.release.set()
    await until(lambda: job().stage == "fitting", what="the fitting")
    await user.should_see(FITTING)
    await user.should_not_see(CANCEL_TRACKING)      # the fitting cannot be cancelled
    assert not clip.exists()                        # deleted once its landmarks were written
    held_fit.set()
    await until(ended, what="the end of the job")
    await user.should_see(BADGE)
    await user.should_see("dinner.track.json")
    (page,) = pages
    track_path, landmarks_path = job().track_path, job().landmarks_path
    assert page.video.setup.track_path == track_path and track_path.name == "dinner.track.json"
    assert landmarks_path.name == "dinner.landmarks.json" and landmarks_path.parent == track_path.parent
    assert track_path.parent.parent == server().folder and job().serial == 1 and job().message == ""
    assert read_track(track_path).height_cm == 170 and read_track(track_path).arm == "right"
    await user.should_see(DOWNLOAD_LANDMARKS)
    click(user, DOWNLOAD_TRACK)
    saved = tmp_path / "downloaded.json"
    saved.write_bytes((await user.download.next(timeout=30)).content)
    assert downloaded_names == ["dinner.track.json"]
    assert saved.read_bytes() == track_path.read_bytes()
    read_track(saved)


async def test_height_is_asked_for_with_the_clip(user, tracker):
    await user.open("/"); await upload_clip(user)
    click(user, TRACK)
    await user.should_see(HEIGHT_FIRST)
    await asyncio.sleep(2 * gui_app.POLL_S)
    assert tracker.calls == [] and not job().running and server().version == 0
    assert dialog(user).value


async def test_start_and_end_reach_the_tracker(user, tracker):
    await user.open("/"); await upload_clip(user)
    await track(user, 170, start=1.0, end=4.0)
    await until(lambda: tracker.calls, what="the stand-in's call")
    (call,) = tracker.calls
    assert call["start_s"] == 1.0 and call["end_s"] == 4.0
    assert call["sample_fps"] == number(load_defaults(), "video", "sample_fps")
    await until(ended, what="the end of the job")


async def test_a_file_of_another_type_or_over_the_limit_is_refused(user, monkeypatch):
    await user.open("/")
    with pytest.raises(ConfigError) as wrong_type:
        safe_name("notes.txt", CLIP_TYPES, "clip")
    await upload_clip(user, "notes.txt", b"some notes")
    await user.should_see(str(wrong_type.value))
    assert not dialog(user).value
    monkeypatch.setattr(videopanel, "MAX_CLIP_BYTES", 10)
    await upload_clip(user, "dinner.mp4", b"x" * 11)
    await user.should_see(CLIP_TOO_LARGE)
    assert not dialog(user).value
    assert files_in(server().folder) == []


async def test_cancel_stops_the_tracking_and_deletes_the_clip(user, tracker):
    tracker.release.clear()
    await user.open("/"); await upload_clip(user); await track(user)
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await user.should_see(CANCEL_TRACKING)
    click(user, CANCEL_TRACKING)
    await until(ended, what="the end of the job")
    await user.should_see(TRACKING_CANCELLED)
    await user.should_not_see(BADGE)
    await user.should_not_see(DOWNLOAD_LANDMARKS)
    assert not tracker.calls[0]["clip"].exists()
    assert job().landmarks_path is None and job().track_path is None and job().serial == 0
    assert files_in(server().folder) == []


async def test_a_refusal_after_tracking_keeps_the_landmarks(user, tracker, monkeypatch, downloaded_names, tmp_path):
    resting = parts_of_resting_arm(standard_sim())[1]
    tracker.raw = lambda: resting
    await user.open("/"); await upload_clip(user); await track(user)
    await until(ended, what="the end of the job")
    assert job().message == NO_BITE and job().track_path is None and job().serial == 0
    await user.should_see(NO_BITE)
    await user.should_not_see(BADGE)
    assert not tracker.calls[0]["clip"].exists()
    click(user, DOWNLOAD_LANDMARKS)
    saved = tmp_path / "downloaded.landmarks.json"
    saved.write_bytes((await user.download.next(timeout=30)).content)
    assert downloaded_names == ["dinner.landmarks.json"]
    assert len(read_landmarks(saved).times_s) == len(resting.times_s)


async def test_missing_tracker_files_are_a_sentence_not_a_crash(user, monkeypatch, synthetic_track_file):
    class Unready:
        """A tracker whose files are missing, as ``Sam3dBackend.check_ready`` says it; never asked to track."""

        def __init__(self) -> None:
            self.checked: list[Path] = []

        def check_ready(self, models_dir):
            self.checked.append(models_dir)
            raise ConfigError(MISSING)

        def track_video(self, *args, **kwargs):
            raise AssertionError("the tracker was asked to track without its files")

    unready = Unready()
    monkeypatch.setattr(backend, "get_backend", lambda *args, **kwargs: unready)
    monkeypatch.setattr(backend, "extra_installed", lambda: True)
    await user.open("/"); await upload_clip(user); await track(user)
    await until(ended, what="the end of the job")
    assert job().message == MISSING and unready.checked == [backend.models_dir()]
    await user.should_see(MISSING)
    assert files_in(server().folder) == []                 # the clip is deleted on this path too
    assert clip_upload(user).enabled
    await open_track_file(user, synthetic_track_file)        # the page stays usable
    await user.should_see(BADGE)


async def test_a_landmarks_file_is_fitted_without_the_tracker(user, tmp_path, monkeypatch, held_fit, pages):
    def no_tracker(*args, **kwargs):
        raise AssertionError("a landmarks file was given to the tracker")

    monkeypatch.setattr(tracking, "_track_clip", no_tracker)
    landmarks = tmp_path / "dinner.landmarks.json"
    write_landmarks(landmarks, standard_raw())
    await user.open("/"); await open_track_file(user, landmarks)
    assert dialog(user).value
    await user.should_see("dinner.landmarks.json")
    await user.should_not_see(BADGE)
    await track(user, 170, "right")
    assert job().running and job().stage == "fitting"
    await user.should_see(FITTING)
    await user.should_not_see(CANCEL_TRACKING)
    held_fit.set()
    await until(ended, what="the end of the job")
    await user.should_see(BADGE)
    await user.should_see("dinner.track.json")
    (page,) = pages
    assert page.video.setup.track_path.name == "dinner.track.json"
    assert job().landmarks_path is None                      # the tracker did not run
    await user.should_not_see(DOWNLOAD_LANDMARKS)


async def test_one_clip_at_a_time(user, tracker):
    tracker.release.clear()
    await user.open("/"); await upload_clip(user); await track(user)
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await upload_clip(user, "lunch.mp4"); await track(user)
    await user.should_see(TRACKING_IN_PROGRESS)
    assert dialog(user).value and len(tracker.calls) == 1
    landmarks = Path(server().new_folder()) / "lunch.landmarks.json"
    write_landmarks(landmarks, standard_raw())
    assert server().start_landmarks(landmarks, 170.0, "right", None, None) == (False, TRACKING_IN_PROGRESS)
    tracker.release.set()
    await until(ended, what="the end of the job")


async def test_a_page_opened_during_tracking_shows_it_and_opens_its_track(user, tracker, pages):
    tracker.release.clear()
    await user.open("/"); await upload_clip(user); await track(user)
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await user.open("/")                                    # a second page
    await user.should_see("Tracking frame 5 of 5")
    await user.should_see(CANCEL_TRACKING)
    tracker.release.set()
    await until(ended, what="the end of the job")
    await user.should_see(BADGE)
    await user.should_see("dinner.track.json")
    first, second = pages
    assert second.video.setup.track_path == job().track_path
    await until(lambda: first.video.active, what="the first page opening its track")
    await user.open("/")                                    # a page opened after the job finished
    await asyncio.sleep(2 * gui_app.POLL_S)
    await user.should_not_see(BADGE)
    assert not pages[2].video.active


async def test_a_page_with_a_track_loaded_keeps_its_own_when_another_finishes(user, tracker, synthetic_track_file,
                                                                             pages):
    tracker.release.clear()
    await user.open("/"); await upload_clip(user); await track(user)
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    tracker.release.set()
    await until(ended, what="the end of the job")
    first, second = pages
    await until(lambda: first.video.active, what="the page that started the job opening its track")
    assert first.video.setup.track_path == job().track_path
    await asyncio.sleep(2 * gui_app.POLL_S)
    assert second.video.setup.track_path.name == "synthetic-track.json"
    await user.should_see("synthetic-track.json")


async def test_the_page_that_started_a_job_opens_its_track_over_its_own(user, tracker, synthetic_track_file, pages):
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    await upload_clip(user); await track(user)
    await until(ended, what="the end of the job")
    (page,) = pages
    await until(lambda: page.video.setup.track_path == job().track_path, what="the job's track opening")
    await user.should_see("dinner.track.json")


async def test_a_clip_left_without_tracking_is_deleted(user, tracker):
    await user.open("/"); await upload_clip(user)
    (clip,) = files_in(server().folder)
    with user:
        dialog(user).value = False                          # the dialog closed without "Track"
    assert not clip.exists() and tracker.calls == []


async def test_stopping_the_server_cancels_the_tracking_and_removes_its_folder(tracker, request):
    tracker.release.clear()
    main_file = request.config.inipath.parent / request.config.getini("main_file")
    async with user_simulation(main_file=main_file) as user:
        await user.open("/"); await upload_clip(user); await track(user)
        await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
        running = server()
        folder, clip = running.folder, tracker.calls[0]["clip"]
        assert folder.is_dir() and clip.is_file()
    assert running._idle.is_set()
    assert not folder.exists()


def test_the_tracker_is_asked_for_only_in_track_clip(monkeypatch, tmp_path):
    class Ready:
        name = "stand-in"

        def __init__(self) -> None:
            self.asked: list[tuple] = []

        def check_ready(self, models_dir):
            self.asked.append(("check_ready", models_dir))

        def track_video(self, video_path, *, sample_fps, start_s, end_s, progress=None, cancel=None):
            self.asked.append(("track_video", video_path, sample_fps, start_s, end_s, progress, cancel))
            return "landmarks"

    ready = Ready()
    monkeypatch.setattr(backend, "get_backend", lambda *args, **kwargs: ready)
    clip, cancel = tmp_path / "dinner.mp4", threading.Event()
    assert tracking._track_clip(clip, 30.0, 1.0, None, print, cancel) == "landmarks"
    assert ready.asked == [("check_ready", backend.models_dir()), ("track_video", clip, 30.0, 1.0, None, print, cancel)]


def test_the_interface_imports_no_tracker():
    out = subprocess.run([sys.executable, "-c", "import sys, easybite.gui.app; "
                          "print([m for m in ('torch','cv2','rtmlib','onnxruntime') if m in sys.modules])"],
                         capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


# --- regressions -----------------------------------------------------------------------------------------

async def test_a_clip_left_in_the_dialog_is_deleted_with_its_page(user, tracker):
    await user.open("/"); await upload_clip(user)
    (clip,) = files_in(server().folder)
    assert dialog(user).value                               # "Track" not pressed
    first = user.client
    await user.open("/")                                    # another page, so the first one can go
    first.delete()                                          # as NiceGUI deletes a page whose browser has gone for good
    assert not clip.exists() and tracker.calls == []


class _FailingUpload(SmallFileUpload):
    """An upload whose ``save`` writes a few bytes and then fails, as a full disk makes it."""

    async def save(self, path) -> None:
        Path(path).write_bytes(self._data[:4])
        raise OSError(28, "No space left on device", str(path))


async def test_a_clip_whose_save_fails_is_deleted_and_the_dialog_says_why(user, tracker):
    await user.open("/")
    upload = clip_upload(user)
    before = set(background_tasks.running_tasks)
    with user:
        await upload.handle_uploads([_FailingUpload("dinner.mp4", "video/mp4", b"not a real clip")])
    await asyncio.gather(*(background_tasks.running_tasks - before))
    assert files_in(server().folder) == []                  # the part written is not kept
    assert dialog(user).value
    sentence = "The clip could not be saved: [Errno 28] No space left on device: 'dinner.mp4'"
    await user.should_see(sentence)
    assert not any(str(server().folder) in label.text for label in user.find(kind=ui.label).elements)
    await track(user)                                       # there is no clip to track
    await asyncio.sleep(2 * gui_app.POLL_S)
    assert tracker.calls == [] and not job().running and server().version == 0


async def test_an_unexpected_failure_names_the_file_not_the_servers_folder(user, tracker):
    def no_space():
        clip = tracker.calls[0]["clip"]
        (job_folder,) = [d for d in server().folder.iterdir() if d != clip.parent]
        raise OSError(28, "No space left on device", str(job_folder / "dinner.landmarks.json"))

    tracker.raw = no_space
    await user.open("/"); await upload_clip(user); await track(user)
    await until(ended, what="the end of the job")
    message = job().message
    no_space = "OSError: [Errno 28] No space left on device: 'dinner.landmarks.json'"
    assert message == TRACKING_FAILED.format(error=no_space)
    assert str(server().folder) not in message
    await user.should_see(message)
    assert job().track_path is None and files_in(server().folder) == []


@pytest.mark.parametrize("height", [0, -170, 1000])
async def test_a_height_the_program_refuses_starts_nothing(user, tracker, tmp_path, height):
    with pytest.raises(ConfigError) as refused:
        body_dims(Person(height_cm=float(height)), load_defaults())
    await user.open("/"); await upload_clip(user)
    await track(user, height)
    await user.should_see(str(refused.value))
    assert dialog(user).value
    landmarks = tmp_path / "dinner.landmarks.json"          # a landmarks file's height is checked as a clip's
    write_landmarks(landmarks, standard_raw())
    await open_track_file(user, landmarks)
    await track(user, height)
    await user.should_see(str(refused.value))
    await asyncio.sleep(2 * gui_app.POLL_S)
    assert tracker.calls == [] and not job().running and server().version == 0
    assert dialog(user).value


async def test_a_page_opens_the_track_of_its_own_job_only(user, tracker, synthetic_track_file, pages):
    # Page A's job ends without a track and page B starts one before A looks again: when B's job ends with a track,
    # A keeps the track it has loaded, and B opens its own.
    resting = parts_of_resting_arm(standard_sim())[1]
    tracker.raw = lambda: resting                           # A's job is refused once its landmarks are fitted
    tracker.release.clear()
    await user.open("/"); await open_track_file(user, synthetic_track_file)
    await user.should_see(BADGE)
    await upload_clip(user); await track(user)
    await until(tracker.waiting.is_set, what="the stand-in's fifth frame")
    await user.open("/")                                    # page B
    first, second = pages
    landmarks = Path(server().new_folder()) / "lunch.landmarks.json"
    write_landmarks(landmarks, standard_raw())
    running, real_finish, started = server(), server()._finish, []

    def finish_then_start(track_path, message):            # B starts in the same step as A's job ends
        real_finish(track_path, message)
        running._finish = real_finish
        with user:
            started.append(second.video.fit_landmarks(landmarks, 170.0, "right", None, None))

    running._finish = finish_then_start
    tracker.release.set()
    await until(lambda: started and ended(), what="the end of B's job")
    assert started == [(True, "")] and job().track_path is not None and job().track_path.name == "lunch.track.json"
    await until(lambda: second.video.active, what="page B opening its track")
    await asyncio.sleep(2 * gui_app.POLL_S)
    assert first.video.setup.track_path.name == "synthetic-track.json"
    assert second.video.setup.track_path == job().track_path


# --- the test clip, on the GPU -----------------------------------------------------------------------------

@pytest.mark.gpu
async def test_the_test_clip_tracked_through_the_page(user, pages):    # needs the video extra, the models and the clip
    pytest.importorskip("cv2")
    assert TEST_CLIP.is_file(), f"the test clip is not in {TEST_CLIP.parent}"
    await user.open("/")
    assert clip_upload(user).enabled
    await upload_clip(user, TEST_CLIP.name, TEST_CLIP.read_bytes())
    (clip,) = files_in(server().folder)                     # the page works on an uploaded copy, never on the clip
    assert clip.name == TEST_CLIP.name and clip.read_bytes() == TEST_CLIP.read_bytes()
    await track(user, 115, "right")
    await until(ended, timeout=900, what="the end of the tracking")
    assert job().message == "" and job().track_path.name == "Eating-test.track.json"
    await user.should_see(BADGE)
    assert not clip.exists()
    (page,) = pages
    assert page.video.setup.track_path == job().track_path
    # The tracker's landmarks agree with the committed ones as closely as tests/test_video_backend.py demands.
    raw, fixture = page.video.setup.track.raw, read_landmarks(TEST_CLIP_LANDMARKS)
    assert raw.detected.all() and len(raw.times_s) == len(fixture.times_s)
    distance = np.concatenate([np.linalg.norm(raw.joints[name] - fixture.joints[name], axis=-1)
                               for name in fixture.joints])
    assert np.median(distance) <= 0.002
    assert raw.stature_m == pytest.approx(fixture.stature_m, abs=0.001)
    kept = read_landmarks(job().landmarks_path)
    assert np.array_equal(kept.times_s, raw.times_s) and np.array_equal(kept.joints["mouth"], raw.joints["mouth"])
    # A search from the page lists what `easybite search --track` lists for that track file (with the typed pose).
    click(user, "Search for best poses")
    await until(lambda: not runs().state.running, timeout=300, what="the end of the search")
    theirs = tracked_prepared(read_track(job().track_path), utensil="spoon", hand_posture="clip", overrides=(),
                              check_hand=True, mouth_time_s=None, load_time_s=None)
    expected = [row_cells(label, r)
                for label, r in tracked_rows(tracked_search(theirs, baseline=run_pose(GuiState().pose)))]
    shown = table(user).rows
    assert [row["label"] for row in shown] == [cells["pose"] for cells in expected]
    assert [{key: row[key] for key in cells} for row, cells in zip(shown, expected)] == expected
