"""The tracker's backend: frames read as displayed, the camera's movement, following the person, and the test clip.

Everything here needs the video extra (OpenCV). The clips are written with ffmpeg. The tracker itself is a
stand-in in every test but the last, which is marked ``gpu``: it tracks the test clip with SAM 3D Body and needs
the models (``EASYBITE_MODELS_DIR``) and the clip in ``external/motion-spike/videos``.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")                    # this file runs only with the extra

from easybite.cli import main  # noqa: E402
from easybite.values import ConfigError  # noqa: E402
from easybite.video import backend, sam3d  # noqa: E402
from easybite.video.frames import camera_drift, read_frames  # noqa: E402
from easybite.video.io import read_landmarks, read_track  # noqa: E402
from easybite.video.mhr import MHR_JOINT_COUNT  # noqa: E402
from easybite.video.sam3d import Sam3dBackend, choose_box  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "external" / "motion-spike" / "videos" / "Eating-test.mp4"
FIXTURE = ROOT / "tests" / "data" / "video" / "eating_test_landmarks.json"
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="writing a test clip needs ffmpeg")


def write_clip(tmp_path: Path, width: int = 64, height: int = 36, seconds: float = 1.0, fps: int = 30,
               rotate_flag: int | None = None, name: str = "clip.mp4") -> Path:
    """A clip of dark frames with a bright top-left corner; ``rotate_flag`` turns it clockwise for display.

    ``rotate_flag=90`` is the phone's "rotate 90" tag: the frames are stored as written and shown turned a
    quarter clockwise (ffmpeg's ``-display_rotation`` counts counter-clockwise, hence the minus).
    """
    frame = np.full((height, width, 3), 20, np.uint8)
    frame[:8, :8] = 255
    count = int(round(seconds * fps))
    path = tmp_path / name
    rotation = [] if rotate_flag is None else ["-display_rotation", str(-rotate_flag)]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                    "-r", str(fps), *rotation, "-i", "-", "-c:v", "mpeg4", "-q:v", "2", str(path)],
                   input=np.stack([frame] * count).tobytes(), check=True)
    return path


def textured_image(height: int = 360, width: int = 640, seed: int = 0) -> np.ndarray:
    """A grey image with blotches of every size, the same for each seed: corners for the tracker of points to hold."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), np.float32)
    for size in (4, 16, 64):
        noise = rng.normal(size=(height // size + 1, width // size + 1)).astype(np.float32)
        image += cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    image = (image - image.min()) / (image.max() - image.min()) * 255
    return image.astype(np.uint8)


def rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    """``image`` turned about its centre, as a camera rolled by ``degrees`` sees it."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(degrees), 1.0)
    return cv2.warpAffine(image, m, (w, h), borderMode=cv2.BORDER_REFLECT)


# --- frames ------------------------------------------------------------------------------------------------

@needs_ffmpeg
def test_frames_come_as_displayed(tmp_path):        # Review Focus 5
    path = write_clip(tmp_path, width=64, height=36, rotate_flag=90)
    _, frame = next(read_frames(path, 30.0, None, None))
    assert frame.shape[:2] == (64, 36) and frame[:8, -8:].mean() > 200   # the corner is now top-right


@needs_ffmpeg
def test_frames_are_trimmed_and_thinned(tmp_path):
    times = [t for t, _ in read_frames(write_clip(tmp_path, seconds=2, fps=30), 10.0, 0.5, 1.5)]
    assert times[0] == pytest.approx(0.5, abs=0.04) and len(times) == pytest.approx(10, abs=1)


@needs_ffmpeg
def test_every_frame_is_read_when_the_rate_asked_is_the_clips_or_more(tmp_path):
    times = [t for t, _ in read_frames(write_clip(tmp_path, seconds=1, fps=30), 60.0, None, None)]
    assert len(times) == 30 and times == pytest.approx([i / 30 for i in range(30)])


def test_a_file_that_is_not_a_clip_is_refused(tmp_path):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video", encoding="utf-8")
    with pytest.raises(ConfigError, match="notes.mp4"):
        next(read_frames(path, 30.0, None, None))


def test_a_clip_whose_frame_rate_cannot_be_read_is_refused(tmp_path, monkeypatch):
    class NoRate:
        """A clip that opens but says nothing of its frame rate."""

        def __init__(self, *args):
            pass

        def isOpened(self):
            return True

        def set(self, *args):
            return True

        def get(self, prop):
            return 0.0

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", NoRate)
    with pytest.raises(ConfigError, match="frame rate") as e:
        next(read_frames(tmp_path / "clip.mp4", 30.0, None, None))
    assert str(e.value).count(".") <= 2 and "clip.mp4" in str(e.value)


# --- camera movement ---------------------------------------------------------------------------------------

def test_a_still_camera_does_not_drift():
    frames = [textured_image()] * 10
    assert max(camera_drift(frames, [None] * 10).values()) < 0.2


def test_a_rolled_camera_is_measured():
    frames = [rotate(textured_image(), d) for d in np.linspace(0, 6, 13)]
    assert camera_drift(frames, [None] * 13)["roll"] == pytest.approx(6.0, abs=1.0)


def test_a_panned_camera_is_measured():
    # The scene slides 20 px left a frame for 10 frames, at a focal length of 0.72 x 360 px: each frame's turn
    # is atan(20 / 259.2), and the turns add up.
    image = textured_image(360, 900)
    frames = [image[:, 20 * k:20 * k + 640] for k in range(11)]
    drift = camera_drift(frames, [None] * 11)
    assert drift["pan"] == pytest.approx(10 * np.degrees(np.arctan(20 / (0.72 * 360))), abs=1.0)
    assert drift["roll"] < 0.5 and drift["tilt"] < 0.5


def test_a_cut_to_another_shot_is_not_a_turn():
    frames = [textured_image()] * 3 + [textured_image(seed=1)] * 3
    assert max(camera_drift(frames, [None] * 6).values()) < 0.2


def test_the_person_s_box_is_left_out_of_the_camera_s_movement():
    # Inside the box the picture turns; outside it stands still: the camera did not move.
    still = textured_image()
    box = np.array([200.0, 60.0, 440.0, 300.0])
    frames = []
    for d in np.linspace(0, 20, 11):
        frame = still.copy()
        frame[60:300, 200:440] = rotate(still, d)[60:300, 200:440]
        frames.append(frame)
    assert max(camera_drift(frames, [box] * 11).values()) < 0.5


# --- following the person ----------------------------------------------------------------------------------

def test_the_largest_box_is_taken_first_and_then_followed_by_its_centre():
    near_big = np.array([[0, 0, 100, 200], [300, 0, 340, 80]], float)
    first = choose_box(near_big, None)
    np.testing.assert_array_equal(first, near_big[0])
    # Someone larger walks in on the right; the box nearest the last centre (50, 100) is kept.
    later = np.array([[250, 0, 640, 360], [10, 5, 110, 205]], float)
    np.testing.assert_array_equal(choose_box(later, np.array([50.0, 100.0])), later[1])
    assert choose_box(np.zeros((0, 4)), np.array([50.0, 100.0])) is None


class StandInModel:
    """The tracker's model with nothing loaded: a person in the frames ``with_person`` (all when None)."""

    device = "a stand-in"

    def __init__(self, with_person=None):
        self.with_person, self.frames, self.closed = with_person, 0, False

    def detect(self, frame_bgr):
        index, self.frames = self.frames, self.frames + 1
        if self.with_person is not None and index not in self.with_person:
            return np.zeros((0, 4))
        h, w = frame_bgr.shape[:2]
        return np.array([[w * 0.25, h * 0.1, w * 0.75, h * 0.9]])

    def estimate(self, frame_rgb, box):
        joints = np.zeros((MHR_JOINT_COUNT, 3), np.float32)
        joints[:, 1] = np.linspace(-1.0, 0.0, MHR_JOINT_COUNT)
        return joints, np.zeros(45, np.float32), np.zeros(28, np.float32)

    def stature(self, shape, scale):
        return 1.62

    def reset_peak(self):
        pass

    def peak_gib(self):
        return 0.5

    def close(self):
        self.closed = True


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A complete models folder of empty files, and the backend's model replaced by a stand-in."""
    from easybite.video import setup
    folder = tmp_path / "models"
    for name in setup.required_files("dinov3"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"")
    monkeypatch.setenv("EASYBITE_MODELS_DIR", str(folder))
    model = StandInModel()
    monkeypatch.setattr("easybite.video.sam3d._load_model", lambda folder, backbone: model)
    return model


@needs_ffmpeg
def test_the_backend_tracks_a_clip_with_the_stand_in(tmp_path, models):
    clip = write_clip(tmp_path, width=96, height=160, seconds=1, name="Lunch at home.mp4")
    said = []
    raw = Sam3dBackend().track_video(clip, sample_fps=30.0, start_s=None, end_s=None,
                                     progress=lambda done, total, words: said.append((done, total, words)))
    assert len(raw.times_s) == 30 and raw.detected.all() and raw.stature_m == 1.62
    assert raw.metadata["filename"] == "Lunch at home.mp4" and raw.metadata["coverage"] == 1.0
    assert raw.metadata["backend"] == "sam3d_body" and raw.metadata["backbone"] == "dinov3"
    assert raw.metadata["sample_fps"] == 30.0 and raw.metadata["source_fps"] == pytest.approx(30.0)
    assert raw.metadata["duration_s"] == pytest.approx(1.0) and raw.metadata["device"] == "a stand-in"
    assert set(raw.camera_drift_deg) == {"roll", "tilt", "pan"}
    assert said[0] == (1, 30, "Tracking frame 1 of 30") and (30, 30, "Tracking frame 30 of 30") in said
    assert "0.50 GiB" in said[-1][2] and "allocated tensors only" in said[-1][2]
    assert models.closed and str(tmp_path) not in repr(raw.metadata)


@needs_ffmpeg
def test_frames_without_a_person_are_not_detected(tmp_path, models):
    models.with_person = set(range(5, 30))
    raw = Sam3dBackend().track_video(write_clip(tmp_path), sample_fps=30.0, start_s=None, end_s=None)
    assert not raw.detected[:5].any() and raw.detected[5:].all()
    assert np.isnan(raw.joints["head"][:5]).all() and raw.metadata["coverage"] == pytest.approx(25 / 30)


@needs_ffmpeg
def test_a_clip_with_nobody_in_it_is_refused(tmp_path, models):
    models.with_person = set()
    with pytest.raises(ConfigError, match="clip.mp4") as e:
        Sam3dBackend().track_video(write_clip(tmp_path), sample_fps=30.0, start_s=None, end_s=None)
    assert "person" in str(e.value) and models.closed


@needs_ffmpeg
def test_a_part_with_no_frames_is_refused(tmp_path, models):
    with pytest.raises(ConfigError, match="no frames"):
        Sam3dBackend().track_video(write_clip(tmp_path), sample_fps=30.0, start_s=5.0, end_s=6.0)


@needs_ffmpeg
def test_tracking_stops_when_cancelled(tmp_path, models):
    cancel = threading.Event()

    def progress(done, total, words):
        if done == 3:
            cancel.set()

    with pytest.raises(backend.Cancelled):
        Sam3dBackend().track_video(write_clip(tmp_path), sample_fps=30.0, start_s=None, end_s=None,
                                   progress=progress, cancel=cancel)
    assert models.closed and models.frames == 3


def test_get_backend_gives_the_sam3d_backend():
    tracker = backend.get_backend("sam3d_body", "dinov3")
    assert isinstance(tracker, sam3d.Sam3dBackend) and tracker.name == "sam3d_body"


# --- the test clip, on the GPU -----------------------------------------------------------------------------

@pytest.mark.gpu
def test_the_test_clip_end_to_end(tmp_path):         # needs the models and external/motion-spike/videos/Eating-test.mp4
    assert main(["track", str(CLIP), "--height", "115", "--out", str(tmp_path / "t.json")]) == 0
    t = read_track(tmp_path / "t.json")
    assert t.raw.metadata["coverage"] == 1.0 and t.raw.camera_drift_deg is not None
    # The tracker's landmarks are kept beside the track, written before the fit (the final review's I10).
    kept = read_landmarks(tmp_path / "t.landmarks.json")
    assert np.array_equal(kept.times_s, t.raw.times_s) and np.array_equal(kept.joints["mouth"], t.raw.joints["mouth"])
    # The package's tracker gives the landmarks that Task 1's gate verified against the motion spike.
    fixture = read_landmarks(FIXTURE)
    assert t.raw.detected.all() and len(t.raw.times_s) == len(fixture.times_s)
    distance = np.concatenate([np.linalg.norm(t.raw.joints[name] - fixture.joints[name], axis=-1)
                               for name in fixture.joints])
    assert np.median(distance) <= 0.002
    assert t.raw.stature_m == pytest.approx(fixture.stature_m, abs=0.001)
    assert main(["search", "--track", str(tmp_path / "t.json"), "--out", str(tmp_path / "s")]) == 0
