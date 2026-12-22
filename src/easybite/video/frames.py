"""Reading a clip's frames as a viewer sees them, and how much the camera moved.

Spec 5.3 and 5.5. ``read_frames`` gives the frames of a clip with OpenCV,
turned by the file's rotation tag as a phone or a video player shows them,
each with its time from the clip's start: frame ``i`` is at ``i / fps``,
the clip's own frame rate. It reads every frame when the rate asked for is
the clip's or more, otherwise the frame nearest each step of ``1 /
sample_fps`` from the first frame kept. A clip that cannot be read, or whose
frame rate cannot be read, is refused: no rate is assumed.

``camera_drift`` is a rough measure of how far the camera turned during the
clip, and nothing is corrected with it. Between each frame and the next it
follows background points (corners found outside the person's box) with
pyramidal Lucas-Kanade optical flow, forward and back, and fits a rotation,
a uniform scale and a shift with RANSAC to the points that come back to
within ``_BACK_PX`` of where they started. The rotation is the camera's roll; the
shift of the frame's centre, over the focal length (``[video]
drift_focal_factor`` times the frame's height), gives its pan and tilt.
The turns are added up from frame to frame, and each axis's range over the
clip is reported, in degrees. A pair of frames with too few points to fit,
or in which fewer than ``_MIN_BACK`` of the points come back (a cut to
another shot, or a blur), adds nothing. The numbers below that tune the point tracker are those of
OpenCV's own examples, not settings.

OpenCV is imported inside the functions, so that importing this module
needs no video extra.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from easybite.values import ConfigError, load_defaults, number

# The point tracker: corners to find, their quality relative to the best and their spacing (px); the flow's
# window (px) and pyramid levels; how near its start a point tracked forward and back must end (px), and the
# least fraction of the points that must; RANSAC's reprojection limit (px); and the fewest points for a fit.
_CORNERS, _CORNER_QUALITY, _CORNER_SPACING = 300, 0.01, 7
_FLOW_WINDOW, _FLOW_LEVELS = 21, 3
_BACK_PX, _MIN_BACK = 1.0, 0.5
_RANSAC_PX = 2.0
_MIN_POINTS = 8


def _open(path: Path):
    """The clip at ``path`` opened with its rotation tag applied, and its frame rate; ``ConfigError`` if neither."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ConfigError(f"The clip {path.name} cannot be read as a video.")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ConfigError(f"The frame rate of the clip {path.name} cannot be read, so its frames cannot be timed.")
    return capture, fps


def _kept(fps: float, sample_fps: float, start_s: float | None, end_s: float | None):
    """Whether frame ``i`` is read: inside ``[start_s, end_s]``, and one per step of ``1 / sample_fps``."""
    first = max(0, math.ceil((start_s or 0.0) * fps - 1e-9))
    ratio = fps / sample_fps

    def keep(i: int) -> bool:
        if i < first or (end_s is not None and i / fps > end_s + 1e-9):
            return False
        if ratio <= 1.0:
            return True
        k = math.floor((i - first) / ratio + 0.5)
        return math.floor(first + k * ratio + 0.5) == i

    return keep


def clip_timing(path: Path) -> tuple[float, int]:
    """The clip's frame rate and its number of frames, counted by reading them all; ``ConfigError`` as above."""
    capture, fps = _open(path)
    try:
        count = 0
        while capture.grab():
            count += 1
    finally:
        capture.release()
    return fps, count


def frames_kept(fps: float, count: int, sample_fps: float, start_s: float | None, end_s: float | None) -> int:
    """How many of a clip's ``count`` frames ``read_frames`` gives."""
    keep = _kept(fps, sample_fps, start_s, end_s)
    return sum(keep(i) for i in range(count))


def read_frames(path: Path, sample_fps: float, start_s: float | None,
                end_s: float | None) -> Iterator[tuple[float, np.ndarray]]:
    """(time from the clip's start, frame as displayed (BGR): the file's rotation flag applied), in order.

    Every frame when ``sample_fps`` is the clip's frame rate or more.
    """
    capture, fps = _open(path)
    keep = _kept(fps, sample_fps, start_s, end_s)
    try:
        i = 0
        while True:
            if end_s is not None and i / fps > end_s + 1e-9:
                return
            if not keep(i):
                if not capture.grab():
                    return
            else:
                ok, frame = capture.read()
                if not ok:
                    return
                yield i / fps, frame
            i += 1
    finally:
        capture.release()


def _grey(frame: np.ndarray) -> np.ndarray:
    import cv2

    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _outside(shape: tuple[int, int], box: np.ndarray | None) -> np.ndarray:
    """A mask (255 where points may be taken) of the frame outside ``box`` [x1, y1, x2, y2]."""
    mask = np.full(shape, 255, np.uint8)
    if box is not None:
        h, w = shape
        x1, y1, x2, y2 = np.asarray(box, dtype=float)[:4]
        mask[max(0, int(y1)):min(h, int(math.ceil(y2))), max(0, int(x1)):min(w, int(math.ceil(x2)))] = 0
    return mask


def _in_box(points: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    if box is None:
        return np.zeros(len(points), dtype=bool)
    x1, y1, x2, y2 = np.asarray(box, dtype=float)[:4]
    return (points[:, 0] >= x1) & (points[:, 0] <= x2) & (points[:, 1] >= y1) & (points[:, 1] <= y2)


def _turn(before: np.ndarray, after: np.ndarray, box_before, box_after,
          focal_px: float) -> tuple[float, float, float] | None:
    """The camera's (roll, tilt, pan) in degrees from frame ``before`` to ``after``; None with too few points."""
    import cv2

    corners = cv2.goodFeaturesToTrack(before, _CORNERS, _CORNER_QUALITY, _CORNER_SPACING,
                                      mask=_outside(before.shape, box_before))
    if corners is None or len(corners) < _MIN_POINTS:
        return None
    flow = {"winSize": (_FLOW_WINDOW, _FLOW_WINDOW), "maxLevel": _FLOW_LEVELS}
    moved, status, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None, **flow)
    back, status_back, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, None, **flow)
    a, b = corners.reshape(-1, 2), moved.reshape(-1, 2)
    ok = (status.ravel() == 1) & (status_back.ravel() == 1) & (np.linalg.norm(back.reshape(-1, 2) - a, axis=1)
                                                               <= _BACK_PX)
    if ok.mean() < _MIN_BACK:
        return None
    keep = ok & ~_in_box(b, box_after)
    a, b = a[keep], b[keep]
    if len(a) < _MIN_POINTS:
        return None
    m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=_RANSAC_PX)
    if m is None:
        return None
    h, w = before.shape
    centre = np.array([w / 2.0, h / 2.0])
    shift = m[:, :2] @ centre + m[:, 2] - centre
    roll = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    return roll, math.degrees(math.atan2(shift[1], focal_px)), math.degrees(math.atan2(shift[0], focal_px))


class DriftTracker:
    """Streaming camera-drift accumulator keeping only the previous frame (O(1) memory)."""

    def __init__(self, focal_factor: float | None = None) -> None:
        self._factor = (number(load_defaults(), "video", "drift_focal_factor", least="positive")
                        if focal_factor is None else float(focal_factor))
        self._previous: np.ndarray | None = None
        self._prev_box: np.ndarray | None = None
        self._total = np.zeros(3, dtype=float)
        self._lo = np.zeros(3, dtype=float)
        self._hi = np.zeros(3, dtype=float)

    def update(self, frame: np.ndarray, box: np.ndarray | None) -> None:
        grey = _grey(frame)
        if self._previous is not None:
            turn = _turn(self._previous, grey, self._prev_box, box, self._factor * grey.shape[0])
            if turn is not None:
                self._total = self._total + np.asarray(turn, dtype=float)
                self._lo = np.minimum(self._lo, self._total)
                self._hi = np.maximum(self._hi, self._total)
        self._previous = grey
        self._prev_box = box

    def result(self) -> dict[str, float]:
        ranges = self._hi - self._lo
        return {"roll": float(ranges[0]), "tilt": float(ranges[1]), "pan": float(ranges[2])}


def camera_drift(frames: Sequence[np.ndarray], boxes: Sequence[np.ndarray | None]) -> dict[str, float]:
    """{"roll", "tilt", "pan"}: the range over the clip of the camera's turn, in degrees (see the module's notes).

    ``boxes[i]`` is the person's box [x1, y1, x2, y2] in ``frames[i]`` (pixels), or None.
    """
    if len(frames) != len(boxes):
        raise ValueError(f"one box per frame: {len(frames)} frames, {len(boxes)} boxes")
    tracker = DriftTracker()
    for frame, box in zip(frames, boxes):
        tracker.update(frame, box)
    return tracker.result()
