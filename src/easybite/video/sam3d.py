"""The SAM 3D Body tracker: a clip in, the person's landmarks out.

Spec 5.3. ``Sam3dBackend`` is the ``TrackerBackend`` named ``sam3d_body``.
It runs Meta's SAM 3D Body on the GPU as the motion spike did, without
rendering:

- every frame kept by ``frames.read_frames`` goes to YOLOX (``rtmlib``, ONNX
  on the CPU, 640 x 640), which finds the people in it. In the first frame
  with anyone, the largest box is the person; afterwards it is the box
  whose centre is nearest the previous frame's person's (``choose_box``),
  so that someone walking behind does not take over. A frame with no box is
  not detected, and the tracker is not run on it;
- the tracker runs on the frame (RGB) in that box, with full inference and
  no mask, and gives the body model's 127 joints (``mhr.py``), its shape
  and its skeleton's scale;
- the person's standing height (``stature_m``) is that of the body model in
  its rest pose with the median shape and scale over the detected frames:
  the rest pose stands along the model's own y axis, and the height is its
  vertices' extent along y;
- the camera's movement is measured on the frames, shrunk to at most
  ``_DRIFT_HEIGHT`` pixels high, outside the person's boxes
  (``frames.camera_drift``).

Everything is read from the models folder (``setup.layout``): the tracker's
code is imported from there, ``torch.hub`` is pointed at the local DINOv3
copy, ``HF_HUB_OFFLINE`` is set, and nothing is downloaded. The body model
is always the ``mhr_model.pt`` of that folder (``MOMENTUM_ENABLED`` is set
while the tracker is imported, which keeps it from using an installed
``mhr`` package instead). After the checkpoint is loaded, the weights
missing from it must be exactly the body model's, which come from
``mhr_model.pt``, apart from three that the tracker's code sets itself
(``check_checkpoint_keys``); anything else means the files do not belong
together. The peak GPU memory reported counts the tensors PyTorch allocated, not its
cache or the CUDA context.

PyTorch, OpenCV, ``rtmlib`` and the tracker's code are imported inside the
functions that use them, so that importing this module, and
``check_ready``, need no video extra.
"""

from __future__ import annotations

import contextlib
import io
import logging
import multiprocessing
import os
import sys
import threading
import time
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from easybite.values import ConfigError
from easybite.video import setup
from easybite.video.backend import Cancelled, check_backbone, models_dir
from easybite.video.frames import DriftTracker, clip_timing, frames_kept, read_frames
from easybite.video.mhr import MHR_JOINT_COUNT, rawtrack_from_mhr
from easybite.video.types import RawTrack

_MODEL_LOCK = threading.Lock()

NAME = "sam3d_body"
# The frames the camera's movement is measured on are shrunk to at most this height (pixels), to keep them in memory.
_DRIFT_HEIGHT = 480
_DINOV3_HUB = "facebookresearch/dinov3"
# Weights that may be missing from the checkpoint besides the body model's, because the tracker's code sets them
# itself when it builds the model, the same every time: DINOv3's mask token (zeros, and at inference only ever
# added times 0) and the two copies of the hands' original pose components that SAM3DBody keeps (the identity,
# and never read). The model has no batch-norm layers, so no ``num_batches_tracked`` counter is allowed for.
_SET_BY_THE_CODE = frozenset({"backbone.encoder.mask_token", "head_pose.hand_pose_comps_ori",
                              "head_pose_hand.hand_pose_comps_ori"})
_GIB = 1024 ** 3


def choose_box(boxes: np.ndarray, previous_centre: np.ndarray | None) -> np.ndarray | None:
    """The person's box [x1, y1, x2, y2] among ``boxes`` (k, >= 4); None when there is none.

    The largest when ``previous_centre`` is None (no person yet), otherwise
    the one whose centre is nearest it.
    """
    boxes = np.asarray(boxes, dtype=float)
    if boxes.size == 0:
        return None
    boxes = boxes.reshape(len(boxes), -1)[:, :4]
    if previous_centre is None:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[int(np.argmax(areas))]
    centres = (boxes[:, :2] + boxes[:, 2:4]) / 2
    return boxes[int(np.argmin(np.linalg.norm(centres - previous_centre, axis=1)))]


@contextlib.contextmanager
def _quiet():
    """The tracker's own printing, warnings and DINOv3's log lines are kept off the terminal.

    On a worker thread, process-global ``sys.stdout`` and ``warnings.filters`` are left untouched so concurrent
    threads are never raced.
    """
    logger = logging.getLogger("dinov3")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        if threading.current_thread() is threading.main_thread():
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                yield
        else:
            yield
    finally:
        logger.setLevel(level)


@contextlib.contextmanager
def _hf_offline():
    """Set ``HF_HUB_OFFLINE=1`` while tracking runs and restore its previous value afterwards."""
    before = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = before


@contextlib.contextmanager
def _hub_from(local_dir: Path | None):
    """While building the model, ``torch.hub.load("facebookresearch/dinov3", ...)`` reads ``local_dir``; nothing else.

    With ``source="github"`` torch.hub asks GitHub for the default branch
    even when a copy is cached; ``source="local"`` imports ``hubconf.py``
    from the folder and asks nothing.
    """
    import torch

    hub_load = torch.hub.load

    def load(repo_or_dir, model, *args, source="github", **kwargs):
        if repo_or_dir != _DINOV3_HUB or local_dir is None:
            raise RuntimeError(f"the tracker asked torch.hub for {repo_or_dir}, which is not in the models folder")
        return hub_load(str(local_dir), model, *args, source="local", **kwargs)

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = hub_load


@contextlib.contextmanager
def _momentum_off():
    """``MOMENTUM_ENABLED`` set while the tracker's body-model head is imported (see the module's notes)."""
    before = os.environ.get("MOMENTUM_ENABLED")
    os.environ["MOMENTUM_ENABLED"] = "0"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("MOMENTUM_ENABLED", None)
        else:
            os.environ["MOMENTUM_ENABLED"] = before


def body_model_keys(keys: Iterable[str]) -> set[str]:
    """The weight names among ``keys`` that belong to a body model: those under a submodule named ``mhr``."""
    return {key for key in keys if "mhr" in key.split(".")[:-1]}


def check_checkpoint_keys(missing: Iterable[str], unexpected: Iterable[str], body_keys: Iterable[str],
                          checkpoint: Path) -> None:
    """``ConfigError`` unless the checkpoint's weights belong with the tracker's code.

    The weights missing from the checkpoint must be exactly the body model's
    (``body_keys``, which come from ``mhr_model.pt``), apart from the names in
    ``_SET_BY_THE_CODE``, which may be missing or not. So it refuses:

    - a missing weight that is neither the body model's nor one of those
      names: the model would run with it left at its starting value;
    - a body-model weight that is not missing, because the checkpoint holds
      it: loading it would replace the value from ``mhr_model.pt``;
    - any weight of the checkpoint the model has no place for (``unexpected``).

    Nothing else is passed over. The sentence names up to three of them.
    """
    missing, body = set(missing), set(body_keys)
    problems = [f"{k} is missing from it" for k in sorted(missing - body - _SET_BY_THE_CODE)]
    problems += [f"{k} is in it but belongs to the body model" for k in sorted(body - missing)]
    problems += [f"{k} is in it but not in the tracker" for k in sorted(set(unexpected))]
    if problems:
        more = f", and {len(problems) - 3} more" if len(problems) > 3 else ""
        raise ConfigError(f"The checkpoint {checkpoint} does not fit the tracker's code ({'; '.join(problems[:3])}"
                          f"{more}): run 'easybite track-setup' again.")


class _Model:
    """SAM 3D Body and YOLOX loaded from the models folder, on the GPU and the CPU."""

    def __init__(self, folder: Path, backbone: str) -> None:
        import torch
        from rtmlib import YOLOX

        setup.verify_models(folder, backbone)
        paths = setup.layout(folder, backbone)
        if not torch.cuda.is_available():
            raise ConfigError("Tracking a clip needs an NVIDIA GPU with CUDA, and PyTorch finds none.")
        self.torch, self.cuda = torch, torch.device("cuda")
        self.device = torch.cuda.get_device_name(0)
        self.model = self.estimator = self.detector = None
        try:
            with _MODEL_LOCK:
                code = str(paths["code"])
                if code not in sys.path:
                    sys.path.insert(0, code)
                with _quiet(), _momentum_off(), _hub_from(paths["dinov3"]):
                    from sam_3d_body import SAM3DBodyEstimator
                    from sam_3d_body.models.meta_arch import SAM3DBody
                    from sam_3d_body.utils.config import get_config

                    cfg = get_config(str(paths["config"]))
                    cfg.defrost()
                    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(paths["mhr"])
                    cfg.freeze()
                    model = SAM3DBody(cfg)
                    checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
                    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
                    result = model.load_state_dict(state, strict=False)
                    del checkpoint, state
            check_checkpoint_keys(result.missing_keys, result.unexpected_keys, body_model_keys(model.state_dict()),
                                  paths["checkpoint"])
            self.model = model.to(self.cuda).eval()
            with _quiet():
                self.estimator = SAM3DBodyEstimator(sam_3d_body_model=self.model, model_cfg=cfg, human_detector=None,
                                                    human_segmentor=None, fov_estimator=None)
            with _quiet():
                self.detector = YOLOX(onnx_model=str(paths["yolox"]), model_input_size=(640, 640),
                                      backend="onnxruntime", device="cpu")
        except BaseException:
            self.close()
            raise

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        """YOLOX's person boxes (k, 4) in ``frame_bgr``."""
        boxes = self.detector(frame_bgr)
        return np.zeros((0, 4)) if boxes is None or len(boxes) == 0 else np.asarray(boxes)[:, :4]

    def estimate(self, frame_rgb: np.ndarray, box: np.ndarray):
        """(joints (127, 3), shape (45,), scale (28,)) of the person in ``box``; None when the tracker finds nobody."""
        with self.torch.no_grad(), _quiet():
            outputs = self.estimator.process_one_image(frame_rgb, bboxes=np.asarray(box, np.float32)[None, :4],
                                                       use_mask=False, inference_type="full")
        if not outputs:
            return None
        out = outputs[0]
        return (np.asarray(out["pred_joint_coords"], np.float32), np.asarray(out["shape_params"], np.float32),
                np.asarray(out["scale_params"], np.float32))

    def stature(self, shape: np.ndarray, scale: np.ndarray) -> float:
        """The body model's height standing in its rest pose with ``shape`` and ``scale``, metres.

        ``mhr_forward`` with no translation, rotation, body pose or expression,
        and no hand pose (which leaves the hand parameters at zero), gives the
        rest pose in the body model's own frame: standing along +y, feet
        slightly apart, arms out and down.
        """
        torch, head = self.torch, self.model.head_pose
        device = head.scale_mean.device
        with torch.no_grad():
            verts = head.mhr_forward(
                global_trans=torch.zeros(1, 3, device=device), global_rot=torch.zeros(1, 3, device=device),
                body_pose_params=torch.zeros(1, 133, device=device), hand_pose_params=None,
                scale_params=torch.as_tensor(scale, dtype=torch.float32, device=device)[None],
                shape_params=torch.as_tensor(shape, dtype=torch.float32, device=device)[None],
                expr_params=torch.zeros(1, head.num_face_comps, device=device))
        height = verts[0, :, 1].double().cpu().numpy()
        return float(height.max() - height.min())

    def reset_peak(self) -> None:
        self.torch.cuda.reset_peak_memory_stats()

    def peak_gib(self) -> float:
        """The most GPU memory PyTorch's tensors took since ``reset_peak``, GiB: allocated tensors only."""
        return self.torch.cuda.max_memory_allocated() / _GIB

    def close(self) -> None:
        import gc

        self.estimator = None
        self.model = None
        self.detector = None
        gc.collect()
        if getattr(self, "torch", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def _real_load_model(folder: Path, backbone: str) -> _Model:
    return _Model(folder, backbone)


_load_model = _real_load_model


def _subprocess_worker(conn, cancel_event, backbone: str, video_path: Path, sample_fps: float,
                       start_s: float | None, end_s: float | None) -> None:
    try:
        def report(done: int, total: int, words: str) -> None:
            conn.send(("progress", (done, total, words)))

        raw = Sam3dBackend(backbone)._track_in_process(
            video_path, sample_fps=sample_fps, start_s=start_s, end_s=end_s, progress=report, cancel=cancel_event)
        conn.send(("ok", raw))
    except Cancelled:
        conn.send(("cancelled", None))
    except ConfigError as e:
        conn.send(("config_error", str(e)))
    except Exception as e:  # noqa: BLE001 - forwarded across the pipe
        conn.send(("error", f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


def _track_in_subprocess(backbone: str, video_path: Path, *, sample_fps: float, start_s: float | None,
                         end_s: float | None, progress=None, cancel=None) -> RawTrack:
    """Run ``Sam3dBackend`` in an isolated spawned subprocess so PyTorch, ``sys.path`` and globals stay out of the
    host process and CUDA memory is reclaimed completely on exit."""
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    cancel_event = ctx.Event()
    process = ctx.Process(target=_subprocess_worker,
                          args=(child, cancel_event, backbone, video_path, sample_fps, start_s, end_s), daemon=True)
    try:
        process.start()
    except BaseException:
        child.close()
        parent.close()
        process.close()
        raise
    child.close()
    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancel_event.set()
            if parent.poll(0.1):
                try:
                    kind, payload = parent.recv()
                except EOFError:
                    break
                if kind == "progress":
                    if progress is not None:
                        progress(*payload)
                elif kind == "ok":
                    return payload
                elif kind == "cancelled":
                    raise Cancelled()
                elif kind == "config_error":
                    raise ConfigError(payload)
                else:
                    raise RuntimeError(payload)
            elif not process.is_alive():
                break
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        raise RuntimeError(f"tracking subprocess exited unexpectedly (code {process.exitcode})")
    finally:
        if process.is_alive():
            cancel_event.set()
            process.join(2.0)
            if process.is_alive():
                process.terminate()
                process.join(1.0)
            if process.is_alive():
                process.kill()
                process.join()
        else:
            process.join()
        parent.close()
        process.close()


def _shrunk_grey(frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """``frame_bgr`` in grey, at most ``_DRIFT_HEIGHT`` high, and the factor its pixels were scaled by."""
    import cv2

    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = grey.shape
    if h <= _DRIFT_HEIGHT:
        return grey, 1.0
    factor = _DRIFT_HEIGHT / h
    return cv2.resize(grey, (max(1, round(w * factor)), _DRIFT_HEIGHT), interpolation=cv2.INTER_AREA), factor


class Sam3dBackend:
    """SAM 3D Body with the backbone ``dinov3`` (``vith`` is refused by ``backend.check_backbone``)."""

    name = NAME

    def __init__(self, backbone: str = "dinov3") -> None:
        check_backbone(backbone)
        self.backbone = backbone

    def check_ready(self, models_dir: Path) -> None:
        """``ConfigError`` naming the files missing from ``models_dir``; nothing when they are all there."""
        if missing := setup.missing_files(Path(models_dir), self.backbone):
            raise ConfigError(f"The tracker's files are missing from {models_dir}: {', '.join(missing)}. "
                              f"Run 'easybite track-setup'.")

    def track_video(self, video_path: Path, *, sample_fps: float, start_s: float | None, end_s: float | None,
                    progress=None, cancel=None) -> RawTrack:
        """The landmarks of the person in the clip; ``progress(i, n, words)`` after each frame; ``Cancelled``."""
        video_path = Path(video_path)
        folder = models_dir()
        self.check_ready(folder)
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        # From a worker thread (e.g. the NiceGUI web server) with the real model loader, isolate tracking in a
        # spawned subprocess so global state, sys.path and CUDA memory never leak into the server process.
        if threading.current_thread() is not threading.main_thread() and _load_model is _real_load_model:
            return _track_in_subprocess(self.backbone, video_path, sample_fps=sample_fps, start_s=start_s,
                                        end_s=end_s, progress=progress, cancel=cancel)
        return self._track_in_process(video_path, sample_fps=sample_fps, start_s=start_s, end_s=end_s,
                                      progress=progress, cancel=cancel)

    def _track_in_process(self, video_path: Path, *, sample_fps: float, start_s: float | None, end_s: float | None,
                          progress=None, cancel=None) -> RawTrack:
        folder = models_dir()
        with _hf_offline():
            started = time.perf_counter()
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            fps, count = clip_timing(video_path)
            total = frames_kept(fps, count, sample_fps, start_s, end_s)
            if total == 0:
                raise ConfigError(f"The clip {video_path.name} has no frames between {start_s or 0:g} s and "
                                  f"{count / fps if end_s is None else end_s:g} s.")
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            model = _load_model(folder, self.backbone)
            times, joints, shapes, scales, detected = [], [], [], [], []
            drift_tracker = DriftTracker()
            frames = read_frames(video_path, sample_fps, start_s, end_s)
            try:
                model.reset_peak()
                centre = None
                for i, (t, frame) in enumerate(frames, start=1):
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    box = choose_box(model.detect(frame), centre)
                    found = None if box is None else model.estimate(np.ascontiguousarray(frame[:, :, ::-1]), box)
                    if found is None:
                        joints.append(np.full((MHR_JOINT_COUNT, 3), np.nan, np.float32))
                    else:
                        centre = (box[:2] + box[2:4]) / 2
                        joints.append(found[0])
                        shapes.append(found[1])
                        scales.append(found[2])
                    times.append(t)
                    detected.append(found is not None)
                    grey, factor = _shrunk_grey(frame)
                    drift_tracker.update(grey, None if box is None else box * factor)
                    if progress is not None:
                        progress(i, total, f"Tracking frame {i} of {total}")
                peak = model.peak_gib()
                if not shapes:
                    raise ConfigError(f"No person was found in any frame of the clip {video_path.name}.")
                stature = model.stature(np.median(np.stack(shapes), axis=0), np.median(np.stack(scales), axis=0))
                device = model.device
            finally:
                frames.close()
                model.close()
        drift = drift_tracker.result()
        metadata = {"backend": NAME, "backbone": self.backbone,
                    "revision": setup.SOURCES[f"weights_{self.backbone}"].revision,
                    "source_fps": fps, "duration_s": count / fps, "sample_fps": min(float(sample_fps), fps),
                    "coverage": float(np.mean(detected)), "device": device, "filename": video_path.name}
        if progress is not None:
            progress(len(times), total, f"Tracked {len(times)} frames in {time.perf_counter() - started:.0f} s; the "
                                        f"GPU's peak memory was {peak:.2f} GiB, counting allocated tensors only.")
        return rawtrack_from_mhr(np.stack(joints), np.array(times), np.array(detected), stature, metadata,
                                 camera_drift_deg=drift)

