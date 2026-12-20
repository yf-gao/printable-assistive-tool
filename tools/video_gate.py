"""The packaging gate: run SAM 3D Body inside easybite's own environment and compare with the spike.

The spike ran Meta's SAM 3D Body tracker in a separate Python 3.11 environment. This script runs
the same tracker from ``uv sync --extra video`` on Python 3.12, the way the spike's
``run_sam3d_body.py`` did: the largest YOLOX box of each frame (rtmlib, ONNX on the CPU), the
tracker on every frame with ``human_detector=None`` and full inference, and no rendering. The
tracker's source and the DINOv3 source are taken from local copies, with ``HF_HUB_OFFLINE=1`` and
``torch.hub`` sent to the cached DINOv3 folder, so nothing is downloaded and no file in either
copy is written.

It saves ``FILE.npz`` with

- ``joint_coords (T, 127, 3)``: the body model's joints per frame, metres, in the tracker's
  camera orientation (x right, y down, z away), not yet moved by its camera translation; NaN where
  YOLOX found nobody;
- ``joint_names (127,)``: from ``mhr_model.pt`` (``character_torch.skeleton.joint_names``);
- ``detected (T,)``: whether YOLOX found a person in the frame;
- ``fps ()``: the clip's frame rate;
- ``shape_params (T, 45)`` and ``scale_params (T, 28)``: the tracker's body shape and skeleton
  scale coefficients per frame (NaN where not detected), from which ``stature_m`` is computed;
- ``stature_m ()``: the standing height of the fitted body. The body model (``MHRHead.mhr_forward``)
  is run once in its rest pose (no translation, rotation, body or hand pose, no expression) with the
  median over detected frames of ``shape_params`` and ``scale_params``; it stands along the model's
  own y axis, and the stature is its vertices' extent along y (``rest_pose_stature``).

It prints the commit of each source tree, the median and largest distance between its joints and
the spike's ``pred_joint_coords`` over all frames and joints, the peak GPU memory, the joint names
and ``stature_m``, and exits with status 1 if the median distance is over 2 mm or the peak memory
over 8 GB.

    uv run python tools/video_gate.py CLIP --spike DIR --out FILE.npz

``DIR`` is the spike's folder: ``sam-3d-body/`` (the tracker's source and its checkpoint folder
``checkpoints/sam-3d-body-dinov3/``), ``GEM-X/weights/yolox_humanart.onnx`` and the spike's result
``outputs/<clip name>/sam3d_body/sam3d_body_results.npz``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
# Importing the tracker and DINOv3 must not leave .pyc files in their source folders.
sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

# The DINOv3 source the tracker's backbone is built from: facebookresearch/dinov3 at this commit, as
# torch.hub saves it (a GitHub archive of the branch, unpacked, no .git folder). The digest is
# source_digest() of that folder, and also of `git archive` of the commit.
DINOV3_REPO = "facebookresearch/dinov3"
DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
DINOV3_DIGEST = "0389aafef4614add2090f2907f210698df48f16d3f2b845b6002c4ebb6aea0f8"

MAX_MEDIAN_MM = 2.0
MAX_PEAK_GB = 8.0


def source_digest(root: Path) -> str:
    """SHA-256 over every file's relative path and content, in path order, leaving out ``__pycache__``."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def git_commit(repo: Path) -> tuple[str, bool]:
    """The checked-out commit of ``repo`` and whether any tracked file differs from it."""
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    # --no-optional-locks: status does not rewrite the repository's index while it looks.
    changes = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "status", "--porcelain",
                              "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
    return commit, bool(changes)


def load_dinov3_from(local_dir: Path) -> None:
    """Send the tracker's ``torch.hub.load("facebookresearch/dinov3", ...)`` to ``local_dir``.

    With ``source="github"`` torch.hub asks GitHub for the default branch even when the folder is
    cached; ``source="local"`` imports ``hubconf.py`` from the folder and asks nothing.
    """
    hub_load = torch.hub.load

    def load(repo_or_dir, model, *args, source="github", **kwargs):
        if repo_or_dir != DINOV3_REPO:
            raise RuntimeError(f"the gate loads only {DINOV3_REPO} through torch.hub, not {repo_or_dir}")
        return hub_load(str(local_dir), model, *args, source="local", **kwargs)

    torch.hub.load = load


def detect_primary_person_boxes(video_path: Path, yolox_onnx: Path) -> list[np.ndarray | None]:
    """The largest YOLOX person box [x1, y1, x2, y2] of each frame, or None; as the spike found them."""
    from rtmlib import YOLOX

    det = YOLOX(onnx_model=str(yolox_onnx), model_input_size=(640, 640), backend="onnxruntime", device="cpu")
    cap = cv2.VideoCapture(str(video_path))
    boxes: list[np.ndarray | None] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        bboxes = det(frame)
        if bboxes is not None and len(bboxes) > 0:
            areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
            boxes.append(bboxes[int(np.argmax(areas))][:4].astype(np.float32)[None, :])
        else:
            boxes.append(None)
    cap.release()
    return boxes


def rest_pose_stature(model, shape: np.ndarray, scale: np.ndarray) -> float:
    """The height of the body model standing in its rest pose with this shape and scale, metres.

    ``mhr_forward`` with zero translation, rotation, body pose and expression and no hand pose gives
    the rest pose in the body model's own frame, before the tracker turns it to the camera: standing
    along +y, feet slightly apart, arms out and down. The height is the vertices' extent along y.
    """
    head = model.head_pose
    device = head.scale_mean.device
    with torch.no_grad():
        verts = head.mhr_forward(
            global_trans=torch.zeros(1, 3, device=device),
            global_rot=torch.zeros(1, 3, device=device),
            body_pose_params=torch.zeros(1, 133, device=device),
            hand_pose_params=None,
            scale_params=torch.as_tensor(scale, dtype=torch.float32, device=device)[None],
            shape_params=torch.as_tensor(shape, dtype=torch.float32, device=device)[None],
            expr_params=torch.zeros(1, head.num_face_comps, device=device),
        )
    height = verts[0, :, 1].double().cpu().numpy()
    return float(height.max() - height.min())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clip", type=Path)
    parser.add_argument("--spike", required=True, type=Path, help="the spike's folder (external/motion-spike)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sam3d_dir = args.spike / "sam-3d-body"
    ckpt_dir = sam3d_dir / "checkpoints" / "sam-3d-body-dinov3"
    ckpt, mhr = ckpt_dir / "model.ckpt", ckpt_dir / "assets" / "mhr_model.pt"
    yolox_onnx = args.spike / "GEM-X" / "weights" / "yolox_humanart.onnx"
    spike_npz = args.spike / "outputs" / args.clip.stem / "sam3d_body" / "sam3d_body_results.npz"
    dinov3_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov3_main"
    for path in (args.clip, ckpt, mhr, yolox_onnx, spike_npz, dinov3_dir / "hubconf.py"):
        if not path.exists():
            raise SystemExit(f"missing: {path}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the gate needs the GPU")

    sam3d_commit, sam3d_changed = git_commit(sam3d_dir)
    dinov3_digest = source_digest(dinov3_dir)
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}) on {torch.cuda.get_device_name(0)}, "
          f"Python {sys.version.split()[0]}")
    print(f"sam_3d_body source: {sam3d_dir}, commit {sam3d_commit}"
          + (" WITH LOCAL CHANGES" if sam3d_changed else ", unchanged"))
    print(f"DINOv3 source: {dinov3_dir}, commit {DINOV3_COMMIT} "
          + ("(content matches)" if dinov3_digest == DINOV3_DIGEST
             else f"CONTENT DIFFERS (digest {dinov3_digest})"))

    sys.path.insert(0, str(sam3d_dir))
    load_dinov3_from(dinov3_dir)
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    t0 = time.perf_counter()
    model, model_cfg = load_sam_3d_body(str(ckpt), device=torch.device("cuda"), mhr_path=str(mhr))
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg, human_detector=None,
                                   human_segmentor=None, fov_estimator=None)
    joint_names = list(model.head_pose.mhr.character_torch.skeleton.joint_names)
    print(f"model loaded in {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    boxes = detect_primary_person_boxes(args.clip, yolox_onnx)
    print(f"YOLOX: a person in {sum(b is not None for b in boxes)} of {len(boxes)} frames "
          f"({time.perf_counter() - t0:.1f} s)")

    cap = cv2.VideoCapture(str(args.clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    torch.cuda.reset_peak_memory_stats()
    n_joints = len(joint_names)
    joint_coords, shape_params, scale_params, detected = [], [], [], []
    t0 = time.perf_counter()
    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        bbox = boxes[frame_idx] if frame_idx < len(boxes) else None
        outputs = []
        if bbox is not None:
            # The estimator prints a line per frame; keep the gate's output readable.
            with contextlib.redirect_stdout(io.StringIO()):
                outputs = estimator.process_one_image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), bboxes=bbox,
                                                      use_mask=False, inference_type="full")
        if outputs:
            joint_coords.append(outputs[0]["pred_joint_coords"].astype(np.float32))
            shape_params.append(outputs[0]["shape_params"].astype(np.float32))
            scale_params.append(outputs[0]["scale_params"].astype(np.float32))
        else:
            joint_coords.append(np.full((n_joints, 3), np.nan, np.float32))
            shape_params.append(np.full(model.head_pose.num_shape_comps, np.nan, np.float32))
            scale_params.append(np.full(model.head_pose.num_scale_comps, np.nan, np.float32))
        detected.append(bool(outputs))
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  frame {frame_idx}, {frame_idx / (time.perf_counter() - t0):.2f} frames/s", flush=True)
    cap.release()
    infer_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    joint_coords, detected = np.stack(joint_coords), np.array(detected)
    shape_params, scale_params = np.stack(shape_params), np.stack(scale_params)
    stature_m = rest_pose_stature(model, np.median(shape_params[detected], axis=0),
                                  np.median(scale_params[detected], axis=0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, joint_coords=joint_coords, joint_names=np.array(joint_names),
                        stature_m=np.array(stature_m), fps=np.array(fps), detected=detected,
                        shape_params=shape_params, scale_params=scale_params)

    spike = np.load(spike_npz)["pred_joint_coords"]
    if spike.shape != joint_coords.shape:
        raise SystemExit(f"the spike's joints are {spike.shape}, these are {joint_coords.shape}")
    dist_mm = np.linalg.norm(joint_coords[detected] - spike[detected], axis=-1) * 1000
    median_mm, max_mm = float(np.median(dist_mm)), float(dist_mm.max())

    print(f"\n{frame_idx} frames at {fps:.3f} fps, {int(detected.sum())} with a person; "
          f"tracking took {infer_s:.1f} s ({frame_idx / infer_s:.2f} frames/s)")
    print(f"joint names ({n_joints}):")
    for start in range(0, n_joints, 6):
        print("  " + "  ".join(f"{i:3d} {joint_names[i]:<22}" for i in range(start, min(start + 6, n_joints))))
    print(f"stature_m: {stature_m:.4f} (the body model's rest pose with the median shape and scale, "
          "its vertices' height)")
    print(f"distance to the spike's pred_joint_coords over {dist_mm.size} joints: "
          f"median {median_mm:.4f} mm, largest {max_mm:.4f} mm (limit: median {MAX_MEDIAN_MM} mm)")
    print(f"peak GPU memory: {peak_gb:.2f} GB (limit {MAX_PEAK_GB} GB)")
    print(f"saved {args.out}")
    passed = median_mm <= MAX_MEDIAN_MM and peak_gb < MAX_PEAK_GB
    print("GATE PASSED" if passed else "GATE FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
