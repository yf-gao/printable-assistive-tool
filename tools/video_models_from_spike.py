"""Assemble a tracker models folder from files already on this computer, for development.

``easybite track-setup`` is what a user runs: it shows the licences, asks to
accept them and downloads the tracker's files. This script is for a
developer who already has those files from the motion spike (the exploratory
code that preceded the video feature; not in the repository), under licences
they accepted then: it lays them out as ``track-setup`` would
(``easybite.video.setup``) without downloading anything, so that

    EASYBITE_MODELS_DIR=OUT_DIR easybite track CLIP ...

runs on them. The two source trees are copied (Python writes its caches
beside them, which must not land in the spike's folders) and checked against
the digests of their pinned commits; the weights, the body model and the
detector are linked, not copied, and each of them that ``setup.SOURCES``
pins (all but the weights' LICENSE) is checked against its SHA-256 first.
On any mismatch, or a file missing, what was made in OUT_DIR for that source
is removed before the script exits, so ``easybite track`` (which only looks
for the files) never runs an unchecked copy. Only the dinov3 backbone is
assembled. Nothing is written in SPIKE_DIR or in the DINOv3 folder.

    uv run --no-sync python tools/video_models_from_spike.py SPIKE_DIR OUT_DIR [--dinov3 DIR]

``SPIKE_DIR`` holds ``sam-3d-body/`` (the tracker's source at its pinned
commit, with ``checkpoints/sam-3d-body-dinov3/`` from Hugging Face) and
``GEM-X/weights/yolox_humanart.onnx``. ``--dinov3`` is the DINOv3 source as
torch.hub saved it (default: ``facebookresearch_dinov3_main`` in torch.hub's
folder, ``$TORCH_HOME/hub`` or ``~/.cache/torch/hub``). Keep ``OUT_DIR`` out
of the repository's tracked files (``results/`` is ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

from easybite.video import setup

BACKBONE = "dinov3"


def _torch_hub_dinov3() -> Path:
    home = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
    return home / "hub" / "facebookresearch_dinov3_main"


def _copy_tree(source: Path, dest: Path, members: tuple[str, ...] | None, digest: str) -> None:
    """``members`` of ``source`` (all when None) copied to ``dest`` without caches; exits if the digest differs."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", ".git", "*.pyc")
    for entry in sorted(source.iterdir()):
        if members is not None and entry.name not in members:
            continue
        if entry.name in (".git", "__pycache__"):
            continue
        if entry.is_dir():
            shutil.copytree(entry, dest / entry.name, ignore=ignore)
        else:
            shutil.copy2(entry, dest / entry.name)
    found = setup.source_digest(dest)
    if found != digest:
        shutil.rmtree(dest)
        sys.exit(f"{source} is not the pinned source: digest {found}, expected {digest}; {dest} was removed")


def _remove(dest: Path) -> None:
    if dest.is_symlink() or dest.exists():
        dest.unlink()


def _link_checked(pairs: list[tuple[Path, Path, str | None]]) -> None:
    """Link each ``(source, dest, sha256)`` once all are found and match; else remove every dest and exit."""
    for source, _, sha256 in pairs:
        wrong = (f"missing: {source}" if not source.is_file() else
                 f"{source} is not the pinned file (SHA-256 {sha256})" if sha256 and _sha256(source) != sha256 else
                 None)
        if wrong:
            for _, dest, _ in pairs:
                _remove(dest)
            sys.exit(f"{wrong}; nothing of it was left in the models folder")
    for source, dest, _ in pairs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        _remove(dest)
        dest.symlink_to(source.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spike", type=Path, help="the motion spike's folder")
    parser.add_argument("out", type=Path, help="the models folder to make")
    parser.add_argument("--dinov3", type=Path, default=_torch_hub_dinov3(), help="the DINOv3 source folder")
    args = parser.parse_args()

    code, dinov3 = setup.SOURCES["sam3d_code"], setup.SOURCES["dinov3_code"]
    _copy_tree(args.spike / "sam-3d-body", args.out / code.folder, code.members, code.digest)
    _copy_tree(args.dinov3, args.out / dinov3.folder, dinov3.members, dinov3.digest)

    checkpoints = args.spike / "sam-3d-body" / "checkpoints" / f"sam-3d-body-{BACKBONE}"
    weights = f"weights/sam-3d-body-{BACKBONE}"
    for source in (setup.SOURCES[f"weights_{BACKBONE}"], setup.SOURCES[f"body_model_{BACKBONE}"]):
        pinned = dict(source.sha256)
        _link_checked([(checkpoints / name, args.out / weights / name, pinned.get(name)) for name in source.files])

    yolox = setup.SOURCES["yolox"]
    detector = args.spike / "GEM-X" / "weights" / "yolox_humanart.onnx"
    _link_checked([(detector, args.out / yolox.folder / yolox.files[0], yolox.digest)])

    missing = setup.missing_files(args.out, BACKBONE)
    if missing:
        sys.exit(f"still missing from {args.out}: {', '.join(missing)}")
    print(f"Assembled the {BACKBONE} models folder in {args.out}; run with EASYBITE_MODELS_DIR={args.out}")


if __name__ == "__main__":
    main()
