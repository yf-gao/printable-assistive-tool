"""The tracker that turns a clip into landmarks: what one is, where its files are, and getting one.

Spec 5.3. A tracker (``TrackerBackend``) follows the person in a clip and
returns a ``RawTrack``. It needs the optional ``video`` extra (PyTorch, OpenCV
and ``rtmlib``) and the files ``easybite track-setup`` downloads into
``models_dir()``. Nothing here imports the extra: ``extra_installed`` only
looks for it, and ``get_backend`` imports the tracker's own module
(``easybite.video.sam3d``) when it is asked for one, so that plain
``easybite`` starts without PyTorch.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Protocol

from easybite.values import ConfigError, config_folder
from easybite.video.types import RawTrack

NEEDS_EXTRA = "Video tracking needs the video extra: run 'uv sync --extra video', then 'easybite track-setup'."
# The backbones the command line takes; only those in SUPPORTED_BACKBONES can be set up and tracked with.
BACKBONES: tuple[str, ...] = ("dinov3", "vith")
SUPPORTED_BACKBONES: tuple[str, ...] = ("dinov3",)
NOT_SUPPORTED = ("The {backbone} backbone is not supported yet: it needs a package the video extra does not "
                 "install. Use dinov3.")
MODELS_DIR_ENV = "EASYBITE_MODELS_DIR"
_EXTRA_MODULES = ("torch", "cv2", "rtmlib")


class Cancelled(Exception):
    """Raised by a tracker's ``track_video`` when its ``cancel`` event is set."""


class TrackerBackend(Protocol):
    name: str

    def check_ready(self, models_dir: Path) -> None:
        """``ConfigError`` naming what is missing from ``models_dir``; nothing when the tracker can run."""

    def track_video(self, video_path: Path, *, sample_fps: float, start_s: float | None,
                    end_s: float | None, progress=None, cancel=None) -> RawTrack:
        """The landmarks of the person in the clip, ``progress(done, total, words)`` as it goes; ``Cancelled``."""


def models_dir() -> Path:
    """Where the tracker's files are: ``$EASYBITE_MODELS_DIR`` when set, otherwise ``models`` in ``config_folder()``."""
    folder = os.environ.get(MODELS_DIR_ENV)
    return Path(folder) if folder else config_folder() / "models"


def extra_installed() -> bool:
    """Whether the video extra's PyTorch, OpenCV and ``rtmlib`` can be found; none of them is imported."""
    return all(importlib.util.find_spec(name) is not None for name in _EXTRA_MODULES)


def check_backbone(backbone: str) -> None:
    """``ConfigError`` unless ``backbone`` is one of ``SUPPORTED_BACKBONES``."""
    if backbone not in BACKBONES:
        raise ConfigError(f"the backbone is one of {', '.join(BACKBONES)}, got {backbone!r}")
    if backbone not in SUPPORTED_BACKBONES:
        raise ConfigError(NOT_SUPPORTED.format(backbone=backbone))


def get_backend(name: str = "sam3d_body", backbone: str = "dinov3") -> TrackerBackend:
    """The tracker ``name`` with ``backbone``; ``ConfigError(NEEDS_EXTRA)`` without the video extra or its module."""
    if name != "sam3d_body":
        raise ConfigError(f"the tracker is sam3d_body, got {name!r}")
    check_backbone(backbone)
    if not extra_installed():
        raise ConfigError(NEEDS_EXTRA)
    try:
        from easybite.video.sam3d import Sam3dBackend
    except ModuleNotFoundError as e:         # only the module itself missing; any other import error is itself
        if e.name != "easybite.video.sam3d":
            raise
        raise ConfigError(NEEDS_EXTRA) from None
    return Sam3dBackend(backbone)
