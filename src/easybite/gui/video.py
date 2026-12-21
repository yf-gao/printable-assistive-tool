"""What the setup holds in video mode, and the plain functions the page's video mode is built on. No NiceGUI here.

``VideoSetup`` is the "Video" group of the setup: the track opened (and its
file), the hand posture chosen and the instants typed on the timeline. It
belongs to the page, as ``GuiState`` does. ``video_prepared`` turns it into
the run the command line's ``--track`` builds for the same choices
(``video.run.tracked_prepared``): the track's person, body and table, with
the utensil of the setup; the setup's person, conditions and scene do not
reach it. A mistake gives the command line's sentence, as a ``FieldError``
naming the part of the page that caused it: ``"utensil"``, ``"timeline"``
(a typed instant, or a bite that cannot be found) or ``"video"`` (anything
else). ``video_run`` is what a run thread works on (``VideoRun``): a
``Prepared`` of its own, never one a page draws from, and what a saved
result keeps of the setup.

``open_track`` reads a track file, ``is_landmarks_file`` tells a landmarks
file (what ``easybite track`` writes beside its output) from a whole track,
and ``safe_name`` names an uploaded file with no part of a path taken from
it. ``locked_values`` are the numbers of the setup a track decides, shown
greyed; ``timeline`` is the movement's span and the bite's two instants.
``VideoProgress`` is what the tracker says of its progress.

Lengths are in centimetres, times in seconds, as the field names say.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from easybite.evaluate import run_files
from easybite.gui.state import _UNSAFE, MAX_NAME_CHARS, FieldError, GuiState, _check_utensil
from easybite.values import ConfigError
from easybite.video.bite import NO_BITE, NO_TIME_BEFORE_MOUTH
from easybite.video.io import read_track
from easybite.video.optimize import Prepared
from easybite.video.run import tracked_prepared
from easybite.video.types import Track

MAX_CLIP_BYTES = 150_000_000            # an uploaded clip
CLIP_TYPES = (".mp4", ".mov")
TRACK_TYPES = (".json",)
HAND_POSTURES = {"clip": "From the clip", "default": "Default"}
# The start of NO_TIME_BEFORE_MOUTH, before its first number: the sentence as raised has its numbers filled in.
_NO_TIME_BEFORE_MOUTH_START = NO_TIME_BEFORE_MOUTH.split("{", 1)[0]


@dataclass
class VideoSetup:
    """The "Video" group of the setup: the track opened, its file, the hand posture, the instants typed (or None)."""

    track: Track | None = None
    track_path: Path | None = None
    hand_posture: str = "clip"              # a key of HAND_POSTURES
    mouth_time_s: float | None = None
    load_time_s: float | None = None


@dataclass(frozen=True)
class VideoRun:
    """What a video run works on: its own ``Prepared``, and what a saved result keeps of the setup."""

    prepared: Prepared
    track_path: Path
    hand_posture: str
    mouth_time_s: float | None
    load_time_s: float | None


@dataclass(frozen=True)
class VideoProgress:
    """The tracker's progress: ``done`` of ``total`` steps, and what it is doing in words."""

    done: int
    total: int
    words: str


@dataclass(frozen=True)
class Timeline:
    """The movement's first and last instants and its grid step, and the bite's load and mouth instants (s)."""

    start_s: float
    end_s: float
    step_s: float
    load_s: float
    mouth_s: float


def safe_name(filename: str, suffixes: tuple[str, ...], default: str) -> str:
    """An uploaded file's name with no part of a path: its stem cleaned, its suffix lowercased and one of ``suffixes``.

    The folder is dropped (whether written with ``/`` or ``\\``); each
    character of the stem other than a letter, digit, ``-`` or ``_`` is made
    ``_``, and the stem is cut to ``MAX_NAME_CHARS`` (``default`` when
    nothing is left). A suffix not among ``suffixes`` is a ``ConfigError``
    naming the types taken.
    """
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, suffix = name.rpartition(".")
    suffix = f".{suffix.lower()}" if dot else ""
    if suffix not in suffixes:
        raise ConfigError(f"{name} cannot be opened here: the file should be a {' or '.join(suffixes)} file")
    return (_UNSAFE.sub("_", stem)[:MAX_NAME_CHARS] or default) + suffix


def is_landmarks_file(path: Path) -> bool:
    """Whether ``path`` holds a landmarks file: JSON with landmarks and no retargeting, which a whole track has."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return isinstance(data, dict) and "landmarks" in data and "retarget" not in data


def open_track(path: Path) -> Track:
    """The track in the track file at ``path``; a file that is not one is a ``FieldError`` of ``"video"``."""
    try:
        return read_track(Path(path))
    except ConfigError as e:
        raise FieldError(str(e), "video") from None


def _is_timeline(message: str) -> bool:
    return ("--mouth-time" in message or "--load-time" in message or message == NO_BITE
            or message.startswith(_NO_TIME_BEFORE_MOUTH_START))


def video_prepared(setup: VideoSetup, state: GuiState) -> Prepared:
    """The run of ``setup``'s track as ``--track`` builds it, with ``state``'s utensil; checked as the command line does.

    The utensil is checked first, as ``to_config`` checks it (a
    ``FieldError`` of ``"utensil"``). Then ``tracked_prepared`` builds the
    run with no settings and the hand check on; its ``ConfigError`` becomes a
    ``FieldError`` with the same sentence, of ``"timeline"`` for a typed
    instant or a bite that cannot be found, else of ``"video"``. Each call
    builds a new model.
    """
    if setup.track is None:
        raise ConfigError("there is no track to run: open a track file first")
    _check_utensil(state.utensil)
    try:
        return tracked_prepared(setup.track, utensil=state.utensil, hand_posture=setup.hand_posture, overrides=(),
                                check_hand=True, mouth_time_s=setup.mouth_time_s, load_time_s=setup.load_time_s)
    except ConfigError as e:
        raise FieldError(str(e), "timeline" if _is_timeline(str(e)) else "video") from None


def video_run(setup: VideoSetup, state: GuiState) -> VideoRun:
    """What a video run works on: a new ``Prepared`` of ``setup`` and ``state``, and what a saved result keeps.

    The files a saved result keeps are read now (``run_files``), so a
    refusal there comes before the run, as on the command line; it is a
    ``FieldError`` of ``"utensil"``, the only file a video run names.
    ``setup`` must have its track's file.
    """
    if setup.track_path is None:
        raise ConfigError("a video run needs the track's file, and the setup has none")
    prepared = video_prepared(setup, state)
    try:
        run_files(prepared.cfg)
    except ConfigError as e:
        raise FieldError(str(e), "utensil") from None
    return VideoRun(prepared, Path(setup.track_path), setup.hand_posture, setup.mouth_time_s, setup.load_time_s)


def locked_values(prepared: Prepared) -> dict[str, object]:
    """The setup's numbers the track decides, by ``GuiState`` field name: the person's height and arm, the table's."""
    person, scene = prepared.cfg.person, prepared.cfg.scene
    return {"height_cm": person.height_cm, "arm": person.arm, "seat_height_cm": scene.seat_height_cm,
            "table_height_cm": scene.table_height_cm, "edge_distance_cm": scene.edge_distance_cm}


def timeline(prepared: Prepared) -> Timeline:
    """The movement's span and grid step, and the instants of the bite ``prepared`` is run with."""
    times, bite = prepared.track.retarget.times_s, prepared.track.bite
    return Timeline(start_s=float(times[0]), end_s=float(times[-1]), step_s=float(times[1] - times[0]),
                    load_s=float(bite.load_time_s), mouth_s=float(bite.mouth_time_s))
