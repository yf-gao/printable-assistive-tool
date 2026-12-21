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
it; ``names_only`` takes the server's folder out of a message.
``locked_values`` are the numbers of the setup a track decides, shown
greyed; ``timeline`` is the movement's span and the bite's two instants.
``VideoProgress`` is what the tracker says of its progress.

Once a video run has results: ``video_table_rows`` are the results table's
rows, every number through the terminal table's own cells
(``video.report.row_cells``), with a ``VIDEO_COLUMNS`` count of warnings;
``video_first_to_watch`` picks the row that plays first. A watched row plays
its recorded or its adjusted movement (``VARIANTS``; ``movements`` are the
ones it offers, ``default_variant`` the one it plays first),
sampled for playback in the clip's time by ``video_frames`` (any movement by
``movement_frames``) and named by ``variant_title``. ``video_notes`` are the
sentences shown with every video result, ``video_report_files`` the three
files the command line's ``--out`` writes, and ``video_generate`` a holder
on a model of its own with what its files and the page say about it.

Lengths are in centimetres, times in seconds, as the field names say.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from easybite.evaluate import run_files
from easybite.gui.state import (_UNSAFE, MAX_NAME_CHARS, PLAYBACK_FPS, FieldError, GuiState, _check_utensil,
                                holder_shape, playback_times)
from easybite.holder.assemble import Holder, HolderRequest
from easybite.holder.replay import Replay
from easybite.model import SimModel
from easybite.pose import Pose
from easybite.report import pose_words
from easybite.values import ConfigError
from easybite.video.bite import NO_BITE, NO_TIME_BEFORE_MOUTH
from easybite.video.io import read_track
from easybite.video.optimize import Prepared, TrackedPoseResult, prepare
from easybite.video.report import CLAIMS, COLUMNS, SEARCH_NOTE, holder_notes, pose_lines, row_cells, write_result
from easybite.video.run import tracked_holder, tracked_prepared
from easybite.video.track import tracking_warnings
from easybite.video.types import Track

MAX_CLIP_BYTES = 150_000_000            # an uploaded clip
CLIP_TYPES = (".mp4", ".mov")
TRACK_TYPES = (".json",)
HAND_POSTURES = {"clip": "From the clip", "default": "Default"}
# The start of NO_TIME_BEFORE_MOUTH, before its first number: the sentence as raised has its numbers filled in.
_NO_TIME_BEFORE_MOUTH_START = NO_TIME_BEFORE_MOUTH.split("{", 1)[0]
# The results table's columns: the terminal table's, with how many warnings a pose has before its status.
VIDEO_COLUMNS: tuple[tuple[str, str], ...] = (*COLUMNS[:-1], ("warnings", "warnings"), COLUMNS[-1])
VARIANTS = ("recorded", "adjusted")
CANCELLED = "The search was cancelled; a cancelled video search keeps no results."
_TIME_EPS = 1e-9
_PATH_CHAR = r"[^\s'\"/\\:,;()\[\]]"   # a character of one part of a path, as a message quotes it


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


def names_only(message: str, folder: Path) -> str:
    """``message`` with each path inside ``folder`` replaced by its file's name, and ``folder`` itself left out.

    What the server says of its files names them as the user does, never by
    the server's temporary folder.
    """
    root = re.escape(str(folder))
    pattern = re.compile(rf"{root}(?!{_PATH_CHAR})((?:[/\\]{_PATH_CHAR}+)*)")
    return pattern.sub(lambda m: re.split(r"[/\\]", m.group(1))[-1], message)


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


# --- a video run's results ------------------------------------------------------------------------------------

def video_playable(r: TrackedPoseResult) -> bool:
    """Whether a row can be watched: any pose but a rejected one, which has no movement to show the utensil on."""
    return r.status != "rejected"


def video_first_to_watch(rows: Sequence[tuple[str, TrackedPoseResult]]) -> str | None:
    """The label of the first feasible row in the order given (the search's own), else of the first playable one."""
    for wanted in (lambda r: r.status == "feasible", video_playable):
        label = next((label for label, r in rows if wanted(r)), None)
        if label is not None:
            return label
    return None


def movements(r: TrackedPoseResult) -> tuple[str, ...]:
    """The movements a watched row offers (keys of ``VARIANTS``): the recorded one, and the adjusted one if it has one.

    A rejected pose has no adjusted movement, nor any movement to play: it is never watched.
    """
    return tuple(v for v in VARIANTS if v == "recorded" or (video_playable(r) and r.Q_adjusted is not None))


def default_variant(r: TrackedPoseResult) -> str:
    """The movement a watched row plays first: the adjusted one when the pose has one, else the recorded one."""
    return movements(r)[-1]


def video_table_rows(rows: Sequence[tuple[str, TrackedPoseResult]]) -> list[dict]:
    """The results table's rows, in the order given: the terminal table's cells of each (``row_cells``), and more.

    Each row also holds its ``label``; ``warnings``, how many warnings the
    pose has (empty for none); whether it can be watched (``playable``);
    ``exportable`` (never: a video run has no reference file) and ``points``
    (none: a video run has one movement); its six pose numbers in words
    (``report.pose_words``); and ``lines``, what the opened row says: the
    reason, then the recorded, adjusted and change lines of the terminal's
    ``pose_lines``, then the warnings.
    """
    out = []
    for label, r in rows:
        # pose_lines gives the label's line, the option and the reason first; the rest are indented, warnings dashed.
        lines = [r.reason, *(line.removeprefix("  ").removeprefix("- ") for line in pose_lines(label, r)[3:])]
        out.append({**row_cells(label, r), "warnings": str(len(r.warnings)) if r.warnings else "", "label": label,
                    "playable": video_playable(r), "exportable": False, "pose_words": pose_words(r.pose),
                    "points": [], "lines": lines})
    return out


def movement_frames(sim: SimModel, times_s: np.ndarray, Q: np.ndarray, phases: Sequence[str],
                    fps: int = PLAYBACK_FPS) -> tuple[list[dict], list[float], list[str]]:
    """A movement on the grid ``times_s`` (postures ``Q``, ``phases``) as drawing frames every ``1/fps`` s.

    The instants run from the first instant of ``times_s`` to its last, in the
    clip's time; each joint angle is interpolated linearly between grid
    instants, and each instant takes the phase of the last grid instant at or
    before it. Returns the frames (``SimModel.frame``), their instants and
    their phases. The utensil is drawn at the pose set on ``sim``.
    """
    grid = np.asarray(times_s, dtype=float)
    Q = np.asarray(Q, dtype=float)
    times = float(grid[0]) + playback_times(float(grid[-1] - grid[0]), fps)
    times[-1] = float(grid[-1])
    postures = np.column_stack([np.interp(times, grid, Q[:, j]) for j in range(Q.shape[1])])
    before = np.searchsorted(grid, times + _TIME_EPS, side="right") - 1
    return [sim.frame(q) for q in postures], [float(t) for t in times], [phases[i] for i in before]


def video_frames(sim: SimModel, r: TrackedPoseResult, variant: str) -> tuple[list[dict], list[float], list[str]]:
    """``r``'s recorded or adjusted movement (``variant``) as ``movement_frames``, with ``r``'s pose set on ``sim``.

    A rejected pose has no movement to play, and a pose with no adjusted
    movement none of that variant: ``ValueError``, as for a variant not in
    ``VARIANTS``.
    """
    if variant not in VARIANTS:
        raise ValueError(f"the movement is one of {', '.join(VARIANTS)}, got {variant!r}")
    Q = r.Q_recorded if variant == "recorded" else r.Q_adjusted
    if not video_playable(r) or Q is None:
        raise ValueError(f"this pose has no {variant} movement to play")
    sim.set_pose(r.pose)
    return movement_frames(sim, r.times_s, Q, r.phases)


def variant_title(label: str, r: TrackedPoseResult, variant: str) -> str:
    """What the caption says is playing: the row's label and which movement, the adjusted one with its change.

    ``ValueError`` for the adjusted movement of a pose without one, and for a
    variant not in ``VARIANTS``.
    """
    if variant == "recorded":
        return f"{label}, recorded movement"
    if variant != "adjusted" or r.change is None:
        raise ValueError(f"this pose has no {variant} movement")
    return f"{label}, adjusted movement (changed by {r.change.rms_deg:.1f} degrees RMS)"


def video_notes(run: VideoRun, searched: bool) -> list[str]:
    """The sentences shown with every video result: what was weak in the tracking, a search's note, the claims."""
    tracking = tracking_warnings(run.prepared.track, run.prepared.defaults)
    return [*tracking, *([SEARCH_NOTE] if searched else []), *CLAIMS]


def video_report_files(run: VideoRun, rows: Sequence[tuple[str, TrackedPoseResult]],
                       searched: bool) -> dict[str, bytes]:
    """The three files the command line's ``--out`` writes for ``rows`` (``write_result``), by file name."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_result(Path(tmp), run.prepared, rows, track_path=run.track_path, hand_posture=run.hand_posture,
                             mouth_time_s=run.mouth_time_s, load_time_s=run.load_time_s, searched=searched)
        return {path.name: path.read_bytes() for path in paths}


def video_generate(run: VideoRun, pose: Pose, request: HolderRequest
                   ) -> tuple[Holder, Replay | None, object, dict]:
    """The holder for ``pose`` on ``run``, built as the command line's ``holder --track`` builds it.

    The work is done on a new ``Prepared`` of ``run``'s track and run, never on
    ``run.prepared``. Returns the holder, its replay on the adjusted movement
    (``None`` when there was none), the mesh to draw (``holder_shape``, ``None``
    when not built) and the notes its files and the page give
    (``video.report.holder_notes``).
    """
    prepared = prepare(run.prepared.track, run.prepared.cfg)
    holder, replay, result = tracked_holder(prepared, pose, request)
    notes = holder_notes(prepared, result, replay is not None, track_name=run.track_path.name,
                         hand_posture=run.hand_posture, mouth_time_s=run.mouth_time_s, load_time_s=run.load_time_s)
    return holder, replay, holder_shape(holder), notes
