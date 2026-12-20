"""The video commands of ``easybite``: ``track``, ``track-setup``, and ``--track`` on ``score``, ``search``, ``holder``.

Spec 5.11. ``cli`` reads the command line and imports this module only for
these commands, so that level 1's commands start without the video modules.
Each function takes the parsed arguments and returns the exit code; a
mistake in what was given is a ``ConfigError``, as in ``cli``.

``track`` turns a clip (through the tracker of ``backend``) or the landmarks
of a track or landmarks file into a complete track file, and prints what it
says (``track.track_lines``). After the tracker has run on a clip, its
landmarks are written beside ``--out`` first (``landmarks_path``), so a
refusal after minutes of tracking loses nothing: that file can be tracked
again, with ``--start`` and ``--end`` choosing its frames. A whole track
file tracked again keeps the proportions and the camera pitch that were
typed when it was made, unless new ones are typed. With ``--track``,
``score``, ``search`` and ``holder`` take the run from the track
(``run.tracked_prepared``): the options that describe what the clip already
shows are refused, each group of them named in one sentence. What was weak
in the tracking (``track.tracking_warnings``) is printed once for the run. A
video result is written with ``report.write_result`` and read back by
``holder --result`` (``report.video_result_run``), which builds the same
run. A holder of a video run says which movement its replay used and how far
it is from the recorded one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from easybite.cli import (_HOLDER_RUN_OPTIONS, _SCENE_OPTIONS, _given_common, _holder_request, _make_folder, _number,
                          _override, _pose, _ProgressLine, _without_track)
from easybite.evaluate import run_files
from easybite.person import Person
from easybite.report import YOUR_POSE
from easybite.utensil import KINDS
from easybite.values import ConfigError, load_defaults, number
from easybite.video import backend
from easybite.video.io import read_landmarks, read_track, write_landmarks, write_track
from easybite.video.optimize import Prepared, TrackedPoseResult, score_pose
from easybite.video.proportions import BODY_KEYS
from easybite.video.report import STATUS_WORDS, terminal_table, tracked_rows, write_result
from easybite.video.run import tracked_prepared
from easybite.video.track import frames_between, make_track, track_lines, tracking_warnings
from easybite.video.types import SIDES

HEIGHT_NEEDED = "--height is needed: the person's height in centimetres"
CLIP_ONLY = "{options} needs the clip; a track file is already tracked"
CLIP_SAYS = "{options} cannot be given with --track: the clip already says it"
NOT_USED = "{options} cannot be given with --track: the video search does not use it"
LANDMARKS_WRITTEN = "Wrote the tracker's landmarks to {path}."
LANDMARKS_KEPT = "The tracker's landmarks are kept in {path} and can be given to 'easybite track' in place of the clip."
KEPT_FROM_FILE = "Kept from {name}, as typed when it was made: {what}."
# (option, argparse destination) of the common options the clip answers, and of those the video search has no use for
_CLIP_SAYS = (("--height", "height"), ("--weight", "weight"), ("--arm", "arm"), ("--condition", "condition"),
              ("--dish", "dish"), *((option, field) for option, field, _ in _SCENE_OPTIONS), ("--scoop", "scoop"))
_NOT_USED = (("--poses", "poses"), ("--workers", "workers"), ("--export-reference", "export_reference"))


def _given(args: argparse.Namespace, options) -> str:
    """The options of ``options`` that ``args`` sets, sorted and joined by commas; empty when none."""
    return ", ".join(sorted(option for option, dest in options if getattr(args, dest, None) not in (None, [])))


def _status_line(r: TrackedPoseResult) -> str:
    return f"Status: {STATUS_WORDS.get(r.status, r.status)}. {r.reason}"


# --- track ----------------------------------------------------------------------------------------------------

def _typed_body(settings: list[str]) -> dict[str, float]:
    typed = {}
    for text in settings:
        key, value = _override(text)
        if not key.startswith("body.") or key[len("body."):] not in BODY_KEYS or isinstance(value, str):
            raise ConfigError(f"--set takes body.KEY=VALUE here, KEY one of {', '.join(BODY_KEYS)} (a fraction of the "
                              f"height), such as body.forearm=0.16; got {text!r}")
        typed[key[len("body."):]] = value
    return typed


def landmarks_path(out: Path) -> Path:
    """Where ``track`` writes a clip's landmarks: beside ``out``, ``.landmarks.json`` in place of ``.json``."""
    name = out.name[:-len(".json")] if out.name.lower().endswith(".json") else out.name
    return out.with_name(name + ".landmarks.json")


def _kept_from_file(path: Path, typed_body: dict[str, float], pitch: float | None
                    ) -> tuple[dict[str, float], float | None, list[str]]:
    """A whole track file's typed proportions and typed camera pitch, where the command types none, and their words."""
    if "retarget" not in json.loads(path.read_text(encoding="utf-8")):       # a landmarks file: nothing was typed
        return typed_body, pitch, []
    made = read_track(path)
    kept = []
    if pitch is None and made.camera_pitch_from == "typed":
        pitch = made.camera_pitch_deg
        kept.append(f"camera pitch {pitch:.1f} degrees")
    typed_body = dict(typed_body)
    for key in made.body_typed:
        if key not in typed_body:
            typed_body[key] = made.body[key]
            kept.append(f"body.{key}={made.body[key]:g}")
    return typed_body, pitch, kept


def _file_person(path: Path, height_cm: float | None, arm: str | None) -> tuple[float, str]:
    """The typed height and arm, else the file's (a whole track's ``person``): a landmarks file has no height."""
    if height_cm is not None and arm is not None:
        return height_cm, arm
    person = json.loads(path.read_text(encoding="utf-8")).get("person")      # read_landmarks has read it as JSON
    person = person if isinstance(person, dict) else {}
    if height_cm is None:
        value = person.get("height_cm")
        if value is None:
            raise ConfigError(HEIGHT_NEEDED)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path} is not a track file easybite can read: person.height_cm should be a number.")
        height_cm = float(value)
    if arm is None:
        arm = person.get("arm", Person().arm)
        if arm not in SIDES:
            raise ConfigError(f"{path} is not a track file easybite can read: person.arm should be "
                              f"{' or '.join(SIDES)}.")
    return height_cm, arm


def _clip_landmarks(args: argparse.Namespace, clip: Path, out: Path, start_s: float | None, end_s: float | None):
    """The clip's landmarks from the tracker, its progress on standard error; ``Cancelled`` is an interruption."""
    sample_fps = (number(load_defaults(), "video", "sample_fps", least="positive") if args.sample_fps is None
                  else _number(args.sample_fps, "--sample-fps"))
    if not sample_fps > 0:
        raise ConfigError(f"--sample-fps must be above 0, got {args.sample_fps}")
    tracker = backend.get_backend(backbone=args.backbone or backend.BACKBONES[0])
    tracker.check_ready(backend.models_dir())
    if not clip.is_file():
        raise ConfigError(f"There is no clip {clip}.")
    _make_folder(str(out.parent), "--out")        # before the clip is tracked, which takes minutes
    line = _ProgressLine(sys.stderr)
    try:
        return tracker.track_video(clip, sample_fps=sample_fps, start_s=start_s, end_s=end_s,
                                   progress=lambda done, total, words: line.show(words))
    except backend.Cancelled:
        raise KeyboardInterrupt from None          # main says "interrupted" and exits with 130
    finally:
        line.end()


def track(args: argparse.Namespace) -> int:
    source, out = Path(args.source), Path(args.out)
    typed_body = _typed_body(args.set)
    height_cm = None if args.height is None else _number(args.height, "--height")
    pitch = None if args.camera_pitch is None else _number(args.camera_pitch, "--camera-pitch")
    start_s, end_s = (None if text is None else _number(text, option)
                      for text, option in ((args.start, "--start"), (args.end, "--end")))
    landmarks = None
    if source.suffix.lower() == ".json":
        clip_only = (("--sample-fps", "sample_fps"), ("--backbone", "backbone"))
        if given := _given(args, clip_only):
            raise ConfigError(CLIP_ONLY.format(options=given))
        raw = read_landmarks(source)
        if start_s is not None or end_s is not None:
            raw = frames_between(raw, start_s, end_s)
        height_cm, arm = _file_person(source, height_cm, args.arm)
        typed_body, pitch, kept = _kept_from_file(source, typed_body, pitch)
        if kept:
            print(KEPT_FROM_FILE.format(name=source.name, what=", ".join(kept)))
    else:
        if height_cm is None:
            raise ConfigError(HEIGHT_NEEDED)
        arm = args.arm or Person().arm
        raw = _clip_landmarks(args, source, out, start_s, end_s)
        landmarks = landmarks_path(out)
        try:
            write_landmarks(landmarks, raw)
        except OSError as e:
            raise ConfigError(f"cannot write the tracker's landmarks to {landmarks}: {e.strerror or e}") from None
        print(LANDMARKS_WRITTEN.format(path=landmarks), flush=True)
    try:
        made = make_track(raw, height_cm, arm, load_defaults(), camera_pitch_deg=pitch, typed_body=typed_body)
    except ConfigError as e:
        if landmarks is None:
            raise
        raise ConfigError(f"{e} {LANDMARKS_KEPT.format(path=landmarks)}") from None
    _make_folder(str(out.parent), "--out")
    try:
        write_track(out, made)
    except OSError as e:
        raise ConfigError(f"--out {out}: cannot write the file: {e.strerror or e}") from None
    print("\n".join(track_lines(made)))
    print(f"Wrote {out}")
    return 0


def track_setup(args: argparse.Namespace) -> int:
    backend.check_backbone(args.backbone)
    if not backend.extra_installed():
        raise ConfigError(backend.NEEDS_EXTRA)
    try:
        from easybite.video.setup import run_setup
    except ModuleNotFoundError as e:         # only the module itself missing; any other import error is itself
        if e.name != "easybite.video.setup":
            raise
        raise ConfigError(backend.NEEDS_EXTRA) from None
    run_setup(args.backbone)
    return 0


# --- score, search and holder with --track --------------------------------------------------------------------

def _run(args: argparse.Namespace, overrides: tuple) -> tuple[Prepared, dict]:
    """The run of ``--track`` and what ``write_result`` keeps of it, after the refusals of spec 5.11."""
    if given := _given(args, _CLIP_SAYS):
        raise ConfigError(CLIP_SAYS.format(options=given))
    if given := _given(args, _NOT_USED):
        raise ConfigError(NOT_USED.format(options=given))
    mouth, load = (None if text is None else _number(text, option)
                   for text, option in ((args.mouth_time, "--mouth-time"), (args.load_time, "--load-time")))
    if args.utensil not in KINDS and not Path(args.utensil).is_file():
        raise ConfigError(f"utensil file {args.utensil} not found; give spoon, fork or the path of an STL file")
    hand = args.hand_posture or "clip"
    prepared = tracked_prepared(read_track(Path(args.track)), utensil=args.utensil, hand_posture=hand,
                                overrides=overrides, check_hand=not args.no_hand_check, mouth_time_s=mouth,
                                load_time_s=load)
    run_files(prepared.cfg)         # the files a saved result keeps: a refusal there comes now, not after the search
    return prepared, {"track_path": Path(args.track), "hand_posture": hand, "mouth_time_s": mouth, "load_time_s": load}


def _write(out: Path | None, prepared: Prepared, rows, saved: dict, searched: bool = False) -> None:
    if out is not None:
        result, report, copy = write_result(out, prepared, rows, **saved, searched=searched)
        print(f"\nWrote {result}, {report} and {copy}.")


def _tracking(prepared: Prepared) -> list[str]:
    return tracking_warnings(prepared.track, prepared.defaults)


def score(args: argparse.Namespace) -> int:
    pose = _pose(args.pose, "--pose")
    prepared, saved = _run(args, tuple(_override(s) for s in args.set))
    out = _make_folder(args.out, "--out")
    result = score_pose(prepared, pose)
    rows = [(YOUR_POSE, result)]
    print(terminal_table(rows, _tracking(prepared)))
    print(f"\n{_status_line(result)}")
    _write(out, prepared, rows, saved)
    return 0


def search(args: argparse.Namespace) -> int:
    from easybite.video.search import search as tracked_search  # looked up here, so a test can stand in for it
    baseline = None if args.baseline is None else _pose(args.baseline, "--baseline")
    prepared, saved = _run(args, tuple(_override(s) for s in args.set))
    out = _make_folder(args.out, "--out")
    line = _ProgressLine(sys.stderr)
    try:
        result = tracked_search(prepared, baseline=baseline,
                                progress=lambda done, total, words: line.show(f"Step {done} of {total}: {words}"))
    finally:
        line.end()
    rows = tracked_rows(result)
    print(terminal_table(rows, _tracking(prepared), searched=True))
    if result.message:
        print(f"\n{result.message}")
    _write(out, prepared, rows, saved, searched=True)
    return 0


def holder(args: argparse.Namespace) -> int:
    """``holder --track FILE --pose POSE``, or ``holder --result`` of a video result: built as level 1's ``holder``."""
    from easybite.holder.output import write_holder
    from easybite.holder.replay import NOT_BUILT
    from easybite.video.report import CLAIMS, holder_notes, tracking_block, video_result_run
    from easybite.video.run import tracked_holder
    overrides = [(text, _override(text)[0]) for text in args.set]
    holder_sets = [text for text, key in overrides if key.startswith("holder.")]
    run_sets = [text for text, key in overrides if not key.startswith("holder.")]
    if args.track is not None:
        if args.pose is None:
            raise ConfigError("--track takes --pose, the pose to build the holder for; --result cannot be given "
                              "with it")
        if args.label is not None:
            raise ConfigError("--label goes with --result; it cannot be given with --pose")
        pose = _pose(args.pose, "--pose")
        prepared, saved = _run(args, tuple(_override(s) for s in run_sets))
    else:
        _without_track(args)
        if args.label is None:
            raise ConfigError("--result needs --label, the label of the pose in the result file")
        if given := _given_common(args, run_sets):
            raise ConfigError(f"{_HOLDER_RUN_OPTIONS} (given: {', '.join('--' + g.replace('_', '-') for g in given)})")
        prepared, pose, saved = video_result_run(Path(args.result), args.label)
    request = _holder_request(args, holder_sets)
    built, run, result = tracked_holder(prepared, pose, request)
    notes = holder_notes(prepared, result, run is not None, track_name=Path(saved["track_path"]).name,
                         hand_posture=saved["hand_posture"], mouth_time_s=saved["mouth_time_s"],
                         load_time_s=saved["load_time_s"])
    for line in tracking_block(notes["tracking_warnings"]):
        print(line)
    print(_status_line(result))
    print(built.reason)
    for warning in built.warnings:
        print(f"Warning: {warning}")
    if run is not None:
        print(notes["replay_line"])
        print(run.reason)
    else:
        print(NOT_BUILT if built.outcome != "built" else notes["replay_line"])
    print()
    print("\n".join(CLAIMS))
    if built.outcome == "built":
        out = _make_folder(args.out, "--out")
        for path in write_holder(out, built, run, notes):
            print(f"Wrote {path}")
    return 1 if built.outcome == "error" else 0
