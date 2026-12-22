"""The ``easybite`` command: score one pose, search poses, look at the model, start the interface, list presets,
write a holder's pocket test, build a holder, track a clip of the person eating.

``easybite score --pose TF,OP,TT,SW,TU,RO`` scores one pose over every
ticked dish and tested dish position and prints the results table;
``easybite search`` searches poses and prints the short list. Both take
the common options, which describe the run: the person (``--height`` in
centimetres, ``--weight`` in kilograms, ``--arm``), the conditions, any
``--set KEY=VALUE`` overrides, the utensil, the scoop styles allowed, the
dishes and the scene (every distance in centimetres). The six pose numbers
are millimetres and degrees, in the order of ``pose.POSE_FIELDS``.
``--out DIR`` writes ``result.json`` and ``report.html`` there.

``easybite holder --hand PATH`` builds the holder on a mesh of the person's
own hand, with the band shaped to it unless ``--clip`` names another.

``easybite track`` turns a phone clip of the person eating, or a track
file, into a track file; ``--track FILE`` on ``score``, ``search`` and
``holder`` judges poses against the movement it recorded. These video
commands are in ``video.commands``, imported only when one is run; without
``--track`` the other commands are as they were.

Exit codes: 0 when the run finished (a pose with no movement found is a
result); 2 for a mistake in what was asked (a ``ConfigError``: the message
on standard error, no traceback), and for ``presets`` when a condition of
the user's own could not be read (the rest are still listed); 1 for an
internal error, and also when the scored pose (or, in a search, every
pose) ended in an ``error``; 130 when interrupted (Ctrl-C).

A pose may be given as ``--pose -5,15,20,20,0,0`` as well as
``--pose=-5,15,20,20,0,0`` (the same for ``--baseline``): ``main`` joins
the option with a following value that starts like a number, which argparse
would otherwise take for an option. The ``--out`` and ``--export-reference``
folders are created once the run and pose have been checked and before
anything is solved, so a folder that cannot be made stops the run at once.
``holder`` is the exception: its ``--out`` folder is made only for a holder
that was built, after it was built, so a refusal or an error leaves no folder.

Importing this module sets the thread-count variables to one
(``threads.one_numerical_thread``) before its own imports load NumPy,
SciPy, CasADi and MuJoCo, so every command solves with one numerical thread
and gives the same numbers whatever the number of cores; ``main`` sets them
again. It has to happen here, at import: the console script imports this
module, and with it NumPy and SciPy, before it calls ``main``. Nothing else
runs at import: the search's worker processes are started with ``spawn``,
which may import this module again.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

from easybite.threads import one_numerical_thread

one_numerical_thread()      # before the imports below load the numerical libraries

from easybite import model
from easybite.condition import list_presets, load_condition
from easybite.evaluate import PoseResult, RunConfig, build, evaluate_pose, run_defaults, run_files, run_settings
from easybite.model import SimModel
from easybite.person import ARMS, Person
from easybite.pose import POSE_FIELDS, Pose
from easybite.reference import export_reference
from easybite.report import (YOUR_POSE, check_words, pose_option, search_extra, search_rows,
                             terminal_table, write_report_html, write_result_json)
from easybite.scene import DISHES, SceneSetup, validate_scene
from easybite.search import Robustness, SearchProgress, SearchResult, search, search_settings
from easybite.solver import idle_posture
from easybite.utensil import KINDS
from easybite.values import ConfigError

SCOOP_STYLES = ("pitch", "roll")
RESULT_FILE = "result.json"
REPORT_FILE = "report.html"
_BACKBONES = ("dinov3", "vith")             # video.backend.BACKBONES, not imported here
POSE_OPTIONS = ("--pose", "--baseline")     # options whose value is six numbers, the first possibly negative
_STARTS_LIKE_A_NUMBER = re.compile(r"\s*[-+]?\.?\d")
# The scene options: (option, SceneSetup field), every value in centimetres.
_SCENE_OPTIONS = (
    ("--from-edge", "from_edge_cm", "distance from the table's near edge to the dish centre"),
    ("--sideways", "sideways_cm", "distance of the dish centre from the table's centre line, toward the eating arm"),
    ("--radius", "radius_cm", "radius of the ring of further tested dish positions (0: the selected one only)"),
    ("--seat-height", "seat_height_cm", "seat height"),
    ("--table-height", "table_height_cm", "table height"),
    ("--edge-distance", "edge_distance_cm", "distance from the front of the trunk to the table's near edge"),
)


# --- reading the command line ----------------------------------------------------------------------

def _words(field: str) -> tuple[str, str]:
    """A pose field's name in words and its unit: ``"tilt_up_deg"`` gives ``("tilt up", "°")``."""
    name, unit = field.rsplit("_", 1)
    return name.replace("_", " "), "°" if unit == "deg" else f" {unit}"


_POSE_HELP = ", ".join(f"{name} ({unit.strip()})" for name, unit in map(_words, POSE_FIELDS))


def _number(text: str, where: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ConfigError(f"{where}: {text.strip()!r} is not a number") from None
    if not math.isfinite(value):
        raise ConfigError(f"{where}: the value must be a finite number, got {text.strip()!r}")
    return value


def _pose(text: str, option: str) -> Pose:
    parts = text.split(",")
    if len(parts) != len(POSE_FIELDS):
        raise ConfigError(f"{option} takes {len(POSE_FIELDS)} numbers separated by commas: {_POSE_HELP}; "
                          f"got {text!r}")
    return Pose(*(_number(p, f"{option} {field}") for p, field in zip(parts, POSE_FIELDS)))


def _override(text: str) -> tuple[str, float | str]:
    key, sep, value = text.partition("=")
    key, value = key.strip(), value.strip()
    if not sep or not key or not value:
        raise ConfigError(f"--set takes KEY=VALUE, such as joint.elbow_bend.range_max=100; got {text!r}")
    if key == "hand_posture":
        return key, value
    return key, _number(value, f"--set {key}")


def _search_counts(text: str) -> tuple[int, int]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2 or not all(p.isdecimal() for p in parts):
        raise ConfigError(f"--poses takes two whole numbers separated by a comma (round 1, round 2), got {text!r}")
    return int(parts[0]), int(parts[1])


def _config(args: argparse.Namespace) -> RunConfig:
    """The run the common options describe; an option not given keeps ``RunConfig``'s default."""
    person = Person(**{name: value for name, value in (("height_cm", args.height), ("weight_kg", args.weight),
                                                       ("arm", args.arm)) if value is not None})
    scene = SceneSetup(**{field: getattr(args, field) for _, field, _ in _SCENE_OPTIONS
                          if getattr(args, field) is not None})
    if args.dish:
        scene = replace(scene, dishes=tuple(args.dish))
    if args.utensil not in KINDS and not Path(args.utensil).is_file():
        raise ConfigError(f"utensil file {args.utensil} not found; give spoon, fork or the path of an STL file")
    cfg = RunConfig(person=person, overrides=tuple(_override(s) for s in args.set), utensil=args.utensil,
                    scene=scene, check_hand=not args.no_hand_check)
    if args.condition:
        cfg = replace(cfg, conditions=tuple(args.condition))
    if args.scoop:
        cfg = replace(cfg, scoop_styles=tuple(dict.fromkeys(args.scoop)))
    return cfg


def _joined_pose_values(argv: Sequence[str]) -> list[str]:
    """``argv`` with ``--pose VALUE`` written ``--pose=VALUE`` when VALUE starts like a number (``-5,15,…``)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in POSE_OPTIONS and i + 1 < len(argv) and _STARTS_LIKE_A_NUMBER.match(argv[i + 1]):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def _checked_model(cfg: RunConfig) -> SimModel:
    """The run's model, built after its scene is checked: a mistake in the run is reported before anything else."""
    validate_scene(cfg.scene, run_defaults(cfg))
    return build(cfg)


def _make_folder(folder: str | None, option: str) -> Path | None:
    if folder is None:
        return None
    path = Path(folder)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ConfigError(f"{option} {folder}: cannot create the folder: {e.strerror or e}") from None
    return path


# --- writing ---------------------------------------------------------------------------------------

def _pose_numbers(pose: Pose) -> str:
    return ", ".join(f"{name} {round(getattr(pose, field), 1) + 0.0:.1f}{unit}"
                     for field, (name, unit) in zip(POSE_FIELDS, map(_words, POSE_FIELDS)))


def _write(out: Path, cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]], extra: dict | None = None) -> None:
    write_result_json(out / RESULT_FILE, cfg, rows, extra)
    write_report_html(out / REPORT_FILE, cfg, rows, extra)
    print(f"\nWrote {out / RESULT_FILE} and {out / REPORT_FILE}.")


class _ProgressLine:
    """The search's progress as one line on ``stream``: rewritten in place on a terminal, else one line each."""

    def __init__(self, stream: TextIO) -> None:
        self.stream, self.in_place, self.written, self.width = stream, stream.isatty(), False, 0

    def __call__(self, p: SearchProgress) -> None:
        self.show(f"Scored {p.done} of {p.total} poses")

    def show(self, text: str) -> None:
        """``text`` as the line, padded on a terminal to cover a longer line before it."""
        self.stream.write(f"\r{text.ljust(self.width)}" if self.in_place else f"{text}\n")
        self.stream.flush()
        self.written, self.width = True, max(self.width, len(text))

    def end(self) -> None:
        if self.in_place and self.written:
            self.stream.write("\n")
            self.stream.flush()


# --- the commands ----------------------------------------------------------------------------------

_TRACK_ONLY = (("--hand-posture", "hand_posture"), ("--mouth-time", "mouth_time"), ("--load-time", "load_time"))


def _without_track(args: argparse.Namespace) -> None:
    """Refuse the options that go with ``--track`` when it is not given."""
    if given := sorted(option for option, dest in _TRACK_ONLY if getattr(args, dest) is not None):
        raise ConfigError(f"{', '.join(given)} goes with --track")


def _track(args: argparse.Namespace) -> int:
    from easybite.video import commands         # imported here: the other commands do not need the video modules
    return commands.track(args)


def _track_setup(args: argparse.Namespace) -> int:
    from easybite.video import commands
    return commands.track_setup(args)


def _presets(args: argparse.Namespace) -> int:
    """Every condition with its description; one that cannot be read says why on its own line.

    The list goes on past an unreadable condition of the user's own; the
    exit code is then 2, as for any mistake in what easybite was given.
    """
    names = list_presets()
    width = max(map(len, names))
    unreadable = 0
    for name in names:
        try:
            text = load_condition(name).description
        except ConfigError as e:
            unreadable += 1
            text = f"cannot be read: {_one_line(e)}"
        print(f"{name.ljust(width)}  {text}")
    if unreadable:
        what = ("condition of your own could not be read; its line above says why" if unreadable == 1 else
                "conditions of your own could not be read; their lines above say why")
        raise ConfigError(f"{unreadable} {what}")
    return 0


def _score(args: argparse.Namespace) -> int:
    if args.track is not None:
        from easybite.video import commands
        return commands.score(args)
    _without_track(args)
    cfg = _config(args)
    pose = _pose(args.pose, "--pose")
    sim = _checked_model(cfg)
    run_files(cfg)              # the files a saved result keeps: a refusal there comes now, not after solving
    out = _make_folder(args.out, "--out")
    reference = _make_folder(args.export_reference, "--export-reference")
    result = evaluate_pose(cfg, pose, sim)
    rows = [(YOUR_POSE, result)]
    print(terminal_table(rows, run_settings(cfg)))
    if out is not None:
        _write(out, cfg, rows)
    if reference is not None:
        export_reference(reference, cfg, pose, label=YOUR_POSE)
        print(f"\nWrote the reference files to {reference}.")
    return 1 if result.status == "error" else 0


def _search_lines(result: SearchResult, labeled: Sequence[tuple[str, PoseResult, Robustness | None]]) -> list[str]:
    """Each pose's six numbers and pose-error check, then the counts by status and the caveat."""
    width = max((len(label) for label, _, _ in labeled), default=0)
    lines = ["", "Poses (millimetres and degrees in the palm frame; the --pose option repeats them exactly):"]
    for label, r, check in labeled:
        tail = "" if check is None else f", pose-error check: {check_words(check)}"
        lines.append(f"{label.ljust(width)}  {_pose_numbers(r.pose)}{tail}")
        lines.append(f"{''.ljust(width)}  {pose_option(r.pose)}")
    if not result.shortlist:
        lines.append("No pose was feasible, so the short list is empty.")
    lines += ["", "Tried poses by status: " + ", ".join(f"{n} {status}" for status, n in result.counts.items()) + ".",
              result.caveat]
    return lines


def _search(args: argparse.Namespace) -> int:
    if args.track is not None:
        from easybite.video import commands
        return commands.search(args)
    _without_track(args)
    cfg = _config(args)
    baseline = None if args.baseline is None else _pose(args.baseline, "--baseline")
    settings = search_settings(run_defaults(cfg))
    if args.poses is not None:
        n1, n2 = _search_counts(args.poses)
        settings = replace(settings, n_round1=n1, n_round2=n2)
    if args.workers is not None:
        settings = replace(settings, workers=args.workers)
    _checked_model(cfg)         # a mistake in the run is reported here, once, rather than by every worker
    run_files(cfg)              # the files a saved result keeps: a refusal there comes now, not after the search
    out = _make_folder(args.out, "--out")
    progress = _ProgressLine(sys.stderr)
    try:
        result = search(cfg, settings, baseline=baseline, progress=progress)
    finally:
        progress.end()
    labeled = search_rows(result)
    rows = [(label, r) for label, r, _ in labeled]
    print(terminal_table(rows, run_settings(cfg)))
    print("\n".join(_search_lines(result, labeled)))
    if out is not None:
        _write(out, cfg, rows, search_extra(result, labeled))
    every = [*result.all_results, *([result.baseline] if result.baseline is not None else [])]
    return 1 if every and all(r.status == "error" for r in every) else 0


def _view(args: argparse.Namespace) -> int:
    cfg = _config(args)
    sim = _checked_model(cfg)
    if args.pose is not None:
        sim.set_pose(_pose(args.pose, "--pose"))
    model.view(sim, idle_posture(sim, run_defaults(cfg)))      # the interface's starting posture
    return 0


def _pocket_test(args: argparse.Namespace) -> int:
    from easybite.holder.output import write_pocket_test    # imported here: the other commands do not need it
    from easybite.holder.screw import check_screw_settings
    from easybite.holder.settings import holder_settings
    from easybite.values import load_defaults
    overrides = dict(_override(s) for s in args.set)
    # a refused setting stops the run before any folder is made
    check_screw_settings(holder_settings(load_defaults(), overrides))
    if args.utensil not in KINDS and not Path(args.utensil).is_file():
        raise ConfigError(f"utensil file {args.utensil} not found; give spoon, fork or the path of an STL file")
    out = _make_folder(args.out, "--out")
    for path in write_pocket_test(out, args.utensil, overrides):
        print(f"Wrote {path}")
    return 0


_NO_REPLAY = "The replay was not done: no solved movement was given (use --result and --label to replay one)."
_HOLDER_RUN_OPTIONS = "--result takes the run from the saved result, so no common option can be given with it"


def _given_common(args: argparse.Namespace, run_sets: Sequence[str]) -> list[str]:
    """The names of the common options ``args`` sets away from their defaults (``--set`` counts ``run_sets`` only)."""
    defaults = vars(_common().parse_args([]))
    given = {k: v for k, v in vars(args).items() if k in defaults and k != "set" and v != defaults[k]}
    return sorted(given) + (["set"] if run_sets else [])


def _holder_request(args: argparse.Namespace, holder_sets: Sequence[str]):
    """What the options ask of the holder; ``ConfigError`` for a contoured band without ``--hand`` or with ``--scale``.
    Without ``--clip`` the band is shaped to the hand given, or is the example band."""
    from easybite.holder.assemble import CONTOURED_CLIP, HolderRequest, check_contoured
    clip = args.clip if args.clip is not None else "example" if args.hand is None else CONTOURED_CLIP
    request = HolderRequest(
        clip=clip, hand=args.hand, scale=None if args.scale is None else _number(args.scale, "--scale"),
        closed_end=args.closed_end.replace("-", "_"),
        toward_fingers_mm=None if args.band_position is None else _number(args.band_position, "--band-position"),
        overrides=tuple(_override(s) for s in holder_sets), strap_openings=not args.no_strap_openings)
    check_contoured(request)
    return request


def _holder(args: argparse.Namespace) -> int:
    """Build the holder; only a built holder makes the ``--out`` folder and writes its files.

    The folder is made after the request is checked and the holder generated, so a mistake in what was asked
    (exit 2), a refused holder (exit 0) and an error (exit 1) leave no folder behind. A run taken from a saved
    result reads its own conditions from a scratch folder that is removed at the end.
    """
    from easybite.holder.assemble import generate_holder
    from easybite.holder.output import pose_from_result_file, write_holder
    from easybite.holder.replay import movements_from_file, replay
    overrides = [(text, _override(text)[0]) for text in args.set]
    holder_sets = [text for text, key in overrides if key.startswith("holder.")]
    run_sets = [text for text, key in overrides if not key.startswith("holder.")]
    if (args.pose is None) == (args.result is None):
        raise ConfigError("give either --pose or --result with --label")
    if args.track is not None or args.result is not None:
        from easybite.video.report import is_video_result
        if args.track is not None or is_video_result(Path(args.result)):
            from easybite.video import commands
            return commands.holder(args)
    _without_track(args)
    with tempfile.TemporaryDirectory(prefix="easybite-holder-") as scratch:
        if args.pose is not None:
            if args.label is not None:
                raise ConfigError("--label goes with --result; it cannot be given with --pose")
            cfg = _config(argparse.Namespace(**{**vars(args), "set": run_sets}))
            pose, entry = _pose(args.pose, "--pose"), None
        else:
            if args.label is None:
                raise ConfigError("--result needs --label, the label of the pose in the result file")
            if given := _given_common(args, run_sets):
                raise ConfigError(f"{_HOLDER_RUN_OPTIONS} (given: {', '.join('--' + g.replace('_', '-') for g in given)})")
            cfg, pose, entry = pose_from_result_file(Path(args.result), args.label, Path(scratch))
        request = _holder_request(args, holder_sets)
        holder = generate_holder(cfg, pose, request)
        run = None if entry is None else replay(cfg, holder, movements_from_file(entry))
        print(holder.reason)
        for warning in holder.warnings:
            print(f"Warning: {warning}")
        print(_NO_REPLAY if run is None else run.reason)
        if holder.outcome == "built":
            out = _make_folder(args.out, "--out")
            for path in write_holder(out, holder, run):
                print(f"Wrote {path}")
    return 1 if holder.outcome == "error" else 0


def _gui(args: argparse.Namespace) -> int:
    from easybite.gui import app        # imported here: the other commands do not need the interface's packages
    app.run(host=args.host, port=args.port)
    return 0


# --- the parser ------------------------------------------------------------------------------------

def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    run = p.add_argument_group("the run")
    run.add_argument("--condition", action="append", default=[], metavar="NAME",
                     help="a condition preset (see 'easybite presets') or a condition file; repeat to combine "
                          "(default: healthy)")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override one setting, such as joint.elbow_bend.range_max=100 (degrees) or "
                          "hand_posture=relaxed; repeatable")
    run.add_argument("--utensil", default=RunConfig().utensil, metavar="spoon|fork|PATH",
                     help="an example utensil or the path of an STL with its .toml description beside it "
                          "(default: %(default)s)")
    run.add_argument("--scoop", action="append", choices=SCOOP_STYLES, default=[],
                     help="a scoop style the spoon may use; repeatable (default: both)")
    run.add_argument("--no-hand-check", action="store_true",
                     help="score poses where the utensil passes through the hand instead of rejecting them")
    person = p.add_argument_group("the person")
    person.add_argument("--height", type=float, metavar="CM", help=f"height in centimetres "
                                                                   f"(default: {Person().height_cm:g})")
    person.add_argument("--weight", type=float, metavar="KG", help=f"weight in kilograms "
                                                                   f"(default: {Person().weight_kg:g})")
    person.add_argument("--arm", choices=ARMS, help=f"the eating arm (default: {Person().arm})")
    scene = p.add_argument_group("the scene (centimetres)")
    scene.add_argument("--dish", action="append", choices=DISHES, default=[],
                       help="a dish to test; repeatable (default: plate)")
    setup = SceneSetup()
    for option, field, words in _SCENE_OPTIONS:
        scene.add_argument(option, dest=field, type=float, metavar="CM",
                           help=f"{words}, in centimetres (default: {getattr(setup, field):g})")
    return p


def _tracked() -> argparse.ArgumentParser:
    """The options of a run taken from a track file, shared by ``score``, ``search`` and ``holder``."""
    p = argparse.ArgumentParser(add_help=False)
    video = p.add_argument_group("a recorded movement (see 'easybite track')")
    video.add_argument("--track", metavar="FILE",
                       help="a track file: judge poses against the movement it recorded; the person, the table and "
                            "the condition come from the clip")
    video.add_argument("--hand-posture", choices=("clip", "default"),
                       help="with --track, the hand: the fingers' posture while carrying in the clip, or the default "
                            "posture (default: clip)")
    video.add_argument("--mouth-time", metavar="S",
                       help="with --track, the instant the food reaches the mouth, in seconds from the clip's start "
                            "(default: found in the clip)")
    video.add_argument("--load-time", metavar="S",
                       help="with --track, the instant the food is taken up, in seconds from the clip's start "
                            "(default: found in the clip)")
    return p


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="easybite", description="Simulate a seated person eating with a utensil fixed to the palm, "
                                     "and score utensil poses.")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND", required=True)
    common, tracked = _common(), _tracked()
    pose_help = f"the six pose numbers separated by commas: {_POSE_HELP}"

    score = commands.add_parser("score", parents=[common, tracked], help="score one pose",
                                description="Score one pose over every ticked dish and tested dish position.")
    score.add_argument("--pose", required=True, metavar="TF,OP,TT,SW,TU,RO", help=pose_help)
    score.add_argument("--out", metavar="DIR", help=f"write {RESULT_FILE} and {REPORT_FILE} into DIR")
    score.add_argument("--export-reference", metavar="DIR",
                       help="write the hand and the utensil at the pose as STL files (palm frame, millimetres) "
                            "into DIR")
    score.set_defaults(run=_score)

    found = commands.add_parser("search", parents=[common, tracked], help="search poses for a short list",
                                description="Search utensil poses and print a short list, each pose checked "
                                            "for pose errors.")
    found.add_argument("--baseline", metavar="TF,OP,TT,SW,TU,RO", help=f"your own pose, scored beside the "
                                                                         f"search: {pose_help}")
    found.add_argument("--poses", metavar="N1,N2", help="how many poses to try in round 1 and in round 2")
    found.add_argument("--workers", type=int, metavar="N",
                       help="how many worker processes score poses (default: the CPU count minus 2)")
    found.add_argument("--out", metavar="DIR", help=f"write {RESULT_FILE} and {REPORT_FILE} into DIR")
    found.set_defaults(run=_search)

    view = commands.add_parser("view", parents=[common], help="open the MuJoCo viewer on the model",
                               description="Open MuJoCo's viewer on the model in the starting posture the "
                                           "interface draws (a starting posture, not a result).")
    view.add_argument("--pose", metavar="TF,OP,TT,SW,TU,RO", help=f"{pose_help} (default: all zero)")
    view.set_defaults(run=_view)

    test = commands.add_parser("pocket-test", help="write the pocket test piece, the screw and the utensil",
                               description="Write a small test piece (the pocket and its threaded boss, no band), "
                                           "the printed screw and the utensil, to print first and check the fit.")
    test.add_argument("--utensil", default=RunConfig().utensil, metavar="spoon|fork|PATH",
                      help="an example utensil or the path of an STL with its .toml description beside it "
                           "(default: %(default)s)")
    test.add_argument("--set", action="append", default=[], metavar="holder.KEY=VALUE",
                      help="override one holder setting, such as holder.clearance_mm=0.4 (millimetres); repeatable")
    test.add_argument("--out", required=True, metavar="DIR",
                      help="write pocket-test.stl, screw.stl and utensil.stl into DIR")
    test.set_defaults(run=_pocket_test)

    holder = commands.add_parser(
        "holder", parents=[common, tracked], help="write a printable palm-clip holder for a pose",
        description="Build the holder for a pose: a typed one (--pose, with the common options or with --track), or "
                    "one from a saved result (--result and --label), whose solved movements are replayed with the "
                    "holder attached (for a track, the recorded bite adjusted to the pose). A refused holder writes "
                    "no files and prints why.")
    holder.add_argument("--pose", metavar="TF,OP,TT,SW,TU,RO", help=pose_help)
    holder.add_argument("--result", metavar="FILE", help="a saved result.json to take the run and the pose from")
    holder.add_argument("--label", help="the label of the pose in --result")
    holder.add_argument("--hand", metavar="PATH",
                        help="a mesh of the person's own hand (.stl, .obj or .glb) with its .toml description beside it, "
                             "used in place of the model hand")
    holder.add_argument("--clip", metavar="contoured|example|PATH",
                        help="a band shaped to the hand given with --hand, the example band, or the path of a clip STL "
                             "with its .toml description (default: contoured with --hand, example without)")
    holder.add_argument("--scale", metavar="S", help="the clip's scale factor, 0.5 to 2 (default: fitted to the hand); "
                                                     "not for a contoured band")
    holder.add_argument("--closed-end", choices=("thumb", "little-finger"), default="thumb",
                        help="the side of the closed end (default: %(default)s)")
    holder.add_argument("--band-position", metavar="MM",
                        help="the band's position toward the fingers from the palm's centre, in millimetres "
                             "(default: from holder.band_toward_fingers_mm)")
    holder.add_argument("--no-strap-openings", action="store_true",
                        help="do not cut the hook-and-loop strap openings near the band's free ends")
    holder.add_argument("--out", required=True, metavar="DIR",
                        help="write holder.stl, screw.stl, pocket-test.stl, holder.json and README.txt into DIR")
    holder.set_defaults(run=_holder)

    track = commands.add_parser(
        "track", help="follow the person eating in a clip and write a track file",
        description="Follow the person eating in a phone clip (needs the video extra and a GPU) and write the track "
                    "file that --track takes. A track or landmarks file (.json) is tracked again from its landmarks, "
                    "on the CPU, with any new height, arm, camera pitch, body proportion or start and end; a track "
                    "file keeps the camera pitch and proportions typed when it was made unless new ones are given. "
                    "A clip's landmarks are written first, beside --out, as NAME.landmarks.json.")
    track.add_argument("source", metavar="CLIP_OR_TRACK", help="a video clip, or a track or landmarks file (.json)")
    track.add_argument("--out", required=True, metavar="FILE", help="the track file to write")
    track.add_argument("--height", metavar="CM", help="the person's height in centimetres (needed for a clip; "
                                                      "default for a track file: the file's)")
    track.add_argument("--arm", choices=ARMS, help="the eating arm (default: the track file's, else right)")
    track.add_argument("--camera-pitch", metavar="DEG", help="how far the camera looks down, in degrees "
                                                             "(default: measured from the person, or for a track "
                                                             "file the pitch typed when it was made)")
    track.add_argument("--start", metavar="S", help="where to start, in seconds of the clip (default: the clip's start; "
                                                    "for a track or landmarks file, its frames from then on)")
    track.add_argument("--end", metavar="S", help="where to stop, in seconds of the clip (default: the clip's end; "
                                                  "for a track or landmarks file, its frames up to then)")
    track.add_argument("--sample-fps", metavar="N", help="clip only: frames tracked per second "
                                                         "(default: video.sample_fps of the defaults)")
    track.add_argument("--backbone", choices=_BACKBONES, help=f"clip only: the tracker's backbone "
                                                              f"(default: {_BACKBONES[0]})")
    track.add_argument("--set", action="append", default=[], metavar="body.KEY=VALUE",
                       help="type one body proportion as a fraction of the height instead of the clip's, such as "
                            "body.forearm=0.16; repeatable (a track file keeps those typed when it was made)")
    track.set_defaults(run=_track)

    setup = commands.add_parser("track-setup", help="download the tracker's files, once",
                                description="Show the tracker's licences, ask to accept each, and download the "
                                            "tracker's files (needs the video extra and a Hugging Face login).")
    setup.add_argument("--backbone", choices=_BACKBONES, default=_BACKBONES[0],
                       help="the tracker's backbone (default: %(default)s)")
    setup.set_defaults(run=_track_setup)

    gui = commands.add_parser("gui", help="start the graphical interface in the browser")
    gui.add_argument("--port", type=int, default=8080, help="(default: %(default)s)")
    gui.add_argument("--host", default="127.0.0.1",
                     help="the address to listen on (default: %(default)s, this machine only)")
    gui.set_defaults(run=_gui)

    presets = commands.add_parser("presets", help="list the condition presets")
    presets.set_defaults(run=_presets)
    return parser


def _one_line(e: BaseException) -> str:
    return " ".join(str(e).split())


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command ``argv`` (default: the process's arguments) and return its exit code."""
    one_numerical_thread()              # again, in case a caller changed the variables after the import
    try:
        args = _parser().parse_args(_joined_pose_values(sys.argv[1:] if argv is None else list(argv)))
    except SystemExit as e:             # argparse has printed its message (or the help)
        return e.code if isinstance(e.code, int) else 0 if e.code is None else 2
    try:
        return args.run(args)
    except ConfigError as e:
        print(f"easybite: error: {_one_line(e)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("easybite: interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"easybite: internal error: {type(e).__name__}: {_one_line(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
