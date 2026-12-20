"""What a person reads about a video run: a terminal table, ``result.json``, ``report.html`` and the track's copy.

Spec 5.11 and 6. A video run's rows are its poses, each a
``TrackedPoseResult`` with its label: ``YOUR_POSE`` for a baseline, then the
short list A, B, … (``tracked_rows``). Every pose shows two sets of numbers
side by side, each labelled: those of the recorded movement and those of the
movement stage 2 adjusted to complete the bite with the pose. The adjusted
numbers never stand in for the recorded ones. Each pose's reason and
warnings (the table plane's and the track's own bite warnings) are shown
with it, and every table, result file and report carries ``CLAIMS``: what
the numbers can and cannot say about the person.

``write_result`` writes ``result.json``, ``report.html`` and the track
file's bytes, as they are, as ``TRACK_COPY``, so that the folder alone is
enough to open the result again (``pose_from_video_result``). The result
keeps the track copy's SHA-256 and what ``run.tracked_config`` is given:
the utensil (as ``evaluate.saved_config`` names it, with its files' record
from ``evaluate.run_files`` for one given by file), the hand posture chosen,
whether the hand was checked, the user's own settings in the order given
(not the ``body.*`` and ``hand_posture`` entries, which come from the track)
and the instants typed, if any. ``"config"`` records the whole run. Numbers
are rounded to 6 decimals except the six pose numbers, the user's settings
and the instants typed, which are kept exactly so that the run and the pose
come back as they were. No folder of the user's is written, only file names; keys are
sorted and nothing depends on the clock, so the same run writes the same
bytes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from easybite.evaluate import run_defaults, run_files, saved_config
from easybite.holder.output import _stored_utensil
from easybite.model import DISTMAX_M
from easybite.pose import POSE_FIELDS, Pose
from easybite.report import _STYLE, YOUR_POSE, _clean, _e, pose_option, pose_words, short_list_label
from easybite.utensil import KINDS
from easybite.values import NOTICE, ConfigError
from easybite.video.io import _filename, _version, read_track, track_sha256
from easybite.video.optimize import PathMetrics, Prepared, TrackedPoseResult, prepare
from easybite.video.run import HAND_POSTURES, tracked_config
from easybite.video.search import TrackedSearchResult
from easybite.video.track import with_instants
from easybite.video.types import Track

CLAIMS = ("The numbers say how well the pose fits the tracked movement, not the person: a phone tracker places "
          "the hand to within centimetres.",
          "The table's height is estimated from the clip and is on the cautious side.",
          "Up is estimated; a constant stoop toward the camera is partly straightened.")
TRACK_COPY = "track.json"
RESULT_FILE, REPORT_FILE = "result.json", "report.html"      # the names cli.RESULT_FILE and cli.REPORT_FILE give
MODE = "video"
HEADINGS = ("pose", "mouth gap mm (recorded / adjusted)", "carry tilt deg, recorded (RMS / largest)",
            "change deg (RMS / largest)", "hand clearance mm", "status")
STATUS_WORDS = {"feasible": "feasible", "needs_adjustment": "needs adjustment", "infeasible": "infeasible",
                "rejected": "rejected"}
_FROM_THE_TRACK = ("body.", "hand_posture")     # override keys tracked_config takes from the track, not the user
_MM_PER_M = 1000.0


# --- rows and cells -------------------------------------------------------------------------------------------

def tracked_rows(result: TrackedSearchResult) -> list[tuple[str, TrackedPoseResult]]:
    """A video search's rows as shown and saved: the baseline (``YOUR_POSE``) if any, then the short list, A, B, …"""
    shortlist = [(short_list_label(i), r) for i, r in enumerate(result.shortlist)]
    return ([(YOUR_POSE, result.baseline)] if result.baseline is not None else []) + shortlist


def _cells(label: str, r: TrackedPoseResult) -> list[str]:
    """The row of ``r``, one cell per ``HEADINGS``; a rejected pose has no numbers."""
    status = STATUS_WORDS.get(r.status, r.status)
    if r.recorded is None or r.adjusted is None or r.change is None:
        return [label, "", "", "", "", status]
    rec, adj = r.recorded, r.adjusted
    return [label, f"{rec.mouth_gap_mm:.0f} / {adj.mouth_gap_mm:.0f}",
            f"{rec.carry_rms_tilt_deg:.0f} / {rec.carry_max_tilt_deg:.0f}",
            f"{r.change.rms_deg:.1f} / {r.change.max_deg:.1f}", f"{rec.clearance_mm['hand']:.1f}", status]


def _clearance(d_mm: float) -> str:
    return f"over {_MM_PER_M * DISTMAX_M:.0f}" if d_mm >= _MM_PER_M * DISTMAX_M else f"{d_mm:.1f}"


def _measures(m: PathMetrics) -> list[tuple[str, str, str]]:
    """``m``'s numbers in words: (name, value, unit)."""
    c = m.clearance_mm
    return [("mouth gap", f"{m.mouth_gap_mm:.1f}", "mm"), ("scoop gap", f"{m.scoop_gap_mm:.1f}", "mm"),
            ("mouth cone", f"{m.mouth_cone_deg:.0f}", "deg"), ("tilt at the mouth", f"{m.mouth_tilt_deg:.0f}", "deg"),
            ("carry tilt RMS", f"{m.carry_rms_tilt_deg:.0f}", "deg"),
            ("carry tilt largest", f"{m.carry_max_tilt_deg:.0f}", "deg"),
            ("trunk clearance", _clearance(c["trunk"]), "mm"), ("head clearance", _clearance(c["head"]), "mm"),
            ("table clearance", _clearance(c["table"]), "mm")]


def _change_words(r: TrackedPoseResult) -> str:
    ch = r.change
    return (f"change to the movement: RMS {ch.rms_deg:.1f} deg, largest {ch.max_deg:.1f} deg "
            f"({ch.max_joint.replace('_', ' ')} at {ch.max_time_s:.1f} s)")


def _pose_lines(label: str, r: TrackedPoseResult) -> list[str]:
    """Under the table: the pose's six numbers and option, its reason, both sets of numbers and its warnings."""
    lines = [f"{label}: {pose_words(r.pose)}", f"  {pose_option(r.pose)}", f"  {r.reason}"]
    if r.recorded is not None and r.adjusted is not None and r.change is not None:
        for name, m in (("recorded", r.recorded), ("adjusted", r.adjusted)):
            lines.append(f"  {name}: " + ", ".join(f"{what} {value} {unit}" for what, value, unit in _measures(m)))
        lines.append(f"  {_change_words(r)}")
    lines += [f"  - {w}" for w in r.warnings]
    return lines


def terminal_table(rows: Sequence[tuple[str, TrackedPoseResult]]) -> str:
    """``rows`` as an aligned text table, then each pose's numbers, reason and warnings, then the notice and ``CLAIMS``.

    The mouth gap is shown for the recorded and the adjusted movement side by
    side; each pose's lines below the table give both sets in full.
    """
    table = [list(HEADINGS)] + [_cells(label, r) for label, r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(HEADINGS))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    for label, r in rows:
        lines += ["", *_pose_lines(label, r)]
    return "\n".join([*lines, "", NOTICE, *CLAIMS])


# --- the saved result -----------------------------------------------------------------------------------------

def _metrics(m: PathMetrics | None) -> dict | None:
    if m is None:
        return None
    return {"mouth_gap_mm": m.mouth_gap_mm, "scoop_gap_mm": m.scoop_gap_mm, "mouth_cone_deg": m.mouth_cone_deg,
            "mouth_tilt_deg": m.mouth_tilt_deg, "carry_max_tilt_deg": m.carry_max_tilt_deg,
            "carry_rms_tilt_deg": m.carry_rms_tilt_deg, "clearance_mm": dict(m.clearance_mm)}


def _exact_pose(pose: Pose) -> dict[str, float]:
    return {field: float(getattr(pose, field)) + 0.0 for field in POSE_FIELDS}       # + 0.0: no -0.0


def _exact(value):
    """A setting's value as JSON data, unrounded: a list for a tuple."""
    if isinstance(value, (tuple, list)):
        return [_exact(v) for v in value]
    return float(value) if isinstance(value, float) else value


def _user_overrides(prepared: Prepared) -> list[tuple[str, object]]:
    return [(k, v) for k, v in prepared.cfg.overrides if not k.startswith(_FROM_THE_TRACK)]


def result_dict(prepared: Prepared, rows: Sequence[tuple[str, TrackedPoseResult]], *, track_sha256: str,
                hand_posture: str, mouth_time_s: float | None, load_time_s: float | None,
                track_name: str | None = None) -> dict:
    """``result.json``'s content: plain JSON data, numbers rounded to 6 decimals but those that rebuild the run.

    The six pose numbers, the user's settings and the instants typed are
    kept exactly, so that the run and the pose come back as they were.

    ``track_sha256`` is the SHA-256 of the track copy's bytes; ``track_name``
    the track file's own name (its file name alone is kept). ``hand_posture``
    is the choice the run was made with (``"clip"`` or ``"default"``), which
    must agree with ``prepared.cfg``: ``ValueError`` otherwise.
    ``mouth_time_s`` and ``load_time_s`` are the instants typed, or ``None``.
    """
    cfg = prepared.cfg
    has_clip_hand = any(k == "hand_posture" for k, _ in cfg.overrides)
    if hand_posture not in HAND_POSTURES or has_clip_hand != (hand_posture == "clip"):
        raise ValueError(f"the hand posture {hand_posture!r} is not the one the run was made with")
    poses = [{"label": label, "pose": None, "status": r.status, "reason": r.reason, "warnings": list(r.warnings),
              "recorded": _metrics(r.recorded), "adjusted": _metrics(r.adjusted), "change": r.change}
             for label, r in rows]
    d = _clean({
        "mode": MODE, "easybite_version": _version(), "notice": NOTICE, "claims": list(CLAIMS),
        "config": saved_config(cfg), "hand_posture": hand_posture,
        "run": {"utensil": saved_config(cfg)["utensil"], "check_hand": bool(cfg.check_hand), "overrides": []},
        "instants": {"mouth_time_s": mouth_time_s, "load_time_s": load_time_s},
        "track": {"file": TRACK_COPY, "sha256": track_sha256,
                  "name": None if track_name is None else _filename(track_name)},
        "poses": poses, **run_files(cfg)})
    d["run"]["overrides"] = [[k, _exact(v)] for k, v in _user_overrides(prepared)]
    d["instants"] = {"mouth_time_s": None if mouth_time_s is None else float(mouth_time_s),
                     "load_time_s": None if load_time_s is None else float(load_time_s)}
    for entry, (_, r) in zip(d["poses"], rows):
        entry["pose"] = _exact_pose(r.pose)
    return d


def _report_html(data: Mapping, rows: Sequence[tuple[str, TrackedPoseResult]]) -> str:
    """One self-contained HTML page: the notice and claims, the table, each pose's numbers, the run."""
    head = "".join(f"<th>{_e(h)}</th>" for h in HEADINGS)
    body = "".join("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in _cells(label, r)) + "</tr>" for label, r in rows)
    parts = ["<!DOCTYPE html>",
             '<html lang="en"><head><meta charset="utf-8"><title>easybite video report</title>'
             f"<style>{_STYLE}</style></head>",
             "<body><h1>easybite video report</h1>",
             f'<p class="notice">{_e(data["notice"])}</p>',
             "".join(f'<p class="notice">{_e(c)}</p>' for c in data["claims"]),
             "<h2>Results</h2>", f"<table><tr>{head}</tr>{body}</table>", "<h2>Each pose</h2>"]
    for label, r in rows:
        parts.append(f"<h3>{_e(label)}</h3><p>{_e(pose_words(r.pose))}</p><p><code>{_e(pose_option(r.pose))}"
                     f"</code></p><p>{_e(r.reason)}</p>")
        if r.recorded is not None and r.adjusted is not None and r.change is not None:
            cells = "".join(f"<tr><td>{_e(what)}, {_e(unit)}</td><td>{_e(rec)}</td><td>{_e(adj)}</td></tr>"
                            for (what, rec, unit), (_, adj, _) in zip(_measures(r.recorded), _measures(r.adjusted)))
            parts.append("<table><tr><th>measure</th><th>recorded movement</th><th>adjusted movement</th></tr>"
                         f"{cells}</table><p>{_e(_change_words(r))}.</p>")
        if r.warnings:
            parts.append("<ul>" + "".join(f"<li>{_e(w)}</li>" for w in r.warnings) + "</ul>")
    track, instants, run = data["track"], data["instants"], data["run"]
    about = [("track file", track["name"] or track["file"]), ("track copy", track["file"]),
             ("track SHA-256", track["sha256"]), ("utensil", run["utensil"]), ("hand posture", data["hand_posture"]),
             ("hand checked", "yes" if run["check_hand"] else "no"),
             ("mouth instant", "found in the clip" if instants["mouth_time_s"] is None
              else f"{instants['mouth_time_s']:g} s, typed"),
             ("load instant", "found in the clip" if instants["load_time_s"] is None
              else f"{instants['load_time_s']:g} s, typed"),
             *((f"setting {k}", json.dumps(v)) for k, v in run["overrides"]),
             ("easybite version", data["easybite_version"])]
    parts += ["<h2>About this run</h2>",
              "<table>" + "".join(f"<tr><td>{_e(k)}</td><td>{_e(v)}</td></tr>" for k, v in about) + "</table>",
              "</body></html>"]
    return "\n".join(parts) + "\n"


def write_result(folder: Path, prepared: Prepared, rows: Sequence[tuple[str, TrackedPoseResult]], *,
                 track_path: Path, hand_posture: str, mouth_time_s: float | None,
                 load_time_s: float | None) -> list[Path]:
    """Write ``result.json``, ``report.html`` and the track file's bytes as ``TRACK_COPY`` into ``folder``.

    The folder is made if need be. Returns the three paths, in that order.
    The track copy is the file at ``track_path`` byte for byte, and the
    SHA-256 the result keeps is of those bytes.
    """
    track_bytes = Path(track_path).read_bytes()
    data = result_dict(prepared, rows, track_sha256=hashlib.sha256(track_bytes).hexdigest(), hand_posture=hand_posture,
                       mouth_time_s=mouth_time_s, load_time_s=load_time_s, track_name=Path(track_path).name)
    text = json.dumps(data, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / RESULT_FILE, folder / REPORT_FILE, folder / TRACK_COPY]
    paths[0].write_text(text, encoding="utf-8")
    paths[1].write_text(_report_html(data, rows), encoding="utf-8")
    paths[2].write_bytes(track_bytes)
    return paths


# --- reading it back ------------------------------------------------------------------------------------------

def _read(path: Path) -> object:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror or e}") from None
    except ValueError:
        raise ConfigError(f"{path} is not a result file: it is not JSON") from None


def is_video_result(path: Path) -> bool:
    """Whether ``path`` is a video run's ``result.json`` (``"mode": "video"``); ``False`` for anything else."""
    try:
        data = _read(path)
    except ConfigError:
        return False
    return isinstance(data, dict) and data.get("mode") == MODE


def _number_or_none(x: object, what: str, path: Path) -> float | None:
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ConfigError(f"{path}: the {what} should be a number or null")
    return float(x)


def tracked_prepared(track: Track, *, utensil: str, hand_posture: str, overrides: tuple[tuple[str, object], ...],
                     check_hand: bool, mouth_time_s: float | None, load_time_s: float | None) -> Prepared:
    """``track`` prepared on its ordinary run, its bite found again at the typed instants if any.

    The instants are found with the run's own defaults (its settings
    applied); the run is then made on the track with that bite, since its
    table follows the bite.
    """
    cfg = tracked_config(track, utensil, hand_posture, overrides, check_hand)
    if mouth_time_s is not None or load_time_s is not None:
        track = with_instants(track, run_defaults(cfg), mouth_time_s=mouth_time_s, load_time_s=load_time_s)
        cfg = tracked_config(track, utensil, hand_posture, overrides, check_hand)
    return prepare(track, cfg)


def pose_from_video_result(path: Path, label: str) -> tuple[Prepared, Pose]:
    """The prepared run and the pose labelled ``label`` of the video result ``path``, from its folder alone.

    The track is ``TRACK_COPY`` beside ``path``, which must have the SHA-256
    the result keeps. The run is rebuilt with ``tracked_config`` from what
    the result keeps, the bite found again at the instants typed. A utensil
    given by file is looked up by its file name in the user's uploaded
    utensils folder and must be the one the run was made with, as level 1
    does for its own results. Raises ``ConfigError`` when the file cannot be
    read or is not a video result, the track copy is missing or differs, the
    utensil cannot be found, or there is no pose labelled ``label`` (the
    sentence names the labels the file has).
    """
    path = Path(path)
    data = _read(path)
    if not isinstance(data, dict) or data.get("mode") != MODE:
        raise ConfigError(f"{path} is not a video result: it does not say \"mode\": \"video\"")
    entries = [e for e in data.get("poses", []) if isinstance(e, dict)] if isinstance(data.get("poses"), list) else []
    labels = [str(e.get("label")) for e in entries]
    if label not in labels:
        raise ConfigError(f"no pose labelled {label!r}; the file has: {', '.join(labels)}")
    entry = entries[labels.index(label)]
    try:
        pose = Pose(**{field: float(entry["pose"][field]) for field in POSE_FIELDS})
    except (KeyError, TypeError, ValueError):
        raise ConfigError(f"{path}: the pose labelled {label!r} has no readable six pose numbers") from None

    copy = path.parent / TRACK_COPY
    if not copy.is_file():
        raise ConfigError(f"there is no {TRACK_COPY} beside {path}: a video result is opened with its track's copy")
    kept = data.get("track")
    if not isinstance(kept, dict) or kept.get("sha256") != track_sha256(copy):
        raise ConfigError(f"{copy} is not the track the result was run on: its SHA-256 differs")

    run, hand_posture, instants = data.get("run"), data.get("hand_posture"), data.get("instants")
    if not isinstance(run, dict) or not isinstance(instants, dict):
        raise ConfigError(f"{path}: the result does not keep what its run was made with (run and instants)")
    if hand_posture not in HAND_POSTURES:
        raise ConfigError(f"{path}: the hand posture should be one of {', '.join(HAND_POSTURES)}")
    utensil, check_hand, pairs = run.get("utensil"), run.get("check_hand"), run.get("overrides")
    if not isinstance(utensil, str) or not isinstance(check_hand, bool) or not isinstance(pairs, list) \
            or not all(isinstance(p, list) and len(p) == 2 and isinstance(p[0], str) for p in pairs):
        raise ConfigError(f"{path}: the utensil, the hand check and the settings of the run cannot be read")
    if utensil not in KINDS:
        utensil = _stored_utensil(data, utensil, path)
    overrides = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in pairs)
    prepared = tracked_prepared(read_track(copy), utensil=utensil, hand_posture=hand_posture, overrides=overrides,
                                check_hand=check_hand,
                                mouth_time_s=_number_or_none(instants.get("mouth_time_s"), "mouth instant", path),
                                load_time_s=_number_or_none(instants.get("load_time_s"), "load instant", path))
    return prepared, pose
