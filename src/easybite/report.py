"""What a person reads about a run: table cells, a terminal table, a result file and an HTML report.

``result_cells`` is the one formatter of a pose's row. The terminal table,
the HTML report and the screen all show its cells, so their numbers never
differ. A feasible pose shows its worst headline over every tested point:
angles in whole degrees (halves round up), the smallest margin with its
joint, the highest arm effort as a percentage with its joint, the scoop
styles used, the movement cost as a sort order (never a verdict) and RULA.
Any other pose shows no numbers, only its reason in the status cell; a
crash or timeout reads ``Error: …`` and never "No movement found".

Every report carries ``notices(settings)``: the notice, and the table-rest
note whenever a strength limit is below the healthy default.

The result file (``write_result_json``) holds, for every pose and every
tested point, the solver's outcome and counts, the scoop, the measures and
the movement stored every ``STORE_STEP_S`` seconds and at the last instant:
joint angles (degrees), holding torques (N·m) and the load the utensil puts
on the hand (``palm_wrench``: force in N and torque about the palm origin
in N·m, both in the palm frame). Those rows are the solver's own rows of
the fine verification grid, which holds every tenth of a second whenever
the bite's phase durations are whole multiples of its step; otherwise the
curve is sampled at the stored instants and the torques and wrench are
computed on the run's model as the solver computes them. ``sources`` gives
where every number of the run came from: the defaults after overrides
(``"user"`` for an overridden one), the joints after conditions and
overrides, a hand posture table, the scene setup (a dish position or
chair or table height that differs from its default is ``"user"``) and the
person (height, weight and arm: ``"user"`` where they differ from
``Person()``'s, otherwise ``"estimate"`` for the numbers and
``"definition"`` for the arm). A run that names a user's condition or an
uploaded utensil also keeps their contents (``evaluate.run_files``), so the
file is enough to run it again elsewhere; such files are named by their file
names alone (``evaluate.saved_config``), never by a path.
Numbers are rounded to 6 decimals, keys are sorted, and nothing depends on
the clock, so the same run writes the same bytes. A value that is not
finite, such as the margin of a body with no free joint, is written
``null``.

The terminal table is followed by a line for every tested point at which
no movement was found. The HTML report is one file that needs no network:
the notices, the results table, anything ``extra`` holds, for each pose
its six numbers and a table of every tested point (``point_rows``, the
page's expanded rows), the run's setup, for each pose a plot per joint of
its angle through the centre point's bite (phases shaded and named, the
scoop style in the title; PNG drawn with matplotlib's Agg canvas, embedded
in base64), then every value's source.
"""

from __future__ import annotations

import base64
import dataclasses
import html
import io
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from easybite.bite import external_force
from easybite.condition import JOINTS, Settings
from easybite.evaluate import PointResult, PoseResult, RunConfig, _combine, as_dict, build, run_defaults, \
    run_files, run_settings, saved_config
from easybite.holder.settings import CUSTOM_HAND_SETTINGS
from easybite.measures import Headline
from easybite.person import Person
from easybite.pose import POSE_FIELDS, Pose
from easybite.scene import SceneSetup
from easybite.search import Robustness, SearchResult
from easybite.solver import BiteResult, phase_at
from easybite.symbolic import params_of
from easybite.values import NOTICE, TABLE_REST_NOTE, Sourced

SCHEMA_VERSION = 1
YOUR_POSE = "your pose"                  # the label of the user's own pose: scored, or a search's baseline
COLUMNS: tuple[tuple[str, str], ...] = (
    ("pose", "pose"),
    ("shoulder_lift", "shoulder lift"),
    ("trunk_lean", "trunk lean"),
    ("neck_bend", "neck bend"),
    ("margin", "smallest margin"),
    ("effort", "highest effort"),
    ("scoop", "scoop"),
    ("sort_order", "sort order (not a verdict)"),
    ("rula", "RULA (coarse; made for healthy workers)"),
    ("status", "status"),
)
UNCONVERGED = "Cost may not be the lowest: the optimiser stopped early."
STORE_STEP_S = 0.1          # the result file stores the movement at this step, and at the last instant
_ON_GRID_S = 1e-9           # a fine-grid instant this close to a stored instant is that instant
_DECIMALS = 6
# Where the default person's numbers come from; a value that differs from ``Person()``'s is "user".
_PERSON_SOURCES = {"height_cm": "estimate", "weight_kg": "estimate", "arm": "definition"}
_PHASE_COLOURS = {"load": "#dbe9f6", "carry": "#e5f3dc", "mouth": "#fbe4d0", "return": "#ece1f3"}


# --- cells ----------------------------------------------------------------------------------------

def _words(joint: str) -> str:
    return joint.replace("_", " ")


def _whole(x: float) -> int:
    """``x`` to the nearest whole number, halves up."""
    return math.floor(x + 0.5)


def _degrees(x: float) -> str:
    return f"{_whole(x)}°"


def _margin(h: Headline) -> str:
    if not math.isfinite(h.margin_deg):
        return "no free joint"
    return f"{_degrees(h.margin_deg)} ({_words(h.margin_joint)})"


def _effort(h: Headline) -> str:
    if not h.effort_joint:
        return f"{_whole(100.0 * h.effort_share)}% (no free arm joint)"
    return f"{_whole(100.0 * h.effort_share)}% ({_words(h.effort_joint)})"


def result_cells(label: str, r: PoseResult) -> dict[str, str]:
    """The row of pose ``r`` labelled ``label``: one text cell per ``COLUMNS`` key, in that order.

    Only a feasible pose has numbers. Any other pose has the five measure
    cells, the sort order and RULA empty and its reason in ``status``,
    prefixed ``Error:`` for an error. A feasible pose with a point whose
    optimiser stopped early says so in ``status``.
    """
    cells = {key: "" for key, _ in COLUMNS}
    cells["pose"] = label
    cells["scoop"] = ", ".join(r.scoops_used)
    if r.status != "feasible":
        cells["status"] = f"Error: {r.reason}" if r.status == "error" else r.reason
        return cells
    h = r.worst
    cells.update(shoulder_lift=_degrees(h.shoulder_lift_deg), trunk_lean=_degrees(h.trunk_lean_deg),
                 neck_bend=_degrees(h.neck_bend_deg), margin=_margin(h), effort=_effort(h),
                 sort_order=f"{r.score:.3f}", rula=str(r.rula))
    if any(not p.bite.converged for p in r.points):
        cells["status"] = UNCONVERGED
    return cells


def point_label(point: PointResult, points: Sequence[PointResult]) -> str:
    """``point`` in words: its dish, which tested position it is, and where that is, in centimetres."""
    same_dish = [p for p in points if p.dish == point.dish]
    k = next(i for i, p in enumerate(same_dish) if p is point)
    where = "centre" if k == 0 else f"ring {k}"
    return (f"{point.dish}, {where} ({_cm(point.from_edge_m)} cm from the edge, "
            f"{_cm(point.sideways_m)} cm sideways)")


def _cm(x_m: float) -> str:
    return f"{round(x_m * 100.0, 1) + 0.0:g}"


def point_rows(result: PoseResult) -> list[dict]:
    """One row per tested point of ``result``, in the order tested: where it is and its cells.

    Each point is put through ``result_cells`` as a pose of that one point,
    so a point's numbers are formatted as a row's are and a point with no
    movement found shows its reason and no numbers. The ``pose`` cell names
    the point (``point_label``). The report's per-point tables and the
    page's expanded rows are both these rows.
    """
    rows = []
    for i, p in enumerate(result.points):
        cells = result_cells(point_label(p, result.points), _combine(result.pose, [p]))
        rows.append({**cells, "index": i, "dish": p.dish, "outcome": p.bite.outcome})
    return rows


def failing_point_lines(rows: Sequence[tuple[str, PoseResult]]) -> list[str]:
    """One line for each tested point of ``rows`` at which no movement was found or the solver failed."""
    lines = []
    for label, r in rows:
        for p in r.points:
            if p.bite.outcome != "found":
                reason = _combine(r.pose, [p]).reason
                lines.append(f"{label}: {'Error: ' if p.bite.outcome == 'error' else ''}{reason}")
    return lines


def _exact(x: float) -> str:
    return repr(float(x) + 0.0)          # + 0.0: no -0.0


def pose_words(pose: Pose) -> str:
    """The six pose numbers with their names and units, each exactly as ``pose_option`` and ``pose.json`` give it.

    ``toward fingers 0.0 mm, out of palm 15.0 mm, …, roll 0.0°``. The
    result file's ``pose`` holds the same numbers rounded to 6 decimals.
    """
    words = []
    for field in POSE_FIELDS:
        name, unit = field.rsplit("_", 1)
        words.append(f"{name.replace('_', ' ')} {_exact(getattr(pose, field))}{'°' if unit == 'deg' else ' mm'}")
    return ", ".join(words)


def short_list_label(i: int) -> str:
    """The label of the ``i``-th short-listed pose: A to Z, then AA, AB, …"""
    label = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        label = chr(ord("A") + r) + label
    return label


def pose_option(pose: Pose) -> str:
    """``pose`` as a ``--pose`` option that gives back exactly the same numbers."""
    return "--pose=" + ",".join(repr(float(getattr(pose, field))) for field in POSE_FIELDS)


def check_words(check: Robustness) -> str:
    """A pose-error check in words, the only place it is worded.

    ``held 12/12`` or ``did not hold: 9/12`` for a whole check; ``not
    checked`` when no shifted pose was tried and ``checked 7 of 12,
    cancelled`` when the search was cancelled part-way through the check,
    since neither says anything about the pose.
    """
    if check.n_tried == 0:
        return "not checked"
    if check.n_tried < check.n_expected:
        return f"checked {check.n_tried} of {check.n_expected}, cancelled"
    return f"held {check.n_feasible}/{check.n_tried}" if check.holds else \
        f"did not hold: {check.n_feasible}/{check.n_tried}"


def search_rows(result: SearchResult) -> list[tuple[str, PoseResult, Robustness | None]]:
    """A search's rows as shown and reported: the baseline (``YOUR_POSE``) if any, then the short list, A, B, …

    Each short-listed pose comes with its pose-error check; the baseline with ``None``.
    """
    shortlist = [(short_list_label(i), r, check) for i, (r, check) in enumerate(zip(result.shortlist,
                                                                                   result.robustness))]
    return ([(YOUR_POSE, result.baseline, None)] if result.baseline is not None else []) + shortlist


def search_extra(result: SearchResult, labeled: Sequence[tuple[str, PoseResult, Robustness | None]]) -> dict:
    """What a search's result file and report keep besides its rows: caveat, counts, checks and each exact pose.

    Each pose-error check is kept as numbers (``pose_error_checks``) and in
    the words ``check_words`` gives it (``pose_error_check_words``).
    """
    checks = {label: check for label, _, check in labeled if check is not None}
    return {"caveat": result.caveat, "counts": result.counts, "pose_error_checks": checks,
            "pose_error_check_words": {label: check_words(check) for label, check in checks.items()},
            "poses": {label: pose_option(r.pose) for label, r, _ in labeled}}


def notices(settings: Settings) -> list[str]:
    """The notice, and the table-rest note when any strength limit is below the healthy default."""
    return [NOTICE, TABLE_REST_NOTE] if settings.strength_reduced else [NOTICE]


def terminal_table(rows: Sequence[tuple[str, PoseResult]], settings: Settings | None = None) -> str:
    """``rows`` as an aligned text table, a line for each tested point with no movement, then the notices.

    The notices are ``notices(settings)``, the notice alone if ``None``. The
    table's status cell names a failed pose's first failing point; the lines
    under it (``failing_point_lines``) name every one.
    """
    table = [[heading for _, heading in COLUMNS]]
    table += [list(result_cells(label, r).values()) for label, r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(COLUMNS))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in table]
    lines.insert(1, "  ".join("-" * w for w in widths))
    failing = failing_point_lines(rows)
    if failing:
        lines += ["", "Tested points with no movement:", *failing]
    notes = [NOTICE] if settings is None else notices(settings)
    return "\n".join([*lines, "", *notes])


# --- plain data -----------------------------------------------------------------------------------

def _clean(x):
    """``x`` as JSON data: numbers rounded to 6 decimals, a number that is not finite as ``None``."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _clean(as_dict(x))
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, Mapping):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float):
        return round(x, _DECIMALS) + 0.0 if math.isfinite(x) else None     # + 0.0: no -0.0
    if x is None or isinstance(x, (bool, int, str)):
        return x
    raise TypeError(f"cannot write a {type(x).__name__} to the result file")


class _RunModel:
    """The run's model, built the first time a movement has to be recomputed off the fine grid."""

    def __init__(self, cfg: RunConfig, defaults: dict) -> None:
        self.cfg, self.defaults, self.sim = cfg, defaults, None

    def movement(self, pose: Pose, point: PointResult, times: np.ndarray) -> tuple[np.ndarray, ...]:
        """Postures, holding torques and palm wrenches at ``times``, computed as ``solver.solve_bite`` does."""
        bite = point.bite
        if bite.curve is None or bite.timeline is None or bite.scoop is None:
            raise ValueError("this movement has no curve to sample at the stored instants")
        if self.sim is None:
            self.sim = build(self.cfg)
        sim, tl = self.sim, bite.timeline
        sim.set_pose(pose)
        sim.set_dish(point.dish, point.from_edge_m, point.sideways_m)
        food_mass = params_of(sim, self.defaults).food_mass_kg
        Q = bite.curve.at(times)
        torques, wrenches = [], []
        for t, q in zip(times, Q):
            force = external_force(sim, tl, bite.scoop, float(t), self.defaults)
            food = food_mass if tl.segment_at(float(t)).food_on else 0.0
            torques.append(sim.holding_torque(q, force, food))
            wrenches.append(sim.palm_wrench(q, force, food))
        return Q, np.array(torques), np.array(wrenches)


def _stored_instants(T: float) -> np.ndarray:
    n = math.floor(T / STORE_STEP_S + _ON_GRID_S)
    times = np.arange(n + 1) * STORE_STEP_S
    if T - times[-1] > _ON_GRID_S:
        return np.append(times, T)
    times[-1] = T
    return times


def _movement(pose: Pose, point: PointResult, model: _RunModel) -> dict:
    bite = point.bite
    fine = np.asarray(bite.times, dtype=float)
    times = _stored_instants(float(fine[-1]))
    nearest = np.abs(fine[None, :] - times[:, None]).argmin(axis=1)
    if np.all(np.abs(fine[nearest] - times) <= _ON_GRID_S):
        times, Q, torques = fine[nearest], np.asarray(bite.Q)[nearest], np.asarray(bite.torques)[nearest]
        wrenches = None if bite.palm_wrenches is None else np.asarray(bite.palm_wrenches)[nearest]
    else:
        Q, torques, wrenches = model.movement(pose, point, times)
    return {
        "times_s": times,
        "phases": None if bite.timeline is None else [phase_at(bite, float(t)) for t in times],
        "joint_angles_deg": {name: np.degrees(Q[:, i]) for i, name in enumerate(JOINTS)},
        "torques_nm": {name: torques[:, i] for i, name in enumerate(JOINTS)},
        "palm_wrench": None if wrenches is None else {"force_n": wrenches[:, :3], "torque_nm": wrenches[:, 3:]},
    }


def _point_dict(pose: Pose, point: PointResult, model: _RunModel) -> dict:
    bite, scoop = point.bite, point.bite.scoop
    d = {
        "dish": point.dish, "from_edge_cm": 100.0 * point.from_edge_m, "sideways_cm": 100.0 * point.sideways_m,
        "outcome": bite.outcome, "message": bite.message, "blocker": bite.blocker,
        "n_starts": bite.n_starts, "n_refinements": bite.n_refinements, "converged": bite.converged,
        "attempts": bite.attempts, "cost": bite.cost, "measures": point.measures,
        "scoop_style": bite.scoop_style,
        "scoop_heading_deg": None if scoop is None else math.degrees(scoop.heading),
        "scoop_offset_cm": None if scoop is None else [100.0 * scoop.offset_x, 100.0 * scoop.offset_y],
        "times_s": None, "phases": None, "joint_angles_deg": None, "torques_nm": None, "palm_wrench": None,
    }
    if bite.outcome == "found":
        d.update(_movement(pose, point, model))
    return d


def _pose_dict(label: str, r: PoseResult, model: _RunModel) -> dict:
    return {"label": label, "pose": r.pose, "status": r.status, "reason": r.reason,
            "cells": result_cells(label, r), "worst": r.worst, "score": r.score, "rula": r.rula,
            "scoops_used": r.scoops_used, "points": [_point_dict(r.pose, p, model) for p in r.points]}


def pose_entry(cfg: RunConfig, label: str, r: PoseResult) -> dict:
    """The entry ``result.json`` keeps for ``r``, labelled ``label`` in a run of ``cfg``, exactly as
    ``write_result_json`` writes it (plain data, numbers rounded to 6 decimals): its movements are the stored
    samples, one every 0.1 s, that a holder's replay reads back (``holder.replay.movements_from_file``)."""
    return _clean(_pose_dict(label, r, _RunModel(cfg, run_defaults(cfg))))


def _sources(cfg: RunConfig, defaults: dict, settings: Settings) -> dict:
    def walk(node: Mapping) -> dict:
        return {k: v.source if isinstance(v, Sourced) else walk(v)
                for k, v in node.items() if isinstance(v, (Sourced, Mapping))}

    out = walk(defaults)
    # no run uses these
    out["holder"] = {k: v for k, v in out.get("holder", {}).items() if k not in CUSTOM_HAND_SETTINGS}
    out["joints"] = {name: dict(joint.sources) for name, joint in settings.joints.items()}
    if isinstance(settings.hand_posture, Mapping):
        out["hand_posture"] = {k: v.source for k, v in settings.hand_posture.items() if isinstance(v, Sourced)}
    person = Person()
    out["person"] = {name: "user" if getattr(cfg.person, name) != getattr(person, name) else default
                     for name, default in _PERSON_SOURCES.items()}
    scene = out.setdefault("scene", {})
    for f in dataclasses.fields(SceneSetup):
        default = defaults.get("scene", {}).get(f.name)
        if isinstance(default, Sourced):
            scene[f.name] = default.source if getattr(cfg.scene, f.name) == default.value else "user"
    return out


def result_dict(cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]], extra: dict | None = None) -> dict:
    """The result file's content: plain JSON data, every number finite and rounded to 6 decimals.

    ``rows`` are the run's poses, each with its label, in the order shown.
    ``extra`` (such as a search's counts and caveat) is kept under ``"extra"``.
    """
    defaults = run_defaults(cfg)
    settings = run_settings(cfg, defaults)
    model = _RunModel(cfg, defaults)
    d = {"schema_version": SCHEMA_VERSION, "notices": notices(settings), "config": saved_config(cfg),
         "sources": _sources(cfg, defaults, settings),
         "poses": [_pose_dict(label, r, model) for label, r in rows], **run_files(cfg)}
    if extra is not None:
        d["extra"] = extra
    return _clean(d)


def write_result_json(path: Path, cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]],
                      extra: dict | None = None) -> None:
    """``result_dict`` written to ``path`` as UTF-8 JSON with sorted keys; the same run writes the same bytes."""
    text = json.dumps(result_dict(cfg, rows, extra), sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


# --- HTML -----------------------------------------------------------------------------------------

_STYLE = """
body { font-family: sans-serif; margin: 2em; color: #222; }
.notice { border-left: 4px solid #b55; padding: 0.4em 0.8em; background: #fbf3f3; }
table { border-collapse: collapse; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 0.25em 0.6em; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
img { display: block; margin: 0.5em 0; }
"""


def _e(text: object) -> str:
    return html.escape(str(text))


def _flat(tree: Mapping, prefix: str = "") -> list[tuple[str, object]]:
    out = []
    for key, value in sorted(tree.items()):
        name = f"{prefix}{key}"
        out += _flat(value, name + ".") if isinstance(value, Mapping) and value else [(name, value)]
    return out


def _key_table(tree: Mapping, headings: tuple[str, str]) -> str:
    rows = "".join(f"<tr><td>{_e(k)}</td><td>{_e(json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v)}"
                   f"</td></tr>" for k, v in _flat(tree))
    return f"<table><tr><th>{_e(headings[0])}</th><th>{_e(headings[1])}</th></tr>{rows}</table>"


def _results_table(rows: Sequence[tuple[str, PoseResult]]) -> str:
    head = "".join(f"<th>{_e(heading)}</th>" for _, heading in COLUMNS)
    body = "".join("<tr>" + "".join(f"<td>{_e(cell)}</td>" for cell in result_cells(label, r).values()) + "</tr>"
                   for label, r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _point_tables(rows: Sequence[tuple[str, PoseResult]]) -> str:
    """Under each pose's heading, a table of every tested point (``point_rows``)."""
    head = "<th>tested point</th>" + "".join(f"<th>{_e(heading)}</th>" for key, heading in COLUMNS if key != "pose")
    parts = []
    for label, r in rows:
        parts.append(f"<h3>{_e(label)}</h3><p>{_e(pose_words(r.pose))}</p>")
        if not r.points:
            parts.append(f"<p>No point was tested: {_e(r.reason)}</p>")
            continue
        body = "".join("<tr>" + "".join(f"<td>{_e(row[key])}</td>" for key, _ in COLUMNS) + "</tr>"
                       for row in point_rows(r))
        parts.append(f"<table><tr>{head}</tr>{body}</table>")
    return "".join(parts)


def _png(fig: Figure) -> str:
    buffer = io.BytesIO()
    # No Software text chunk: it names matplotlib's version and web address, so the bytes would change with it.
    FigureCanvasAgg(fig).print_png(buffer, metadata={"Software": None})
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _scoop_words(bite: BiteResult) -> str:
    return "fork" if bite.kind == "fork" else f"{bite.scoop_style} scoop"


def _joint_plot(bite: BiteResult, i: int) -> str:
    fig = Figure(figsize=(7.0, 2.4), dpi=100)
    ax = fig.add_subplot()
    if bite.timeline is not None:
        spans: list[list] = []
        for seg in bite.timeline.segments:
            if spans and spans[-1][0] == seg.phase:
                spans[-1][2] = seg.t1
            else:
                spans.append([seg.phase, seg.t0, seg.t1])
        for phase, t0, t1 in spans:
            ax.axvspan(t0, t1, color=_PHASE_COLOURS.get(phase, "#eeeeee"), linewidth=0)
            ax.text((t0 + t1) / 2, 0.96, phase, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8, color="#555555")
    ax.plot(bite.times, np.degrees(np.asarray(bite.Q)[:, i]), color="#1f4e8c", linewidth=1.5)
    ax.set_xlim(float(bite.times[0]), float(bite.times[-1]))
    ax.set_title(f"{_words(JOINTS[i])}, {_scoop_words(bite)}", fontsize=10)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("angle (°)")
    fig.tight_layout()
    return (f'<img alt="{_e(_words(JOINTS[i]))} angle through the bite" '
            f'src="data:image/png;base64,{_png(fig)}">')


def _pose_plots(label: str, r: PoseResult) -> str:
    title = f"<h3>{_e(label)}</h3>"
    centre = r.points[0] if r.points else None
    if centre is None or centre.bite.outcome != "found":
        return f"{title}<p>No movement to plot at the centre point.</p>"
    where = (f"The {centre.dish} {100.0 * centre.from_edge_m:g} cm from the table edge and "
             f"{100.0 * centre.sideways_m:g} cm sideways, {_scoop_words(centre.bite)}.")
    return title + f"<p>{_e(where)}</p>" + "".join(_joint_plot(centre.bite, i) for i in range(len(JOINTS)))


def _extra_html(extra: Mapping) -> str:
    parts = [f"<p>{_e(v)}</p>" if isinstance(v, str)
             else f"<p>{_e(k)}:</p><pre>{_e(json.dumps(v, sort_keys=True, indent=1, ensure_ascii=False))}</pre>"
             for k, v in extra.items()]
    return "<h2>About this run</h2>" + "".join(parts)


def write_report_html(path: Path, cfg: RunConfig, rows: Sequence[tuple[str, PoseResult]],
                      extra: dict | None = None) -> None:
    """One self-contained HTML file: notices, results table, ``extra``, every tested point, setup, plots, sources."""
    data = result_dict(cfg, [], extra)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8"><title>easybite report</title>'
        f"<style>{_STYLE}</style></head>",
        "<body><h1>easybite report</h1>",
        "".join(f'<p class="notice">{_e(note)}</p>' for note in data["notices"]),
        "<h2>Results</h2>",
        _results_table(rows),
        "" if extra is None else _extra_html(data["extra"]),
        "<h2>Every tested point</h2>",
        _point_tables(rows),
        "<h2>Setup</h2>",
        _key_table(data["config"], ("setting", "value")),
        "<h2>Joint angles through the bite at the centre point</h2>",
        "".join(_pose_plots(label, r) for label, r in rows),
        "<h2>Sources</h2>",
        _key_table(data["sources"], ("value", "source")),
        "</body></html>",
    ]
    Path(path).write_text("\n".join(parts) + "\n", encoding="utf-8")
