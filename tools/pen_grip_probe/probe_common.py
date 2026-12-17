"""Shared set-up for the pen-grasp probe (docs/validation.md, "Why the pen grasp has no movement").

Everything here reads easybite and changes nothing in it. It calls private
functions of ``easybite.solver`` (``_settings``, ``_stage_a``,
``_clear_of_table``, ``_start_posture``, ``_wrap``) and of
``easybite.problems``, and ``StageAX`` is a copy of ``problems.StageA`` that
can leave rules out. That is accepted for a diagnostic outside ``src/``; if
the solver changes, these tools may need to follow it.

The run is check 1's: healthy person, spoon, plate 20 cm from the table's
edge and 5 cm sideways, one position, hand check off. "Feasible" means what
the solver means: every kept rule, re-measured with MuJoCo's exact distances
(``solver.all_rule_values``), at most ``[solver] feasible_below``.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import casadi as cs  # noqa: E402
import numpy as np  # noqa: E402

from easybite.bite import ANGLE_SCALE_RAD, COLLISION_SCALE_M, ScoopChoice, rule_expressions, timeline  # noqa: E402
from easybite.cost import posture_expression  # noqa: E402
from easybite.evaluate import RunConfig, build, run_defaults  # noqa: E402
from easybite.pose import Pose  # noqa: E402
from easybite.problems import _choice_bounds, _choice_rules, _choice_unknowns, _Joints, _run  # noqa: E402
from easybite.scene import SceneSetup, dish_points  # noqa: E402
from easybite.solver import (START_HEADINGS_DEG, START_POSTURES, _clear_of_table, _settings, _stage_a,  # noqa: E402
                             _start_posture, _wrap, all_rule_values)
from easybite.symbolic import Params, params_of, sym_of  # noqa: E402

# The pen grasp is ORDINARY_GRIP in tests/test_validation.py; the test pose is TEST_POSE in
# tests/conftest.py; the first attempt is the grip check 1 used before the grip was corrected.
POSES = {"pen": Pose(59, 11, 53, 74, -44, -46), "test": Pose(0, 15, 20, 20, 0, 0),
         "first": Pose(40, 10, 35, 90, -30, -45)}
VARIANTS = ("pitch", "roll_left", "roll_right")
STROKE_RULES = ("stroke_position", "stroke_tilt")
RANDOM_SEED_BASE = 1000          # random start i uses numpy seed 1000 + i
MAX_WORKERS = 8

OUT = Path(__file__).resolve().parents[2] / "results" / "validation" / "pen-grip-probe"


def out_dir(quick: bool) -> Path:
    """Where a script writes: results/validation/pen-grip-probe/, or its quick/ folder for a --quick run."""
    path = OUT / "quick" if quick else OUT
    path.mkdir(parents=True, exist_ok=True)
    return path


def arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true",
                        help="a few starts only, to check the script runs; writes under quick/")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"worker processes (at most {MAX_WORKERS})")
    return parser


def setup(pose: str = "pen", edge: float = 20.0, side: float = 5.0, bite: dict | None = None):
    """The check-1 model with ``pose``, the plate at (``edge``, ``side``) cm and ``[bite]`` numbers changed.

    Returns ``(sim, defaults, settings, params)``. A changed number goes through
    ``RunConfig.overrides``, so an unknown key is refused.
    """
    overrides = tuple((f"bite.{key}", float(value)) for key, value in sorted((bite or {}).items()))
    cfg = RunConfig(scene=SceneSetup(radius_cm=0, from_edge_cm=edge, sideways_cm=side), check_hand=False,
                    overrides=overrides)
    defaults = run_defaults(cfg)
    sim = build(cfg)
    sim.set_pose(POSES[pose])
    sim.set_dish(cfg.scene.dishes[0], *dish_points(cfg.scene, defaults)[0])
    return sim, defaults, _settings(defaults), params_of(sim, defaults)


# --- which rules a job keeps ------------------------------------------------------------------

# Rule groups that single_changes.py can drop from the full stage A problem.
DROPS = {
    "collisions": lambda name, group, subject, t, end: group == "collision",
    "table_pairs": lambda name, group, subject, t, end: group == "collision" and subject.endswith("-table"),
    "strength": lambda name, group, subject, t, end: group == "strength",
    "in_dish": lambda name, group, subject, t, end: name == "in_dish",
    "tilt": lambda name, group, subject, t, end: name == "stroke_tilt",
    "tilt_at_end": lambda name, group, subject, t, end: name == "stroke_tilt" and t is not None and abs(t - end) < 1e-9,
    "up": lambda name, group, subject, t, end: name == "up",
    "mouth": lambda name, group, subject, t, end: name in ("mouth_position", "mouth_cone"),
}


def keeper(spec: dict, stroke_end: float):
    """A predicate ``(name, group, subject, t) -> keep?`` for a job (``t`` is None for the rule on the choice).

    Full problem (``stroke_only`` false): every rule except the groups in
    ``drop``. Stroke only: the stroke's path and tilt, plus the groups in
    ``add`` ("in_dish", "strength", "collisions"); the collisions added can be
    narrowed to ``pairs_only`` or widened to all but ``pairs_except``.
    """
    drop = tuple(spec.get("drop", ()))
    unknown = [d for d in drop if d not in DROPS]
    if unknown:
        raise ValueError(f"unknown rule groups to drop: {unknown}")
    add = tuple(spec.get("add", ()))
    only, excluded = spec.get("pairs_only"), tuple(spec.get("pairs_except", ()))

    if not spec.get("stroke_only"):
        def keep(name, group, subject, t):
            return not any(DROPS[d](name, group, subject, t, stroke_end) for d in drop)
        return keep

    def keep(name, group, subject, t):
        if name in STROKE_RULES:
            return True
        if name == "in_dish":
            return "in_dish" in add
        if group == "strength":
            return "strength" in add
        if group == "collision" and "collisions" in add:
            return (only is None or subject in only) and subject not in excluded
        return False
    return keep


# --- stage A with rules left out ---------------------------------------------------------------

class StageAX:
    """A copy of ``problems.StageA`` that keeps only the rules ``keep`` accepts, at ``instants``.

    Identical to it otherwise: the same rule expressions, slacks, posture and
    step terms, IPOPT options, bounds and start. The solver's own ``_stage_a``
    is used whenever nothing is left out.
    """

    def __init__(self, sim, sym, tl, defaults, regularisation, ipopt, keep, instants=None):
        self.tl = tl
        self.instants = tuple(instants if instants is not None else tl.key_instants())
        self.joints = j = _Joints(sim)
        nf, K = len(j.free), len(self.instants)
        X = cs.MX.sym("q", nf, K)
        choice, p = cs.MX.sym("choice", 3), cs.MX.sym("p", Params.N)
        qs = [j.full(X[:, k]) for k in range(K)]
        values = [rule[3] for k, t in enumerate(self.instants)
                  for rule in rule_expressions(sym, tl, t, qs[k], choice, p, defaults) if keep(*rule[:3], t)]
        values += [rule[3] for rule in _choice_rules(sym, tl, choice, p, defaults) if keep(*rule[:3], None)]
        V = cs.vertcat(*values)
        S = cs.MX.sym("s", V.numel())
        posture = sum(cs.sum1(posture_expression(sim, q, defaults)) for q in qs)
        steps = sum(cs.sumsqr((X[:, k + 1] - X[:, k]) / j.span) for k in range(K - 1))
        objective = cs.sum1(S) + regularisation * (posture + steps)
        self.n_q = nf * K
        self.n_slack = int(V.numel())
        x = cs.vertcat(cs.vec(X), choice, S)
        self.solver = cs.nlpsol("stage_ax", "ipopt", {"x": x, "p": p, "f": objective, "g": V - S},
                                ipopt.options(warm=False))
        self.values = cs.Function("stage_ax_values", [cs.vec(X), choice, p], [V])

    def solve(self, Q_key, choice, params):
        j = self.joints
        xq = np.clip(np.asarray(Q_key, dtype=float)[:, j.free], j.lo, j.hi).ravel()
        c0 = _choice_unknowns(choice, self.tl, params.inner_radius)
        clo, chi = _choice_bounds(self.tl, params.inner_radius)
        p = params.vector()
        slack = np.maximum(self.values(xq, c0, p).full().ravel(), 0.0)
        K = len(self.instants)
        lbx = np.concatenate([np.tile(j.lo, K), clo, np.zeros(self.n_slack)])
        ubx = np.concatenate([np.tile(j.hi, K), chi, np.full(self.n_slack, np.inf)])
        out = _run(self.solver, np.concatenate([xq, c0, slack]), lbx, ubx, np.full(self.n_slack, -np.inf), p)
        Q = np.tile(j.locked, (K, 1))
        Q[:, j.free] = np.clip(out.x[:self.n_q].reshape(K, len(j.free)), j.lo, j.hi)
        return out, Q, ScoopChoice(*(float(x) for x in out.x[self.n_q:self.n_q + 3]))


# --- starts ------------------------------------------------------------------------------------

def solver_start(sim, s, index: int) -> tuple[np.ndarray, ScoopChoice]:
    """The solver's own start ``index`` (``START_POSTURES`` with ``START_HEADINGS_DEG``), raised clear of the table."""
    name = list(START_POSTURES)[index]
    q = _clear_of_table(sim, _start_posture(sim, name), s.start_table_clearance, s.start_raise_step,
                        s.start_raise_max_steps)
    return q, ScoopChoice(math.radians(START_HEADINGS_DEG[index]))


def random_start(sim, s, index: int) -> tuple[np.ndarray, ScoopChoice]:
    """Free joints uniform in their ranges (seed 1000 + ``index``), raised clear of the table; heading uniform."""
    rng = np.random.default_rng(RANDOM_SEED_BASE + index)
    q = sim.neutral_q()
    q[sim.free] = rng.uniform(sim.lo[sim.free], sim.hi[sim.free])
    q = _clear_of_table(sim, q, s.start_table_clearance, s.start_raise_step, s.start_raise_max_steps)
    return q, ScoopChoice(rng.uniform(-math.pi, math.pi))


def starts(n_random: int, n_solver: int = 4) -> list[tuple[str, int]]:
    return [("solver", i) for i in range(n_solver)] + [("random", i) for i in range(n_random)]


# --- sizes in millimetres and degrees ----------------------------------------------------------

_DISTANCE_TOLERANCE = {"start": "position_tolerance_mm", "end": "position_tolerance_mm",
                       "mouth_position": "position_tolerance_mm",
                       "stroke_position": "stroke_position_tolerance_mm"}
_ANGLE_TOLERANCE = {"stroke_tilt": "scoop_tilt_tolerance_deg", "mouth_cone": "mouth_cone_half_angle_deg"}


def size(tl, t: float, v, bite: dict, inner_radius: float) -> str:
    """A broken rule's size in mm or degrees (the conversions of tests/stage_a_diagnosis.py, and in-dish)."""
    if v.name in _DISTANCE_TOLERANCE:
        tol = bite[_DISTANCE_TOLERANCE[v.name]].value
        return f"{tol * math.sqrt(max(v.value + 1.0, 0.0)):.1f} mm off, {tol:g} mm allowed"
    if v.name in _ANGLE_TOLERANCE or v.name == "up":
        tol_deg = tl.segment_at(t).up_tolerance_deg if v.name == "up" else bite[_ANGLE_TOLERANCE[v.name]].value
        tol = math.radians(tol_deg)
        cos = math.cos(tol) - v.value * (math.cos(tol) - math.cos(tol + ANGLE_SCALE_RAD))
        return f"{math.degrees(math.acos(max(-1.0, min(1.0, cos)))):.1f}° off, {tol_deg:g}° allowed"
    if v.group == "collision":
        return f"{v.value * COLLISION_SCALE_M * 1000:.1f} mm inside the collision margin"
    if v.group == "strength":
        return f"needs {v.value + 1.0:.2f} times its strength"
    if v.name == "in_dish":      # bite.choice_expressions: (offset^2 - r^2) / r^2
        r = inner_radius - bite["scoop_edge_margin_cm"].value / 100.0 - bite["scoop_stroke_cm"].value / 200.0
        return (f"stroke centre {r * math.sqrt(max(v.value + 1.0, 0.0)) * 1000:.1f} mm from the dish centre, "
                f"{r * 1000:.1f} mm allowed")
    return f"rule value {v.value:.2f}"


# --- one job: one start of one configuration, in a worker process ------------------------------

_MODELS: dict = {}
_PROBLEMS: dict = {}


def _model(spec: dict):
    key = (spec["pose"], spec.get("edge", 20.0), spec.get("side", 5.0),
           tuple(sorted(spec.get("bite", {}).items())))
    if key not in _MODELS:
        _MODELS[key] = setup(spec["pose"], spec.get("edge", 20.0), spec.get("side", 5.0), spec.get("bite"))
    return key, _MODELS[key]


def _problem(model_key, model, spec: dict):
    sim, defaults, s, _ = model
    only = spec.get("pairs_only")
    rules = (spec["variant"], tuple(spec.get("drop", ())), bool(spec.get("stroke_only")), tuple(spec.get("add", ())),
             None if only is None else tuple(only), tuple(spec.get("pairs_except", ())))
    key = (model_key, rules)
    if key not in _PROBLEMS:
        tl = timeline("spoon", spec["variant"], defaults)
        stroke = tl.segments[1]
        keep = keeper(spec, stroke.t1)
        if not spec.get("drop") and not spec.get("stroke_only"):
            problem = _stage_a(sim, tl, defaults, s)          # the solver's own problem
        else:
            instants = (stroke.t0, (stroke.t0 + stroke.t1) / 2, stroke.t1) if spec.get("stroke_only") else None
            problem = StageAX(sim, sym_of(sim, defaults), tl, defaults, s.stage_a_regularisation, s.ipopt, keep,
                              instants)
        _PROBLEMS[key] = (tl, problem, keep)
    return _PROBLEMS[key]


def job(spec: dict) -> dict:
    """Solve stage A (or its copy) from one start and re-measure every kept rule with exact distances."""
    t0 = time.time()
    try:
        model_key, model = _model(spec)
        sim, defaults, s, params = model
        tl, problem, keep = _problem(model_key, model, spec)
        kind, index = spec["start"]
        q0, c0 = (solver_start if kind == "solver" else random_start)(sim, s, index)
        out, Q, choice = problem.solve(np.tile(q0, (len(problem.instants), 1)), c0, params)
        choice = _wrap(choice)
        values = [(t, v) for t, v in all_rule_values(sim, tl, choice, np.array(problem.instants), Q, defaults)
                  if keep(v.name, v.group, v.subject, None if v.name == "in_dish" else t)]
        worst = max(v.value for _, v in values)
        broken = [{"t": round(t, 3), "rule": v.name, "subject": v.subject, "value": round(v.value, 3),
                   "size": size(tl, t, v, defaults["bite"], params.inner_radius)}
                  for t, v in values if v.value > s.feasible_below]
        return {"spec": spec, "worst": worst, "feasible": worst <= s.feasible_below, "objective": out.objective,
                "ipopt_status": out.status, "broken": broken, "instants": list(problem.instants), "Q": Q.tolist(),
                "choice": [choice.heading, choice.offset_x, choice.offset_y], "seconds": time.time() - t0}
    except Exception as e:  # noqa: BLE001 - a failed job is reported, not hidden
        import traceback
        return {"spec": spec, "error": repr(e), "traceback": traceback.format_exc(), "worst": math.inf,
                "feasible": False}


def _spec_key(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True)


def run(specs: list[dict], workers: int) -> list[dict]:
    """Every job in a ``spawn`` pool of at most 8 workers; results in a fixed order (by spec)."""
    workers = max(1, min(workers, MAX_WORKERS))
    t0 = time.time()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        results = list(pool.imap_unordered(job, specs, chunksize=1))
    results.sort(key=lambda r: _spec_key(r["spec"]))
    print(f"{len(results)} jobs in {time.time() - t0:.0f} s with {workers} workers", flush=True)
    return results


def summary(results: list[dict], rows: list[tuple[str, dict]]) -> str:
    """One line per configuration row and variant, then the closest attempt's broken rules."""
    lines = []
    for label, config in rows:
        for variant in VARIANTS:
            rs = [r for r in results if r["spec"].get("row") == label and r["spec"]["variant"] == variant]
            if not rs:
                continue
            ok = sum(r["feasible"] for r in rs)
            errors = [r for r in rs if "error" in r]
            best = min(rs, key=lambda r: (r["worst"], _spec_key(r["spec"])))
            solver = [r["worst"] for r in sorted(rs, key=lambda r: r["spec"]["start"][1])
                      if r["spec"]["start"][0] == "solver"]
            median = statistics.median(r["worst"] for r in rs)
            lines.append(f"{label} | {variant}: {ok}/{len(rs)} feasible; lowest largest rule value {best['worst']:.3f} "
                         f"(start {best['spec']['start'][0]} {best['spec']['start'][1]}); median {median:.3g}; "
                         f"solver's starts " + ", ".join(f"{w:.3g}" for w in solver)
                         + (f"; ERRORS {len(errors)}: {errors[0]['error']}" if errors else ""))
            for b in best.get("broken", []):
                lines.append(f"      t={b['t']:.2f} s {b['rule']} ({b['subject']}): value {b['value']:.2f}, "
                             f"{b['size']}")
    return "\n".join(lines) + "\n"


def write(results: list[dict], rows: list[tuple[str, dict]], folder: Path, name: str) -> str:
    """``name``.json (every job) and ``name``.txt (the summary) in ``folder``; returns the summary."""
    (folder / f"{name}.json").write_text(json.dumps(results, sort_keys=True) + "\n", encoding="utf-8")
    text = summary(results, rows)
    (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return text
