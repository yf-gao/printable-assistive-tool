"""Solve one bite: how every joint moves, or a named reason why no movement was found.

``solve_bite`` takes a model with its pose and dish set and returns a
``BiteResult``. For each scoop variant (``pitch``, ``roll_left`` and
``roll_right`` for a spoon; one for a fork) it

1. solves stage A (``problems.StageA``) from fixed starting guesses, each
   first raised clear of the table, and keeps the attempts whose rule
   values, re-measured with MuJoCo's exact distances, are all at most
   ``[solver] feasible_below``;
2. takes the best attempt of ``pitch`` and of the better roll side on to
   stage B (``problems.StageB``), started from a curve fitted through the
   attempt's key-instant postures;
3. verifies the curve on a fine grid (``all_rule_values``). If every failure
   is a collision, the worst failing instants get collision slots (stage B's
   extra collision rules at those instants, each failing pair with an extra
   margin that covers how far the symbolic clearance overstated MuJoCo's
   distance there, plus ``slot_buffer_mm``); otherwise the solving step is
   halved. Stage B is then solved again from the current curve, at most
   ``max_refinements`` times in all.

The verified variant with the lowest movement cost is the result. A variant
that is not found carries a ``Blocker``: what kept the closest attempt from
meeting the rules, and in which phase. It is looked for at the earliest
failing instant of the closest stage A attempt, or at the worst failing
instant of the last stage B curve, in this order: a locked joint whose
release lowers the instant's largest rule value (``range``, the joint
lowering it most), a strength limit, a collision, a free joint within
``near_bound_deg`` of a bound whose release lowers it (``range``), else
``unknown``. When only the rule that the stroke stays in the dish fails,
the blocker is ``unknown`` with subject ``stroke``: the stroke does not fit
in the dish at a reachable place. The optimiser's own success flag
never decides an outcome; ``converged`` only says whether the cost may not
be the lowest. Problems are built once per model, variant and grid step and
remembered on the model's ``SymModel``; ``PROBLEMS_BUILT`` counts them. The
first solve builds every variant's problems at the normal step; a
halved-step problem is built the first time any pose needs it.
Nothing here reads a clock.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from easybite.bite import (COLLISION_SCALE_M, ConstraintValue, ScoopChoice, Timeline, choice_values, external_force,
                           rule_values, timeline)
from easybite.condition import JOINTS
from easybite.cost import CostParts, movement_cost
from easybite.curve import JointCurve, fit_curve
from easybite.model import SimModel
from easybite.problems import SLOT_OFF_M, SLOT_PAIRS, IpoptSettings, Slot, StageA, StageB, segment_grid
from easybite.symbolic import Params, params_of, sym_of
from easybite.values import ConfigError, Sourced, number

PROBLEMS_BUILT = 0

# Starting postures for stage A, in the order they are tried, each paired with a stroke heading.
# Joints not named stay at the model's neutral; every angle is clipped to the joint's range. Before stage A
# uses one, it is raised clear of the table (``clear_of_table``).
START_POSTURES: dict[str, dict[str, float]] = {
    "arm_forward": {"shoulder_plane": 80, "shoulder_lift": 45, "elbow_bend": 90, "forearm_rotation": 45},
    "elbow_out": {"shoulder_plane": 30, "shoulder_lift": 60, "elbow_bend": 100, "forearm_rotation": 60},
    "lean_in": {"shoulder_plane": 80, "shoulder_lift": 45, "elbow_bend": 90, "forearm_rotation": 45,
                "trunk_lean_forward": 20, "neck_bend": 15},
    "neutral": {},
}
START_HEADINGS_DEG: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
# The joints that raise a start clear of the table, one step at a time ([solver] start_raise_*).
_RAISING_JOINTS = ("elbow_bend", "shoulder_lift")
_START_TABLE_PAIRS = tuple((group, "table") for group in ("hand", "forearm", "upper_arm", "utensil"))
_NO_ROOM_M = 1e-9                      # a stroke-centre radius this small is no room (rounding of cm sums)
# What each task rule's failure means, for a blocker with no joint, strength or collision cause.
_RULE_WORDS = {"start": "the utensil cannot reach its starting place above the dish",
               "end": "the utensil cannot get back to its place above the dish",
               "stroke_position": "the spoon cannot follow the scoop's path",
               "stroke_tilt": "the spoon cannot hold the scoop's tilt",
               "press_position": "the fork cannot follow the press's path",
               "press_direction": "the fork cannot press straight down",
               "up": "the utensil cannot be kept level enough",
               "mouth_position": "the utensil cannot reach the mouth",
               "mouth_cone": "the utensil cannot point into the mouth"}
_PHASE_WORDS = {"load": "loading the food", "carry": "the carry", "mouth": "the approach to the mouth",
                "return": "the return"}


@dataclass(frozen=True)
class Blocker:
    kind: Literal["range", "strength", "collision", "unknown"]
    phase: str
    subject: str        # a joint name, or a pair such as "hand–table"
    detail: str
    rule: str = ""      # for kind "unknown": the task rule that fails most at the instant, if any


@dataclass(frozen=True)
class StyleAttempt:
    style: Literal["pitch", "roll_left", "roll_right", "fork"]
    outcome: Literal["found", "not_found", "not_refined"]   # not_refined: feasible at the key instants, not taken further
    total_cost: float | None
    reason: str


@dataclass(frozen=True, eq=False)
class BiteResult:
    outcome: Literal["found", "not_found", "error"]
    kind: Literal["spoon", "fork"]
    scoop_style: Literal["pitch", "roll"] | None      # which way the simulated person scooped; None for a fork
    timeline: Timeline | None
    scoop: ScoopChoice | None
    curve: JointCurve | None
    times: np.ndarray | None           # the fine grid used for verification, seconds
    Q: np.ndarray | None               # (len(times), 11) radians
    torques: np.ndarray | None         # (len(times), 11)
    palm_wrenches: np.ndarray | None   # (len(times), 6)
    cost: CostParts | None
    converged: bool                    # False: verified feasible, but the optimiser stopped early
    blocker: Blocker | None
    attempts: tuple[StyleAttempt, ...]
    n_starts: int
    n_refinements: int
    message: str                       # one plain sentence


# --- numbers and checks -----------------------------------------------------------------------

@dataclass(frozen=True)
class _Settings:
    control_spacing: float
    dt_solve: float
    dt_verify: float
    max_refinements: int
    feasible_below: float
    collision_slots: int
    slot_buffer_m: float
    stage_a_regularisation: float   # weight of stage A's posture and step terms against its slacks
    near_bound: float               # radians: a joint this close to a bound counts as at it
    release: float                  # radians: how far past its bound a joint is moved to see if it blocks
    start_table_clearance: float    # metres: how far each start keeps the arm and utensil from the table
    start_raise_step: float         # radians: one step of raising a start clear of the table
    start_raise_max_steps: int      # at most this many steps
    ipopt: IpoptSettings


def _whole(defaults: dict, key: str) -> int:
    value = number(defaults, "solver", key, least="zero")
    if value != int(value):
        raise ConfigError(f"solver.{key} must be a whole number, got {value:g}")
    return int(value)


def _settings(defaults: dict) -> _Settings:
    max_iter = _whole(defaults, "ipopt_max_iter")
    if max_iter < 1:
        raise ConfigError(f"solver.ipopt_max_iter must be at least 1, got {max_iter}")
    acceptable_iter = _whole(defaults, "acceptable_iter")
    if acceptable_iter < 1:
        raise ConfigError(f"solver.acceptable_iter must be at least 1, got {acceptable_iter}")

    def positive(key: str) -> float:
        return number(defaults, "solver", key, least="positive")

    return _Settings(
        control_spacing=positive("control_spacing_s"),
        dt_solve=positive("dt_solve_s"),
        dt_verify=positive("dt_verify_s"),
        max_refinements=_whole(defaults, "max_refinements"),
        feasible_below=number(defaults, "solver", "feasible_below", least="zero"),
        collision_slots=_whole(defaults, "collision_slots"),
        slot_buffer_m=number(defaults, "solver", "slot_buffer_mm", least="zero") / 1000.0,
        stage_a_regularisation=number(defaults, "solver", "stage_a_regularisation", least="zero"),
        near_bound=math.radians(number(defaults, "solver", "near_bound_deg", least="zero")),
        release=math.radians(positive("release_deg")),
        start_table_clearance=number(defaults, "solver", "start_table_clearance_mm", least="zero") / 1000.0,
        start_raise_step=math.radians(positive("start_raise_step_deg")),
        start_raise_max_steps=_whole(defaults, "start_raise_max_steps"),
        ipopt=IpoptSettings(max_iter, positive("ipopt_tol"), positive("acceptable_tol"),
                            positive("acceptable_constr_viol_tol"), positive("acceptable_compl_inf_tol"),
                            positive("acceptable_obj_change_tol"), acceptable_iter, positive("mu_init")))


def _variants(kind: str, styles: Sequence[str]) -> tuple[str | None, ...]:
    if kind not in ("spoon", "fork"):
        raise ConfigError(f"the utensil kind is spoon or fork, got {kind!r}")
    styles = tuple(styles)
    if not styles:
        raise ConfigError("allow at least one scoop style (pitch, roll)")
    unknown = [s for s in styles if s not in ("pitch", "roll")]
    if unknown:
        raise ConfigError(f"scoop styles are pitch and roll, got {', '.join(map(repr, unknown))}")
    if kind == "fork":
        return (None,)
    return (("pitch",) if "pitch" in styles else ()) + (("roll_left", "roll_right") if "roll" in styles else ())


def _check_stroke_fits(sim: SimModel, params: Params, defaults: dict) -> None:
    """The stroke's centre must have room inside the dish; ``choice_expressions`` divides by this radius."""
    stroke = number(defaults, "bite", "scoop_stroke_cm", least="positive")
    margin = number(defaults, "bite", "scoop_edge_margin_cm", least="zero")
    room = params.inner_radius - margin / 100.0 - stroke / 200.0
    if room <= _NO_ROOM_M:
        raise ConfigError(
            f"the scoop stroke does not fit in the {sim.active_dish}: bite.scoop_stroke_cm ({stroke:g}) and "
            f"bite.scoop_edge_margin_cm ({margin:g}) leave no room inside its "
            f"{params.inner_radius * 100:g} cm inner radius")


def _numbers_key(defaults: dict) -> tuple:
    """Every number a problem is built from: [bite], [cost] and [solver]."""
    return tuple((table, k, v.value) for table in ("bite", "cost", "solver")
                 for k, v in sorted(defaults.get(table, {}).items()) if isinstance(v, Sourced))


def _problem(sim: SimModel, defaults: dict, key: tuple, build: Callable[[], object]):
    """The problem under ``key``, built on first use and remembered on the model's ``SymModel``."""
    global PROBLEMS_BUILT
    derived = sym_of(sim, defaults).derived
    key = ("solver", _numbers_key(defaults), *key)
    if key not in derived:
        derived[key] = build()
        PROBLEMS_BUILT += 1
    return derived[key]


def _stage_a(sim: SimModel, tl: Timeline, defaults: dict, s: _Settings) -> StageA:
    return _problem(sim, defaults, ("A", tl),
                    lambda: StageA(sim, sym_of(sim, defaults), tl, defaults, s.stage_a_regularisation,
                                   s.ipopt))


def _stage_b(sim: SimModel, tl: Timeline, dt: float, defaults: dict, s: _Settings) -> StageB:
    return _problem(sim, defaults, ("B", tl, dt),
                    lambda: StageB(sim, sym_of(sim, defaults), tl, dt, s.control_spacing, s.collision_slots, defaults,
                                   s.ipopt))


# --- measuring --------------------------------------------------------------------------------

def all_rule_values(sim: SimModel, tl: Timeline, choice: ScoopChoice, times: np.ndarray, Q: np.ndarray,
                    defaults: dict) -> list[tuple[float, ConstraintValue]]:
    """Every rule value at every instant of ``times`` for postures ``Q``, with MuJoCo's exact collisions.

    A spoon's rule on the scoop choice alone (the stroke stays in the dish) is
    listed at the stroke's first instant.
    """
    out = [(float(t), v) for t, q in zip(times, Q) for v in rule_values(sim, tl, choice, float(t), q, defaults)]
    if tl.kind == "spoon":
        out += [(tl.segments[1].t0, v) for v in choice_values(sim, choice, defaults)]
    return out


def _finite(values: list[tuple[float, ConstraintValue]]) -> list[tuple[float, ConstraintValue]]:
    """``values`` unchanged, or ``ValueError`` if any is not a finite number.

    ``max`` passes over a NaN that is not first, so a verdict taken from these
    values would ignore it; the bite becomes an ``error`` instead.
    """
    for t, v in values:
        if not math.isfinite(v.value):
            raise ValueError(f"the rule {v.name} ({v.subject}) is not a finite number at {t:.2f} s: {v.value}")
    return values


def _largest(values: Sequence[ConstraintValue]) -> float:
    return max(v.value for v in values)


def _pair(subject: str) -> str:
    return subject.replace("-", "–")


def _release(sim: SimModel, q: np.ndarray, j: int, s: _Settings) -> list[np.ndarray]:
    """Postures with joint ``j`` moved ``release_deg`` past each bound it sits at (both ways if locked)."""
    out = []
    for bound, step, near in ((sim.lo[j], -s.release, q[j] - sim.lo[j] <= s.near_bound),
                              (sim.hi[j], s.release, sim.hi[j] - q[j] <= s.near_bound)):
        if near or not sim.free[j]:
            moved = q.copy()
            moved[j] = bound + step
            out.append(moved)
    return out


def _bound_words(sim: SimModel, q: np.ndarray, j: int) -> str:
    if not sim.free[j]:
        return f"locked at {math.degrees(sim.lo[j]):.0f}°"
    side, bound = ("lower", sim.lo[j]) if q[j] - sim.lo[j] <= sim.hi[j] - q[j] else ("upper", sim.hi[j])
    return f"at its {side} limit of {math.degrees(bound):.0f}°"


_NO_ROOM = "the stroke does not fit in the dish at a reachable place"


def _choice_names(sim: SimModel, tl: Timeline, choice: ScoopChoice, defaults: dict) -> set[str]:
    """Names of the rules on the scoop choice alone (the stroke stays in the dish); none for a fork."""
    return {v.name for v in choice_values(sim, choice, defaults)} if tl.kind == "spoon" else set()


def _no_room(tl: Timeline) -> Blocker:
    """The blocker when only the rules on the scoop choice fail."""
    stroke = tl.segments[1]
    return Blocker("unknown", stroke.phase, "stroke", f"{_NO_ROOM} at {stroke.t0:.2f} s")


def _name_blocker(sim: SimModel, tl: Timeline, choice: ScoopChoice, t: float, q: np.ndarray, defaults: dict,
                  s: _Settings) -> Blocker:
    """What blocks posture ``q`` at instant ``t``.

    In order: a locked joint whose release lowers the instant's largest rule
    value (the one lowering it most), a strength limit, a collision, a free
    joint near a bound whose release lowers it, else the task rule that fails
    most (kind unknown, every failing task rule in the detail).
    """
    values = rule_values(sim, tl, choice, t, q, defaults)
    phase = tl.segment_at(t).phase
    over = [v for v in values if v.value > s.feasible_below]
    largest = _largest(values)

    def most_freeing(joints) -> int | None:
        best, best_gain = None, 0.0
        for j in joints:
            for moved in _release(sim, q, j, s):
                gain = largest - _largest(rule_values(sim, tl, choice, t, moved, defaults))
                if gain > best_gain:
                    best, best_gain = j, gain
        return best

    locked = most_freeing(j for j in range(len(JOINTS)) if not sim.free[j])
    if locked is not None:
        return Blocker("range", phase, JOINTS[locked], f"{_bound_words(sim, q, locked)} at {t:.2f} s")
    strength = [v for v in over if v.group == "strength"]
    if strength:
        worst = max(strength, key=lambda v: v.value)
        return Blocker("strength", phase, worst.subject,
                       f"needs {worst.value + 1:.2f} times its strength at {t:.2f} s")
    collision = [v for v in over if v.group == "collision"]
    if collision:
        worst = max(collision, key=lambda v: v.value)
        return Blocker("collision", phase, _pair(worst.subject),
                       f"{worst.value * COLLISION_SCALE_M * 1000:.1f} mm inside the collision margin at {t:.2f} s")
    best = most_freeing(j for j in range(len(JOINTS)) if sim.free[j])
    if best is not None:
        return Blocker("range", phase, JOINTS[best], f"{_bound_words(sim, q, best)} at {t:.2f} s")
    task = sorted((v for v in over if v.group == "task"), key=lambda v: -v.value)
    if task:
        return Blocker("unknown", phase, task[0].subject,
                       f"{', '.join(v.name for v in task)} not met at {t:.2f} s", rule=task[0].name)
    return Blocker("unknown", phase, "working_end", "target out of reach")


def _sentence(b: Blocker) -> str:
    during = _PHASE_WORDS.get(b.phase, b.phase)
    if b.kind == "range":
        return f"the {b.subject.replace('_', ' ')} runs out of range during {during}"
    if b.kind == "strength":
        return f"the {b.subject.replace('_', ' ')} is not strong enough during {during}"
    if b.kind == "collision":
        first, second = b.subject.split("–", 1)
        return f"the {first.replace('_', ' ')} cannot keep clear of the {second.replace('_', ' ')} during {during}"
    if b.subject == "stroke":
        return f"{_NO_ROOM} during {during}"
    if b.rule in _RULE_WORDS:
        return f"{_RULE_WORDS[b.rule]} during {during}"
    return f"the target is out of reach during {during}"


# --- one variant --------------------------------------------------------------------------------

@dataclass(frozen=True)
class _KeyAttempt:
    """One stage A solve, re-measured."""

    Q: np.ndarray                   # (key instants, 11)
    choice: ScoopChoice
    objective: float
    worst: float                    # largest rule value with exact collisions
    values: tuple[tuple[float, ConstraintValue], ...]


@dataclass(frozen=True)
class _Variant:
    style: str
    tl: Timeline
    outcome: Literal["found", "not_found", "not_refined"]
    reason: str
    worst: float = math.inf
    best: _KeyAttempt | None = None
    blocker: Blocker | None = None
    curve: JointCurve | None = None
    choice: ScoopChoice | None = None
    converged: bool = False
    refinements: int = 0
    measured: tuple | None = None   # (times, Q, torques, palm_wrenches, cost)


def start_posture(sim: SimModel, name: str) -> np.ndarray:
    """The start posture ``name`` of ``START_POSTURES`` on ``sim``: unnamed joints at neutral, all within range.

    A locked joint stays at its lock (its range is the lock alone).
    """
    q = sim.neutral_q()
    for joint, deg in START_POSTURES[name].items():
        q[JOINTS.index(joint)] = math.radians(deg)
    return np.clip(q, sim.lo, sim.hi)


def clear_of_table(sim: SimModel, q: np.ndarray, clearance: float, step: float, max_steps: int) -> np.ndarray:
    """``q`` raised until the hand, forearm, upper arm and utensil are each ``clearance`` (m) from the table.

    Each step raises one of ``_RAISING_JOINTS`` by ``step`` (radians, up to
    its upper bound; a locked joint is never moved), whichever leaves the
    largest smallest distance, the first of them on a tie. ``q`` comes back
    as it is when it is already clear; after ``max_steps`` steps, or when no
    joint can be raised further, the clearest posture reached does.
    """
    def smallest(p: np.ndarray) -> float:
        return float(sim.distances(p, _START_TABLE_PAIRS).min())

    raising = [j for j in (JOINTS.index(name) for name in _RAISING_JOINTS) if sim.free[j]]
    best = current = q
    best_d = smallest(q)
    for _ in range(max_steps):
        if best_d >= clearance:
            break
        moves = []
        for j in raising:
            if current[j] < sim.hi[j]:
                moved = current.copy()
                moved[j] = min(moved[j] + step, sim.hi[j])
                moves.append((smallest(moved), moved))
        if not moves:
            break
        d, current = max(moves, key=lambda m: m[0])     # max keeps the first of equal moves
        if d > best_d:
            best, best_d = current, d
    return best


# The names these had before they were public; the pen-grip probe and the solver tests use them.
_start_posture, _clear_of_table = start_posture, clear_of_table


def raised_start(sim: SimModel, name: str, defaults: dict) -> np.ndarray:
    """Start posture ``name`` raised clear of the table as stage A raises it (``[solver] start_*`` of ``defaults``)."""
    s = _settings(defaults)
    return clear_of_table(sim, start_posture(sim, name), s.start_table_clearance, s.start_raise_step,
                          s.start_raise_max_steps)


def idle_posture(sim: SimModel, defaults: dict) -> np.ndarray:
    """The posture drawn before anything is solved (the page, ``easybite view``): the first start posture, raised.

    It is stage A's first start, raised clear of the table as the solver
    raises it; locked joints are at their locks. It is a starting posture,
    not a result.
    """
    return raised_start(sim, next(iter(START_POSTURES)), defaults)


def _starts(sim: SimModel, tl: Timeline, n_starts: int, warm_start: BiteResult | None,
            s: _Settings) -> list[tuple[np.ndarray, ScoopChoice]]:
    """Stage A's starts: the first ``n_starts`` postures, raised clear of the table, with their headings.

    A ``warm_start``'s postures and scoop replace the first start as they are.
    """
    K = len(tl.key_instants())
    starts = [(np.tile(clear_of_table(sim, start_posture(sim, name), s.start_table_clearance, s.start_raise_step,
                                      s.start_raise_max_steps), (K, 1)),
               ScoopChoice(math.radians(heading)))
              for name, heading in zip(START_POSTURES, START_HEADINGS_DEG)][:n_starts]
    if warm_start is not None and warm_start.curve is not None:
        at = np.minimum(np.array(tl.key_instants()), warm_start.curve.T)
        starts[0] = (np.clip(warm_start.curve.at(at), sim.lo, sim.hi), warm_start.scoop or ScoopChoice())
    return starts


def _wrap(choice: ScoopChoice) -> ScoopChoice:
    return dataclasses.replace(choice, heading=math.remainder(choice.heading, 2 * math.pi))


def _key_attempt(sim: SimModel, tl: Timeline, problem: StageA, start: tuple[np.ndarray, ScoopChoice],
                 params: Params, defaults: dict) -> _KeyAttempt:
    out, Q, choice = problem.solve(*start, params)
    choice = _wrap(choice)
    values = _finite(all_rule_values(sim, tl, choice, np.array(problem.instants), Q, defaults))
    return _KeyAttempt(Q, choice, out.objective, max(v.value for _, v in values), tuple(values))


def _stage_a_variant(sim: SimModel, style: str | None, kind: str, defaults: dict, s: _Settings, params: Params,
                     n_starts: int, warm_start: BiteResult | None) -> tuple[_Variant, list[_KeyAttempt]]:
    tl = timeline(kind, style, defaults)
    problem = _stage_a(sim, tl, defaults, s)
    attempts = [_key_attempt(sim, tl, problem, start, params, defaults)
                for start in _starts(sim, tl, n_starts, warm_start, s)]
    feasible = sorted((a for a in attempts if a.worst <= s.feasible_below), key=lambda a: a.objective)
    name = style or "fork"
    if feasible:
        return _Variant(name, tl, "not_refined", "feasible at the key instants", feasible[0].worst, feasible[0]), feasible
    closest = min(attempts, key=lambda a: a.worst)
    blocker = _closest_blocker(sim, tl, problem, closest, defaults, s)
    return _Variant(name, tl, "not_found", f"no starting guess met every rule at the key instants: {_sentence(blocker)}",
                    closest.worst, closest, blocker), []


def _closest_blocker(sim: SimModel, tl: Timeline, problem: StageA, closest: _KeyAttempt, defaults: dict,
                     s: _Settings) -> Blocker:
    """The blocker of stage A's closest attempt, at its earliest failing instant."""
    choice_only = _choice_names(sim, tl, closest.choice, defaults)
    failing = [t for t, v in closest.values if v.value > s.feasible_below and v.name not in choice_only]
    if not failing:
        return _no_room(tl)
    t = min(failing)
    q = closest.Q[list(problem.instants).index(t)] if t in problem.instants else closest.Q[1]
    return _name_blocker(sim, tl, closest.choice, t, q, defaults, s)


def _measure(sim: SimModel, tl: Timeline, choice: ScoopChoice, curve: JointCurve, times: np.ndarray,
             params: Params, defaults: dict) -> tuple:
    Q, Qdot = curve.at(times), curve.velocity(times)
    torques, wrenches, points = [], [], []
    for t, q in zip(times, Q):
        force = external_force(sim, tl, choice, float(t), defaults)
        food = params.food_mass_kg if tl.segment_at(float(t)).food_on else 0.0
        torques.append(sim.holding_torque(q, force, food))
        wrenches.append(sim.palm_wrench(q, force, food))
        points.append(sim.working_point(q)[0])
    torques, wrenches = np.array(torques), np.array(wrenches)
    cost = movement_cost(sim, times, Q, Qdot, torques, defaults, np.array(points))
    return times, Q, torques, wrenches, cost


def _slots_for(sim: SimModel, tl: Timeline, curve: JointCurve, params: Params, defaults: dict,
               failing: list[tuple[float, ConstraintValue]], slots: list[Slot], s: _Settings) -> list[Slot]:
    """The slots after a fine check whose failures are all collisions: the worst failing instants get slots.

    At each such instant, each failing pair's extra margin is how far the symbolic clearance overstates
    MuJoCo's distance there (at least 0), plus the buffer; other pairs that apply there get 0, pairs that
    do not apply are switched off. Slots already set are kept; an instant that already has one takes the
    larger extras.
    """
    sym, p = sym_of(sim, defaults), params.vector()
    worst_at: dict[float, float] = {}
    for t, v in failing:
        worst_at[t] = max(worst_at.get(t, -math.inf), v.value)
    by_time = {slot.t: slot for slot in slots}
    free = s.collision_slots - len(slots)
    for t in sorted(worst_at, key=lambda t: (-worst_at[t], t)):
        if t not in by_time and free == 0:
            continue
        q = curve.at(np.array([t]))[0]
        applies = set(tl.segment_at(t).pairs)
        failed = {v.subject for tt, v in failing if tt == t}
        exact = dict(zip(SLOT_PAIRS, sim.distances(q, SLOT_PAIRS)))
        extras = []
        for pair in SLOT_PAIRS:
            if pair not in applies:
                extras.append(SLOT_OFF_M)
            elif f"{pair[0]}-{pair[1]}" in failed:
                symbolic = float(sym.clearance(q, p, pair))
                extras.append(max(0.0, symbolic - exact[pair]) + s.slot_buffer_m)
            else:
                extras.append(0.0)
        if t in by_time:
            old = by_time[t].extras
            by_time[t] = Slot(t, tuple(max(a, b) for a, b in zip(old, extras)))
        else:
            by_time[t] = Slot(t, tuple(extras))
            free -= 1
    return sorted(by_time.values(), key=lambda slot: slot.t)


def _refine_variant(sim: SimModel, v: _Variant, defaults: dict, s: _Settings, params: Params) -> _Variant:
    """Stage B and C for a variant whose key-instant attempt is feasible."""
    tl, attempt = v.tl, v.best
    dt = s.dt_solve
    problem = _stage_b(sim, tl, dt, defaults, s)
    keys = np.array(tl.key_instants())
    straight = np.column_stack([np.interp(problem.times, keys, attempt.Q[:, j]) for j in range(len(JOINTS))])
    control = fit_curve(tl.T, problem.n, problem.times, straight, sim.lo, sim.hi).control
    choice, slots, refinements = attempt.choice, [], 0
    fine = segment_grid(tl, s.dt_verify)
    while True:
        out, control, choice = problem.solve(control, choice, params, slots)
        choice = _wrap(choice)
        curve = JointCurve(tl.T, control)
        values = _finite(all_rule_values(sim, tl, choice, fine, curve.at(fine), defaults))
        _, worst = max(values, key=lambda tv: tv[1].value)
        if worst.value <= s.feasible_below:
            measured = _measure(sim, tl, choice, curve, fine, params, defaults)
            reason = "verified on the fine grid" + (f" after {refinements} refinements" if refinements else "")
            return dataclasses.replace(v, outcome="found", reason=reason, worst=worst.value, curve=curve,
                                       choice=choice, converged=out.converged, refinements=refinements,
                                       measured=measured)
        if refinements >= s.max_refinements:
            break
        refinements += 1
        failing = [(t, value) for t, value in values if value.value > s.feasible_below]
        if all(value.group == "collision" for _, value in failing):
            slots = _slots_for(sim, tl, curve, params, defaults, failing, slots, s)
        else:
            dt /= 2
            problem = _stage_b(sim, tl, dt, defaults, s)
    choice_only = _choice_names(sim, tl, choice, defaults)
    posture_failing = [(t, value) for t, value in values
                       if value.value > s.feasible_below and value.name not in choice_only]
    if posture_failing:
        t_fail = max(posture_failing, key=lambda tv: tv[1].value)[0]
        blocker = _name_blocker(sim, tl, choice, t_fail, curve.at(np.array([t_fail]))[0], defaults, s)
    else:
        blocker = _no_room(tl)
    return dataclasses.replace(
        v, outcome="not_found", worst=worst.value, blocker=blocker, refinements=refinements,
        reason=f"the curve broke a rule on the fine grid after {refinements} refinements: {_sentence(blocker)}")


# --- the bite -----------------------------------------------------------------------------------

def _attempt(v: _Variant) -> StyleAttempt:
    cost = v.measured[4].total if v.measured is not None else None
    return StyleAttempt(v.style, v.outcome, cost, v.reason)


def _counts(n_starts: int, kind: str, n_variants: int, refinements: int) -> str:
    guesses = f"{n_starts} starting guess" + ("es" if n_starts != 1 else "")
    variants = f", {n_variants} scoop variant" + ("s" if n_variants != 1 else "") if kind == "spoon" else ""
    tried = f", {refinements} refinement" + ("s" if refinements != 1 else "")
    return f"{guesses}{variants}{tried} tried"


def _solve(sim: SimModel, kind: str, defaults: dict, variants: tuple, s: _Settings, params: Params,
           n_starts: int, warm_start: BiteResult | None) -> BiteResult:
    # Every variant's problems at the normal step are built now, whichever variants go on to stage B,
    # so that a later pose or dish only ever builds a halved-step problem.
    for style in variants:
        tl = timeline(kind, style, defaults)
        _stage_a(sim, tl, defaults, s)
        _stage_b(sim, tl, s.dt_solve, defaults, s)
    stage_a = [_stage_a_variant(sim, style, kind, defaults, s, params, n_starts, warm_start) for style in variants]
    done = {v.style: v for v, _ in stage_a}
    ranked = {v.style: feasible[0].objective for v, feasible in stage_a if feasible}
    rolls = sorted((style for style in ("roll_left", "roll_right") if style in ranked), key=lambda st: ranked[st])
    onward = [style for style in ("pitch", "fork") if style in ranked] + rolls[:1]
    for style in rolls[1:]:
        done[style] = dataclasses.replace(done[style], reason="feasible at the key instants; the other roll side "
                                                              "ranked better and was taken further")
    for style in onward:
        done[style] = _refine_variant(sim, done[style], defaults, s, params)
    attempts = tuple(_attempt(done[v.style]) for v, _ in stage_a)
    refinements = sum(v.refinements for v in done.values())
    counts = _counts(n_starts, kind, len(variants), refinements)
    found = [done[style] for style in onward if done[style].outcome == "found"]
    if found:
        best = min(found, key=lambda v: v.measured[4].total)
        times, Q, torques, wrenches, cost = best.measured
        style = None if kind == "fork" else ("pitch" if best.style == "pitch" else "roll")
        how = f" with a {style} scoop" if style else ""
        early = "" if best.converged else "; the optimiser stopped early, so a less costly movement may exist"
        return BiteResult("found", kind, style, best.tl, best.choice, best.curve, times, Q, torques, wrenches, cost,
                          best.converged, None, attempts, n_starts, refinements,
                          f"Movement found{how}{early} ({counts}).")
    closest = min((v for v in done.values() if v.blocker is not None), key=lambda v: v.worst)
    return BiteResult("not_found", kind, None, closest.tl, None, None, None, None, None, None, None, False,
                      closest.blocker, attempts, n_starts, refinements,
                      f"No movement found: {_sentence(closest.blocker)} ({counts}).")


def solve_bite(sim: SimModel, kind: Literal["spoon", "fork"], defaults: dict, *,
               styles: Sequence[str] = ("pitch", "roll"), n_starts: int = 4,
               warm_start: BiteResult | None = None) -> BiteResult:
    """How every joint moves through one bite with the pose and dish set on ``sim``, or why no movement was found.

    ``styles`` restricts a spoon to ``pitch``, ``roll`` or both; a fork has no
    scoop style. ``n_starts`` (1 to 4) is how many of ``START_POSTURES`` are
    tried. A ``warm_start`` result's postures and scoop replace the first start.
    Configuration mistakes raise ``ConfigError``; anything that fails inside
    the solve is returned as outcome ``error``.
    """
    if kind != sim.utensil.kind:
        raise ConfigError(f"the model holds a {sim.utensil.kind}, not a {kind}")
    variants = _variants(kind, styles)
    if isinstance(n_starts, bool) or not isinstance(n_starts, int) or not 1 <= n_starts <= len(START_POSTURES):
        raise ConfigError(f"n_starts must be a whole number from 1 to {len(START_POSTURES)}, got {n_starts!r}")
    s = _settings(defaults)
    params = params_of(sim, defaults)
    if kind == "spoon":
        _check_stroke_fits(sim, params, defaults)
    try:
        return _solve(sim, kind, defaults, variants, s, params, n_starts, warm_start)
    except Exception as e:      # noqa: BLE001 - every failure inside becomes an error outcome, never not_found
        return BiteResult("error", kind, None, None, None, None, None, None, None, None, None, False, None, (),
                          n_starts, 0, f"The solver failed: {type(e).__name__}: {e}")


def phase_at(result: BiteResult, t: float) -> str:
    """The phase of the bite (load, carry, mouth, return) at ``t`` seconds."""
    if result.timeline is None:
        raise ValueError("this result has no timeline")
    return result.timeline.segment_at(t).phase
