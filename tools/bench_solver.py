"""Time the bite solver on four bites and write ``docs/solver-benchmark.md``.

The bites: a healthy spoon bite on the plate, the same in the bowl, a spoon
bite with the wrist fixed straight, and a healthy fork bite, all with the
test pose ``(0, 15, 20, 20, 0, 0)`` and the dish at 20 cm from the edge,
5 cm to the side. Each bite is solved twice: the first solve builds the
problems, the second reuses them. Times are wall-clock, one thread. For
each bite it records which stage A starts were feasible per variant, and
sets the counts beside typed-in counts from before earlier changes.

Run with ``OMP_NUM_THREADS=1 uv run python tools/bench_solver.py``.
"""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import casadi as cs  # noqa: E402
import numpy as np  # noqa: E402

import easybite.solver as solver  # noqa: E402
from easybite.condition import apply_conditions, load_condition  # noqa: E402
from easybite.model import build_sim  # noqa: E402
from easybite.person import Person  # noqa: E402
from easybite.pose import Pose  # noqa: E402
from easybite.problems import StageA, StageB  # noqa: E402
from easybite.scene import SceneSetup  # noqa: E402
from easybite.utensil import example_utensil  # noqa: E402
from easybite.values import load_defaults  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "solver-benchmark.md"
POSE = Pose(0, 15, 20, 20, 0, 0)
BITES = (("healthy spoon, plate", "spoon", (), "plate"),
         ("healthy spoon, bowl", "spoon", (), "bowl"),
         ("wrist fixed straight, spoon, plate", "spoon", ("wrist-fixed-straight",), "plate"),
         ("healthy fork, plate", "fork", (), "plate"))
TARGET_S = 5.0

log: list[dict] = []
# The stage A starts of the timed solve: (variant, start name, largest rule value re-measured with exact distances).
starts: list[tuple[str, str, float]] = []
VARIANTS = {"spoon": ("pitch", "roll_left", "roll_right"), "fork": ("fork",)}

# Before the realistic spoon (the straight spoon, the 3 cm table top): per bite, the stage A starts that were feasible
# (pitch, roll_left, roll_right), the hand-table distance at the end of the stroke of the found movement (mm),
# and the time per bite once built (s). The counts and the distance were measured at commit d92147e with
# the same counting as below; the times are those of this document at that commit.
BEFORE = {"healthy spoon, plate": ((2, 3, 0), "found (roll)", "2.3", 40.5),
          "healthy spoon, bowl": ((0, 0, 0), "not_found", "-", 30.3)}

# Before the starts were cleared of the table (stage A started from the four postures as written, three of them inside the table): per bite,
# the stage A starts that were feasible per variant (pitch, roll_left, roll_right for a spoon; fork for a fork),
# the outcome and the time per bite once built (s). Outcomes, times and the two plate-and-bowl counts are this
# document's at commit a56c4a1 (written at f129945; the solver did not change between them). The counts of the
# wrist-fixed and fork bites, which that document did not give, were measured at commit 06d2f8c with the same
# counting as below.
BEFORE_CLEAR = {"healthy spoon, plate": ((3, 3, 0), "found (roll)", 52.3),
                "healthy spoon, bowl": ((0, 0, 0), "not_found", 32.6),
                "wrist fixed straight, spoon, plate": ((3, 0, 0), "found (pitch)", 36.2),
                "healthy fork, plate": ((1,), "found", 10.7)}


class TimedA(StageA):
    def __init__(self, *args, **kwargs):
        t0 = time.perf_counter()
        super().__init__(*args, **kwargs)
        log.append({"what": "build A", "style": args[2].style, "s": time.perf_counter() - t0})

    def solve(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = super().solve(*args, **kwargs)
        log.append({"what": "solve A", "style": self.tl.style, "s": time.perf_counter() - t0,
                    "iterations": out[0].iterations, "status": out[0].status})
        return out


class TimedB(StageB):
    def __init__(self, *args, **kwargs):
        t0 = time.perf_counter()
        super().__init__(*args, **kwargs)
        log.append({"what": "build B", "style": args[2].style, "dt": args[3], "s": time.perf_counter() - t0})

    def solve(self, *args, **kwargs):
        t0 = time.perf_counter()
        out = super().solve(*args, **kwargs)
        slots = args[3] if len(args) > 3 else kwargs.get("slots", ())
        log.append({"what": "solve B", "style": self.tl.style, "dt": self.dt, "slots": len(slots),
                    "s": time.perf_counter() - t0, "iterations": out[0].iterations, "status": out[0].status})
        return out


_key_attempt = solver._key_attempt


def recorded_key_attempt(sim, tl, problem, start, params, defaults):
    """Stage A from one start, recorded. Without a warm start the starts come in ``START_POSTURES`` order."""
    attempt = _key_attempt(sim, tl, problem, start, params, defaults)
    variant = tl.style or "fork"
    name = list(solver.START_POSTURES)[sum(v == variant for v, _, _ in starts)]
    starts.append((variant, name, attempt.worst))
    return attempt


def feasible_counts(kind: str, feasible_below: float) -> tuple[int, ...]:
    """Per variant of ``kind``, how many stage A starts of the last solve were feasible."""
    return tuple(sum(worst <= feasible_below for v, _, worst in starts if v == variant) for variant in VARIANTS[kind])


solver.StageA, solver.StageB = TimedA, TimedB
solver._key_attempt = recorded_key_attempt


def model(kind: str, conditions: tuple, dish: str, defaults: dict):
    scene = defaults["scene"]
    setup = SceneSetup(dishes=(dish,), from_edge_cm=20.0, sideways_cm=5.0, radius_cm=0.0,
                       seat_height_cm=scene["seat_height_cm"].value, table_height_cm=scene["table_height_cm"].value,
                       edge_distance_cm=scene["edge_distance_cm"].value)
    settings = apply_conditions(defaults, [load_condition(c) for c in conditions], {})
    sim = build_sim(Person(), settings, setup, example_utensil(kind), defaults)
    sim.set_pose(POSE)
    sim.set_dish(dish, 0.20, 0.05)
    return sim


def solve(sim, kind: str, defaults: dict):
    del log[:], starts[:]
    t0 = time.perf_counter()
    result = solver.solve_bite(sim, kind, defaults)
    return result, time.perf_counter() - t0, list(log)


def before_after(name: str, sim, result, second_s: float, feasible_below: float) -> list[str]:
    """Two rows of the before-and-after table for a spoon bite: the typed ``BEFORE`` and this run."""
    counts, outcome, gap, before_s = BEFORE[name]
    rows = [f"| {name} | before | {' | '.join(f'{n}/4' for n in counts)} | {outcome} | {gap} | {before_s:.1f} |"]
    after = feasible_counts("spoon", feasible_below)
    gap = "-"
    if result.outcome == "found":
        q = result.curve.at(np.array([result.timeline.segments[1].t1]))[0]
        gap = f"{sim.distances(q, [('hand', 'table')])[0] * 1000:.1f}"
    style = f" ({result.scoop_style})" if result.scoop_style else ""
    rows.append(f"| {name} | after | {' | '.join(f'{n}/4' for n in after)} | {result.outcome}{style} | {gap} | "
                f"{second_s:.1f} |")
    return rows


def clear_rows(name: str, kind: str, result, second_s: float, feasible_below: float) -> tuple[list[str], int, int]:
    """Two rows of the table for the cleared starts (the typed ``BEFORE_CLEAR`` and this run), and the two totals."""
    def cells(counts: tuple[int, ...]) -> str:
        spoon = counts if kind == "spoon" else ("-",) * 3
        fork = counts if kind == "fork" else ("-",)
        return " | ".join(c if c == "-" else f"{c}/4" for c in (*spoon, *fork))

    counts, outcome, before_s = BEFORE_CLEAR[name]
    after = feasible_counts(kind, feasible_below)
    style = f" ({result.scoop_style})" if result.scoop_style else ""
    rows = [f"| {name} | before | {cells(counts)} | {sum(counts)} | {outcome} | {before_s:.1f} |",
            f"| {name} | after | {cells(after)} | {sum(after)} | {result.outcome}{style} | {second_s:.1f} |"]
    return rows, sum(counts), sum(after)


def verdict(before: int, after: int) -> str:
    """The before-and-after totals of feasible starts in words."""
    if after == before:
        return "No net gain: as many starts are feasible as before."
    change = abs(after - before)
    return f"A net {'gain' if after > before else 'loss'} of {change} feasible start{'s' if change != 1 else ''}."


def main() -> None:
    defaults = load_defaults()
    feasible_below = defaults["solver"]["feasible_below"].value
    rows, details, changes, fork = [], [], [], "The healthy fork bite was not found."
    clear, clear_before, clear_after = [], 0, 0
    for name, kind, conditions, dish in BITES:
        sim = model(kind, conditions, dish, defaults)
        _, first_s, first = solve(sim, kind, defaults)
        result, second_s, second = solve(sim, kind, defaults)
        if name in BEFORE:
            changes += before_after(name, sim, result, second_s, feasible_below)
        two, before_n, after_n = clear_rows(name, kind, result, second_s, feasible_below)
        clear += two
        clear_before, clear_after = clear_before + before_n, clear_after + after_n
        if kind == "fork" and result.outcome == "found":
            lowest = min(sim.working_point(q)[0][2] for q in result.Q)
            top = sim.setup.table_height_cm / 100.0
            where = "above" if lowest > top else "below"
            fork = (f"The healthy fork bite's working end is lowest at z = {lowest:.3f} m over\n"
                    f"the whole bite, {where} the {top:.2f} m table top. With the 3 cm table top\n"
                    "it carried the food under the table (z = 0.66 m at mid-carry, the\n"
                    "forearm under the table's near edge).")
        build_s = sum(e["s"] for e in first if e["what"].startswith("build"))
        a = [e for e in second if e["what"] == "solve A"]
        b = [e for e in second if e["what"] == "solve B"]
        style = result.scoop_style or "-"
        rows.append(f"| {name} | {result.outcome} ({style}) | {build_s:.1f} | {sum(e['s'] for e in a):.1f} | "
                    f"{sum(e['s'] for e in b):.1f} | {second_s:.1f} | {result.n_refinements} | "
                    f"{sum(e['iterations'] for e in a)} | {sum(e['iterations'] for e in b)} |")
        details.append(f"### {name}\n\n{result.message}\n\n| solve | variant | start | feasible | step (s) | slots | "
                       "time (s) | iterations | IPOPT status |\n|---|---|---|---|---|---|---|---|---|")
        started = iter(starts)
        for e in (e for e in second if e["what"].startswith("solve")):
            start, feasible = "", ""
            if e["what"] == "solve A":
                _, start, worst = next(started)
                feasible = "yes" if worst <= feasible_below else "no"
            details.append(f"| {e['what'][-1]} | {e['style'] or 'fork'} | {start} | {feasible} | {e.get('dt', '')} | "
                           f"{e.get('slots', '')} | {e['s']:.2f} | {e['iterations']} | {e['status']} |")
        details.append("")
        print(rows[-1], flush=True)
    solved = [float(r.split("|")[6]) for r in rows]
    text = BENCHMARK.format(
        machine=f"{platform.processor() or platform.machine()}, Python {platform.python_version()}, "
                f"CasADi {cs.__version__}, one thread",
        rows="\n".join(rows), details="\n".join(details), changes="\n".join(changes), fork=fork,
        clear="\n".join(clear), clear_before=clear_before, clear_after=clear_after,
        verdict=verdict(clear_before, clear_after),
        raise_step=defaults["solver"]["start_raise_step_deg"].value,
        raise_steps=defaults["solver"]["start_raise_max_steps"].value,
        slowest=max(solved), fastest=min(solved),
        target=TARGET_S, factor=max(solved) / TARGET_S)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")


BENCHMARK = """# Solver benchmark

Written by `tools/bench_solver.py` ({machine}). Four bites with the test
pose `(0, 15, 20, 20, 0, 0)` and the dish 20 cm from the table edge, 5 cm to
the eating side. IPOPT uses a limited-memory Hessian everywhere, stops at
the acceptable level of `[solver]`, and starts stage B as a warm start (see
`src/easybite/problems.py`).

**The target was missed.** The target was one bite, all scoop variants
included, in under {target:.0f} s once the problems are built. Solving takes
{fastest:.0f} to {slowest:.0f} s per bite here, up to about {factor:.0f} times the target.

| bite | outcome | build problems (s, once) | stage A (s) | stage B (s) | bite once built (s) | refinements | stage A iterations | stage B iterations |
|---|---|---|---|---|---|---|---|---|
{rows}

Stage A is solved from four starts for each variant (three variants for a
spoon, one for a fork); stage B for the pitch variant and the better roll
side, and again after each refinement. The bite time also includes the
fine-grid checks and the final measures.

**The bowl is still not found by the four starts.** With the straight
spoon no start reached a feasible key-instant solution for any variant, at
300, 600 or 3000 iterations; from 18 seeded random starts per variant
(1500 iterations) pitch became feasible once and roll_left never, and
from that pitch attempt stages B and C found a verified bite in 14 s.
The realistic spoon, its bowl tilted 12° from the handle, did not change the
verdict. With the four starts no variant is feasible at 300 iterations.
At 3000 iterations two roll_left starts converge, but only with the
stroke's centre 4.9 cm from the bowl's centre where 3.5 cm is allowed
(`in_dish` 0.96); pitch and roll_right stay at 0 of 4. From 18 seeded
random starts per variant, roll_left became feasible twice and pitch
never; from both feasible roll_left attempts stages B and C failed after
3 refinements, the utensil still passing into the rim while loading the
food. These figures come from separate runs, not from this tool.

## Before and after the realistic spoon

A later change gave the working end its own axes, replaced the straight example
spoon with one whose bowl is tilted 12° tip-up from its handle, made the
table solid from the floor to its top, and checks the utensil against the
table in every segment. "pitch", "roll_left" and "roll_right" count the
stage A starts (of 4) whose rule values, re-measured with MuJoCo's exact
distances, are all at most `feasible_below`. "Hand–table" is MuJoCo's
distance from the hand to the table at the end of the stroke of the found
movement (the collision margin is 2 mm). The "before" rows were measured
at commit d92147e with the same counting; their times are this document's
at that commit.

| bite | | pitch | roll_left | roll_right | outcome | hand–table at stroke end (mm) | bite once built (s) |
|---|---|---|---|---|---|---|---|
{changes}

{fork}

The "after" rows are this run, so they include every later change to the
solver, such as the cleared starts below.

## Starts that begin clear of the table

Since that change the table is solid below its top, and at the test pose three
of stage A's four starting postures began inside it: MuJoCo's hand–table
distance was −29 mm for `arm_forward`, −140 mm for `lean_in` and −126 mm
for `neutral`; `elbow_out` was 55 mm clear. Each start is now moved clear
of the table before stage A uses it: while the hand, forearm, upper arm or
utensil is closer than `start_table_clearance_mm` to the table, the elbow
bend or the shoulder lift, whichever leaves the most room, is raised by {raise_step:g}°
(at most {raise_steps:g} steps, within the joint ranges; a locked joint is not moved).
The columns count the stage A starts (of 4) per variant whose rule values,
re-measured with MuJoCo's exact distances, are all at most
`feasible_below`; "Per solve" below names which starts they were. The
"before" rows are typed in: outcomes, times and the counts of the two
healthy spoon bites are this document's at commit a56c4a1; the counts of
the wrist-fixed and fork bites, which it did not give, were measured at
commit 06d2f8c with this tool's counting. They come from those separate
runs, not from this one.

Feasible starts over the four bites: {clear_before} before, {clear_after} after. {verdict}

| bite | | pitch | roll_left | roll_right | fork | feasible starts | outcome | bite once built (s) |
|---|---|---|---|---|---|---|---|---|
{clear}

## Per solve, problems built

{details}
## What stopping at the acceptable level costs

IPOPT stops once its acceptable-level tests (`acceptable_tol` 0.3,
constraint violation and complementarity 10⁻², objective change 10⁻³)
hold for 5 iterations in a row, instead of at `ipopt_tol`. Every result is
still checked on the fine grid, so this costs nothing in correctness. It
costs in optimality. On the healthy pitch bite (measured with the straight
spoon, before the realistic spoon), stage B stopped after 156 iterations at a total
cost of 0.5375. Run to full convergence (Solve_Succeeded, 480–600
iterations) it reached 0.5222, so the stopped answer is about 3%
dearer than the local optimum. Without the stop, IPOPT spent hundreds of
iterations chasing dual infeasibility while the objective moved 0.2%.
`converged` stays true for an acceptable-level stop.

## Tried and rejected

- **Exact Hessian.** About 47 ms per stage A iteration and 1 s per stage B
  iteration, against 7 ms and 60 ms with limited memory. IPOPT added
  Hessian regularisation up to 10⁷ (the problem is strongly non-convex) and
  still hit 300 iterations. Building stage B with it took 39 s.
- **Exact Hessian without the collision rows** (through MX): 0.93 s per
  iteration, 400+ iterations.
- **Objective-only Hessian:** fails.
- **Squared slacks in stage A** (the first form, Σs²): fails under every
  option set tried; linear slacks (Σs) are used.
- **Warm-start options in stage A:** harmful from an infeasible start
  (values end in the thousands); stage A runs without them.
- **asinh rescaling of the rule values; hard constraints without slacks;
  tightening the tolerance in steps; least-squares reach then polish;
  solving the stroke instants first and chaining the others** (with
  limited-memory or exact SX Hessians): none helped.
- **Raising one collision margin for every pair** when the fine check
  failed on a collision: the failures were the hand passing through the
  rim between grid instants (the smooth clearance agreed with MuJoCo to
  0.5 mm), and a margin raised by 6–7 mm for every pair cannot be met
  during the stroke, where the hand passes 2 mm above the table. Replaced
  by collision slots at the failing instants.
- **Denser palm cover** (13 × 10 spheres): no change; the failures were
  sampling, not the cover.
- **Compiling the problems to C** (CasADi JIT, gcc -O1): 204 s to compile
  stage A, solves only 1.3 times faster, and it needs a C compiler.
- **Other IPOPT options in stage A** (`mu_strategy adaptive`, `mu_init`,
  `nlp_scaling_method none`, `limited_memory_max_history`): no help.
- Collisions are not the bottleneck: all 12 collision functions together
  (13 since utensil–table was added) cost about 250 µs per posture,
  their Jacobians about 400 µs. The time goes into the number of IPOPT
  iterations.
"""

if __name__ == "__main__":
    main()
