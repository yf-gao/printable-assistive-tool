"""Time the bite solver on four bites and write ``docs/solver-benchmark.md``.

The bites: a healthy spoon bite on the plate, the same in the bowl, a spoon
bite with the wrist fixed straight, and a healthy fork bite, all with the
test pose ``(0, 15, 20, 20, 0, 0)`` and the dish at 20 cm from the edge,
5 cm to the side. Each bite is solved twice: the first solve builds the
problems, the second reuses them. Times are wall-clock, one thread.

Run with ``OMP_NUM_THREADS=1 uv run python tools/bench_solver.py``.
"""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import casadi as cs  # noqa: E402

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


solver.StageA, solver.StageB = TimedA, TimedB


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
    del log[:]
    t0 = time.perf_counter()
    result = solver.solve_bite(sim, kind, defaults)
    return result, time.perf_counter() - t0, list(log)


def main() -> None:
    defaults = load_defaults()
    rows, details = [], []
    for name, kind, conditions, dish in BITES:
        sim = model(kind, conditions, dish, defaults)
        _, first_s, first = solve(sim, kind, defaults)
        result, second_s, second = solve(sim, kind, defaults)
        build_s = sum(e["s"] for e in first if e["what"].startswith("build"))
        a = [e for e in second if e["what"] == "solve A"]
        b = [e for e in second if e["what"] == "solve B"]
        style = result.scoop_style or "-"
        rows.append(f"| {name} | {result.outcome} ({style}) | {build_s:.1f} | {sum(e['s'] for e in a):.1f} | "
                    f"{sum(e['s'] for e in b):.1f} | {second_s:.1f} | {result.n_refinements} | "
                    f"{sum(e['iterations'] for e in a)} | {sum(e['iterations'] for e in b)} |")
        details.append(f"### {name}\n\n{result.message}\n\n| solve | variant | step (s) | slots | time (s) | "
                       "iterations | IPOPT status |\n|---|---|---|---|---|---|---|")
        details += [f"| {e['what'][-1]} | {e['style'] or 'fork'} | {e.get('dt', '')} | {e.get('slots', '')} | "
                    f"{e['s']:.2f} | {e['iterations']} | {e['status']} |" for e in second if e["what"].startswith("solve")]
        details.append("")
        print(rows[-1], flush=True)
    solved = [float(r.split("|")[6]) for r in rows]
    text = BENCHMARK.format(
        machine=f"{platform.processor() or platform.machine()}, Python {platform.python_version()}, "
                f"CasADi {cs.__version__}, one thread",
        rows="\n".join(rows), details="\n".join(details), slowest=max(solved), fastest=min(solved),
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

**The bowl is not found by the four starts.** No start reaches a feasible
key-instant solution for any variant, at 300, 600 or 3000 iterations. A
verified bowl bite does exist: from a seeded random start (1 of 18 tried
with pitch), stage A became feasible in 145 iterations, at heading 101°,
with postures close to the `elbow_out` start. From there stage B and the
fine check found it in 14 s. The cause is outside the solver. The example
spoon is perfectly straight and the utensil frame forces `up` perpendicular
to the handle, so a level spoon can hardly clear a bowl's rim (rim 6 cm,
food 4.5 cm). Task 11a gives the working end its own axes and ships a
realistic spoon.

## Per solve, problems built

{details}
## What stopping at the acceptable level costs

IPOPT stops once its acceptable-level tests (`acceptable_tol` 0.3,
constraint violation and complementarity 10⁻², objective change 10⁻³)
hold for 5 iterations in a row, instead of at `ipopt_tol`. Every result is
still checked on the fine grid, so this costs nothing in correctness. It
costs in optimality. On the healthy pitch bite, stage B stopped after 156
iterations at a total cost of 0.5375. Run to full convergence (Solve_Succeeded,
480–600 iterations) it reached 0.5222, so the stopped answer is about 3%
dearer than the local optimum. Without the stop, IPOPT spent hundreds of
iterations chasing dual infeasibility while the objective moved 0.2%.
`converged` stays true for an acceptable-level stop.

## Known oddities

- **The fork carries the food under the table.** In the healthy fork bite,
  at mid-carry, the fork tip is at z = 0.66 m, below the 0.74 m table top,
  and the forearm hangs under the table's near edge. The rules allow it:
  the table is only a 3 cm slab, and a fork may tilt 60° in the carry, so
  the comfort terms prefer a hanging arm. The fork's refinements were all
  the hand passing through the slab's edge between grid instants on the
  way back up. The verified movement is legal but not realistic. Task 11a
  makes the table solid below its top.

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
  cost about 250 µs per posture, their Jacobians about 400 µs. The time goes
  into the number of IPOPT iterations.
"""

if __name__ == "__main__":
    main()
