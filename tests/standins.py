"""Stand-ins for the search and interface tests: hand-built results and evaluators with ``evaluate_pose``'s signature.

The evaluators are top-level functions so that the search's worker
processes can import and call them. Each returns at once (unless it is
meant to sleep, crash or raise) a hand-built ``PoseResult`` that is a fixed
function of the pose, and records the ``stop_at_first_failure`` keyword it
was called with in the result's reason.

``stand_in_evaluate``: a pose with ``out_of_palm_mm`` below 10 is rejected,
one with ``roll_deg`` above 30 is infeasible, every other is feasible with
shoulder lift ``50 + 0.3·toward_fingers + 0.1·|swing|`` and trunk lean
``10 − 0.05·toward_fingers + 0.05·|tilt|``, so moving the utensil toward the
fingers trades the shoulder against the trunk and the nondominated set has
more than one member.

``played_pose`` builds a result whose points carry a timeline and a curve,
so the interface can play it; ``played_evaluate`` and
``slow_played_evaluate`` return such results (the second after a pause).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from easybite.bite import ScoopChoice, timeline
from easybite.condition import JOINTS
from easybite.cost import CostParts
from easybite.curve import JointCurve, n_control
from easybite.evaluate import PointResult, PoseResult, RunConfig, _combine, run_defaults
from easybite.measures import BiteMeasures, Headline
from easybite.pose import Pose
from easybite.scene import SceneSetup, dish_points
from easybite.search import sample_poses
from easybite.solver import BiteResult, Blocker
from easybite.threads import THREAD_VARIABLES
from easybite.values import load_defaults, number

# The first pose the search samples: the one the sleeping, crashing and raising evaluators pick on.
FIRST_POSE = sample_poses(1, load_defaults())[0]
SLEEP_S = 60.0


def fake(shoulder: float, trunk: float, pose: Pose = Pose(0, 15, 20, 20, 0, 0), score: float | None = None,
         reason: str = "A hand-built feasible pose.") -> PoseResult:
    """A feasible ``PoseResult`` with the given shoulder lift and trunk lean; every other headline number is fixed."""
    headline = Headline(shoulder_lift_deg=shoulder, trunk_lean_deg=trunk, neck_bend_deg=10.0, margin_deg=20.0,
                        margin_joint="elbow_bend", effort_share=0.3, effort_joint="shoulder_lift")
    return PoseResult(pose, "feasible", (), headline, shoulder / 10.0 + trunk if score is None else score, 3,
                      reason, ("pitch",))


# Ten feasible results at poses spread over the bounds; the lowest score (i = 6) is not the first.
spread_of_ten = [fake(30.0 + i, 10.0 - i, pose=Pose(10 * i - 40, 5 + 4 * i, 60 - 10 * i, 18 * i - 90, 0, 0),
                      score=float((i - 6) ** 2)) for i in range(10)]


def _reason(stop_at_first_failure: bool) -> str:
    return f"stand-in, stop_at_first_failure={stop_at_first_failure}"


def _feasible(pose: Pose, stop_at_first_failure: bool) -> PoseResult:
    shoulder = 50.0 + 0.3 * pose.toward_fingers_mm + 0.1 * abs(pose.swing_toward_fingers_deg)
    trunk = 10.0 - 0.05 * pose.toward_fingers_mm + 0.05 * abs(pose.tilt_up_deg)
    return fake(shoulder, trunk, pose=pose, reason=_reason(stop_at_first_failure))


def stand_in_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    reason = _reason(stop_at_first_failure)
    if pose.out_of_palm_mm < 10:
        return PoseResult(pose, "rejected", (), None, None, None, reason, ())
    if pose.roll_deg > 30:
        return PoseResult(pose, "infeasible", (), None, None, None, reason, ())
    return _feasible(pose, stop_at_first_failure)


def nothing_found_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    return PoseResult(pose, "infeasible", (), None, None, None, _reason(stop_at_first_failure), ())


def error_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Every pose ends in an ``error`` (a crash or timeout as the search reports one)."""
    return PoseResult(pose, "error", (), None, None, None, _reason(stop_at_first_failure), ())


def environment_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Feasible; the reason names the worker's process id, the model it was given and its thread variables.

    The thread variables are ``threads.THREAD_VARIABLES``' values, in that order, joined by commas.
    """
    values = ",".join(str(os.environ.get(name)) for name in THREAD_VARIABLES)
    return fake(30.0, 3.0, pose=pose, reason=f"pid={os.getpid()} sim={type(sim).__name__}:{id(sim)} "
                                             f"threads={values}")


def sleeping_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Sleeps ``SLEEP_S`` at ``FIRST_POSE``; every other pose is feasible at once."""
    if pose == FIRST_POSE:
        time.sleep(SLEEP_S)
    return _feasible(pose, stop_at_first_failure)


def crashing_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Ends its worker process at ``FIRST_POSE``; every other pose is feasible at once."""
    if pose == FIRST_POSE:
        os._exit(3)
    return _feasible(pose, stop_at_first_failure)


def raising_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Raises at ``FIRST_POSE``; every other pose is feasible at once."""
    if pose == FIRST_POSE:
        raise RuntimeError("a hand-built failure")
    return _feasible(pose, stop_at_first_failure)


def near_limit_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """Takes ``NEAR_LIMIT_S`` at ``FIRST_POSE`` (well inside a 2 s timeout); every other pose is feasible at once."""
    if pose == FIRST_POSE:
        time.sleep(NEAR_LIMIT_S)
    return _feasible(pose, stop_at_first_failure)


NEAR_LIMIT_S = 0.5
CALL_LOG = "EASYBITE_TEST_CALL_LOG"      # environment variable naming the file logging_evaluate appends to


def logging_evaluate(cfg, pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """``stand_in_evaluate``, appending ``repr((pose, stop_at_first_failure))`` as a line to the file ``$CALL_LOG``."""
    with open(os.environ[CALL_LOG], "a", encoding="utf-8") as f:
        f.write(repr((pose, stop_at_first_failure)) + "\n")
    return stand_in_evaluate(cfg, pose, sim, stop_at_first_failure=stop_at_first_failure)


def never_ready(conn, cfg, evaluate) -> None:
    """A worker body (for ``easybite.search._worker_main``) that never reports its model built."""
    time.sleep(SLEEP_S)


def stops_at_start(conn, cfg, evaluate) -> None:
    """A worker body that stops before reporting its model built, as a worker whose main module fails does."""
    os._exit(1)


# --- hand-built results that can be played (for the interface) ----------------------------------------------

# Where a hand-built movement goes: the arm raised forward, the elbow bent; the shoulder lift rises through the bite.
_PLAY_START_DEG = {"shoulder_plane": 80, "shoulder_lift": 40, "elbow_bend": 90, "forearm_rotation": 45}


def played_bite(kind: str = "spoon", outcome: str = "found", shoulder: float = 40.0) -> BiteResult:
    """A hand-built bite with a timeline and a curve (so it can be played), or one with no movement.

    ``outcome`` ``"not_found"`` gives a bite whose message starts "No movement
    found"; ``"error"`` one whose message names a failure. A found bite's
    shoulder lift goes from ``shoulder`` − 20° to ``shoulder`` and back; it
    lasts the packaged timeline of ``kind`` (5.7 s for a spoon's pitch scoop).
    """
    style = "pitch" if kind == "spoon" else None
    if outcome == "not_found":
        return BiteResult("not_found", kind, None, None, None, None, None, None, None, None, None, False,
                          Blocker("range", "load", "elbow_bend", "a hand-built blocker"), (), 1, 0,
                          "No movement found: the elbow bend reaches its limit during loading the food")
    if outcome == "error":
        return BiteResult("error", kind, None, None, None, None, None, None, None, None, None, False, None, (), 1, 0,
                          "The solver failed: RuntimeError: a hand-built failure")
    defaults = load_defaults()
    tl = timeline(kind, style, defaults)
    n = n_control(tl.T, number(defaults, "solver", "control_spacing_s"))
    rise = np.sin(np.linspace(0.0, math.pi, n))
    control = np.zeros((n, len(JOINTS)))
    for joint, deg in _PLAY_START_DEG.items():
        control[:, JOINTS.index(joint)] = math.radians(deg)
    control[:, JOINTS.index("shoulder_lift")] = np.radians(shoulder - 20.0 + 20.0 * rise)
    curve = JointCurve(tl.T, control)
    times = np.arange(round(tl.T / 0.1) + 1) * 0.1
    times[-1] = tl.T
    Q = curve.at(times)
    cost = CostParts(posture=1.0, effort=1.0, smoothness=0.5, spoon_jerk=0.0, total=2.5)
    return BiteResult("found", kind, "pitch" if kind == "spoon" else None, tl, ScoopChoice(), curve, times, Q,
                      np.zeros_like(Q), np.zeros((len(times), 6)), cost, True, None, (), 1, 0,
                      "A hand-built movement.")


def played_pose(status: str = "feasible", *, shoulder: float = 40.0, trunk: float = 5.0, score: float = 0.3,
                pose: Pose = Pose(0, 15, 20, 20, 0, 0), kind: str = "spoon",
                setup: SceneSetup = SceneSetup()) -> PoseResult:
    """A hand-built pose result over every tested point of ``setup`` (7 on the default plate), in the evaluator's order.

    ``"feasible"``: every point found; the worst shoulder lift is
    ``shoulder`` (the centre point; each ring point 1° less), the trunk lean
    ``trunk`` at the centre and 1° more at each ring point, and the score
    ``score`` (each ring point 0.01 less).
    ``"infeasible"``: the centre found, the first ring point not (with no
    ring, the centre not). ``"error"``: the same with an error. Built with
    ``evaluate``'s own combining, so status, reason and worst headline are
    as ``evaluate_pose`` would give them.
    """
    positions = dish_points(setup, load_defaults())
    failing = 1 if len(positions) > 1 else 0
    points = []
    for dish in setup.dishes:
        for i, (from_edge_m, sideways_m) in enumerate(positions):
            outcome = "found" if status == "feasible" or i != failing else \
                ("not_found" if status == "infeasible" else "error")
            lift = shoulder - (1.0 if i else 0.0)
            bite = played_bite(kind, outcome, lift)
            measures = None if outcome != "found" else BiteMeasures(
                {}, Headline(shoulder_lift_deg=lift, trunk_lean_deg=trunk + i, neck_bend_deg=12.0, margin_deg=20.0 - i,
                             margin_joint="elbow_bend", effort_share=0.3, effort_joint="shoulder_lift"),
                score - 0.01 * i, 3)
            points.append(PointResult(dish, from_edge_m, sideways_m, bite, measures))
            if outcome != "found":
                return _combine(pose, points)
    return _combine(pose, points)


def played_evaluate(cfg: RunConfig, pose: Pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """``evaluate_pose``'s stand-in for the interface: a feasible ``played_pose`` over ``cfg``'s tested points.

    Shoulder and trunk trade against each other as in ``stand_in_evaluate``,
    so a search short-lists several poses; the score is shoulder / 10 + trunk.
    """
    kind = "fork" if cfg.utensil == "fork" else "spoon"
    run_defaults(cfg)
    shoulder = 50.0 + 0.3 * pose.toward_fingers_mm + 0.1 * abs(pose.swing_toward_fingers_deg)
    trunk = 10.0 - 0.05 * pose.toward_fingers_mm + 0.05 * abs(pose.tilt_up_deg)
    return played_pose(pose=pose, kind=kind, setup=cfg.scene, shoulder=shoulder, trunk=trunk,
                       score=shoulder / 10.0 + trunk)


PER_POSE_S = 0.5


def slow_played_evaluate(cfg: RunConfig, pose: Pose, sim=None, *, stop_at_first_failure=False) -> PoseResult:
    """``played_evaluate`` after ``PER_POSE_S`` seconds: a search with it is still running a moment after it starts."""
    time.sleep(PER_POSE_S)
    return played_evaluate(cfg, pose, sim, stop_at_first_failure=stop_at_first_failure)
