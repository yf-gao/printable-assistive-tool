"""Stand-ins for the search tests: hand-built pose results and evaluators with ``evaluate_pose``'s signature.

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
"""

from __future__ import annotations

import os
import time

from easybite.evaluate import PoseResult
from easybite.measures import Headline
from easybite.pose import Pose
from easybite.search import sample_poses
from easybite.values import load_defaults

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
    """Feasible; the reason names the worker's process id, the model it was given and its OMP_NUM_THREADS."""
    return fake(30.0, 3.0, pose=pose, reason=f"pid={os.getpid()} sim={type(sim).__name__}:{id(sim)} "
                                             f"omp={os.environ.get('OMP_NUM_THREADS')}")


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
    """Takes ``NEAR_LIMIT_S`` at ``FIRST_POSE`` (just inside a 1 s timeout); every other pose is feasible at once."""
    if pose == FIRST_POSE:
        time.sleep(NEAR_LIMIT_S)
    return _feasible(pose, stop_at_first_failure)


NEAR_LIMIT_S = 0.8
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
