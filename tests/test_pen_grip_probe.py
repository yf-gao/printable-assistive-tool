"""The free-hand bound of the pen-grasp probe (tools/pen_grip_probe/free_hand_bound.py).

docs/validation.md, "Why the pen grasp has no movement": with the spoon held
rigidly in the pen grasp, no placement of the hand that meets the stroke's
path and tilt keeps the hand clear of the table at the stroke's end, while
the test pose does. Fewer starts than the documented run, so it takes seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import TEST_POSE
from test_validation import ORDINARY_GRIP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "pen_grip_probe"))
import probe_common  # noqa: E402
from free_hand_bound import free_hand_bound  # noqa: E402


def test_probe_poses_are_the_checked_ones():
    assert probe_common.POSES["pen"] == ORDINARY_GRIP
    assert probe_common.POSES["test"] == TEST_POSE


@pytest.mark.parametrize("pose, clears", [("test", True), ("pen", False)])
def test_hand_clears_the_table_at_the_pitch_strokes_end_only_for_the_test_pose(pose, clears):
    result = free_hand_bound(pose, 10.0, styles=("pitch",), fractions=(1.0,), starts=8)
    (row,) = result["rows"]
    assert result["margin_mm"] == 2.0
    assert (row["clearance_mm"] >= result["margin_mm"]) is clears
    # Far from the margin either way (documented run: +18.1 mm and -16.7 mm), not a near miss.
    assert abs(row["clearance_mm"] - result["margin_mm"]) > 10.0


def _stage_a_pair(keep):
    """The solver's own stage A and the probe's copy with ``keep``, for the pen grasp's pitch scoop."""
    from easybite.bite import timeline
    from easybite.solver import _stage_a
    from easybite.symbolic import sym_of

    sim, defaults, s, params = probe_common.setup("pen")
    tl = timeline("spoon", "pitch", defaults)
    own = _stage_a(sim, tl, defaults, s)
    copy = probe_common.StageAX(sim, sym_of(sim, defaults), tl, defaults, s.stage_a_regularisation, s.ipopt, keep)
    return sim, s, params, own, copy


def _differences(sim, s, params, own, copy) -> list[str]:
    """What differs between the two problems: instants, sizes, rule values at a point, one solve."""
    out = []
    if copy.instants != own.instants:
        out.append(f"instants {copy.instants} != {own.instants}")
    if (copy.n_q, copy.n_slack) != (own.n_q, own.n_slack):
        out.append(f"sizes (n_q, n_slack) {(copy.n_q, copy.n_slack)} != {(own.n_q, own.n_slack)}")
        return out
    rng = np.random.default_rng(0)
    free = own.joints
    x = rng.uniform(np.tile(free.lo, len(own.instants)), np.tile(free.hi, len(own.instants)))
    c, p = np.array([0.4, 0.01, -0.02]), params.vector()
    a, b = own.values(x, c, p).full().ravel(), copy.values(x, c, p).full().ravel()
    if not np.array_equal(a, b):
        out.append(f"rule values differ, largest gap {np.max(np.abs(a - b)):g}")
    q0, c0 = probe_common.solver_start(sim, s, 0)
    start = np.tile(q0, (len(own.instants), 1))
    (o1, Q1, ch1), (o2, Q2, ch2) = own.solve(start, c0, params), copy.solve(start, c0, params)
    if o1.objective != o2.objective or not np.array_equal(Q1, Q2) or ch1 != ch2:
        out.append(f"one solve differs: objective {o2.objective!r} != {o1.objective!r}")
    return out


def test_the_probes_copy_of_stage_a_keeping_every_rule_is_the_solvers_stage_a():
    # docs/validation.md says the copy is otherwise identical to stage A; this fails if problems.StageA changes.
    assert _differences(*_stage_a_pair(lambda name, group, subject, t: True)) == []
