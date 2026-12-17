"""The free-hand bound of the pen-grasp probe (tools/pen_grip_probe/free_hand_bound.py).

docs/validation.md, "Why the pen grasp has no movement": with the spoon held
rigidly in the pen grasp, no placement of the hand that meets the stroke's
path and tilt keeps the hand clear of the table at the stroke's end, while
the test pose does. Fewer starts than the documented run, so it takes seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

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
