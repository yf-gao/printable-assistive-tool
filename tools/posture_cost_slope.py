"""How much one more degree at each joint adds to the posture cost, at a saved posture (Task 18).

Reads a result file written by ``easybite`` (``write_result_json``), takes a pose's
first point and the stored instant where shoulder lift is largest, and prints for
each free joint its angle and the change in that joint's posture cost
(``cost.posture_cost``, weight · ((q − neutral)/range)² plus the limit penalty) per
degree moved further from neutral, by a central difference of ±0.01°. It is the
posture term at one instant only, before the cost's time average and balance.

    uv run python tools/posture_cost_slope.py RESULT_JSON [LABEL]
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from easybite.condition import JOINTS
from easybite.cost import posture_cost
from easybite.evaluate import build, config_from_dict, run_defaults
from easybite.pose import Pose

STEP_DEG = 0.01


def main() -> None:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
    label = sys.argv[2] if len(sys.argv) > 2 else data["poses"][0]["label"]
    pose = next(p for p in data["poses"] if p["label"] == label)
    point = pose["points"][0]
    cfg = config_from_dict(data["config"])
    defaults = run_defaults(cfg)
    sim = build(cfg)
    sim.set_pose(Pose(**pose["pose"]))
    angles = np.column_stack([point["joint_angles_deg"][j] for j in JOINTS])
    i = int(np.argmax(angles[:, JOINTS.index("shoulder_lift")]))
    q = np.radians(angles[i])
    print(f"{sys.argv[1]}, pose {label}, t = {point['times_s'][i]:.2f} s (largest shoulder lift)")
    print(f"{'joint':20s} {'angle':>8s} {'neutral':>8s} {'range':>7s} {'weight':>7s} {'cost per degree away from neutral':>36s}")
    for j, name in enumerate(JOINTS):
        if not sim.free[j]:
            continue
        away = 1.0 if q[j] >= sim.neutral[j] else -1.0
        h = math.radians(STEP_DEG)
        up, down = q.copy(), q.copy()
        up[j] += away * h
        down[j] -= away * h
        slope = (posture_cost(sim, up, defaults)[j] - posture_cost(sim, down, defaults)[j]) / (2 * STEP_DEG)
        weight = defaults["joints"][name]["weight"].value
        print(f"{name:20s} {math.degrees(q[j]):8.1f} {math.degrees(sim.neutral[j]):8.1f} "
              f"{math.degrees(sim.hi[j] - sim.lo[j]):7.0f} {weight:7.2f} {slope:36.5f}")


if __name__ == "__main__":
    main()
