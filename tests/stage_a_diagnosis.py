"""Why no movement was found for a pose: the solver's first stage, rule by rule (a diagnostic, Task 18).

When ``solve_bite`` finds no movement it names one blocker. This repeats its
first stage (stage A: the key instants only, from the same starting postures,
with the same problems) for every scoop variant of the run's first dish point,
and writes, for the attempt that came closest in each variant, every rule that
attempt breaks with its size in millimetres or degrees, the posture at each
key instant and the joints within the solver's ``near_bound_deg`` of a limit.

It calls the solver's private stage-A functions, as ``solve_bite`` does, and
changes nothing. ``tests/test_validation.py`` calls ``diagnose`` when check 1
finds no movement. It can be run alone:

    OMP_NUM_THREADS=1 uv run python tests/stage_a_diagnosis.py --pose 40,10,35,90,-30,-45 --out FILE

(the default run: healthy, spoon, plate 20 cm from the edge and 5 cm sideways,
one position, hand check off).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from easybite.bite import ANGLE_SCALE_RAD, COLLISION_SCALE_M
from easybite.condition import JOINTS
from easybite.evaluate import RunConfig, build, run_defaults
from easybite.pose import Pose
from easybite.scene import SceneSetup, dish_points
from easybite.solver import _settings, _stage_a, _stage_a_variant, _variants, params_of

# Rules whose value is a distance against a tolerance, and the [bite] key of that tolerance.
_DISTANCE_TOLERANCE = {"start": "position_tolerance_mm", "end": "position_tolerance_mm",
                       "mouth_position": "position_tolerance_mm",
                       "stroke_position": "stroke_position_tolerance_mm",
                       "press_position": "press_position_tolerance_mm"}
# Rules whose value is an angle against a tolerance ("up" takes the segment's own tolerance).
_ANGLE_TOLERANCE = {"stroke_tilt": "scoop_tilt_tolerance_deg", "mouth_cone": "mouth_cone_half_angle_deg",
                    "press_direction": "fork_press_tolerance_deg"}


def _angle_from_value(value: float, tolerance_deg: float) -> float:
    """The angle (degrees) whose rule value is ``value`` against ``tolerance_deg`` (inverts ``bite._angle_form``)."""
    tol = math.radians(tolerance_deg)
    cos = math.cos(tol) - value * (math.cos(tol) - math.cos(tol + ANGLE_SCALE_RAD))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _size(tl, t: float, v, bite: dict) -> str:
    if v.name in _DISTANCE_TOLERANCE:
        tol = bite[_DISTANCE_TOLERANCE[v.name]].value
        return f"{tol * math.sqrt(max(v.value + 1.0, 0.0)):.1f} mm off, {tol:g} mm allowed"
    if v.name in _ANGLE_TOLERANCE or v.name == "up":
        tol = (tl.segment_at(t).up_tolerance_deg if v.name == "up" else bite[_ANGLE_TOLERANCE[v.name]].value)
        return f"{_angle_from_value(v.value, tol):.1f}° off, {tol:g}° allowed"
    if v.group == "collision":
        return f"{v.value * COLLISION_SCALE_M * 1000:.1f} mm inside the collision margin"
    if v.group == "strength":
        return f"needs {v.value + 1.0:.2f} times its strength"
    return "rule value (1 is clearly broken)"


def diagnose(cfg: RunConfig, pose: Pose) -> dict:
    """Stage A for ``pose`` at ``cfg``'s first dish point: per variant, the closest attempt and what it breaks."""
    defaults = run_defaults(cfg)
    sim = build(cfg)
    sim.set_pose(pose)
    sim.set_dish(cfg.scene.dishes[0], *dish_points(cfg.scene, defaults)[0])
    s = _settings(defaults)
    params = params_of(sim, defaults)
    bite = defaults["bite"]
    out = {"pose": list(vars(pose).values()), "feasible_below": s.feasible_below,
           "near_bound_deg": math.degrees(s.near_bound), "variants": []}
    for style in _variants(sim.utensil.kind, cfg.scoop_styles):
        variant, _ = _stage_a_variant(sim, style, sim.utensil.kind, defaults, s, params, cfg.n_starts, None)
        best = variant.best
        instants = list(_stage_a(sim, variant.tl, defaults, s).instants)
        broken = [{"t": t, "rule": v.name, "group": v.group, "subject": v.subject, "value": v.value,
                   "size": _size(variant.tl, t, v, bite)}
                  for t, v in best.values if v.value > s.feasible_below]
        postures = []
        for t, q in zip(instants, best.Q):
            near = [f"{JOINTS[j]} {math.degrees(q[j]):.0f}° (limits {math.degrees(sim.lo[j]):.0f}° to "
                    f"{math.degrees(sim.hi[j]):.0f}°)"
                    for j in range(len(JOINTS)) if sim.free[j]
                    and min(q[j] - sim.lo[j], sim.hi[j] - q[j]) <= s.near_bound]
            postures.append({"t": t, "deg": {name: round(float(np.degrees(q[j])), 1) for j, name in enumerate(JOINTS)},
                             "near_a_limit": near})
        out["variants"].append({"variant": style, "outcome": variant.outcome, "worst_value": variant.worst,
                                "blocker": None if variant.blocker is None else vars(variant.blocker),
                                "broken": broken, "postures": postures})
    return out


def as_text(d: dict) -> str:
    lines = [f"stage A for pose {d['pose']} (a rule is broken above {d['feasible_below']:g}; "
             f"'near a limit' is within {d['near_bound_deg']:g}°)"]
    for v in d["variants"]:
        lines.append(f"\n== {v['variant']}: {v['outcome']}, largest rule value {v['worst_value']:.2f}, "
                     f"blocker {v['blocker']}")
        lines += [f"   broken at t={b['t']:.2f} s: {b['rule']} ({b['subject']}), value {b['value']:.2f}: {b['size']}"
                  for b in v["broken"]] or ["   no rule broken"]
        for p in v["postures"]:
            near = "; near a limit: " + ", ".join(p["near_a_limit"]) if p["near_a_limit"] else "; no joint near a limit"
            lines.append(f"   posture at t={p['t']:.2f} s: "
                         + ", ".join(f"{k} {x:g}" for k, x in p["deg"].items()) + near)
    return "\n".join(lines) + "\n"


def write(d: dict, path: Path) -> None:
    """``path`` (.txt) and the same name with .json."""
    path = Path(path)
    path.write_text(as_text(d), encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(d, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="The solver's stage A for one pose, rule by rule.")
    parser.add_argument("--pose", required=True, help="six pose numbers, comma separated")
    parser.add_argument("--out", required=True, help="the .txt file to write (a .json beside it)")
    args = parser.parse_args()
    cfg = RunConfig(scene=SceneSetup(radius_cm=0), check_hand=False)
    d = diagnose(cfg, Pose(*(float(x) for x in args.pose.split(","))))
    write(d, Path(args.out))
    print(as_text(d), end="")


if __name__ == "__main__":
    main()
