"""The full stage A problem for the pen grasp with one rule group dropped, one number changed, or the plate moved.

Each scoop variant from the solver's four starts plus 20 random starts. A
changed number goes through ``RunConfig.overrides`` (source "user"); a dropped
group uses a copy of stage A with those rules left out. Writes
single_changes.{json,txt} under results/validation/pen-grip-probe/.

    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/single_changes.py [--quick] [--workers 8]
"""

from __future__ import annotations

import probe_common as C

ROWS = [
    ("all collision rules dropped", {"drop": ("collisions",)}),
    ("the four *-table pairs dropped", {"drop": ("table_pairs",)}),
    ("*-table pairs and in-dish dropped", {"drop": ("table_pairs", "in_dish")}),
    ("stroke tilt dropped", {"drop": ("tilt",)}),
    ("stroke tilt dropped at the stroke's end only", {"drop": ("tilt_at_end",)}),
    ("strength dropped", {"drop": ("strength",)}),
    ("in-dish dropped", {"drop": ("in_dish",)}),
    ("level in lift, carry and mouth (up) dropped", {"drop": ("up",)}),
    ("mouth position and cone dropped", {"drop": ("mouth",)}),
    *[(f"scoop_tilt_tolerance_deg {x}", {"bite": {"scoop_tilt_tolerance_deg": x}}) for x in (15, 20, 30, 45)],
    *[(f"stroke_position_tolerance_mm {x}", {"bite": {"stroke_position_tolerance_mm": x}}) for x in (5, 10)],
    ("scoop_depth_cm 0", {"bite": {"scoop_depth_cm": 0}}),
    ("scoop_stroke_cm 2", {"bite": {"scoop_stroke_cm": 2}}),
    *[(f"scoop_entry_tilt_deg {x}", {"bite": {"scoop_entry_tilt_deg": x}}) for x in (0, 45)],
    ("collision_margin_mm 0", {"bite": {"collision_margin_mm": 0}}),
    *[(f"plate {e} cm from the edge", {"edge": float(e)}) for e in (13, 15, 25, 30)],
    *[(f"plate {s} cm sideways", {"side": float(s)}) for s in (-10, 0, 15)],
]
QUICK_ROWS = ("the four *-table pairs dropped", "scoop_tilt_tolerance_deg 30")


def specs(quick: bool) -> list[dict]:
    rows = [r for r in ROWS if r[0] in QUICK_ROWS] if quick else ROWS
    n_random, n_solver = (1, 1) if quick else (20, 4)
    return [{"row": label, "pose": "pen", "variant": v, "start": st, **config}
            for label, config in rows for v in C.VARIANTS for st in C.starts(n_random, n_solver)]


def main() -> None:
    args = C.arguments(__doc__.splitlines()[0]).parse_args()
    results = C.run(specs(args.quick), args.workers)
    print(C.write(results, ROWS, C.out_dir(args.quick), "single_changes"), end="")


if __name__ == "__main__":
    main()
