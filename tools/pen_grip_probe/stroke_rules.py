"""Can the pen grasp make the stroke at all? The stroke's three key instants only, rules added back a group at a time.

Only the stroke's start, middle and end (0.6, 1.1, 1.6 s), only the stroke path
and stroke tilt, then one group of rules added (in-dish, strength, collisions),
or the collisions with some pairs left out or only some pairs kept. Pen grasp,
each scoop variant, the solver's four starts plus 40 random starts (30 for the
rows that pick collision pairs); the test pose as a control (pitch, 4 + 6).
Writes stroke_rules.{json,txt} under results/validation/pen-grip-probe/.

    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/stroke_rules.py [--quick] [--workers 8]
"""

from __future__ import annotations

import probe_common as C

TABLE = ("utensil-table", "hand-table", "forearm-table", "upper_arm-table")
RIM = ("utensil-rim", "hand-rim", "forearm-rim")
TRUNK = ("hand-trunk", "forearm-trunk", "utensil-trunk")

# (row label, rules kept besides the stroke path and tilt, random starts)
GROUPS = [
    ("stroke path + tilt only", {}, 40),
    ("+ in-dish", {"add": ("in_dish",)}, 40),
    ("+ strength", {"add": ("strength",)}, 40),
    ("+ every collision pair", {"add": ("collisions",)}, 40),
    ("+ every collision pair + in-dish", {"add": ("collisions", "in_dish")}, 40),
    ("+ every pair except hand-table", {"add": ("collisions",), "pairs_except": ("hand-table",)}, 30),
    ("+ every pair except the four *-table pairs", {"add": ("collisions",), "pairs_except": TABLE}, 30),
    ("+ every pair except the three *-rim pairs", {"add": ("collisions",), "pairs_except": RIM}, 30),
    ("+ every pair except the table and rim pairs", {"add": ("collisions",), "pairs_except": TABLE + RIM}, 30),
    ("+ hand-table only", {"add": ("collisions",), "pairs_only": ("hand-table",)}, 30),
    ("+ the four *-table pairs only", {"add": ("collisions",), "pairs_only": TABLE}, 30),
    ("+ the three *-rim pairs only", {"add": ("collisions",), "pairs_only": RIM}, 30),
    ("+ the three *-trunk pairs only", {"add": ("collisions",), "pairs_only": TRUNK}, 30),
    ("+ utensil-dish floor only", {"add": ("collisions",), "pairs_only": ("utensil-dish_floor",)}, 30),
]
CONTROL = [("test pose: stroke path + tilt only", {}, 6),
           ("test pose: + every collision pair + in-dish", {"add": ("collisions", "in_dish")}, 6)]

ROWS = [(f"pen grasp: {label}", {"pose": "pen", "stroke_only": True, **rules}) for label, rules, _ in GROUPS] + \
       [(label, {"pose": "test", "stroke_only": True, **rules}) for label, rules, _ in CONTROL]
RANDOM_STARTS = {f"pen grasp: {label}": n for label, _, n in GROUPS} | {label: n for label, _, n in CONTROL}


def specs(quick: bool) -> list[dict]:
    out = []
    for label, config in ROWS:
        variants = ("pitch",) if config["pose"] == "test" else C.VARIANTS
        n_random, n_solver = (1, 1) if quick else (RANDOM_STARTS[label], 4)
        out += [{"row": label, "variant": v, "start": st, **config}
                for v in variants for st in C.starts(n_random, n_solver)]
    return out


def main() -> None:
    args = C.arguments(__doc__.splitlines()[0]).parse_args()
    results = C.run(specs(args.quick), args.workers)
    print(C.write(results, ROWS, C.out_dir(args.quick), "stroke_rules"), end="")


if __name__ == "__main__":
    main()
