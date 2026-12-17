"""Stage A, the solver's own key-instant problem, from many starts: the test pose (control) and the pen grasp.

Each scoop variant from the solver's four starts plus 20 random starts (test pose)
or 150 random starts (pen grasp). Writes many_starts.{json,txt} under
results/validation/pen-grip-probe/.

    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/many_starts.py [--quick] [--workers 8]
"""

from __future__ import annotations

import probe_common as C

ROWS = [("test pose, all rules", {"pose": "test"}), ("pen grasp, all rules", {"pose": "pen"})]
RANDOM_STARTS = {"test pose, all rules": 20, "pen grasp, all rules": 150}


def specs(quick: bool) -> list[dict]:
    out = []
    for label, config in ROWS:
        n_random, n_solver = (1, 1) if quick else (RANDOM_STARTS[label], 4)
        out += [{"row": label, "variant": v, "start": st, **config}
                for v in C.VARIANTS for st in C.starts(n_random, n_solver)]
    return out


def main() -> None:
    args = C.arguments(__doc__.splitlines()[0]).parse_args()
    results = C.run(specs(args.quick), args.workers)
    print(C.write(results, ROWS, C.out_dir(args.quick), "many_starts"), end="")


if __name__ == "__main__":
    main()
