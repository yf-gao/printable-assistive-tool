"""The free-hand bound: can the hand alone, holding the spoon, keep clear of the table during the stroke?

No arm, no joint ranges, no solver. The hand and spoon are one rigid body
(the fingers do not move and the spoon is fixed to the palm), so where the
hand is follows from where the working end is and how the spoon is turned.
At an instant of the stroke the working end is put on the stroke's path,
shifted by up to the path tolerance (``[bite] stroke_position_tolerance_mm``),
with any heading and any stroke centre the in-dish rule allows, and the spoon
turned by up to the tilt tolerance from the stroke's target attitude (the
same rotation angle the stroke tilt rule measures). A random local search
from 40 starts per instant (250 steps each) looks for the placement with the
largest smallest signed distance from the hand to the table. The stroke rules
and the hand-table rule can all hold only if that distance reaches the
collision margin (``[bite] collision_margin_mm``, 2 mm).

The hand is sampled: each capsule as 25 spheres along its axis, the palm
(a convex mesh) by its vertices, and the table is its box. Sampling can only
overstate the hand's clearance, never understate it, so a placement found
short of the margin is short of it in the model too. The search itself is
not a proof that no better placement exists. The forearm is left out: it is
not rigid to the hand. The feasibility check (``[solver] feasible_below``)
lets each rule go slightly past its tolerance (about 0.25° of tilt, 0.05 mm
of path, 0.1 mm of clearance); the bound uses the tolerances themselves.

    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/free_hand_bound.py [--quick]
    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/free_hand_bound.py --pose pen --tilt 12.5

Without --pose it runs the set in the documentation: test pose at 10°, pen
grasp at 10°, 15°, 17.5° and 20°, first attempt at 10°. Writes
free_hand_bound.txt (and .json) under results/validation/pen-grip-probe/.
"""

from __future__ import annotations

import argparse
import json
import math

import casadi as cs
import mujoco
import numpy as np
import probe_common as C

from easybite.bite import STYLES, _scoop_path
from easybite.values import number

RUNS = (("test", 10.0), ("pen", 10.0), ("pen", 15.0), ("pen", 17.5), ("pen", 20.0), ("first", 10.0))
FRACTIONS = (0.5, 1.0)          # the stroke's middle and end
SEED = 5
STARTS, STEPS = 40, 250
_CAPSULE_SPHERES = 25


def hand_points(sim) -> tuple[np.ndarray, np.ndarray]:
    """Sample points of the hand (world, neutral posture) and the radius each stands for."""
    m, d = sim.model, sim.data
    sim.set_q(sim.neutral_q())
    P, R = [], []
    for g in sim._group_geoms("hand"):
        c, rot, size = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            a = np.linspace(-size[1], size[1], _CAPSULE_SPHERES)
            P.append(c + a[:, None] * rot[:, 2])
            R.append(np.full(_CAPSULE_SPHERES, size[0]))
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            P.append(m.mesh_vert[start:start + n] @ rot.T + c)
            R.append(np.zeros(n))
        else:
            raise ValueError(f"hand geom {m.geom(g).name} is neither a capsule nor a mesh")
    return np.vstack(P), np.concatenate(R)


def box_sdf(P: np.ndarray, centre: np.ndarray, R: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Signed distance of points ``P`` (N, 3) to a box: negative inside."""
    q = np.abs((P - centre) @ R) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)


def rotation(v: np.ndarray) -> np.ndarray:
    """The rotation by angle ``|v|`` about ``v``."""
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def free_hand_bound(pose: str, tilt_deg: float, styles=STYLES, fractions=FRACTIONS, starts: int = STARTS,
                    steps: int = STEPS, seed: int = SEED, model=None) -> dict:
    """The best placement found at each style and stroke fraction; clearances in mm.

    ``model`` is ``probe_common.setup(pose)``'s result, to reuse one; one
    random stream (``seed``) runs through every style and fraction in order.
    """
    sim, defaults, _, params = model if model is not None else C.setup(pose)
    tol = math.radians(tilt_deg)
    path_tol = number(defaults, "bite", "stroke_position_tolerance_mm") / 1000.0
    margin = params.collision_margin_m
    # The in-dish rule (bite.choice_expressions): the stroke centre within this of the dish centre.
    room = (params.inner_radius - number(defaults, "bite", "scoop_edge_margin_cm", least="zero") / 100.0
            - number(defaults, "bite", "scoop_stroke_cm") / 200.0)

    P, radius = hand_points(sim)
    tip, axes0 = sim.working_point(sim.neutral_q())
    local = (P - tip) @ axes0                         # hand points in the working end's frame
    table = sim._group_geoms("table")
    if len(table) != 1 or sim.model.geom_type[table[0]] != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("the table is expected to be one box")
    t_centre = sim.data.geom_xpos[table[0]].copy()
    t_rot = sim.data.geom_xmat[table[0]].reshape(3, 3).copy()
    t_half = sim.model.geom_size[table[0]].copy()
    food = cs.DM(params.dish_centre)

    choice_sym = cs.SX.sym("choice", 3)
    rng = np.random.default_rng(seed)
    rows = []
    for style in styles:
        for s in fractions:
            path = cs.Function("path", [choice_sym], list(_scoop_path(style, s, choice_sym, food, defaults)))

            def clearance(x):
                position, target = (np.asarray(v) for v in path(x[:3]))
                world = position.ravel() + x[6:9] + local @ (rotation(x[3:6]) @ target).T
                return float((box_sdf(world, t_centre, t_rot, t_half) - radius).min())

            def project(x):
                x = x.copy()
                for sl, limit in ((slice(1, 3), room), (slice(3, 6), tol), (slice(6, 9), path_tol)):
                    n = np.linalg.norm(x[sl])
                    if n > limit:
                        x[sl] *= limit / n
                return x

            best_v, best_x = -np.inf, None
            for _ in range(starts):
                x = project(np.array([rng.uniform(-math.pi, math.pi), *rng.uniform(-room, room, 2),
                                      *rng.normal(size=3) * tol, *rng.normal(size=3) * path_tol]))
                v = clearance(x)
                step = np.array([0.3, 0.02, 0.02, tol / 2, tol / 2, tol / 2, 0.001, 0.001, 0.001])
                for i in range(steps):
                    y = project(x + rng.normal(size=9) * step)
                    w = clearance(y)
                    if w > v:
                        x, v = y, w
                    elif i % 50 == 49:
                        step *= 0.6
                if v > best_v:
                    best_v, best_x = v, x
            rows.append({"style": style, "s": s, "clearance_mm": best_v * 1000,
                         "heading_deg": math.degrees(best_x[0]) % 360,
                         "offset_cm": [best_x[1] * 100, best_x[2] * 100],
                         "rotation_deg": math.degrees(np.linalg.norm(best_x[3:6])),
                         "shift_mm": np.linalg.norm(best_x[6:9]) * 1000})
    return {"pose": pose, "tilt_deg": tilt_deg, "margin_mm": margin * 1000, "path_tolerance_mm": path_tol * 1000,
            "starts": starts, "steps": steps, "seed": seed, "rows": rows}


def as_text(result: dict) -> str:
    lines = [f"pose {result['pose']}, tilt tolerance {result['tilt_deg']:g}°, path tolerance "
             f"{result['path_tolerance_mm']:g} mm, collision margin {result['margin_mm']:g} mm, hand only, "
             f"{result['starts']} starts x {result['steps']} steps, seed {result['seed']}"]
    for r in result["rows"]:
        lines.append(f"  {r['style']:10s} s={r['s']:.1f}: best smallest hand-table clearance "
                     f"{r['clearance_mm']:7.1f} mm (heading {r['heading_deg']:.0f}°, stroke centre offset "
                     f"({r['offset_cm'][0]:.1f}, {r['offset_cm'][1]:.1f}) cm, rotation {r['rotation_deg']:.1f}°, "
                     f"shift {r['shift_mm']:.1f} mm)")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="4 starts x 50 steps; writes under quick/")
    parser.add_argument("--pose", choices=sorted(C.POSES), help="one pose (with --tilt) instead of the set")
    parser.add_argument("--tilt", type=float, default=10.0, help="stroke tilt tolerance, degrees")
    parser.add_argument("--starts", type=int, default=None, help=f"starts per instant (default {STARTS})")
    args = parser.parse_args()
    starts, steps = (4, 50) if args.quick else (args.starts or STARTS, STEPS)
    runs = ((args.pose, args.tilt),) if args.pose else RUNS
    models, results = {}, []
    for pose, tilt in runs:
        if pose not in models:
            models[pose] = C.setup(pose)
        result = free_hand_bound(pose, tilt, starts=starts, steps=steps, model=models[pose])
        results.append(result)
        print(as_text(result), end="", flush=True)
    name = "free_hand_bound" if not args.pose else f"free_hand_bound_{args.pose}_{args.tilt:g}"
    if args.starts and not args.quick:
        name += f"_{starts}starts"
    folder = C.out_dir(args.quick)
    (folder / f"{name}.txt").write_text("".join(as_text(r) for r in results), encoding="utf-8")
    (folder / f"{name}.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
