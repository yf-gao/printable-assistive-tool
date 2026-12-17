"""How far below the working end the hand reaches when the spoon has the pitch stroke's target attitude.

Rigid geometry of the hand and spoon only (no arm, no solver). For each grip
the spoon is turned to the pitch stroke's target attitude at its start (30°
tip down), middle (15°) and end (level, bowl up), from ``bite._scoop_path``,
and the lowest point of the hand is measured relative to the working end
(negative: below it). Also the highest that lowest point gets over 4000
random turns of up to the tilt tolerance (10°) from the target. Every hand
shape is measured exactly (capsules analytically, the palm mesh by its
vertices). Writes level_geometry.txt under results/validation/pen-grip-probe/.

    OMP_NUM_THREADS=1 uv run python tools/pen_grip_probe/level_geometry.py [--quick]
"""

from __future__ import annotations

import argparse
import math

import casadi as cs
import mujoco
import numpy as np
import probe_common as C
from free_hand_bound import rotation

from easybite.bite import _scoop_path
from easybite.values import number

SEED = 0
SAMPLES = 4000
INSTANTS = (("stroke start (30° tip down)", 0.0), ("stroke middle (15° tip down)", 0.5), ("stroke end (level)", 1.0))


def geom_lowest(m, d, g: int, up: np.ndarray) -> float:
    """Smallest ``dot(point, up)`` over geom ``g``'s surface (world, current posture)."""
    c = d.geom_xpos[g]
    R = d.geom_xmat[g].reshape(3, 3)
    size = m.geom_size[g]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return c @ up - abs((R.T @ up)[2]) * size[1] - size[0]
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[g]
        start, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        return float(np.min((m.mesh_vert[start:start + n] @ R.T + c) @ up))
    raise ValueError(f"hand geom {m.geom(g).name} is neither a capsule nor a mesh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help=f"200 random turns instead of {SAMPLES}")
    args = parser.parse_args()
    samples = 200 if args.quick else SAMPLES
    rng = np.random.default_rng(SEED)
    lines = []
    for pose in ("test", "pen", "first"):
        sim, defaults, _, _ = C.setup(pose)
        tol = math.radians(number(defaults, "bite", "scoop_tilt_tolerance_deg"))
        tip, Rw = sim.working_point(sim.neutral_q())
        m, d = sim.model, sim.data
        hand = sim._group_geoms("hand")
        up = np.array([0.0, 0.0, 1.0])
        for label, s in INSTANTS:
            # The pitch stroke's target axes at heading 0 (the heading does not change heights).
            Rt = np.asarray(_scoop_path("pitch", s, cs.DM.zeros(3), cs.DM.zeros(3), defaults)[1])

            def lowest(R_target):
                # With the working end's axes at R_target, world 'up' seen in the current posture is Rw R_target^T up.
                u = Rw @ R_target.T @ up
                return min(geom_lowest(m, d, g, u) for g in hand) - tip @ u

            exact = lowest(Rt)
            best = exact
            for _ in range(samples):
                axis = rng.normal(size=3)
                angle = tol * rng.uniform() ** (1 / 3)
                best = max(best, lowest(rotation(axis / np.linalg.norm(axis) * angle) @ Rt))
            lines.append(f"{pose:5s} {label:29s} lowest point of the hand {exact * 1000:6.1f} mm from the working end "
                         f"(highest within {math.degrees(tol):g}°: {best * 1000:6.1f} mm)")
    food_mm = sim.dish_shape().food_surface_m * 1000
    dip_mm = number(defaults, "bite", "scoop_depth_cm", least="zero") * 10
    lines.append(f"plate: food surface {food_mm:.0f} mm above the table top, so the table top is "
                 f"{food_mm:.0f} mm below the working end at the stroke's start and end and "
                 f"{food_mm - dip_mm:.0f} mm below it at mid-stroke; the hand-table rule needs "
                 f"{number(defaults, 'bite', 'collision_margin_mm', least='zero'):g} mm more.")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    (C.out_dir(args.quick) / "level_geometry.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
