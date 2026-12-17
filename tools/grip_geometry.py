"""Geometry of a spoon grip in the model's relaxed hand: landmarks, per-shape clearances, stills.

Used in Task 18 to place the ordinary (pen, or dynamic tripod) grip from the hand's
shape alone, without solving any bite. Everything is at the neutral posture of the
default person (1.70 m) and the example spoon, in the palm frame (``docs/palm-frame.md``),
in millimetres.

    uv run python tools/grip_geometry.py                 # the pen grip from the landmarks
    uv run python tools/grip_geometry.py --pose 40,10,35,90,-30,-45
    MUJOCO_GL=egl uv run python tools/grip_geometry.py --render PREFIX

``pen_grip()`` builds the pose from two landmarks of the hand (see its docstring); the
printout lists where the handle's free end, the web-space landmark, the pinch landmark
and the working end lie, and the signed distance from the spoon to each shape of the
hand (negative: the spoon passes into it).
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np
import PIL.Image

from easybite.evaluate import RunConfig, build
from easybite.pose import Pose, pose_from_matrix, pose_matrix
from easybite.scene import SceneSetup

# The example spoon in its own frame (origin at the handle seat, x along the handle, mm):
# the handle's free end and the working end, from src/easybite/data/utensils/spoon.toml.
FREE_END = np.array([-40.0, 0.0, 0.0])
WORKING_END = np.array([112.3, 0.0, 4.312])
# How far the handle's free end reaches past the web-space landmark, mm.
PAST_THE_WEB_MM = 10.0
_FAR_M = 0.05                 # distances are measured up to this far


def model():
    """The default healthy model, one dish position; the hand is the relaxed hand."""
    return build(RunConfig(scene=SceneSetup(radius_cm=0), check_hand=False))


def landmarks(sim) -> dict[str, np.ndarray]:
    """Landmarks of the model's hand in the palm frame, mm."""
    hand = sim.hand
    caps = {c.name: c for c in hand.capsules}
    index_mcp = caps["index_proximal"].p0 * 1000
    thumb_mcp = caps["thumb_metacarpal"].p1 * 1000
    thumb_tip = caps["thumb_distal"].p1 * 1000
    index_tip = caps["index_distal"].p1 * 1000
    return {"index knuckle (MCP)": index_mcp, "thumb MCP": thumb_mcp,
            "web space": (index_mcp + thumb_mcp) / 2, "thumb tip": thumb_tip, "index tip": index_tip,
            "pinch": (thumb_tip + index_tip) / 2,
            "middle tip": caps["middle_distal"].p1 * 1000}


def pen_grip(sim) -> Pose:
    """The pen grip from the hand's landmarks.

    The handle's axis runs from the web-space landmark (midway between the index
    knuckle and the thumb's MCP joint) to the pinch landmark (midway between the
    thumb tip and the index fingertip); its free end lies ``PAST_THE_WEB_MM`` behind
    the web space. The utensil's up side (perpendicular to the handle) faces as near
    as it can to halfway between the thumb (+z) and the back of the hand (−y).
    """
    lm = landmarks(sim)
    x = lm["pinch"] - lm["web space"]
    x /= np.linalg.norm(x)
    hint = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)
    z = hint - np.dot(hint, x) * x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    free_end = lm["web space"] - PAST_THE_WEB_MM * x
    seat = free_end - R @ FREE_END
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, seat / 1000.0
    return pose_from_matrix(T)


def describe(sim, pose: Pose) -> list[str]:
    T = pose_matrix(pose)
    R, t = T[:3, :3], T[:3, 3] * 1000
    free, work = R @ FREE_END + t, R @ WORKING_END + t
    lm = landmarks(sim)
    axis = R[:, 0]

    def off_axis(p):          # distance of a point from the handle's axis, mm
        v = p - free
        return float(np.linalg.norm(v - np.dot(v, axis) * axis))

    def along(p):             # distance along the axis from the free end, mm
        return float(np.dot(p - free, axis))

    bowl_up = R @ np.array([-0.2079, 0.0, 0.9781])
    lines = [f"pose {', '.join(f'{v:.1f}' for v in (pose.toward_fingers_mm, pose.out_of_palm_mm, pose.toward_thumb_mm, pose.swing_toward_fingers_deg, pose.tilt_up_deg, pose.roll_deg))}",
             f"handle direction {np.round(axis, 3)}, handle up side {np.round(R[:, 2], 3)}, bowl up side {np.round(bowl_up, 3)}",
             f"free end {np.round(free, 1)}, working end {np.round(work, 1)}"]
    for name, p in lm.items():
        lines.append(f"  {name:20s} {np.round(p, 1)}  {along(p):6.1f} mm along the handle, {off_axis(p):5.1f} mm from its axis")
    lines.append("signed distance from the spoon to each shape of the hand (mm; negative: inside):")
    sim.set_pose(pose)
    sim.set_q(sim.neutral_q())
    m, d = sim.model, sim.data
    spoon = [i for i in range(m.ngeom) if m.geom(i).name.startswith("utensil/")]
    for j in range(m.ngeom):
        name = m.geom(j).name
        if name.startswith("hand/"):
            dist = min(mujoco.mj_geomDistance(m, d, i, j, _FAR_M, None) for i in spoon) * 1000
            lines.append(f"  {name:26s} {dist:7.1f}" if dist < _FAR_M * 1000 else f"  {name:26s}  >= {_FAR_M * 1000:.0f}")
    lines.append(f"hand check (smallest over hand and forearm): {sim.hand_clearance() * 1000:.1f} mm")
    return lines


def render(sim, pose: Pose, prefix: str) -> list[str]:
    """Stills of the hand, forearm and spoon alone at the neutral posture, from five directions."""
    sim.set_pose(pose)
    sim.set_q(sim.neutral_q())
    m = sim.model
    shown = ("hand/", "forearm/", "utensil/")
    saved = m.geom_rgba.copy()
    for i in range(m.ngeom):
        if not m.geom(i).name.startswith(shown):
            m.geom_rgba[i, 3] = 0.0
    R = sim.site_mat("palm")
    look = sim.site_pos("palm") + R @ np.array([0.04, 0.03, 0.02])
    renderer = mujoco.Renderer(m, height=480, width=640)
    views = {"palm-side": (0.0, 1.0, 0.2), "thumb-side": (0.2, 0.2, 1.0), "fingertips": (1.0, 0.3, 0.3),
             "back-of-hand": (0.0, -1.0, 0.2), "oblique": (0.6, 0.6, 0.8)}
    written = []
    try:
        for name, in_palm in views.items():
            toward_camera = R @ np.array(in_palm)       # from the hand to the camera, in the world
            toward_camera /= np.linalg.norm(toward_camera)
            forward = -toward_camera
            cam = mujoco.MjvCamera()
            cam.lookat[:] = look
            cam.distance = 0.30
            cam.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
            cam.elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
            renderer.update_scene(sim.data, camera=cam)
            path = f"{prefix}-{name}.png"
            PIL.Image.fromarray(renderer.render()).save(path)
            written.append(path)
    finally:
        m.geom_rgba[:] = saved
        renderer.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pose", help="six pose numbers; default: the pen grip from the landmarks")
    parser.add_argument("--render", metavar="PREFIX", help="also write stills PREFIX-<view>.png")
    args = parser.parse_args()
    sim = model()
    pose = Pose(*(float(v) for v in args.pose.split(","))) if args.pose else pen_grip(sim)
    print("\n".join(describe(sim, pose)))
    if args.render:
        print("\n".join(render(sim, pose, args.render)))


if __name__ == "__main__":
    main()
