"""Draw the palm frame reference picture, ``docs/palm-frame.png``.

Shows the relaxed hand of a 1.70 m person in the palm frame, the three axes
labelled, and the example spoon at pose ``(0, 15, 20, 20, 0, 0)`` with an
arrow on its up side, from the palm side and from the fingertips.

Run with ``uv run python tools/draw_palm_frame.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from easybite.hand import hand_mesh, hand_shape  # noqa: E402
from easybite.pose import Pose, pose_matrix  # noqa: E402
from easybite.utensil import example_utensil  # noqa: E402
from easybite.values import load_defaults  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "palm-frame.png"
STATURE_M = 1.70
POSE = Pose(0, 15, 20, 20, 0, 0)
AXIS_LENGTH_MM = 70.0
LIGHT = np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])
HAND_RGB = (0.93, 0.76, 0.62)
SPOON_RGB = (0.45, 0.52, 0.62)
AXES = (
    ((1.0, 0.0, 0.0), "x: toward fingers", "#c0392b"),
    ((0.0, 1.0, 0.0), "y: out of palm", "#27ae60"),
    ((0.0, 0.0, 1.0), "z: toward thumb", "#2c6fbb"),
)
UP_ARROW_MM = 35.0
VIEWS = (
    ("Seen from the palm side", 40, -60),
    ("Seen from the fingertips", 10, 270),
)


def _shaded(mesh, rgb) -> np.ndarray:
    """Face colours lit from one direction, so the shape reads without a renderer."""
    light = np.clip(mesh.face_normals @ LIGHT, 0.0, 1.0)
    shade = 0.45 + 0.55 * light
    return np.column_stack([np.outer(shade, rgb), np.ones(len(mesh.faces))])


def _draw(ax, hand, spoon, spoon_up, title: str, elev: float, azim: float) -> None:
    # One collection for both meshes, so their faces are depth-sorted together;
    # the axes are drawn on top so they stay readable where they pass inside the hand.
    faces = np.concatenate([hand.vertices[hand.faces], spoon.vertices[spoon.faces]]) * 1000.0
    colours = np.concatenate([_shaded(hand, np.array(HAND_RGB)), _shaded(spoon, np.array(SPOON_RGB))])
    ax.add_collection3d(Poly3DCollection(faces, facecolors=colours, linewidths=0, zorder=1))
    for direction, label, colour in AXES:
        d = np.array(direction) * AXIS_LENGTH_MM
        ax.quiver(0, 0, 0, *d, color=colour, linewidth=2.5, arrow_length_ratio=0.12, zorder=5)
        ax.text(*(d * 1.1), label, color=colour, fontsize=11, fontweight="bold", zorder=6)
    bowl, up = spoon_up
    ax.quiver(*bowl, *(up * UP_ARROW_MM), color="black", linewidth=1.5, arrow_length_ratio=0.2, zorder=5)
    ax.text(*(bowl + up * UP_ARROW_MM * 1.1), "spoon's up side", fontsize=9, zorder=6)
    ax.scatter([0], [0], [0], color="black", s=25, zorder=6)
    ax.text(-8, -8, -8, "origin", fontsize=10, zorder=6)

    points = np.vstack([hand.vertices, spoon.vertices]) * 1000.0
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    half = (points.max(axis=0) - points.min(axis=0)).max() / 2
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.computed_zorder = False
    ax.view_init(elev=elev, azim=azim, vertical_axis="y")
    ax.set_title(title)


def main() -> None:
    defaults = load_defaults()
    hand_length = defaults["body"]["hand_length"].value * STATURE_M
    hand = hand_mesh(hand_shape(hand_length, "relaxed", defaults))
    utensil = example_utensil("spoon")
    T = pose_matrix(POSE)
    spoon = utensil.mesh.copy()
    spoon.apply_transform(T)
    spoon_up = ((T[:3, :3] @ utensil.working_point + T[:3, 3]) * 1000.0, T[:3, 2])

    fig = plt.figure(figsize=(15, 7))
    for i, (title, elev, azim) in enumerate(VIEWS):
        _draw(fig.add_subplot(1, len(VIEWS), i + 1, projection="3d"), hand, spoon, spoon_up, title, elev, azim)
    fig.suptitle("Palm frame: relaxed right hand, example spoon at pose (0, 15, 20, 20, 0, 0)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, metadata={"Software": None})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
