"""Build the example palm-clip band shipped with easybite.

Writes ``example-band.stl`` and ``example-band.toml`` into ``src/easybite/data/clips/``. The mesh is one
closed solid in millimetres, already in the clip frame: origin on the plate's inner face at the band's
centre, x toward the fingers, y out of the palm, z toward the closed end. The band has no utensil holder.

Run with ``uv run python tools/make_example_band.py``.
"""

from __future__ import annotations

from pathlib import Path

import manifold3d as m3

from easybite.holder.solid import to_trimesh

OUT = Path(__file__).resolve().parent.parent / "src" / "easybite" / "data" / "clips"

WIDTH = 25.0                 # along x
PLATE_THICKNESS = 3.5        # plate: y from 0 to 3.5
ARM_THICKNESS = 2.5
GAP = 24.0                   # between the plate's inner face and the arm's
LENGTH = 78.0                # plate and arm, along z, centred on z = 0
RING_INNER_RADIUS = 12.0     # the closed end: a half-ring at +z, its opening the gap
SLOT_X, SLOT_Z = 18.0, 3.0   # a strap slot through each free end
SLOT_FROM_END = 8.0
SEGMENTS = 96

ARM_TOP = -GAP               # the arm's face toward the plate (y)
ARM_BOTTOM = -GAP - ARM_THICKNESS
HALF = LENGTH / 2


def _box(x0, x1, y0, y1, z0, z1) -> m3.Manifold:
    return m3.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def _rod(radius: float, y: float, z: float) -> m3.Manifold:
    """A cylinder along x, WIDTH long and centred on x = 0, with its axis through (y, z)."""
    cyl = m3.Manifold.cylinder(WIDTH, radius, quality=SEGMENTS)
    return cyl.rotate((0, 90, 0)).translate((-WIDTH / 2, y, z))


def build() -> m3.Manifold:
    x0, x1 = -WIDTH / 2, WIDTH / 2
    plate = _box(x0, x1, 0, PLATE_THICKNESS, -HALF, HALF)
    arm = _box(x0, x1, ARM_BOTTOM, ARM_TOP, -HALF, HALF)
    # outer half-disc spans the plate's outer face to the arm's, the inner one is the gap's end
    outer_radius = (PLATE_THICKNESS - ARM_BOTTOM) / 2
    outer = _rod(outer_radius, (PLATE_THICKNESS + ARM_BOTTOM) / 2, HALF)
    inner = _rod(RING_INNER_RADIUS, -GAP / 2, HALF)
    ring = (outer - inner) ^ _box(x0, x1, -100, 100, HALF, 100)
    band = plate + arm + ring
    for y0, y1, z in ((0, PLATE_THICKNESS, -HALF + SLOT_FROM_END), (ARM_BOTTOM, ARM_TOP, -HALF + SLOT_FROM_END)):
        band = band - _box(-SLOT_X / 2, SLOT_X / 2, y0 - 1, y1 + 1, z - SLOT_Z / 2, z + SLOT_Z / 2)
    return band


DESCRIPTION = f"""\
# Example palm-clip band shipped with easybite, built by tools/make_example_band.py.
# It has no utensil holder, so nothing is cut away. The mesh is already in the clip frame.
units = "mm"
hand_length = 183.6                      # the hand length this clip suits: level 1's default hand
palm_point = [0, 0, 0]                   # on the plate's inner face, at the band's centre
out_of_palm = [0, 1, 0]                  # the plate's inner face's normal, pointing away from the hand
toward_closed_end = [0, 0, 1]
cut = []                                 # no utensil holder
attach = ["plate", "closed_end", "arm"]

[parts]                                  # boxes that split the band into its parts
plate = {{ min = [-20, -12, -50], max = [20, 10, {HALF:g}] }}
closed_end = {{ min = [-20, -40, {HALF:g}], max = [20, 10, 70] }}
arm = {{ min = [-20, -40, -50], max = [20, -12, {HALF:g}] }}
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    band = build()
    assert band.status() == m3.Error.NoError and len(band.decompose()) == 1
    to_trimesh(band).export(OUT / "example-band.stl")
    (OUT / "example-band.toml").write_text(DESCRIPTION, encoding="utf-8")
    print(f"example band: {band.volume():.0f} mm³, bounding box {band.bounding_box()}")


if __name__ == "__main__":
    main()
