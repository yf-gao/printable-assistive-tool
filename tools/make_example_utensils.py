"""Build the example spoon and fork shipped with easybite.

Writes ``spoon.stl``, ``spoon.toml``, ``fork.stl`` and ``fork.toml`` into
``src/easybite/data/utensils/``. Each mesh is one closed solid in millimetres,
its handle along +x starting at x = 0 (the handle's free end). The fork's up
side (the side that carries food) is +z. The spoon's bowl and neck are
tilted tip-up from the handle by ``BOWL_TILT_DEG``, so its up side is +z
turned back toward the handle by that angle, as a real spoon's is.

Run with ``uv run python tools/make_example_utensils.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent.parent / "src" / "easybite" / "data" / "utensils"

# Handle bar, shared by both utensils (mm).
HANDLE_LENGTH = 120.0
HANDLE_WIDTH = 8.0
HANDLE_THICKNESS = 2.5
OVERALL_LENGTH = 180.0
SEAT_FROM_FREE_END = 40.0

# Spoon bowl (mm): a shallow oval shell, open side up.
BOWL_LENGTH = 55.0
BOWL_WIDTH = 38.0
BOWL_DEPTH = 9.0
BOWL_WALL = 1.5
# Estimate: a typical table spoon's handle end sits about 25-30 mm above the table when the bowl rests level.
BOWL_TILT_DEG = 12.0

# Fork head (mm): a flat base and four tines bent down toward their tips.
HEAD_LENGTH = OVERALL_LENGTH - HANDLE_LENGTH  # 60
BASE_LENGTH = 26.0
BASE_WIDTH = 22.0
TINE_WIDTH = 2.5
TINE_COUNT = 4
TINE_BEND_DEG = 20.0
# Press direction: along the tines toward their tips, about 20 degrees below the handle.
FORK_PRESS_DIRECTION = (0.94, 0.0, -0.34)


def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
    centre = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    return trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0),
                                transform=trimesh.transformations.translation_matrix(centre))


def _ellipsoid(centre, semi_axes) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m.apply_scale(semi_axes)
    m.apply_translation(centre)
    return m


def _handle() -> trimesh.Trimesh:
    w = HANDLE_WIDTH / 2
    return _box(0.0, HANDLE_LENGTH, -w, w, 0.0, HANDLE_THICKNESS)


def _single_closed(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    if not mesh.is_watertight or mesh.body_count != 1:
        raise RuntimeError(f"{name}: expected one closed mesh, got watertight={mesh.is_watertight}, "
                           f"bodies={mesh.body_count}")
    return mesh


def make_spoon() -> tuple[trimesh.Trimesh, tuple[float, float, float]]:
    """The spoon mesh and its working end (the centre of the bowl's hollow)."""
    rim_z = HANDLE_THICKNESS                      # the bowl's rim is level with the handle's top
    centre_x = OVERALL_LENGTH - BOWL_LENGTH / 2   # bowl ends at the spoon's tip
    outer_axes = (BOWL_LENGTH / 2, BOWL_WIDTH / 2, BOWL_DEPTH)
    inner_axes = (BOWL_LENGTH / 2 - BOWL_WALL, BOWL_WIDTH / 2 - BOWL_WALL, BOWL_DEPTH - BOWL_WALL)
    outer = _ellipsoid((centre_x, 0.0, rim_z), outer_axes)
    lower_half = _box(centre_x - BOWL_LENGTH, centre_x + BOWL_LENGTH, -BOWL_WIDTH, BOWL_WIDTH,
                      rim_z - 2 * BOWL_DEPTH, rim_z)
    shell = trimesh.boolean.intersection([outer, lower_half], engine="manifold")
    # A neck joining the handle to the bowl; its far end is cut away with the hollow.
    neck = _box(HANDLE_LENGTH - 5.0, centre_x - BOWL_LENGTH / 4, -3.0, 3.0, 0.0, HANDLE_THICKNESS)
    hollow = _ellipsoid((centre_x, 0.0, rim_z), inner_axes)
    head = trimesh.boolean.difference([trimesh.boolean.union([neck, shell], engine="manifold"), hollow],
                                      engine="manifold")
    # The bowl and neck turn about the y axis at the neck, where the handle ends, tip up.
    tilt = spoon_tilt()
    head.apply_transform(tilt)
    spoon = trimesh.boolean.union([_handle(), head], engine="manifold")
    working_end = trimesh.transformations.transform_points([(centre_x, 0.0, rim_z - inner_axes[2] / 2)], tilt)[0]
    return _single_closed(spoon, "spoon"), tuple(float(v) for v in working_end)


def spoon_tilt() -> np.ndarray:
    """The 4x4 transform that tilts the spoon's bowl and neck tip-up by ``BOWL_TILT_DEG`` about the neck."""
    pivot = (HANDLE_LENGTH, 0.0, HANDLE_THICKNESS / 2)
    return trimesh.transformations.rotation_matrix(-math.radians(BOWL_TILT_DEG), (0, 1, 0), pivot)


def spoon_up() -> tuple[float, float, float]:
    """The spoon's up side: the bowl's open side, +z tilted with the bowl."""
    return tuple(float(v) for v in spoon_tilt()[:3, :3] @ (0.0, 0.0, 1.0))


def make_fork() -> tuple[trimesh.Trimesh, tuple[float, float, float]]:
    """The fork mesh and its working end (the centre of the tine tips)."""
    w = BASE_WIDTH / 2
    base_x0 = HANDLE_LENGTH - 2.0
    root_x = HANDLE_LENGTH + BASE_LENGTH          # where the tines leave the base
    root_z = HANDLE_THICKNESS / 2
    base = _box(base_x0, root_x + 1.0, -w, w, 0.0, HANDLE_THICKNESS)
    bend = math.radians(TINE_BEND_DEG)
    # Tine length chosen so the tips' centres reach the fork's overall length.
    tine_length = (OVERALL_LENGTH - root_x) / math.cos(bend)
    pitch = (BASE_WIDTH - TINE_WIDTH) / (TINE_COUNT - 1)
    parts = [_handle(), base]
    tips = []
    for i in range(TINE_COUNT):
        y = -w + TINE_WIDTH / 2 + i * pitch
        # A straight tine along +x from 1 mm inside the base, then bent down about its root.
        tine = _box(-1.0, tine_length, -TINE_WIDTH / 2, TINE_WIDTH / 2,
                    -HANDLE_THICKNESS / 2, HANDLE_THICKNESS / 2)
        tine.apply_transform(trimesh.transformations.rotation_matrix(bend, (0, 1, 0)))
        tine.apply_translation((root_x, y, root_z))
        parts.append(tine)
        tips.append((root_x + tine_length * math.cos(bend), y, root_z - tine_length * math.sin(bend)))
    fork = trimesh.boolean.union(parts, engine="manifold")
    working_end = tuple(float(v) for v in np.mean(tips, axis=0))
    return _single_closed(fork, "fork"), working_end


def _vector(v) -> str:
    return "[" + ", ".join(f"{float(x):.4g}" for x in v) + "]"


def description(kind: str, working_end, mass_g: float) -> str:
    lines = [
        f"# Example {kind} shipped with easybite, built by tools/make_example_utensils.py.",
        f'kind = "{kind}"',
        'units = "mm"',
        f"handle_seat = {_vector((SEAT_FROM_FREE_END, 0.0, HANDLE_THICKNESS / 2))}"
        "   # on the handle's axis, 40 mm from its free end",
        "handle_direction = [1, 0, 0]",
        f"working_end = {_vector(working_end)}",
        f"up = {_vector(spoon_up() if kind == 'spoon' else (0, 0, 1))}",
    ]
    if kind == "fork":
        lines.append(f"press_direction = {_vector(FORK_PRESS_DIRECTION)}")
    lines.append(f"mass_g = {mass_g:g}")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, make, mass_g in (("spoon", make_spoon, 35), ("fork", make_fork, 30)):
        mesh, working_end = make()
        stl = OUT / f"{kind}.stl"
        toml = OUT / f"{kind}.toml"
        mesh.export(stl, file_type="stl")
        toml.write_text(description(kind, working_end, mass_g), encoding="utf-8")
        print(f"wrote {stl}")
        print(f"wrote {toml}")


if __name__ == "__main__":
    main()
