"""The chair, the table, the dishes and the tested dish positions.

A dish position is ``(from_edge, sideways)``: the distance from the table's
near edge (the edge closest to the person) to the dish centre, away from the
person, and the distance from the table's centre line (in line with the
middle of the person's body) to the dish centre, positive toward the eating
arm. The table is ``table_width_cm`` wide, centred on that line, and
``table_depth_cm`` deep. Setups are described in centimetres, as the field
names say; positions and dishes are returned in metres.

``add_scene`` builds the chair, table and dishes into a MuJoCo model, in the
world frame (x forward, y to the person's left, z up, origin on the floor
under the hips). The table top's near edge is ``trunk_half_depth`` plus
``edge_distance`` in front of the hips; a dish at ``sideways`` sits at
world y = −sideways, because the eating arm is on the −y side. Both dishes
are always in the model; the one not in use is parked far below the floor.
A setup with ``no_dish`` has a table and no dish (a movement taken from a
clip): both dishes stay parked, and nothing checks where a dish would lie.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mujoco

from easybite.values import ConfigError, Sourced

if TYPE_CHECKING:
    from easybite.person import BodyDims

DISHES = ("plate", "bowl")
_DISH_FIELDS = ("radius_cm", "inner_radius_cm", "rim_height_cm", "floor_thickness_cm", "food_surface_cm")
# Slack for a rim that lies exactly on a table edge, in metres.
_EDGE_TOLERANCE_M = 1e-9
TABLE_THICKNESS_M = 0.03          # the drawn table top
# MuJoCo geom group of geoms that take part in distances but are not drawn (MuJoCo hides group 3 by default).
COLLISION_ONLY_GROUP = 3
# The rim is a closed ring of this many capsules joining points on the dish's outer circle.
RIM_SEGMENTS = 24
PARKED_Z_M = -10.0
# The chair seat is drawn only; it takes no part in distances.
_SEAT_HALF_SIZE_M = (0.22, 0.22, 0.02)
_SEAT_CENTRE_X_M = -0.04
_WOOD = (0.62, 0.45, 0.30, 1.0)
_CHAIR = (0.40, 0.30, 0.22, 1.0)
_CHINA = (0.93, 0.93, 0.90, 1.0)


@dataclass(frozen=True)
class Dish:
    kind: Literal["plate", "bowl"]
    radius_m: float           # outer rim radius
    inner_radius_m: float     # radius of the flat floor inside
    rim_height_m: float       # rim top above the table
    floor_thickness_m: float  # floor top above the table
    food_surface_m: float     # food surface above the table


@dataclass(frozen=True)
class SceneSetup:
    dishes: tuple[str, ...] = ("plate",)
    from_edge_cm: float = 20.0
    sideways_cm: float = 5.0
    radius_cm: float = 5.0
    seat_height_cm: float = 45.0
    table_height_cm: float = 74.0
    edge_distance_cm: float = 10.0
    no_dish: bool = False     # a table and no dish: no dish is placed, drawn or measured


def _is_finite_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _setting(section: dict, path: str, key: str) -> float:
    """``section[key]``, a ``Sourced`` default, as a single finite number."""
    where = f"{path}.{key}"
    entry = section.get(key)
    if not isinstance(entry, Sourced) or isinstance(entry.value, tuple):
        raise ConfigError(f"{where}: missing or not a single number")
    value = entry.value
    if not math.isfinite(value):
        raise ConfigError(f"{where}: value must be finite, got {value!r}")
    return value


def _scene(defaults: dict) -> dict:
    scene = defaults.get("scene")
    if not isinstance(scene, dict):
        raise ConfigError("scene: missing section")
    return scene


def _ring_points(defaults: dict) -> int:
    n = _setting(_scene(defaults), "scene", "ring_points")
    if not n.is_integer() or n < 1:
        raise ConfigError(f"scene.ring_points must be a whole number of at least 1, got {n:g}")
    return int(n)


def _check_position(setup: SceneSetup) -> None:
    for field in ("from_edge_cm", "sideways_cm", "radius_cm"):
        value = getattr(setup, field)
        if not _is_finite_number(value):
            raise ConfigError(f"{field} must be a finite number, got {value!r}")
    if setup.radius_cm < 0:
        raise ConfigError(f"radius_cm must not be negative, got {setup.radius_cm:g}")


def dish(kind: str, defaults: dict) -> Dish:
    """The ``[scene.<kind>]`` dish of ``defaults``, in metres.

    Raises ``ConfigError`` for an unknown kind or an impossible shape.
    """
    if kind not in DISHES:
        raise ConfigError(f"unknown dish {kind!r}; dishes are {', '.join(DISHES)}")
    section = _scene(defaults).get(kind)
    if not isinstance(section, dict):
        raise ConfigError(f"scene.{kind}: missing section")
    cm = {f: _setting(section, f"scene.{kind}", f) for f in _DISH_FIELDS}
    for f, v in cm.items():
        if v <= 0:
            raise ConfigError(f"scene.{kind}.{f} must be greater than 0, got {v:g}")
    if cm["inner_radius_cm"] >= cm["radius_cm"]:
        raise ConfigError(f"scene.{kind}.inner_radius_cm must be smaller than radius_cm "
                          f"({cm['radius_cm']:g}), got {cm['inner_radius_cm']:g}")
    if cm["floor_thickness_cm"] >= cm["rim_height_cm"]:
        raise ConfigError(f"scene.{kind}.floor_thickness_cm must be smaller than rim_height_cm "
                          f"({cm['rim_height_cm']:g}), got {cm['floor_thickness_cm']:g}")
    if cm["food_surface_cm"] <= cm["floor_thickness_cm"]:
        raise ConfigError(f"scene.{kind}.food_surface_cm must be above floor_thickness_cm "
                          f"({cm['floor_thickness_cm']:g}), got {cm['food_surface_cm']:g}")
    return Dish(kind, *(cm[f] / 100.0 for f in _DISH_FIELDS))


def dish_points(setup: SceneSetup, defaults: dict) -> list[tuple[float, float]]:
    """The tested dish positions ``(from_edge_m, sideways_m)``.

    The selected position comes first. When ``radius_cm`` is above 0 a ring
    of ``scene.ring_points`` evenly spaced points at that radius follows,
    starting straight away from the person and turning toward the eating arm.
    """
    _check_position(setup)
    centre = (setup.from_edge_cm / 100.0, setup.sideways_cm / 100.0)
    if setup.radius_cm == 0:
        return [centre]
    n = _ring_points(defaults)
    r = setup.radius_cm / 100.0
    ring = [
        (centre[0] + r * math.cos(2.0 * math.pi * k / n), centre[1] + r * math.sin(2.0 * math.pi * k / n))
        for k in range(n)
    ]
    return [centre, *ring]


def _check_setup(setup: SceneSetup) -> None:
    dishes = setup.dishes
    if isinstance(dishes, str) or not isinstance(dishes, (tuple, list)):
        raise ConfigError(f"dishes must be a list of dish names, got {dishes!r}")
    if not dishes:
        raise ConfigError(f"tick at least one dish ({', '.join(DISHES)})")
    for kind in dishes:
        if kind not in DISHES:
            raise ConfigError(f"unknown dish {kind!r}; dishes are {', '.join(DISHES)}")
        if dishes.count(kind) > 1:
            raise ConfigError(f"dishes: {kind} is listed twice")
    _check_position(setup)
    for field in ("seat_height_cm", "table_height_cm", "edge_distance_cm"):
        value = getattr(setup, field)
        if not _is_finite_number(value):
            raise ConfigError(f"{field} must be a finite number, got {value!r}")
    for field in ("seat_height_cm", "table_height_cm"):
        if getattr(setup, field) <= 0:
            raise ConfigError(f"{field} must be greater than 0, got {getattr(setup, field):g}")
    if setup.edge_distance_cm < 0:
        raise ConfigError(f"edge_distance_cm must not be negative, got {setup.edge_distance_cm:g}")
    if not isinstance(setup.no_dish, bool):
        raise ConfigError(f"no_dish must be true or false, got {setup.no_dish!r}")


def _on_table(point: tuple[float, float], rim_m: float, depth_m: float, half_width_m: float) -> bool:
    from_edge, sideways = point
    return (from_edge - rim_m >= -_EDGE_TOLERANCE_M
            and from_edge + rim_m <= depth_m + _EDGE_TOLERANCE_M
            and abs(sideways) + rim_m <= half_width_m + _EDGE_TOLERANCE_M)


def validate_scene(setup: SceneSetup, defaults: dict) -> None:
    """Raise ``ConfigError`` unless ``setup`` can be simulated.

    At least one known dish must be ticked, every number must be finite and
    in range, and for every ticked dish at every tested point the whole rim
    circle must lie within the table top. With ``no_dish`` no dish is placed,
    so where it would lie is not checked.
    """
    _check_setup(setup)
    scene = _scene(defaults)
    depth_cm = _setting(scene, "scene", "table_depth_cm")
    width_cm = _setting(scene, "scene", "table_width_cm")
    for field, value in (("table_depth_cm", depth_cm), ("table_width_cm", width_cm)):
        if value <= 0:
            raise ConfigError(f"scene.{field} must be greater than 0, got {value:g}")
    depth_m, half_width_m = depth_cm / 100.0, width_cm / 200.0
    if setup.no_dish:
        return
    table = f"the {depth_cm:g} cm deep, {width_cm:g} cm wide table top"
    centre, *ring = dish_points(setup, defaults)
    dishes = [dish(kind, defaults) for kind in setup.dishes]
    for d in dishes:
        if not _on_table(centre, d.radius_m, depth_m, half_width_m):
            raise ConfigError(
                f"the {d.kind} at from_edge_cm {setup.from_edge_cm:g}, sideways_cm {setup.sideways_cm:g} "
                f"is off the table: its rim ({d.radius_m * 100:g} cm radius) must lie within {table}"
            )
    for d in dishes:
        for from_edge, sideways in ring:
            if not _on_table((from_edge, sideways), d.radius_m, depth_m, half_width_m):
                raise ConfigError(
                    f"radius_cm {setup.radius_cm:g} puts the {d.kind} off the table at the tested point "
                    f"{from_edge * 100:.3g} cm from the edge, {sideways * 100:.3g} cm sideways; "
                    f"its rim ({d.radius_m * 100:g} cm radius) must lie within {table}"
                )


def dish_origin(setup: SceneSetup, dims: BodyDims, from_edge_m: float, sideways_m: float) -> tuple[float, float, float]:
    """World position of a dish's centre on the table top, for a dish placed at ``(from_edge, sideways)``."""
    edge_x = dims.trunk_half_depth + setup.edge_distance_cm / 100.0
    return (edge_x + from_edge_m, -sideways_m, setup.table_height_cm / 100.0)


def add_scene(spec: mujoco.MjSpec, setup: SceneSetup, dims: BodyDims, defaults: dict) -> None:
    """Add the chair seat, the table top and both dishes to ``spec``'s world body.

    The table is drawn as a top: a box whose top face is at table height, 3 cm
    thick, ``table_width_cm`` wide centred on y = 0 and ``table_depth_cm`` deep
    (``table/top``, drawn only: it takes no part in distances). For distances
    the table is solid below its top: a box of the same footprint from the
    floor to the top face (``table/solid``, geom group ``table``, in MuJoCo
    geom group ``COLLISION_ONLY_GROUP`` and not drawn), so nothing can pass
    under the top. A dish is a closed ring of ``RIM_SEGMENTS`` capsules of
    radius ``rim_tube_radius_mm`` joining as many evenly spaced points on the
    circle of the dish's outer radius, the tube's top at rim height (group
    ``rim``; no gap a handle could pass through), and a flat cylinder of
    the inner radius and the floor thickness resting on the table (group
    ``dish_floor``). Each dish is a body named after its kind, its origin at
    the dish centre on the table top. The first dish of ``setup.dishes``
    is placed at the setup's position; the other is parked at z = −10 m.
    With ``setup.no_dish`` both are parked.
    """
    _check_setup(setup)
    scene = _scene(defaults)
    depth = _setting(scene, "scene", "table_depth_cm") / 100.0
    width = _setting(scene, "scene", "table_width_cm") / 100.0
    tube = _setting(scene, "scene", "rim_tube_radius_mm") / 1000.0
    if tube <= 0:
        raise ConfigError(f"scene.rim_tube_radius_mm must be greater than 0, got {tube * 1000:g}")
    world = spec.worldbody
    box, capsule, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER

    seat_z = setup.seat_height_cm / 100.0
    world.add_geom(name="chair/seat", type=box, size=list(_SEAT_HALF_SIZE_M),
                   pos=[_SEAT_CENTRE_X_M, 0, seat_z - _SEAT_HALF_SIZE_M[2]], rgba=_CHAIR)

    edge_x, _, table_z = dish_origin(setup, dims, 0.0, 0.0)
    world.add_geom(name="table/top", type=box, size=[depth / 2, width / 2, TABLE_THICKNESS_M / 2],
                   pos=[edge_x + depth / 2, 0, table_z - TABLE_THICKNESS_M / 2], rgba=_WOOD,
                   contype=0, conaffinity=0)
    world.add_geom(name="table/solid", type=box, size=[depth / 2, width / 2, table_z / 2],
                   pos=[edge_x + depth / 2, 0, table_z / 2], rgba=_WOOD, group=COLLISION_ONLY_GROUP)

    for kind in DISHES:
        d = dish(kind, defaults)
        if tube >= d.rim_height_m:
            raise ConfigError(f"scene.rim_tube_radius_mm ({tube * 1000:g}) must be below the "
                              f"{kind}'s rim height ({d.rim_height_m * 1000:g} mm)")
        body = world.add_body(name=kind, pos=[0, 0, PARKED_Z_M])
        ring = [(d.radius_m * math.cos(2.0 * math.pi * k / RIM_SEGMENTS),
                 d.radius_m * math.sin(2.0 * math.pi * k / RIM_SEGMENTS),
                 d.rim_height_m - tube) for k in range(RIM_SEGMENTS)]
        for k in range(RIM_SEGMENTS):
            body.add_geom(name=f"rim/{kind}/{k}", type=capsule, size=[tube, 0, 0], rgba=_CHINA,
                          fromto=[*ring[k], *ring[(k + 1) % RIM_SEGMENTS]])
        body.add_geom(name=f"dish_floor/{kind}", type=cylinder, rgba=_CHINA,
                      size=[d.inner_radius_m, d.floor_thickness_m / 2, 0], pos=[0, 0, d.floor_thickness_m / 2])
    if setup.no_dish:
        return
    spec.body(setup.dishes[0]).pos = list(dish_origin(setup, dims, setup.from_edge_cm / 100.0,
                                                      setup.sideways_cm / 100.0))
