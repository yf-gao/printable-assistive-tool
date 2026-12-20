"""A CasADi copy of the model: kinematics, holding torques and clearances.

IPOPT needs exact derivatives, and CasADi can only differentiate what is
written in CasADi, so the body's kinematics, holding torques and clearances
are written here a second time as ``casadi.SX`` expressions, built by
walking the compiled MuJoCo model of a ``SimModel``. MuJoCo stays the
reference: it verifies a result and draws it; the tests check that the two
agree.

The person, the condition, the hand posture and the utensil's shape are
fixed into a ``SymModel`` when it is built. The utensil pose, the dish and
a few task numbers are parameters ``p`` (``Params.vector``), so one
``SymModel`` serves every pose and every dish position without rebuilding.

**Kinematics.** Each body's frame is its parent's frame moved by the body's
compiled offset and rotation, then turned by each of its hinges in the order
they are defined, each about its axis through its anchor (MuJoCo's order).
The utensil's frame is the palm site's frame times the pose from ``p``.

**Holding torque** is the gradient with respect to ``q`` of the potential
``V = −Σ_b m_b g·c_b(q) − [food_on] m_food g·w(q) − f·w(q)``, with ``g`` the
gravity vector, ``c_b`` body b's centre of mass, ``w`` the working end and
``f`` the external force on it, taken as constant. This is the torque each
joint must supply to hold the posture still, as ``SimModel.holding_torque``.

**Clearance** between a moving group and an obstacle group is a smooth
smallest distance, ``−σ log Σ_i exp(−d_i / σ)`` (σ from ``[solver]
clearance_softness_mm``), over the distances ``d_i`` from the surface of
each sphere covering the moving group to each obstacle shape. Moving groups
are covered with spheres: a capsule by spheres of its radius at most half
a radius apart; a sphere by itself; the palm by a 5 × 4 grid of spheres of
half the palm's thickness in its mid-plane; each utensil hull by 1 mm
spheres on its surface, chosen by farthest-point sampling from vertex 0
until no point of the surface is more than 4 mm from one. (Sampling the
hull's vertices alone leaves the handle's long flat faces bare, and a rim
under the middle of the handle was then seen up to 2 cm too far.) Obstacles are exact shapes: the table a box, the trunk three
capsules and the head a sphere that move with their joints, the rim a torus
(major radius the dish's outer radius, tube radius the rim's), the dish
floor a flat cylinder; rim, floor and dish position come from ``p``. The
table is the box ``SimModel`` measures to: solid from the floor to its top. The
result is close to MuJoCo's exact distances but not identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import casadi as cs
import mujoco
import numpy as np
import trimesh

from easybite.condition import JOINTS
from easybite.model import SimModel, in_distances
from easybite.pose import pose_matrix
from easybite.scene import DISHES
from easybite.values import ConfigError, Sourced

MOVING_GROUPS: tuple[str, ...] = ("utensil", "hand", "forearm", "upper_arm")
OBSTACLE_GROUPS: tuple[str, ...] = ("table", "trunk", "head", "rim", "dish_floor")
PALM_GRID = (5, 4)                 # spheres along the fingers, across the palm
CAPSULE_SPACING = 0.5              # largest gap between a capsule's spheres, in capsule radii
UTENSIL_SPACING_M = 0.004          # no point of a utensil hull is farther than this from a sphere's centre
UTENSIL_POINT_RADIUS_M = 0.001
# Keeps square roots differentiable where their argument reaches zero; moves a distance by at most this.
_EPS_M = 1e-6
_UTENSIL = "utensil"               # frame key of the utensil, which depends on p

# Layout of Params.vector(): name -> (start, length).
_LAYOUT: dict[str, tuple[int, int]] = {}
for _name, _length in (("pose_rotation", 9), ("pose_offset", 3), ("dish_centre", 3), ("rim_z", 1),
                       ("rim_radius", 1), ("inner_radius", 1), ("floor_top_z", 1), ("food_mass_kg", 1),
                       ("collision_margin_m", 1)):
    _LAYOUT[_name] = (sum(n for _, n in _LAYOUT.values()), _length)
_N_PARAMS = sum(n for _, n in _LAYOUT.values())


@dataclass(frozen=True, eq=False)
class Params:
    """Everything that may change between solves without rebuilding a problem. Metres, kilograms."""

    pose: np.ndarray               # (4, 4) utensil frame in the palm frame
    dish_centre: np.ndarray        # (3,) world, at food-surface height
    rim_z: float                   # world z of the rim's top
    rim_radius: float              # the dish's outer radius: the rim torus's major radius
    inner_radius: float            # radius of the dish's flat floor
    floor_top_z: float             # world z of the floor's top
    food_mass_kg: float
    collision_margin_m: float
    N: ClassVar[int] = _N_PARAMS   # length of vector()

    def vector(self) -> np.ndarray:
        """The parameters as one vector, the ``p`` that ``SymModel``'s expressions take."""
        pose = np.asarray(self.pose, dtype=float)
        if pose.shape != (4, 4):
            raise ValueError(f"pose must be a 4x4 transform, got shape {pose.shape}")
        centre = np.asarray(self.dish_centre, dtype=float)
        if centre.shape != (3,):
            raise ValueError(f"dish_centre must be a world point (3,), got shape {centre.shape}")
        return np.concatenate([pose[:3, :3].ravel(), pose[:3, 3], centre,
                               [self.rim_z, self.rim_radius, self.inner_radius, self.floor_top_z,
                                self.food_mass_kg, self.collision_margin_m]]).astype(float)


def _setting(defaults: dict, section: str, key: str) -> float:
    entry = defaults.get(section, {}).get(key) if isinstance(defaults.get(section), dict) else None
    if not isinstance(entry, Sourced) or isinstance(entry.value, tuple):
        raise ConfigError(f"{section}.{key}: missing or not a single number")
    if not math.isfinite(entry.value):
        raise ConfigError(f"{section}.{key}: value must be finite, got {entry.value!r}")
    return float(entry.value)


def _non_negative(defaults: dict, section: str, key: str) -> float:
    value = _setting(defaults, section, key)
    if value < 0:
        raise ConfigError(f"{section}.{key} must not be negative, got {value:g}")
    return value


def collision_margin_m(defaults: dict) -> float:
    """The run's collision margin (``bite.collision_margin_mm``), in metres; it needs no dish."""
    return _non_negative(defaults, "bite", "collision_margin_mm") / 1000.0


def params_of(sim: SimModel, defaults: dict) -> Params:
    """The parameters for the pose and dish currently set on ``sim``, and the bite numbers of ``defaults``."""
    shape = sim.dish_shape()
    rim_z = sim.rim_height_z()
    table_z = rim_z - shape.rim_height_m
    return Params(
        pose=pose_matrix(sim.pose),
        dish_centre=sim.dish_centre(),
        rim_z=rim_z,
        rim_radius=shape.radius_m,
        inner_radius=shape.inner_radius_m,
        floor_top_z=table_z + shape.floor_thickness_m,
        food_mass_kg=_non_negative(defaults, "bite", "food_mass_g") / 1000.0,
        collision_margin_m=collision_margin_m(defaults),
    )


# --- small geometry helpers -------------------------------------------------------------------

def _quat_mat(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=float))
    return R.reshape(3, 3)


def _hinge(axis: np.ndarray, angle: cs.SX) -> cs.SX:
    """Rotation by ``angle`` about the unit ``axis`` (Rodrigues)."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = cs.DM([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return cs.DM.eye(3) + cs.sin(angle) * K + (1.0 - cs.cos(angle)) * cs.mtimes(K, K)


def _columns(x: cs.SX, n: int) -> cs.SX:
    return cs.repmat(x, 1, n)


def _length(sq: cs.SX) -> cs.SX:
    return cs.sqrt(sq + _EPS_M**2)


def _outside_length(sq: cs.SX) -> cs.SX:
    """``√sq``, made differentiable at zero and exactly zero there."""
    return cs.sqrt(sq + _EPS_M**2) - _EPS_M


def _farthest_points(points: np.ndarray, spacing: float) -> np.ndarray:
    """Farthest-point sampling of ``points`` from the first, until every point is within ``spacing`` of one chosen."""
    chosen = [0]
    gap = np.linalg.norm(points - points[0], axis=1)
    while gap.max() > spacing:
        i = int(np.argmax(gap))
        chosen.append(i)
        gap = np.minimum(gap, np.linalg.norm(points - points[i], axis=1))
    return points[chosen]


def _surface_points(hull: trimesh.Trimesh, spacing: float) -> np.ndarray:
    """Points on a hull's surface, its vertices first, no point of the surface farther than ``spacing`` from one."""
    # Triangles with edges no longer than the spacing: every surface point is within it of a corner.
    vertices, _ = trimesh.remesh.subdivide_to_size(hull.vertices, hull.faces, max_edge=spacing)
    return _farthest_points(np.asarray(vertices, dtype=float), spacing)


def _capsule_ends(m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    """End points of capsule geom ``g`` in its body's frame."""
    half = m.geom_size[g, 1] * _quat_mat(m.geom_quat[g])[:, 2]
    return m.geom_pos[g] - half, m.geom_pos[g] + half


@dataclass(frozen=True)
class _Spheres:
    frame: int | str        # body id, or _UTENSIL
    centres: np.ndarray     # (n, 3) in that frame
    radii: np.ndarray       # (n,)


@dataclass(frozen=True)
class _Shape:
    kind: str               # "box", "capsule" or "sphere"
    frame: int              # body id
    a: np.ndarray           # box and sphere: centre; capsule: one end (body frame)
    b: np.ndarray           # box: half sizes; capsule: the other end; sphere: unused
    radius: float           # capsule and sphere
    rotation: np.ndarray    # box: its axes in the body frame


class SymModel:
    """The symbolic copy of one ``SimModel``. Build it with ``sym_of``.

    Every method takes expressions (or numbers) for ``q`` (the 11 joint
    angles in ``JOINTS`` order, locked joints included) and ``p``
    (``Params.vector``) and returns ``casadi.SX`` expressions of them.

    It also carries the numbers of ``sim`` that rules built on it need:
    ``free``, ``cap_pos`` and ``cap_neg`` per joint (as ``SimModel``), the
    utensil's ``utensil_kind`` and its ``press_direction`` (in the working
    end's axes, so that ``working_point``'s axes times it is the press
    direction in the world; ``None`` for a spoon), and ``derived``, where
    functions built from its expressions are remembered (``bite.py``).
    """

    def __init__(self, sim: SimModel, defaults: dict) -> None:
        self.softness_m = _setting(defaults, "solver", "clearance_softness_mm") / 1000.0
        if self.softness_m <= 0:
            raise ConfigError(f"solver.clearance_softness_mm must be greater than 0, got {self.softness_m * 1000:g}")
        self.free = sim.free.copy()
        self.cap_pos = sim.cap_pos.copy()
        self.cap_neg = sim.cap_neg.copy()
        self.utensil_kind = sim.utensil.kind
        press = sim.utensil.press_direction
        self.press_direction = None if press is None else sim.utensil.working_axes.T @ press
        self.derived: dict = {}
        m = sim.model
        self._m = m
        self._check_joints(m)
        self._utensil_body = m.body("utensil").id
        self._palm_site = m.site("palm").id
        skipped = {self._utensil_body} | {m.body(kind).id for kind in DISHES}
        if m.body_parentid[self._utensil_body] != m.site_bodyid[self._palm_site] or m.body_jntnum[self._utensil_body]:
            raise ValueError("the utensil must be a body without joints on the body that carries the palm site")
        self._bodies = []                 # bodies placed by q alone, parents before children
        for b in range(1, m.nbody):
            if b in skipped or m.body_parentid[b] in skipped:
                skipped.add(b)
            else:
                self._bodies.append(b)
        self._sites = {m.site(s).name: s for s in range(m.nsite) if m.site_bodyid[s] in self._bodies}
        rim_geom = next(g for g in range(m.ngeom) if m.geom(g).name.startswith("rim/"))
        self._rim_tube = float(m.geom_size[rim_geom, 0])
        self._table_top_z = self._table_top(m)
        self._moving = {group: self._cover(sim, group) for group in MOVING_GROUPS}
        self._obstacles = {group: self._shapes(group) for group in ("table", "trunk", "head")}

        q = cs.SX.sym("q", len(JOINTS))
        p = cs.SX.sym("p", Params.N)
        f = cs.SX.sym("f", 3)
        food = cs.SX.sym("food_on")
        self._q, self._p = q, p
        frames = self._frames(q, p)
        self._site_fn = {name: cs.Function(f"site_{name}", [q], list(self._site_frame(frames, s)))
                         for name, s in self._sites.items()}
        wp = self._utensil_point(frames, m.site("working_point").id)
        self._working_point_fn = cs.Function("working_point", [q, p], list(wp))
        torque, wrench = self._loads(frames, p, f, food, wp[0])
        self._torque_fn = cs.Function("holding_torque", [q, p, f, food], [torque])
        self._wrench_fn = cs.Function("palm_wrench", [q, p, f, food], [wrench])
        self._frames_expr = frames
        self._clearance_fn: dict[tuple[str, str], cs.Function] = {}

    # --- building ---------------------------------------------------------------------------

    @staticmethod
    def _check_joints(m: mujoco.MjModel) -> None:
        names = tuple(m.joint(j).name for j in range(m.njnt))
        if names != JOINTS:
            raise ValueError(f"the model's joints must be {JOINTS}, got {names}")
        for j in range(m.njnt):
            if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or m.jnt_qposadr[j] != j:
                raise ValueError(f"joint {names[j]} must be a hinge at position {j} of q")

    def _table_top(self, m: mujoco.MjModel) -> float:
        g = m.geom("table/solid").id
        return float(m.geom_pos[g, 2] + m.geom_size[g, 2])

    def _frames(self, q: cs.SX, p: cs.SX) -> dict:
        """World (position, rotation) of every body that moves with q, and of the utensil."""
        m = self._m
        frames: dict = {0: (cs.DM.zeros(3), cs.DM.eye(3))}
        for b in self._bodies:
            x, R = frames[m.body_parentid[b]]
            x = x + cs.mtimes(R, cs.DM(m.body_pos[b]))
            R = cs.mtimes(R, cs.DM(_quat_mat(m.body_quat[b])))
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                anchor = x + cs.mtimes(R, cs.DM(m.jnt_pos[j]))
                adr = m.jnt_qposadr[j]
                R = cs.mtimes(R, _hinge(m.jnt_axis[j], q[adr] - m.qpos0[adr]))
                x = anchor - cs.mtimes(R, cs.DM(m.jnt_pos[j]))
            frames[b] = (x, R)
        palm_x, palm_R = self._site_frame(frames, self._palm_site)
        pose = self.unpack(p)["pose"]
        frames[_UTENSIL] = (palm_x + cs.mtimes(palm_R, pose[:3, 3]), cs.mtimes(palm_R, pose[:3, :3]))
        return frames

    def _site_frame(self, frames: dict, s: int) -> tuple[cs.SX, cs.SX]:
        x, R = frames[self._m.site_bodyid[s]]
        return (x + cs.mtimes(R, cs.DM(self._m.site_pos[s])),
                cs.mtimes(R, cs.DM(_quat_mat(self._m.site_quat[s]))))

    def _utensil_point(self, frames: dict, s: int) -> tuple[cs.SX, cs.SX]:
        """A site of the utensil body, placed by the pose in p."""
        x, R = frames[_UTENSIL]
        return (x + cs.mtimes(R, cs.DM(self._m.site_pos[s])),
                cs.mtimes(R, cs.DM(_quat_mat(self._m.site_quat[s]))))

    def _loads(self, frames: dict, p: cs.SX, f: cs.SX, food: cs.SX, tip: cs.SX) -> tuple[cs.SX, cs.SX]:
        m = self._m
        g = cs.DM(m.opt.gravity)
        fields = self.unpack(p)
        food_weight = food * fields["food_mass_kg"] * g
        V = -cs.dot(food_weight + f, tip)
        for b in [*self._bodies, self._utensil_body]:
            if m.body_mass[b] > 0:
                x, R = frames[_UTENSIL if b == self._utensil_body else b]
                V -= m.body_mass[b] * cs.dot(g, x + cs.mtimes(R, cs.DM(m.body_ipos[b])))
        torque = cs.gradient(V, self._q)

        palm_x, palm_R = self._site_frame(frames, self._palm_site)
        ux, uR = frames[_UTENSIL]
        weight = m.body_mass[self._utensil_body] * g
        load = f + food_weight
        com = ux + cs.mtimes(uR, cs.DM(m.body_ipos[self._utensil_body]))
        moment = cs.cross(com - palm_x, weight) + cs.cross(tip - palm_x, load)
        wrench = cs.vertcat(cs.mtimes(palm_R.T, weight + load), cs.mtimes(palm_R.T, moment))
        return torque, wrench

    def _group_geoms(self, group: str) -> list[int]:
        """The geoms of a group that take part in distances (as ``SimModel``'s)."""
        m = self._m
        return [g for g in range(m.ngeom) if m.geom(g).name.split("/", 1)[0] == group and in_distances(m, g)]

    def _cover(self, sim: SimModel, group: str) -> list[_Spheres]:
        """The spheres covering a moving group, in their bodies' frames."""
        m = self._m
        if group == "utensil":
            if len(self._group_geoms(group)) != len(sim.utensil.hulls):
                raise ValueError("the model's utensil hulls differ from sim.utensil's")
            return [_Spheres(_UTENSIL, pts, np.full(len(pts), UTENSIL_POINT_RADIUS_M))
                    for pts in (_surface_points(h, UTENSIL_SPACING_M) for h in sim.utensil.hulls)]
        out = []
        for g in self._group_geoms(group):
            body, kind = int(m.geom_bodyid[g]), m.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                a, b = _capsule_ends(m, g)
                r = float(m.geom_size[g, 0])
                n = math.ceil(np.linalg.norm(b - a) / (CAPSULE_SPACING * r)) + 1
                centres = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
                out.append(_Spheres(body, centres, np.full(n, r)))
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                out.append(_Spheres(body, m.geom_pos[g][None, :].copy(), np.array([m.geom_size[g, 0]])))
            elif m.geom(g).name == "hand/palm":
                out.append(self._palm_grid(sim))
            else:
                raise ValueError(f"no sphere covering for geom {m.geom(g).name!r}")
        return out

    def _palm_grid(self, sim: SimModel) -> _Spheres:
        """A grid of spheres of half the palm's thickness in its mid-plane, in the hand body's frame."""
        corners, r = np.asarray(sim.hand.palm_spheres), sim.hand.palm_sphere_radius
        lo, hi = corners.min(axis=0) - r, corners.max(axis=0) + r     # the slab, palm frame
        radius = (hi[1] - lo[1]) / 2
        xs = np.linspace(lo[0] + radius, hi[0] - radius, PALM_GRID[0])
        zs = np.linspace(lo[2] + radius, hi[2] - radius, PALM_GRID[1])
        in_palm = np.array([(x, (lo[1] + hi[1]) / 2, z) for x in xs for z in zs])
        s = self._palm_site
        in_body = self._m.site_pos[s] + in_palm @ _quat_mat(self._m.site_quat[s]).T
        return _Spheres(int(self._m.site_bodyid[s]), in_body, np.full(len(in_body), radius))

    def _shapes(self, group: str) -> list[_Shape]:
        m = self._m
        out = []
        for g in self._group_geoms(group):
            body, kind = int(m.geom_bodyid[g]), m.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                out.append(_Shape("box", body, m.geom_pos[g].copy(), m.geom_size[g].copy(), 0.0,
                                  _quat_mat(m.geom_quat[g])))
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                a, b = _capsule_ends(m, g)
                out.append(_Shape("capsule", body, a, b, float(m.geom_size[g, 0]), np.eye(3)))
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                out.append(_Shape("sphere", body, m.geom_pos[g].copy(), np.zeros(3), float(m.geom_size[g, 0]),
                                  np.eye(3)))
            else:
                raise ValueError(f"no obstacle shape for geom {m.geom(g).name!r}")
        return out

    # --- distances to obstacles, for a 3 x n matrix of world points --------------------------

    def _to_shape(self, shape: _Shape, frames: dict, P: cs.SX) -> cs.SX:
        n = P.shape[1]
        x, R = frames[shape.frame]
        if shape.kind == "sphere":
            c = x + cs.mtimes(R, cs.DM(shape.a))
            return _length(cs.sum1((P - _columns(c, n)) ** 2)) - shape.radius
        if shape.kind == "capsule":
            a = x + cs.mtimes(R, cs.DM(shape.a))
            ab = cs.mtimes(R, cs.DM(shape.b - shape.a))
            t = cs.fmin(cs.fmax(cs.mtimes(ab.T, P - _columns(a, n)) / float(np.sum((shape.b - shape.a) ** 2)), 0), 1)
            return _length(cs.sum1((P - _columns(a, n) - cs.mtimes(ab, t)) ** 2)) - shape.radius
        # box
        c = x + cs.mtimes(R, cs.DM(shape.a))
        local = cs.mtimes(cs.mtimes(R, cs.DM(shape.rotation)).T, P - _columns(c, n))
        over = cs.fabs(local) - _columns(cs.DM(shape.b), n)
        inside = cs.fmin(cs.fmax(cs.fmax(over[0, :], over[1, :]), over[2, :]), 0)
        return _outside_length(cs.sum1(cs.fmax(over, 0) ** 2)) + inside

    def _to_obstacle(self, group: str, frames: dict, fields: dict, P: cs.SX) -> list[cs.SX]:
        n = P.shape[1]
        centre = fields["dish_centre"]
        if group == "rim":
            radial = _length((P[0, :] - centre[0]) ** 2 + (P[1, :] - centre[1]) ** 2)
            height = P[2, :] - (fields["rim_z"] - self._rim_tube)
            return [_length((radial - fields["rim_radius"]) ** 2 + height**2) - self._rim_tube]
        if group == "dish_floor":
            radial = _length((P[0, :] - centre[0]) ** 2 + (P[1, :] - centre[1]) ** 2)
            half = (fields["floor_top_z"] - self._table_top_z) / 2
            over_r = radial - fields["inner_radius"]
            over_z = cs.fabs(P[2, :] - (self._table_top_z + half)) - half
            inside = cs.fmin(cs.fmax(over_r, over_z), 0)
            return [_outside_length(cs.fmax(over_r, 0) ** 2 + cs.fmax(over_z, 0) ** 2) + inside]
        return [self._to_shape(shape, frames, P) for shape in self._obstacles[group]]

    def _clearance_expr(self, moving: str, obstacle: str) -> cs.SX:
        frames, fields = self._frames_expr, self.unpack(self._p)
        gaps = []
        for spheres in self._moving[moving]:
            x, R = frames[spheres.frame]
            n = len(spheres.radii)
            P = _columns(x, n) + cs.mtimes(R, cs.DM(spheres.centres.T))
            radii = cs.DM(spheres.radii).T
            gaps += [d - radii for d in self._to_obstacle(obstacle, frames, fields, P)]
        d = cs.horzcat(*gaps)
        least = cs.mmin(d)
        sigma = self.softness_m
        return least - sigma * cs.log(cs.sum2(cs.exp(-(d - least) / sigma)))

    # --- public -------------------------------------------------------------------------------

    def unpack(self, p: cs.SX) -> dict[str, cs.SX]:
        """The ``Params`` fields as expressions of ``p``; ``pose`` is a 4x4 transform."""
        part = {name: p[start:start + n] for name, (start, n) in _LAYOUT.items()}
        rotation = cs.reshape(part.pop("pose_rotation"), 3, 3).T      # vector() holds it row by row
        offset = part.pop("pose_offset")
        part["pose"] = cs.vertcat(cs.horzcat(rotation, offset), cs.DM([[0.0, 0.0, 0.0, 1.0]]))
        return part

    def site(self, name: str, q: cs.SX) -> tuple[cs.SX, cs.SX]:
        """World position (3) and rotation (3x3, columns are the site's axes) of a site that moves with q."""
        if name not in self._site_fn:
            raise ValueError(f"unknown site {name!r} (the working point needs p: use working_point); "
                             f"sites are {', '.join(self._site_fn)}")
        return self._site_fn[name](q)

    def working_point(self, q: cs.SX, p: cs.SX) -> tuple[cs.SX, cs.SX]:
        """World position of the working end and the working end's axes in world (columns x, y, z), as ``SimModel``."""
        return self._working_point_fn(q, p)

    def mouth(self, q: cs.SX) -> tuple[cs.SX, cs.SX]:
        """World position of the mouth and the face's unit forward direction."""
        pos, R = self._site_fn["mouth"](q)
        return pos, R[:, 0]

    def holding_torque(self, q: cs.SX, p: cs.SX, ext_force: cs.SX, food_on: bool) -> cs.SX:
        """Torque (11) each joint must supply to hold q still, as ``SimModel.holding_torque``.

        ``ext_force`` is a world-frame force on the working end; with
        ``food_on`` the food's weight (``food_mass_kg`` of p) hangs there too.
        """
        return self._torque_fn(q, p, ext_force, 1.0 if food_on else 0.0)

    def palm_wrench(self, q: cs.SX, p: cs.SX, ext_force: cs.SX, food_on: bool) -> cs.SX:
        """The load the utensil puts on the hand (force, torque about the palm origin), palm frame, as ``SimModel.palm_wrench``."""
        return self._wrench_fn(q, p, ext_force, 1.0 if food_on else 0.0)

    def clearance(self, q: cs.SX, p: cs.SX, pair: tuple[str, str]) -> cs.SX:
        """Smooth smallest distance (m) between a moving group and an obstacle group; negative is overlap.

        ``pair`` names one of ``MOVING_GROUPS`` and one of ``OBSTACLE_GROUPS``, in either order.
        """
        a, b = pair
        moving, obstacle = (b, a) if b in MOVING_GROUPS and a in OBSTACLE_GROUPS else (a, b)
        if moving not in MOVING_GROUPS or obstacle not in OBSTACLE_GROUPS:
            raise ValueError(f"no clearance for {pair}: a pair is one of {', '.join(MOVING_GROUPS)} "
                             f"and one of {', '.join(OBSTACLE_GROUPS)}")
        key = (moving, obstacle)
        if key not in self._clearance_fn:
            self._clearance_fn[key] = cs.Function(f"clearance_{moving}_{obstacle}", [self._q, self._p],
                                                  [self._clearance_expr(moving, obstacle)])
        return self._clearance_fn[key](q, p)


def sym_of(sim: SimModel, defaults: dict) -> SymModel:
    """The symbolic copy of ``sim``, built on first use and remembered on ``sim``.

    It is rebuilt only if ``defaults`` gives a different clearance softness.
    """
    softness = _setting(defaults, "solver", "clearance_softness_mm")
    cached = sim.derived.get("symbolic")
    if cached is None or cached[0] != softness:
        cached = (softness, SymModel(sim, defaults))
        sim.derived["symbolic"] = cached
    return cached[1]
