"""The assembled model: body, scene and utensil; kinematics, holding torques, distances.

``build_sim`` puts together the body (``body.py``), the chair, table and
dishes (``scene.py``) and the utensil as one MuJoCo model, and wraps it in a
``SimModel``. Postures ``q`` are arrays of joint angles in ``JOINTS`` order,
in radians. Positions are in the world frame (x forward, y to the person's
left, z up), in metres.

Contacts are disabled: nothing here simulates dynamics. Distances come from
``mj_geomDistance``, which treats a mesh geom as its convex hull; the
utensil's hulls and the palm are convex. A geom's group is its name up to
the first ``/``. A geom that MuJoCo could not collide (``contype`` and
``conaffinity`` both 0) is drawn only and takes no part in distances; a geom
in MuJoCo geom group ``scene.COLLISION_ONLY_GROUP`` takes part in distances
and is not drawn (the table is drawn as a 3 cm top but is solid below it).
A scene with ``no_dish`` has no active dish: both dishes stay parked, are
not drawn, and asking for a dish's distance or shape is a ``ValueError``.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
import trimesh

from easybite.body import add_body, set_inertial
from easybite.condition import JOINTS, Settings
from easybite.hand import HandShape, hand_shape
from easybite.person import BodyDims, Person, body_dims
from easybite.pose import Pose, pose_matrix
from easybite.scene import (COLLISION_ONLY_GROUP, DISHES, PARKED_Z_M, Dish, SceneSetup, add_scene, dish, dish_origin,
                            validate_scene)
from easybite.utensil import Utensil
from easybite.values import ConfigError

GROUPS: tuple[str, ...] = ("utensil", "hand", "forearm", "upper_arm", "trunk", "head",
                           "table", "rim", "dish_floor", "holder")
SITES: tuple[str, ...] = ("shoulder", "elbow", "wrist", "palm", "mouth", "working_point")
# Groups whose geoms belong to one dish; only the active dish's count.
_DISH_GROUPS = ("rim", "dish_floor")
NO_DISH = "this scene has no dish"
# mj_geomDistance reports this distance for geoms farther apart than it.
DISTMAX_M = 1.0
_STEEL = (0.75, 0.77, 0.80, 1.0)
_ZERO_POSE = Pose(0, 0, 0, 0, 0, 0)
_SIZES = {int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2), int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
          int(mujoco.mjtGeom.mjGEOM_BOX): ("box", 3)}


@dataclass(frozen=True)
class VisualGeom:
    """One geom to draw, in its own frame (see ``SimModel.frame``).

    ``size`` is MuJoCo's: ``(radius, half_length)`` for a capsule along its z
    axis, ``(radius,)`` for a sphere, half sizes for a box, ``()`` for a mesh.
    A mesh carries its triangles in the geom frame; a dish floor (a MuJoCo
    cylinder) is given as a mesh.
    """

    name: str
    kind: Literal["capsule", "sphere", "box", "mesh"]
    size: tuple
    mesh: trimesh.Trimesh | None
    rgba: tuple


def _group(geom_name: str) -> str:
    return geom_name.split("/", 1)[0]


def in_distances(model: mujoco.MjModel, i: int) -> bool:
    """Whether geom ``i`` takes part in distances: every geom but those that are drawn only."""
    return bool(model.geom_contype[i] or model.geom_conaffinity[i])


class SimModel:
    """The compiled model with its settings, and the numbers later steps ask of it.

    Per joint, in ``JOINTS`` order: ``lo``/``hi`` bounds and ``neutral``
    (radians), ``cap_pos``/``cap_neg`` strength limits (N·m), ``weight``,
    and ``free`` (False for a locked joint, whose ``lo == hi``).
    ``active_dish`` is the placed dish, or ``None`` when the scene has no dish (``SceneSetup.no_dish``).
    """

    def __init__(self, model: mujoco.MjModel, settings: Settings, utensil: Utensil, dims: BodyDims,
                 hand: HandShape, setup: SceneSetup, defaults: dict) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.settings = settings
        self.utensil = utensil
        self.dims = dims
        self.hand = hand
        self.setup = setup
        joints = [settings.joints[name] for name in JOINTS]
        self.lo = np.array([j.lo for j in joints])
        self.hi = np.array([j.hi for j in joints])
        self.free = np.array([j.locked_at is None for j in joints])
        self.cap_pos = np.array([j.strength_pos for j in joints])
        self.cap_neg = np.array([j.strength_neg for j in joints])
        self.weight = np.array([j.weight for j in joints])
        self.neutral = np.array([j.neutral for j in joints])

        self._site = {name: model.site(name).id for name in SITES}
        self._trunk = model.body("trunk").id
        self._utensil_body = model.body("utensil").id
        self._dish_body = {kind: model.body(kind).id for kind in DISHES}
        self._dishes = {kind: dish(kind, defaults) for kind in DISHES}
        self._geoms: dict[str, list[int]] = {g: [] for g in GROUPS}
        self._dish_geoms: dict[tuple[str, str], list[int]] = {}
        for i in range(model.ngeom):
            if not in_distances(model, i):
                continue
            name = model.geom(i).name
            group = _group(name)
            if group in _DISH_GROUPS:
                self._dish_geoms.setdefault((group, name.split("/")[1]), []).append(i)
            elif group in self._geoms:
                self._geoms[group].append(i)
        self._palm_in_hand = -np.asarray(hand.wrist_in_palm)
        self._visual: list[VisualGeom] | None = None
        # Objects derived from this model and built once, such as its symbolic copy (``symbolic.sym_of``).
        self.derived: dict = {}
        self.active_dish: str | None = None if setup.no_dish else setup.dishes[0]
        self.pose = _ZERO_POSE
        self.set_pose(_ZERO_POSE)
        self.set_q(self.neutral_q())

    # --- posture and kinematics -------------------------------------------------

    def neutral_q(self) -> np.ndarray:
        return self.neutral.copy()

    def set_q(self, q) -> None:
        """Set the posture (zero velocity) and run forward kinematics."""
        q = np.asarray(q, dtype=float)
        if q.shape != (len(JOINTS),):
            raise ValueError(f"a posture has {len(JOINTS)} joint angles, got shape {q.shape}")
        if not np.all(np.isfinite(q)):
            bad = ", ".join(name for name, a in zip(JOINTS, q) if not np.isfinite(a))
            raise ValueError(f"a posture's joint angles must be finite numbers; not finite: {bad}")
        self.data.qpos[:] = q
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def site_pos(self, name: str) -> np.ndarray:
        """World position of a site at the current posture."""
        return self.data.site_xpos[self._site[name]].copy()

    def site_mat(self, name: str) -> np.ndarray:
        """3x3 rotation of a site's frame in world at the current posture (columns are its axes)."""
        return self.data.site_xmat[self._site[name]].reshape(3, 3).copy()

    def site_pos_at(self, q, name: str) -> np.ndarray:
        self.set_q(q)
        return self.site_pos(name)

    def working_point(self, q) -> tuple[np.ndarray, np.ndarray]:
        """World position of the working end and the working end's axes in world (columns x, y, z).

        The axes are the utensil frame's rotation times ``Utensil.working_axes``:
        z is the utensil's ``up`` exactly, x the forward direction in the plane
        of a spoon's bowl.
        """
        self.set_q(q)
        return self.site_pos("working_point"), self.site_mat("working_point")

    def mouth(self, q) -> tuple[np.ndarray, np.ndarray]:
        """World position of the mouth and the face's unit forward direction."""
        self.set_q(q)
        return self.site_pos("mouth"), self.site_mat("mouth")[:, 0]

    def shoulder_lift_angle(self, q) -> float:
        """Angle between the upper arm and the trunk's downward axis, radians."""
        self.set_q(q)
        arm = self.site_pos("elbow") - self.site_pos("shoulder")
        down = -self.data.xmat[self._trunk].reshape(3, 3)[:, 2]
        return float(np.arccos(np.clip(arm @ down / np.linalg.norm(arm), -1.0, 1.0)))

    def trunk_lean_angle(self, q) -> float:
        """Angle between the trunk's axis and vertical, radians."""
        self.set_q(q)
        return float(np.arccos(np.clip(self.data.xmat[self._trunk].reshape(3, 3)[2, 2], -1.0, 1.0)))

    # --- utensil pose and dishes --------------------------------------------------

    def set_pose(self, pose: Pose) -> None:
        """Place the utensil on the palm at ``pose``. Takes effect at the next ``set_q``."""
        T = pose_matrix(pose)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, T[:3, :3].flatten())
        self.model.body_pos[self._utensil_body] = self._palm_in_hand + T[:3, 3]
        self.model.body_quat[self._utensil_body] = quat
        self.pose = pose

    def _active(self) -> str:
        """The active dish, or ``ValueError`` when the scene has no dish."""
        if self.active_dish is None:
            raise ValueError(NO_DISH)
        return self.active_dish

    def set_dish(self, kind: str, from_edge_m: float, sideways_m: float) -> None:
        """Make ``kind`` the active dish at ``(from_edge, sideways)``; park the other. Takes effect at the next ``set_q``.

        A scene with no dish has none to place: ``ValueError``.
        """
        if self.setup.no_dish:
            raise ValueError(NO_DISH)
        if kind not in DISHES:
            raise ConfigError(f"unknown dish {kind!r}; dishes are {', '.join(DISHES)}")
        for body in self._dish_body.values():
            self.model.body_pos[body] = (0.0, 0.0, PARKED_Z_M)
        self.model.body_pos[self._dish_body[kind]] = dish_origin(self.setup, self.dims, from_edge_m, sideways_m)
        self.active_dish = kind

    def dish_centre(self) -> np.ndarray:
        """World position of the active dish's centre, at the height of the food's surface."""
        kind = self._active()
        centre = self.model.body_pos[self._dish_body[kind]].copy()
        centre[2] += self._dishes[kind].food_surface_m
        return centre

    def dish_shape(self) -> Dish:
        """The active dish's shape."""
        return self._dishes[self._active()]

    def dish_inner_radius(self) -> float:
        return self._dishes[self._active()].inner_radius_m

    def rim_height_z(self) -> float:
        """World z of the top of the active dish's rim."""
        kind = self._active()
        return float(self.model.body_pos[self._dish_body[kind]][2] + self._dishes[kind].rim_height_m)

    # --- loads --------------------------------------------------------------------

    def _end_load(self, ext_force, food_mass_kg: float) -> np.ndarray:
        """World force on the working end: the external force plus the food's weight."""
        ext = np.zeros(3) if ext_force is None else np.asarray(ext_force, dtype=float)
        if ext.shape != (3,):
            raise ValueError(f"ext_force must be a world-frame force (3,), got shape {ext.shape}")
        return ext + food_mass_kg * self.model.opt.gravity

    def holding_torque(self, q, ext_force=None, food_mass_kg: float = 0.0) -> np.ndarray:
        """Torque each joint must supply to hold ``q`` still, N·m, positive in the joint's positive direction.

        Gravity on the body and utensil (``qfrc_bias`` at zero velocity),
        minus ``Jᵀ·ext_force``, plus ``Jᵀ·(0, 0, g·food_mass)``, with ``J`` the
        working end's position Jacobian and ``ext_force`` a world-frame force
        acting on the working end. No damping, armature or contact terms.
        """
        load = self._end_load(ext_force, food_mass_kg)
        self.set_q(q)
        mujoco.mj_comVel(self.model, self.data)
        bias = np.zeros(self.model.nv)
        mujoco.mj_rne(self.model, self.data, 0, bias)
        jac = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self._site["working_point"])
        return bias - jac.T @ load

    def palm_wrench(self, q, ext_force=None, food_mass_kg: float = 0.0) -> np.ndarray:
        """The load the utensil puts on the hand: (force, torque about the palm origin), palm frame.

        The utensil's weight at its centre of mass, plus the food's weight and
        ``ext_force`` at the working end.
        """
        load = self._end_load(ext_force, food_mass_kg)
        self.set_q(q)
        palm, R = self.site_pos("palm"), self.site_mat("palm")
        weight = self.utensil.mass_kg * self.model.opt.gravity
        com = self.data.xipos[self._utensil_body]
        force = weight + load
        torque = np.cross(com - palm, weight) + np.cross(self.site_pos("working_point") - palm, load)
        return np.concatenate([R.T @ force, R.T @ torque])

    # --- distances ----------------------------------------------------------------

    def _group_geoms(self, group: str) -> list[int]:
        if group in _DISH_GROUPS:
            return self._dish_geoms[(group, self._active())]
        if group not in self._geoms:
            raise ValueError(f"unknown geom group {group!r}; groups are {', '.join(GROUPS)}")
        return self._geoms[group]

    def _smallest_distance(self, a: Sequence[int], b: Sequence[int]) -> float:
        return min(mujoco.mj_geomDistance(self.model, self.data, i, j, DISTMAX_M, None) for i in a for j in b)

    def distances(self, q, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Smallest signed distance (m) between the geoms of each pair of groups; at most ``DISTMAX_M``.

        A pair naming ``rim`` or ``dish_floor`` in a scene with no dish is a ``ValueError``.
        """
        self.set_q(q)
        return np.array([self._smallest_distance(self._group_geoms(a), self._group_geoms(b)) for a, b in pairs])

    def hand_clearance(self) -> float:
        """Smallest signed distance from the utensil to the hand and forearm at the neutral posture; negative is overlap."""
        self.set_q(self.neutral_q())
        return self._smallest_distance(self._geoms["utensil"], self._geoms["hand"] + self._geoms["forearm"])

    # --- drawing ------------------------------------------------------------------

    def _drawn(self) -> list[int]:
        """Every geom except those of the parked dishes and those used for distances only."""
        parked = {i for (_, kind), ids in self._dish_geoms.items() if kind != self.active_dish for i in ids}
        return [i for i in range(self.model.ngeom)
                if i not in parked and self.model.geom_group[i] != COLLISION_ONLY_GROUP]

    def visual_geoms(self) -> list[VisualGeom]:
        """Every geom to draw (the parked dishes, both in a scene with no dish, and the table's solid part left out),
        with what is needed to draw it in the frame ``frame`` gives."""
        if self._visual is None:
            self._visual = [self._visual_geom(i) for i in range(self.model.ngeom)]
        return [self._visual[i] for i in self._drawn()]

    def _visual_geom(self, i: int) -> VisualGeom:
        m = self.model
        name, kind = m.geom(i).name, m.geom_type[i]
        rgba = tuple(float(x) for x in m.geom_rgba[i])
        size = m.geom_size[i]
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            mesh = trimesh.creation.cylinder(radius=float(size[0]), height=2 * float(size[1]))
            return VisualGeom(name, "mesh", (), mesh, rgba)
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]
            v0, nv = m.mesh_vertadr[k], m.mesh_vertnum[k]
            f0, nf = m.mesh_faceadr[k], m.mesh_facenum[k]
            mesh = trimesh.Trimesh(m.mesh_vert[v0:v0 + nv].copy(), m.mesh_face[f0:f0 + nf].copy(), process=False)
            return VisualGeom(name, "mesh", (), mesh, rgba)
        shape, count = _SIZES[int(kind)]
        return VisualGeom(name, shape, tuple(float(x) for x in size[:count]), None, rgba)

    def palm_pose(self, frame: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """The palm frame's origin and axes in world in a drawing frame (``frame``), from the palm's own geom.

        The rotation's columns are toward fingers, out of palm and toward
        thumb (``docs/palm-frame.md``): the ``palm`` site's frame, carried
        by the ``hand/palm`` geom, which sits on the same body.
        """
        if not hasattr(self, "_palm_in_geom"):
            g, site = self.model.geom("hand/palm").id, self._site["palm"]
            Rg, Rs = np.zeros(9), np.zeros(9)
            mujoco.mju_quat2Mat(Rg, self.model.geom_quat[g])
            mujoco.mju_quat2Mat(Rs, self.model.site_quat[site])
            Rg, Rs = Rg.reshape(3, 3), Rs.reshape(3, 3)
            self._palm_in_geom = (Rg.T @ (self.model.site_pos[site] - self.model.geom_pos[g]), Rg.T @ Rs)
        pos, R = frame["hand/palm"]
        offset, turn = self._palm_in_geom
        return np.asarray(pos) + np.asarray(R) @ offset, np.asarray(R) @ turn

    def frame(self, q) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Geom name -> (world position, 3x3 world rotation) at posture ``q``, for the geoms ``visual_geoms`` lists."""
        self.set_q(q)
        return {self.model.geom(i).name: (self.data.geom_xpos[i].copy(), self.data.geom_xmat[i].reshape(3, 3).copy())
                for i in self._drawn()}


def _add_utensil(spec: mujoco.MjSpec, utensil: Utensil) -> None:
    """The utensil as a body under the hand, its four hulls as mesh geoms (group ``utensil``).

    ``SimModel.set_pose`` places the body; its frame is the utensil frame. The
    ``working_point`` site sits at the working end, turned to the working end's axes.
    """
    body = spec.body("hand").add_body(name="utensil")
    length = float(np.ptp(utensil.mesh.vertices[:, 0]))
    rod = utensil.mass_kg * length**2 / 12            # a thin rod along the handle
    set_inertial(body, utensil.mass_kg, utensil.com, [1e-3 * rod, rod, rod])
    for k, hull in enumerate(utensil.hulls):
        spec.add_mesh(name=f"utensil_hull{k}", uservert=hull.vertices.flatten().tolist(),
                      userface=hull.faces.flatten().tolist())
        body.add_geom(name=f"utensil/hull{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"utensil_hull{k}",
                      rgba=_STEEL)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(utensil.working_axes).flatten())
    body.add_site(name="working_point", pos=list(map(float, utensil.working_point)), quat=list(map(float, quat)))


def _add_holder(spec: mujoco.MjSpec, pieces: Sequence[np.ndarray], palm_in_hand: np.ndarray) -> None:
    """The holder's convex pieces as one body under the hand, at the palm origin with the palm frame's axes.

    Each piece is a vertex array in the palm frame, metres, and becomes the mesh geom ``holder/piece{k}`` in
    geom group ``COLLISION_ONLY_GROUP``: it takes part in distances and is not drawn.
    """
    body = spec.body("hand").add_body(name="holder", pos=list(map(float, palm_in_hand)))
    for k, vertices in enumerate(pieces):
        hull = trimesh.convex.convex_hull(np.asarray(vertices, dtype=float))
        spec.add_mesh(name=f"holder_piece{k}", uservert=hull.vertices.flatten().tolist(),
                      userface=hull.faces.flatten().tolist())
        body.add_geom(name=f"holder/piece{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"holder_piece{k}",
                      group=COLLISION_ONLY_GROUP)


def build_sim(person: Person, settings: Settings, setup: SceneSetup, utensil: Utensil,
              defaults: dict, holder_pieces: Sequence[np.ndarray] | None = None) -> SimModel:
    """The model of ``person`` seated at the table of ``setup``, holding ``utensil``.

    The utensil starts at the zero pose; call ``SimModel.set_pose``. The
    model is for the right arm; a left arm is handled by mirroring elsewhere.
    ``holder_pieces`` (vertex arrays in the palm frame, metres) add a body ``holder`` of convex mesh geoms
    for the replay check (``holder/replay.py``); without them the model is exactly what it was.
    """
    validate_scene(setup, defaults)
    dims = body_dims(person, defaults)
    hand = hand_shape(dims.hand_length, settings.hand_posture, defaults)
    spec = mujoco.MjSpec()
    spec.modelname = "easybite"
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.compiler.fusestatic = False
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    spec.visual.headlight.ambient = [0.45] * 3      # drawing only: MuJoCo's default light is dim
    spec.visual.headlight.diffuse = [0.6] * 3
    add_body(spec, dims, settings, hand, setup.seat_height_cm / 100.0)
    add_scene(spec, setup, dims, defaults)
    _add_utensil(spec, utensil)
    if holder_pieces is not None:
        _add_holder(spec, holder_pieces, -np.asarray(hand.wrist_in_palm))
    with warnings.catch_warnings():
        # With the arm hanging (all angles zero, MuJoCo's reference posture)
        # shoulder_plane and shoulder_rotation turn about the same axis, so
        # the mass matrix there is singular. Nothing here inverts it.
        warnings.filterwarnings("ignore", message="Inertia matrix is too close to singular")
        model = spec.compile()
    return SimModel(model, settings, utensil, dims, hand, setup, defaults)


def view(sim: SimModel, q) -> None:
    """Open MuJoCo's viewer on ``sim`` until the window is closed.

    ``q`` is a posture, or a solved bite (a ``solver.BiteResult`` that was
    found), which is played in real time over and over.
    """
    import mujoco.viewer

    times, postures = getattr(q, "times", None), getattr(q, "Q", None)
    if times is None or postures is None:
        if hasattr(q, "outcome"):
            raise ValueError(f"only a found bite can be played; this one is {q.outcome}")
        times, postures = np.zeros(1), np.asarray(q, dtype=float)[None, :]
    sim.set_q(postures[0])
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        start = time.monotonic()
        while viewer.is_running():
            k = int(np.searchsorted(times, (time.monotonic() - start) % max(times[-1], 1e-9), side="right")) - 1
            sim.set_q(postures[max(k, 0)])
            viewer.sync()
            time.sleep(0.02)
