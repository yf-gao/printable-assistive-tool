import numpy as np
import pytest
import trimesh

from conftest import TEST_POSE, Q, build, ik
from easybite.condition import JOINTS
from easybite.person import Person, body_dims
from easybite.pose import Pose
from easybite.values import load_defaults

sim = build(conditions=["healthy"], person=Person(170, 65))
_D = load_defaults()
D = body_dims(Person(170, 65), _D)
UA, FA, HL = D.upper_arm, D.forearm, D.hand_length
m_ua, m_fa, m_hand, m_utensil = D.upper_arm_mass, D.forearm_mass, D.hand_mass, 0.035
# The hand's centre of mass is hand_com of the hand length past the wrist; the
# utensil's is taken as near the centre of the palm (palm_length / 2 past the wrist).
m_hand_and_utensil_moment = (m_hand * (UA + FA + 0.506 * HL)
                             + m_utensil * (UA + FA + _D["hand"]["palm_length"].value * HL / 2))


@pytest.fixture(autouse=True)
def _reset():
    """Each test starts from the test pose with the plate at its default place."""
    sim.set_pose(TEST_POSE)
    sim.set_dish("plate", 0.20, 0.05)


def test_holding_torque_of_a_straight_horizontal_arm():
    q = Q(shoulder_plane=90, shoulder_lift=90)
    expected = 9.81 * (m_ua * 0.436 * UA + m_fa * (UA + 0.430 * FA) + m_hand_and_utensil_moment)
    assert abs(sim.holding_torque(q)[JOINTS.index("shoulder_lift")]) == pytest.approx(expected, rel=0.03)
def test_food_adds_torque():
    q = Q(shoulder_plane=90, shoulder_lift=60, elbow_bend=60); i = JOINTS.index("shoulder_lift")
    assert abs(sim.holding_torque(q, food_mass_kg=0.5)[i]) > abs(sim.holding_torque(q)[i])
def test_upward_push_on_the_tip_reduces_shoulder_torque():
    q = Q(shoulder_plane=90, shoulder_lift=60, elbow_bend=60); i = JOINTS.index("shoulder_lift")
    assert abs(sim.holding_torque(q, ext_force=np.array([0, 0, 5.0]))[i]) < abs(sim.holding_torque(q)[i])
def test_palm_wrench_force_equals_weight_carried():
    w = sim.palm_wrench(Q(elbow_bend=90), food_mass_kg=0.015)
    assert np.linalg.norm(w[:3]) == pytest.approx(9.81 * (0.035 + 0.015), rel=1e-3)
def test_set_pose_moves_the_working_point():
    sim.set_pose(Pose(0, 15, 20, 0, 0, 0)); a, _ = sim.working_point(Q(elbow_bend=90))
    sim.set_pose(Pose(0, 15, 20, 90, 0, 0)); b, _ = sim.working_point(Q(elbow_bend=90))
    assert np.linalg.norm(a - b) > 0.05
def test_hand_clearance_sign():
    sim.set_pose(Pose(0, 15, 20, 20, 0, 0)); assert sim.hand_clearance() > 0
    sim.set_pose(Pose(0, -15, 0, 0, 0, 0)); assert sim.hand_clearance() < -0.002   # through the palm
def test_dish_centre_follows_the_dish():
    sim.set_dish("plate", 0.20, 0.05); p = sim.dish_centre()
    assert p[2] == pytest.approx(0.74 + 0.03) and p[1] == pytest.approx(-0.05) and sim.dish_inner_radius() == pytest.approx(0.10)
    assert p[0] == pytest.approx(0.06 * 1.70 + 0.10 + 0.20)
    sim.set_dish("bowl", 0.30, 0.0); assert sim.dish_centre()[2] == pytest.approx(0.74 + 0.045)
def test_dish_floor_is_an_obstacle():
    sim.set_dish("plate", 0.20, 0.05); q = Q(shoulder_plane=90, shoulder_lift=45, elbow_bend=60)
    assert np.isfinite(sim.distances(q, [("utensil", "dish_floor")])[0])
    assert sim.rim_height_z() == pytest.approx(0.74 + 0.02)
def test_distance_to_table_is_positive_at_rest():
    assert sim.distances(sim.neutral_q(), [("forearm", "table")])[0] > -0.5   # finite, no crash
def test_frame_has_every_visual_geom():
    assert set(sim.frame(sim.neutral_q())) == {g.name for g in sim.visual_geoms()}


# --- checks added in review: each pins a number the brief's tests above leave open ----------

from easybite.model import DISTMAX_M  # noqa: E402
from easybite.pose import pose_matrix  # noqa: E402
from easybite.scene import dish as dish_shape  # noqa: E402

TABLE_Z = 0.74
EDGE_X = D.trunk_half_depth + 0.10
TUBE = 0.003


def utensil_hulls_in_world(q):
    """The utensil's four hulls placed in world from the working point's frame alone."""
    p, axes = sim.working_point(q)
    R = axes @ sim.utensil.working_axes.T                  # the working end's axes back to the utensil frame
    origin = p - R @ sim.utensil.working_point
    return [h.vertices @ R.T + origin for h in sim.utensil.hulls], [h for h in sim.utensil.hulls]


def segment_distances(a0, a1, b0, b1):
    """Distance between segments a0–a1 and b0–b1, for arrays of segments (…, 3) broadcast together."""
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    uu, vv, uv = np.sum(u * u, -1), np.sum(v * v, -1), np.sum(u * v, -1)
    uw, vw = np.sum(u * w, -1), np.sum(v * w, -1)
    det = uu * vv - uv**2
    # Closest point on the line through a for the line through b, clamped; then on b for it, clamped; then back.
    s = np.clip(np.where(det > 1e-18 * uu * vv, (uv * vw - vv * uw) / np.where(det > 0, det, 1.0), 0.0), 0.0, 1.0)
    t = np.clip((uv * s + vw) / vv, 0.0, 1.0)
    s = np.clip((uv * t - uw) / uu, 0.0, 1.0)
    return np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)


def expected_rim_distance(q, kind, centre_xy):
    """Smallest distance from the utensil's hulls to a dish's rim, a ring of 24 capsules, computed here.

    The rim's axis is the closed 24-sided polygon on the dish's outer
    circle; for a convex hull clear of it, the closest pair is at a polygon
    corner against the hull's surface or on a polygon side against a hull edge.
    """
    d = dish_shape(kind, _D)
    angles = 2 * np.pi * np.arange(24) / 24
    corners = np.column_stack([centre_xy[0] + d.radius_m * np.cos(angles), centre_xy[1] + d.radius_m * np.sin(angles),
                               np.full(24, TABLE_Z + d.rim_height_m - TUBE)])
    sides = (corners, np.roll(corners, -1, axis=0))
    best = np.inf
    for vertices, hull in zip(*utensil_hulls_in_world(q)):
        triangles = vertices[hull.faces]
        for c in corners:
            closest = trimesh.triangles.closest_point(triangles, np.tile(c, (len(triangles), 1)))
            best = min(best, float(np.min(np.linalg.norm(closest - c, axis=1))))
        edges = vertices[hull.edges_unique]
        gaps = segment_distances(sides[0][:, None], sides[1][:, None], edges[None, :, 0], edges[None, :, 1])
        best = min(best, float(gaps.min()))
    return best - TUBE


def test_dish_distances_follow_the_active_dish():
    q = Q(shoulder_plane=90, shoulder_lift=70, elbow_bend=60)
    points = np.concatenate(utensil_hulls_in_world(q)[0])
    low = points[np.argmin(points[:, 2])]
    # Put the dish centre right under the utensil's lowest point: the gap to the floor is then vertical.
    from_edge, sideways = low[0] - EDGE_X, -low[1]
    for kind in ("plate", "bowl"):
        sim.set_dish(kind, from_edge, sideways)
        floor_top = TABLE_Z + dish_shape(kind, _D).floor_thickness_m
        floor, rim = sim.distances(q, [("utensil", "dish_floor"), ("utensil", "rim")])
        assert floor < DISTMAX_M and floor == pytest.approx(low[2] - floor_top, abs=1e-6)
        assert rim < DISTMAX_M and rim == pytest.approx(expected_rim_distance(q, kind, low[:2]), abs=1e-5)


def test_forearm_to_table_is_the_known_gap():
    # Arm straight ahead at shoulder height: the forearm lies level over the table.
    sh_z = 0.45 + (0.045 + 0.288) * 1.70
    gap = sim.distances(Q(shoulder_plane=90, shoulder_lift=90), [("forearm", "table")])[0]
    assert gap == pytest.approx(sh_z - D.forearm_radius - TABLE_Z, abs=1e-6)


def test_holding_the_arm_up_needs_a_lifting_torque():
    assert sim.holding_torque(Q(shoulder_plane=90, shoulder_lift=90))[JOINTS.index("shoulder_lift")] > 0


def test_palm_wrench_is_in_the_palm_frame():
    # At elbow 90° with the thumb up, the palm axes are the world axes.
    g, m_food = 9.81, 0.015
    T = pose_matrix(TEST_POSE)
    com = T[:3, :3] @ sim.utensil.com + T[:3, 3]                 # palm frame
    tip = T[:3, :3] @ sim.utensil.working_point + T[:3, 3]
    w_utensil, w_food = np.array([0, 0, -g * m_utensil]), np.array([0, 0, -g * m_food])
    w = sim.palm_wrench(Q(elbow_bend=90), food_mass_kg=m_food)
    assert w[:3] == pytest.approx(w_utensil + w_food, abs=1e-9)
    assert w[3:] == pytest.approx(np.cross(com, w_utensil) + np.cross(tip, w_food), abs=1e-9)


def test_parked_dish_is_not_drawn():
    sim.set_dish("bowl", 0.30, 0.0)
    names = {g.name for g in sim.visual_geoms()}
    assert "dish_floor/bowl" in names and "dish_floor/plate" not in names
    assert not any(n.startswith("rim/plate/") for n in names)
    frame = sim.frame(sim.neutral_q())
    assert set(frame) == names and min(p[2] for p, _ in frame.values()) > -1.0


# --- Task 11a: the working end's axes and the solid table ---------------------------------------

from easybite.symbolic import params_of, sym_of  # noqa: E402


def test_working_point_axes_are_the_bowl_axes():
    q = Q(shoulder_plane=80, shoulder_lift=45, elbow_bend=90)
    _, axes = sim.working_point(q)
    R_utensil = sim.data.xmat[sim.model.body("utensil").id].reshape(3, 3)   # the utensil body's frame is the utensil frame
    assert np.allclose(axes, R_utensil @ sim.utensil.working_axes, atol=1e-9)
    assert not np.allclose(axes, R_utensil, atol=1e-3)                        # the example spoon's bowl is tilted


def test_nothing_goes_under_the_table():
    # The working end 10 cm below the top face, inside the footprint, 15 cm from the near edge.
    q = ik(sim, np.array([EDGE_X + 0.15, -0.05, TABLE_Z - 0.10]))
    clearance = sym_of(sim, _D).clearance(q, params_of(sim, _D).vector(), ("utensil", "table"))
    assert sim.distances(q, [("utensil", "table")])[0] < 0 and float(clearance) < 0


def test_the_drawn_table_is_still_a_thin_top():
    drawn = [g for g in sim.visual_geoms() if g.name.startswith("table")]
    assert [g.name for g in drawn] == ["table/top"]                         # the solid part is not drawn
    assert drawn[0].kind == "box" and drawn[0].size[2] == pytest.approx(0.015)   # half of 3 cm


def test_the_palm_pose_of_a_drawing_frame_is_the_palm_site():
    # The page draws the palm axes from a drawing frame (final review I3); they must be the model's palm frame.
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = sim.lo + rng.random(len(sim.lo)) * (sim.hi - sim.lo)
        origin, R = sim.palm_pose(sim.frame(q))
        assert np.allclose(origin, sim.site_pos("palm"), atol=1e-12)
        assert np.allclose(R, sim.site_mat("palm"), atol=1e-12)


# --- the holder's convex pieces (used by the replay check only) -------------------------------------------------

def _box_piece(centre_mm, half_mm=5.0):
    """A cube as a vertex array in the palm frame, metres."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    return (np.asarray(centre_mm, dtype=float) + corners * half_mm) / 1000.0


def test_model_without_pieces_has_no_holder():
    from easybite.evaluate import RunConfig, build as build_run
    m = build_run(RunConfig()).model
    names = [m.geom(i).name for i in range(m.ngeom)]
    assert not any(n.startswith("holder") for n in names)
    assert all(m.body(i).name != "holder" for i in range(m.nbody))


def test_model_with_pieces_adds_exactly_them():
    from easybite.evaluate import RunConfig, build as build_run
    a = build_run(RunConfig()).model
    pieces = [_box_piece((20, 15, 0)), _box_piece((40, 15, 0)), _box_piece((60, 15, 10))]
    b = build_run(RunConfig(), holder_pieces=pieces).model
    assert (b.ngeom, b.nbody) == (a.ngeom + 3, a.nbody + 1)
    assert [b.geom(i).name for i in range(b.ngeom) if b.geom(i).name.startswith("holder")] == \
        ["holder/piece0", "holder/piece1", "holder/piece2"]
    assert all(b.geom_group[b.geom(f"holder/piece{k}").id] == 3 for k in range(3))   # COLLISION_ONLY_GROUP


def test_pieces_leave_the_level_1_distances_alone():
    from easybite.bite import PAIRS
    from easybite.evaluate import RunConfig, build as build_run
    a = build_run(RunConfig())
    b = build_run(RunConfig(), holder_pieces=[_box_piece((20, 15, 0)), _box_piece((60, 15, 10))])
    assert np.array_equal(a.distances(a.neutral_q(), PAIRS), b.distances(b.neutral_q(), PAIRS))


def test_a_piece_sits_in_the_palm_frame():
    from easybite.evaluate import RunConfig, build as build_run
    sim = build_run(RunConfig(), holder_pieces=[_box_piece((0, 0, 0))])
    sim.set_q(sim.neutral_q())
    g = sim.model.geom("holder/piece0").id
    assert np.allclose(sim.data.geom_xpos[g], sim.site_pos("palm"), atol=1e-6)


def test_a_scene_without_a_dish_has_no_dish_to_hit():
    from easybite.evaluate import RunConfig, build as build_run
    from easybite.scene import SceneSetup
    sim = build_run(RunConfig(scene=SceneSetup(no_dish=True)))
    assert sim.active_dish is None
    assert not any(g.name.startswith(("rim/", "dish_floor/")) for g in sim.visual_geoms())
    assert not any(name.startswith(("rim/", "dish_floor/")) for name in sim.frame(sim.neutral_q()))
    sim.distances(sim.neutral_q(), [("utensil", "table"), ("utensil", "trunk")])        # still measured
    with pytest.raises(ValueError, match="no dish"):
        sim.distances(sim.neutral_q(), [("utensil", "rim")])
    with pytest.raises(ValueError, match="no dish"):
        sim.distances(sim.neutral_q(), [("dish_floor", "hand")])
    for ask in (sim.dish_centre, sim.dish_shape, sim.dish_inner_radius, sim.rim_height_z,
                lambda: sim.set_dish("plate", 0.20, 0.05)):
        with pytest.raises(ValueError, match="this scene has no dish"):
            ask()
    assert all(sim.model.body(kind).pos[2] == -10.0 for kind in ("plate", "bowl"))   # both parked
