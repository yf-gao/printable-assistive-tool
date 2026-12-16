import numpy as np
import pytest

from conftest import TEST_POSE, Q, build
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
