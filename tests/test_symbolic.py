import math

import casadi as cs
import mujoco
import numpy as np
import pytest

from conftest import TEST_POSE, Q, build, ik, random_q, variant
from easybite.bite import ScoopChoice, rule_values, timeline
from easybite.condition import JOINTS
from easybite.person import Person
from easybite.pose import Pose
from easybite.symbolic import Params, params_of, sym_of
from easybite.utensil import load_utensil
from easybite.values import load_defaults

D = load_defaults()
sim = build()
sym = sym_of(sim, D)
sym_q = cs.SX.sym("q", len(JOINTS))
sym_p = cs.SX.sym("p", Params.N)


def num(expr, q, p=None) -> np.ndarray:
    """``expr`` (an expression of ``sym_q`` and, if given, ``sym_p``) evaluated at numbers."""
    inputs, values = [sym_q], [q]
    if p is not None:
        inputs.append(sym_p); values.append(p)
    out = cs.Function("num", inputs, [expr])(*values).full()
    return out.ravel() if out.shape[1] == 1 else out


@pytest.fixture(autouse=True)
def _reset():
    """Each test starts from the test pose with the plate at its default place."""
    sim.set_pose(TEST_POSE)
    sim.set_dish("plate", 0.20, 0.05)


def test_sites_match_mujoco():
    sym = sym_of(sim, D)
    for q in random_q(sim, 20):
        sim.set_q(q)
        for name in ("shoulder", "elbow", "wrist", "palm", "mouth"):
            pos, R = sym.site(name, sym_q)
            assert num(pos, q) == pytest.approx(sim.site_pos(name), abs=1e-9)
            assert num(R, q) == pytest.approx(sim.site_mat(name), abs=1e-9)
def test_working_point_follows_the_pose_parameter_without_rebuilding():
    sym = sym_of(sim, D)
    for pose in (TEST_POSE, Pose(10, 25, -5, 60, -20, 40), Pose(-20, 10, 30, -45, 30, -70)):
        sim.set_pose(pose); p = params_of(sim, D).vector()
        for q in random_q(sim, 5):
            pos, R = sym.working_point(sym_q, sym_p); pw, Rw = sim.working_point(q)
            assert num(pos, q, p) == pytest.approx(pw, abs=1e-9) and num(R, q, p) == pytest.approx(Rw, abs=1e-9)
    assert sym_of(sim, D) is sym
def test_mouth_matches():
    for q in random_q(sim, 5):
        pos, fwd = sym.mouth(sym_q); pm, fm = sim.mouth(q)
        assert num(pos, q) == pytest.approx(pm, abs=1e-9) and num(fwd, q) == pytest.approx(fm, abs=1e-9)
def test_holding_torque_matches_mujoco():
    f = np.array([0.5, -1.0, 5.0]); p = params_of(sim, D).vector()
    for q in random_q(sim, 20):
        assert num(sym.holding_torque(sym_q, sym_p, cs.DM(f), True), q, p) == pytest.approx(
            sim.holding_torque(q, ext_force=f, food_mass_kg=0.015), abs=1e-8)
        assert num(sym.holding_torque(sym_q, sym_p, cs.DM.zeros(3), False), q, p) == pytest.approx(sim.holding_torque(q), abs=1e-8)
def test_palm_wrench_matches_mujoco():
    p = params_of(sim, D).vector()
    for q in random_q(sim, 5):
        assert num(sym.palm_wrench(sym_q, sym_p, cs.DM.zeros(3), True), q, p) == pytest.approx(sim.palm_wrench(q, food_mass_kg=0.015), abs=1e-8)
def test_other_bodies_and_conditions_match_too():
    s2 = build(conditions=["wrist-fixed-angle"], person=Person(185, 90)); y2 = sym_of(s2, D)
    for q in random_q(s2, 10):
        assert num(y2.site("palm", sym_q)[0], q) == pytest.approx(s2.site_pos_at(q, "palm"), abs=1e-9)
def test_dish_parameters_follow_the_dish():
    sim.set_dish("bowl", 0.30, 0.0); p = params_of(sim, D)
    assert p.dish_centre == pytest.approx(sim.dish_centre()) and p.rim_z == pytest.approx(sim.rim_height_z())
    assert p.inner_radius == pytest.approx(0.065) and p.collision_margin_m == pytest.approx(0.002)
PAIRS = [("hand", "table"), ("forearm", "table"), ("hand", "trunk"), ("hand", "head"), ("utensil", "dish_floor"), ("utensil", "rim"), ("utensil", "head")]
# Below this MuJoCo distance the brief's bounds are not asked for: for overlapping shapes MuJoCo
# reports the shortest move that separates them (up to 16 cm for an arm through the 3 cm table
# top), the spheres the depth of the deepest sphere. Both must still report overlap.
DEEP_OVERLAP_M = -0.005
def test_clearance_is_close_to_mujoco_where_it_matters():
    sim.set_pose(TEST_POSE); sim.set_dish("plate", 0.20, 0.05); p = params_of(sim, D).vector(); checked = 0
    for q in random_q(sim, 400):
        exact = sim.distances(q, PAIRS)
        for pair, d in zip(PAIRS, exact):
            if d < 0.05:
                c = num(sym.clearance(sym_q, sym_p, pair), q, p); checked += 1
                if d >= DEEP_OVERLAP_M:
                    assert d - 0.010 <= c <= d + 0.005, (pair, d, c)
                else:
                    assert c < 0, (pair, d, c)
    assert checked > 50
def test_hand_under_the_table_top_is_negative():
    q = ik(sim, np.array([0.40, -0.05, 0.70]))            # working end inside the table
    assert num(sym.clearance(sym_q, sym_p, ("hand", "table")), q, params_of(sim, D).vector()) < 0


# --- checks beyond the brief: each pins something the tests above leave open ----------------

def test_params_vector_round_trips_through_unpack():
    sim.set_pose(Pose(10, 25, -5, 60, -20, 40)); sim.set_dish("bowl", 0.30, 0.02)
    params = params_of(sim, D); fields = sym.unpack(sym_p); v = params.vector()
    assert v.shape == (Params.N,)
    for name in ("pose", "dish_centre", "rim_z", "rim_radius", "inner_radius", "floor_top_z", "food_mass_kg",
                 "collision_margin_m"):
        got = cs.Function("f", [sym_p], [fields[name]])(v).full()
        want = np.asarray(getattr(params, name), dtype=float)
        assert got.reshape(want.shape) == pytest.approx(want, abs=1e-15), name
    assert params.rim_radius == pytest.approx(0.08) and params.floor_top_z == pytest.approx(0.74 + 0.008)


def test_clearance_follows_the_dish_parameter():
    # One posture and one expression; only the dish's place in p changes.
    # The spoon's axes are given as well as its place, so the spoon (and so
    # every distance from it) does not depend on which posture ik returns:
    # pointing left (+y), tip 50° down.
    tilt = math.radians(50)
    axes = np.array([[0.0, -1.0, 0.0], [math.cos(tilt), 0.0, math.sin(tilt)], [-math.sin(tilt), 0.0, math.cos(tilt)]])
    q = ik(sim, sim.dish_centre() + np.array([0.0, 0.0, 0.02]), axes)   # spoon just above the food
    expr = sym.clearance(sym_q, sym_p, ("utensil", "dish_floor"))
    near = params_of(sim, D).vector(); d_near = sim.distances(q, [("utensil", "dish_floor")])[0]
    sim.set_dish("plate", 0.45, -0.40); far = params_of(sim, D).vector()
    d_far = sim.distances(q, [("utensil", "dish_floor")])[0]
    assert d_near < 0.03 and d_far > d_near + 0.05
    assert num(expr, q, near) == pytest.approx(d_near, abs=0.005) and num(expr, q, far) == pytest.approx(d_far, abs=0.005)


DISH_PAIRS = [("utensil", "rim"), ("utensil", "dish_floor"), ("hand", "rim"), ("forearm", "rim")]
def test_clearance_is_close_with_the_rim_right_under_the_utensil_or_hand():
    # Random postures, each with the dish moved so its rim passes under the working end, palm or
    # wrist: this is where the handle lies across the rim, which a coarse covering misses.
    rng = np.random.default_rng(1)
    f = {pair: cs.Function("c", [sym_q, sym_p], [sym.clearance(sym_q, sym_p, pair)]) for pair in DISH_PAIRS}
    edge_x = sim.dish_centre()[0] - 0.20; checked = 0
    for k, q in enumerate(random_q(sim, 600)):
        kind = ("plate", "bowl")[k % 2]; sim.set_dish(kind, 0.20, 0.05); sim.set_q(q)
        under = sim.site_pos(("working_point", "palm", "wrist")[k % 3]) + rng.normal(0.0, 0.02, 3)
        angle = rng.uniform(0.0, 2 * np.pi); radius = sim.dish_shape().radius_m
        sim.set_dish(kind, under[0] - radius * np.cos(angle) - edge_x, -(under[1] - radius * np.sin(angle)))
        p = params_of(sim, D).vector()
        for pair, d in zip(DISH_PAIRS, sim.distances(q, DISH_PAIRS)):
            if DEEP_OVERLAP_M <= d < 0.05:
                c = float(f[pair](q, p)); checked += 1
                assert d - 0.010 <= c <= d + 0.005, (pair, d, c)
    assert checked > 200


def test_clearance_gradient_is_finite():
    p = params_of(sim, D).vector()
    for pair in PAIRS:
        g = cs.gradient(sym.clearance(sym_q, sym_p, pair), sym_q)
        for q in random_q(sim, 5):
            assert np.all(np.isfinite(num(g, q, p))), pair


def test_ik_reaches_a_position_and_axes_mujoco_agrees_with():
    target = Q(shoulder_plane=60, shoulder_lift=55, elbow_bend=100, forearm_rotation=20, wrist_bend=15)
    position, axes = sim.working_point(target)
    q = ik(sim, position, axes)
    reached, R = sim.working_point(q)
    assert np.linalg.norm(reached - position) < 0.0005 and np.allclose(R, axes, atol=0.01)
    with pytest.raises(RuntimeError, match="mm from"):
        ik(sim, np.array([2.0, 0.0, 1.0]))                  # out of reach


def test_clearance_refuses_an_unknown_pair():
    with pytest.raises(ValueError, match="table"):
        sym.clearance(sym_q, sym_p, ("table", "head"))



# --- Task 11a: the working end's axes and the solid table ---------------------------------------

def test_symbolic_working_axes_match_mujoco():
    p = params_of(sim, D).vector()
    for q in random_q(sim, 20):
        assert np.allclose(np.array(sym.working_point(q, p)[1]), sim.working_point(q)[1], atol=1e-8)


def test_fork_press_direction_in_the_world_does_not_depend_on_up(tmp_path):
    # The example fork, and the same fork described with up tilted 15° toward the handle: same world press direction.
    tilt = math.radians(15)
    tilted = load_utensil(*variant(tmp_path, base="fork", up=[-math.sin(tilt), 0.0, math.cos(tilt)]))
    a, b = build(utensil="fork"), build(utensil=tilted)
    q = Q(shoulder_plane=80, shoulder_lift=45, elbow_bend=90, forearm_rotation=45)
    assert not np.allclose(a.working_point(q)[1], b.working_point(q)[1], atol=1e-3)   # the working axes differ
    world, rule = [], []
    for s in (a, b):
        y = sym_of(s, D)
        world.append(np.array(y.working_point(q, params_of(s, D).vector())[1]) @ y.press_direction)
        rule.append(next(v.value for v in rule_values(s, timeline("fork", None, D), ScoopChoice(), 0.9, q, D)
                         if v.name == "press_direction"))
    assert world[0] == pytest.approx(world[1], abs=1e-9) and rule[0] == pytest.approx(rule[1], abs=1e-9)


TABLE_PAIRS = [("utensil", "table"), ("hand", "table"), ("forearm", "table")]


def closest_table_point_z(q, group):
    """World z of the point of the table's solid part closest to ``group`` (MuJoCo's own closest pair)."""
    m = sim.model; table = m.geom("table/solid").id; sim.set_q(q); best = (np.inf, 0.0)
    for g in (i for i in range(m.ngeom) if m.geom(i).name.startswith(group + "/")):
        fromto = np.zeros(6); d = mujoco.mj_geomDistance(m, sim.data, g, table, 1.0, fromto)
        best = min(best, (d, fromto[5]))
    return best[1]


def test_symbolic_table_clearance_matches_mujoco_near_contact():
    # As test_clearance_is_close_to_mujoco_where_it_matters, for the table pairs, with postures that put the
    # working end in front of the table's near face below its top (shaken a little): the forearm, hand and
    # utensil come near the solid part, where the old 3 cm top had nothing.
    rng = np.random.default_rng(2)
    top = sim.setup.table_height_cm / 100.0
    edge_x = sim.dish_centre()[0] - 0.20
    p = params_of(sim, D).vector()
    f = {pair: cs.Function("c", [sym_q, sym_p], [sym.clearance(sym_q, sym_p, pair)]) for pair in TABLE_PAIRS}
    checked = below = 0
    for x in (edge_x - 0.04, edge_x - 0.015):
        for y in (-0.25, -0.12):
            for z in (top - 0.20, top - 0.15, top - 0.10, top - 0.06):
                q0 = ik(sim, np.array([x, y, z]))
                for _ in range(12):
                    q = np.clip(q0 + rng.normal(0.0, math.radians(4), len(JOINTS)), sim.lo, sim.hi)
                    for pair, d in zip(TABLE_PAIRS, sim.distances(q, TABLE_PAIRS)):
                        if DEEP_OVERLAP_M <= d < 0.05:
                            c = float(f[pair](q, p)); checked += 1
                            below += closest_table_point_z(q, pair[0]) < top - 0.031    # under the old 3 cm top
                            assert d - 0.010 <= c <= d + 0.005, (pair, d, c)
    assert checked > 50 and below > 20
