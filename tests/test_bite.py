import math

import casadi as cs
import numpy as np
import pytest

from conftest import TEST_POSE, Q, build, ik
from easybite.bite import (ScoopChoice, choice_values, external_force, press_target, rule_expressions, rule_values,
                           scoop_target, timeline)
from easybite.condition import JOINTS
from easybite.symbolic import Params, params_of, sym_of
from easybite.values import ConfigError, load_defaults, with_overrides

D = load_defaults()
sim = build()
fork_sim = build(utensil="fork")


@pytest.fixture(autouse=True)
def _reset():
    """Each test starts from the test pose with the plate at its default place."""
    for s in (sim, fork_sim):
        s.set_pose(TEST_POSE)
        s.set_dish("plate", 0.20, 0.05)


def test_spoon_timeline():
    tl = timeline("spoon", "pitch", D)
    assert [s.name for s in tl.segments] == ["reach_in", "stroke", "lift", "carry", "mouth", "return"]
    assert [s.phase for s in tl.segments] == ["load", "load", "load", "carry", "mouth", "return"]
    assert tl.T == pytest.approx(5.7) and tl.segments[1].t0 == pytest.approx(0.6) and tl.segments[1].t1 == pytest.approx(1.6)
    assert [s.food_on for s in tl.segments] == [False, False, True, True, True, False]
    assert [s.up_tolerance_deg for s in tl.segments] == [None, None, 15, 15, 15, None]
    assert ("utensil", "head") not in tl.segments[4].pairs and ("utensil", "head") in tl.segments[3].pairs
    assert ("utensil", "dish_floor") in tl.segments[1].pairs
def test_fork_timeline():
    tl = timeline("fork", None, D)
    assert [s.name for s in tl.segments][1] == "press" and tl.T == pytest.approx(5.3)
    assert tl.segments[3].up_tolerance_deg == 60
def test_boundary_belongs_to_the_earlier_segment():
    tl = timeline("spoon", "pitch", D); assert tl.segment_at(0.6).name == "reach_in" and tl.segment_at(0.61).name == "stroke"
def test_key_instants():
    assert timeline("spoon", "pitch", D).key_instants() == pytest.approx([0, 0.6, 1.1, 1.6, 2.2, 2.95, 3.7, 4.2, 5.7])

C = lambda: sim.dish_centre()                       # heading 0, no offset in the tests below
def at(style, s): return scoop_target(sim, timeline("spoon", style, D), ScoopChoice(), 0.6 + s * 1.0, D)
def test_stroke_path_dips_and_travels():
    assert at("pitch", 0.0)[0] == pytest.approx(C() + [-0.02, 0, 0], abs=1e-9)
    assert at("pitch", 0.5)[0] == pytest.approx(C() + [0, 0, -0.01], abs=1e-9)
    assert at("pitch", 1.0)[0] == pytest.approx(C() + [0.02, 0, 0], abs=1e-9)
def test_pitch_scoop_enters_tip_down_and_ends_level():
    a0 = at("pitch", 0.0)[1]; a1 = at("pitch", 1.0)[1]
    assert a0[:, 0] == pytest.approx([math.cos(math.radians(30)), 0, -math.sin(math.radians(30))], abs=1e-9)
    assert a1[:, 0] == pytest.approx([1, 0, 0], abs=1e-9) and a1[:, 2] == pytest.approx([0, 0, 1], abs=1e-9)
def test_roll_left_leads_with_its_left_edge_down():
    a0 = at("roll_left", 0.0)[1]; a1 = at("roll_left", 1.0)[1]
    assert a0[:, 0] == pytest.approx([0, -1, 0], abs=1e-9)                    # handle level, across the travel
    assert a0[:, 1] == pytest.approx([math.cos(math.radians(30)), 0, -math.sin(math.radians(30))], abs=1e-9)
    assert a1[:, 2] == pytest.approx([0, 0, 1], abs=1e-9)
def test_roll_right_leads_with_its_right_edge_down():
    a0 = at("roll_right", 0.0)[1]; right = -a0[:, 1]
    assert a0[:, 0] == pytest.approx([0, 1, 0], abs=1e-9) and right[0] > 0 and right[2] < 0
def test_axes_are_rotations():
    for style in ("pitch", "roll_left", "roll_right"):
        R = at(style, 0.3)[1]; assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
def test_heading_and_offset_move_the_stroke():
    tl = timeline("spoon", "pitch", D)
    p, _ = scoop_target(sim, tl, ScoopChoice(heading=math.pi / 2, offset_x=0.01), 0.6, D)
    assert p == pytest.approx(C() + [0.01, -0.02, 0], abs=1e-9)
def test_no_target_outside_the_stroke():
    tl = timeline("spoon", "pitch", D); assert scoop_target(sim, tl, ScoopChoice(), 3.0, D) is None
def test_press_target_descends_two_centimetres():
    tl = timeline("fork", None, D)
    assert press_target(fork_sim, tl, 0.6, D) == pytest.approx(fork_sim.dish_centre() + [0, 0, 0.02])
    assert press_target(fork_sim, tl, 1.2, D) == pytest.approx(fork_sim.dish_centre())
def test_forces():
    tl = timeline("spoon", "pitch", D)
    assert external_force(sim, tl, ScoopChoice(), 1.1, D) == pytest.approx([-1, 0, 0])
    assert external_force(sim, tl, ScoopChoice(), 3.0, D) == pytest.approx([0, 0, 0])
    tf = timeline("fork", None, D)
    assert external_force(fork_sim, tf, ScoopChoice(), 1.15, D) == pytest.approx([0, 0, 5])
    assert external_force(fork_sim, tf, ScoopChoice(), 0.7, D) == pytest.approx([0, 0, 0])

def vals(t, q, style="pitch"): return {v.name: v for v in rule_values(sim, timeline("spoon", style, D), ScoopChoice(), t, q, D)}
# Heading 0 is not used here: with TEST_POSE and the default plate, ik cannot reach the pitch
# target at heading 0 (the best posture is 5.6° off, several joints at their limits). The heading
# is a free unknown for the solver, so nothing requires it. +40° is the reachable heading closest
# to 0 whose neighbours in a 10° scan (+30°, +50°) are reachable too (scan in task-9-report.md).
REACHABLE = ScoopChoice(heading=math.radians(40))
def test_stroke_rules_are_met_on_the_target_and_broken_off_it():
    tl = timeline("spoon", "pitch", D)
    p, axes = scoop_target(sim, tl, REACHABLE, 1.1, D); q = ik(sim, p, axes)
    v = {r.name: r for r in rule_values(sim, tl, REACHABLE, 1.1, q, D)}
    assert v["stroke_position"].value <= 0 and v["stroke_tilt"].value <= 0
    q2 = q.copy(); q2[JOINTS.index("forearm_rotation")] += math.radians(30)
    assert {r.name: r for r in rule_values(sim, tl, REACHABLE, 1.1, q2, D)}["stroke_tilt"].value > 0
def test_rules_appear_only_where_they_apply():
    q = sim.neutral_q()
    assert "start" in vals(0.0, q) and "start" not in vals(0.3, q) and "end" in vals(5.7, q)
    assert "up" in vals(3.0, q) and "up" not in vals(5.0, q) and "stroke_position" not in vals(3.0, q)
    assert {"mouth_position", "mouth_cone"} <= set(vals(4.2, q)) and "mouth_position" not in vals(4.0, q)
def test_strength_values_one_per_free_joint():
    vs = [v for v in rule_values(sim, timeline("spoon", "pitch", D), ScoopChoice(), 3.0, sim.neutral_q(), D) if v.group == "strength"]
    assert {v.subject for v in vs} == set(JOINTS)
    locked = build(conditions=["wrist-fixed-straight"])
    vs = [v for v in rule_values(locked, timeline("spoon", "pitch", D), ScoopChoice(), 3.0, locked.neutral_q(), D) if v.group == "strength"]
    assert "wrist_bend" not in {v.subject for v in vs}
def test_a_nan_strength_value_is_kept_not_dropped():
    # The larger of a joint's two directions is taken with a NaN kept, so the solver's finiteness check sees it.
    q = sim.neutral_q() * np.nan
    vs = [v for v in rule_values(sim, timeline("spoon", "pitch", D), ScoopChoice(), 3.0, q, D, exact_collisions=False)
          if v.group == "strength"]
    assert vs and all(math.isnan(v.value) for v in vs)
def test_food_weight_counts_only_when_food_is_on():
    DH = with_overrides(D, {"bite.food_mass_g": 500}); tl = timeline("spoon", "pitch", D)
    q = Q(shoulder_plane=90, shoulder_lift=70, elbow_bend=40)
    s = lambda t: next(v.value for v in rule_values(sim, tl, ScoopChoice(), t, q, DH) if v.subject == "shoulder_lift")
    assert s(3.0) > s(5.0)                            # carrying food against returning empty
def test_tip_through_the_dish_floor_is_a_collision():
    p = C() + [0, 0, -0.03]; q = ik(sim, p)
    assert max(v.value for v in rule_values(sim, timeline("spoon", "pitch", D), ScoopChoice(), 1.1, q, D) if v.group == "collision") > 0
def test_stroke_must_stay_in_the_dish():
    assert choice_values(sim, ScoopChoice(), D)[0].value <= 0
    assert choice_values(sim, ScoopChoice(offset_x=0.09), D)[0].value > 0


# --- checks beyond the brief: each pins something the tests above leave open ----------------

sym_q = cs.SX.sym("q", len(JOINTS))
sym_c = cs.SX.sym("choice", 3)
sym_p = cs.SX.sym("p", Params.N)


def from_expressions(s, tl, t, q, choice, defaults=D):
    """``rule_expressions`` evaluated at numbers, the two strength values of a joint folded into the larger."""
    sym = sym_of(s, defaults)
    rules = rule_expressions(sym, tl, t, sym_q, sym_c, sym_p, defaults)
    f = cs.Function("rules", [sym_q, sym_c, sym_p], [cs.vertcat(*[r[3] for r in rules])])
    values = f(q, [choice.heading, choice.offset_x, choice.offset_y], params_of(s, defaults).vector()).full().ravel()
    out = {}
    for (name, group, subject, _), v in zip(rules, values):
        key = ("strength" if group == "strength" else name, group, subject)
        out[key] = max(out.get(key, -np.inf), float(v))
    return out


def test_rule_values_evaluate_the_rule_expressions():
    # With the symbolic clearances, rule_values is rule_expressions at numbers, at every kind of instant.
    choice = ScoopChoice(heading=0.4, offset_x=0.01, offset_y=-0.02)
    for s, tl in ((sim, timeline("spoon", "roll_left", D)), (fork_sim, timeline("fork", None, D))):
        q = Q(shoulder_plane=80, shoulder_lift=45, elbow_bend=90, forearm_rotation=45)
        for t in [*tl.key_instants(), 0.9, 1.0, 1.15]:
            got = {(v.name, v.group, v.subject): v.value
                   for v in rule_values(s, tl, choice, t, q, D, exact_collisions=False)}
            assert got == pytest.approx(from_expressions(s, tl, t, q, choice), abs=1e-9), t


def test_exact_collisions_are_close_to_the_symbolic_ones():
    tl = timeline("spoon", "pitch", D); q = ik(sim, C() + [0, 0, 0.01])
    exact = {v.subject: v.value for v in rule_values(sim, tl, ScoopChoice(), 1.1, q, D) if v.group == "collision"}
    smooth = {v.subject: v.value for v in rule_values(sim, tl, ScoopChoice(), 1.1, q, D, exact_collisions=False)
              if v.group == "collision"}
    assert set(exact) == set(smooth) == {f"{a}-{b}" for a, b in tl.segment_at(1.1).pairs}
    assert exact["utensil-dish_floor"] == pytest.approx(smooth["utensil-dish_floor"], abs=2.5)   # within 5 mm


def test_collision_margin_comes_from_the_parameters():
    tl = timeline("spoon", "pitch", D); q = ik(sim, C() + [0, 0, 0.01])
    def floor(d): return next(v.value for v in rule_values(sim, tl, ScoopChoice(), 1.1, q, d) if v.subject == "utensil-dish_floor")
    assert floor(with_overrides(D, {"bite.collision_margin_mm": 6})) == pytest.approx(floor(D) + 2.0)


def test_start_is_above_the_dish():
    tl = timeline("spoon", "pitch", D)
    above = C().copy(); above[2] = sim.rim_height_z() + 0.05
    q = ik(sim, above)
    assert vals(0.0, q)["start"].value <= 0 and vals(5.7, q)["end"].value <= 0
    q2 = ik(sim, above + [0, 0, 0.01])
    assert vals(0.0, q2)["start"].value > 0
    assert vals(0.0, q)["start"].subject == "working_end" and tl.segment_at(0.0).name == "reach_in"


def test_press_rules():
    tl = timeline("fork", None, D)
    q = ik(fork_sim, press_target(fork_sim, tl, 0.9, D))
    v = {r.name: r for r in rule_values(fork_sim, tl, ScoopChoice(), 0.9, q, D)}
    assert v["press_position"].value <= 0 and "press_direction" in v and "stroke_position" not in v
    _, R = fork_sim.working_point(q)
    down = R @ fork_sim.utensil.press_direction
    angle = math.degrees(math.acos(-down[2]))
    assert (v["press_direction"].value <= 0) == (angle <= 20)


def test_angle_values_cross_zero_at_the_tolerance():
    # The up rule of a lifted spoon: tilt the utensil about its handle by exactly 15° and the value is 0.
    tl = timeline("spoon", "pitch", D)
    sym = sym_of(sim, D)
    rules = {r[0]: r[3] for r in rule_expressions(sym, tl, 3.0, sym_q, sym_c, sym_p, D)}
    up = rules["up"]
    p = params_of(sim, D).vector()
    f = cs.Function("up", [sym_q, sym_p], [up])
    _, R = sym.working_point(sym_q, sym_p)
    tilt = cs.Function("tilt", [sym_q, sym_p], [R[2, 2]])
    q = Q(shoulder_plane=80, shoulder_lift=45, elbow_bend=90, forearm_rotation=45)
    cos_tilt = float(tilt(q, p)); value = float(f(q, p))
    c15, c20 = math.cos(math.radians(15)), math.cos(math.radians(20))
    assert value == pytest.approx((c15 - cos_tilt) / (c15 - c20))


def test_timeline_refuses_a_bad_style_or_kind():
    with pytest.raises(ValueError, match="style"):
        timeline("spoon", None, D)
    with pytest.raises(ValueError, match="style"):
        timeline("fork", "pitch", D)
    with pytest.raises(ValueError, match="kind"):
        timeline("knife", None, D)
    with pytest.raises(ConfigError, match="bite.stroke_s"):
        timeline("spoon", "pitch", with_overrides(D, {"bite.stroke_s": 0}))


def test_instants_outside_the_bite_are_refused():
    tl = timeline("spoon", "pitch", D)
    with pytest.raises(ValueError, match="outside"):
        tl.segment_at(6.0)


def test_durations_follow_the_defaults():
    tl = timeline("spoon", "pitch", with_overrides(D, {"bite.stroke_s": 2.0}))
    assert tl.T == pytest.approx(6.7) and tl.segment_at(2.5).name == "stroke"


def test_press_and_edge_numbers_come_from_the_defaults():
    tf = timeline("fork", None, D)
    assert external_force(fork_sim, tf, ScoopChoice(), 0.9, with_overrides(D, {"bite.fork_press_fraction": 0.6})) \
        == pytest.approx([0, 0, 5])                                    # s = 0.5, inside the last 60%
    assert external_force(fork_sim, tf, ScoopChoice(), 0.9, D) == pytest.approx([0, 0, 0])
    wide = with_overrides(D, {"bite.scoop_edge_margin_cm": 3})        # r = 10 − 3 − 2 = 5 cm
    assert choice_values(sim, ScoopChoice(offset_x=0.06), D)[0].value <= 0
    assert choice_values(sim, ScoopChoice(offset_x=0.06), wide)[0].value > 0
    q = ik(fork_sim, press_target(fork_sim, tf, 0.9, D) + [0.004, 0, 0])   # 4 mm off the press path
    def press(d): return next(v.value for v in rule_values(fork_sim, tf, ScoopChoice(), 0.9, q, d) if v.name == "press_position")
    assert press(D) <= 0 and press(with_overrides(D, {"bite.press_position_tolerance_mm": 3})) > 0



def test_utensil_table_is_checked_in_every_segment():
    for kind, style in (("spoon", "pitch"), ("spoon", "roll_left"), ("spoon", "roll_right"), ("fork", None)):
        assert all(("utensil", "table") in seg.pairs for seg in timeline(kind, style, D).segments)
