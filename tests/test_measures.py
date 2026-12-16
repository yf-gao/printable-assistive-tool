import math
from dataclasses import replace

import numpy as np
import pytest

from conftest import Q, build, found, not_found_result
from easybite.condition import ARM_JOINTS, JOINTS
from easybite.measures import Headline, dominates, measure_bite, worst

sim = build()


def test_measures_from_a_hand_built_result():
    Qs = np.stack([Q(elbow_bend=60), Q(elbow_bend=100), Q(elbow_bend=90)])
    m = measure_bite(sim, found(Qs)).joints["elbow_bend"]
    assert (m.travel_deg, m.min_deg, m.peak_deg, m.margin_deg) == pytest.approx((50, 60, 100, 50))


def test_headline_shoulder_and_trunk():
    Qs = np.stack([Q(shoulder_plane=90, shoulder_lift=70), Q(trunk_lean_forward=12), Q(neck_bend=-9)])
    h = measure_bite(sim, found(Qs)).headline
    assert h.shoulder_lift_deg == pytest.approx(70, abs=0.1)
    assert h.trunk_lean_deg == pytest.approx(12, abs=0.1) and h.neck_bend_deg == pytest.approx(9, abs=0.1)


def test_margin_names_the_joint_and_skips_locked():
    # The brief's posture was Q(s, forearm_rotation=78); with every other joint at zero, elbow_bend sat on its
    # lower limit (margin 0), so the elbow and shoulder are moved off their limits here.
    s = build(conditions=["wrist-fixed-straight"])
    Qs = np.stack([Q(s, forearm_rotation=78, shoulder_lift=30, elbow_bend=80)])
    m = measure_bite(s, found(Qs, s))
    assert m.headline.margin_joint == "forearm_rotation" and m.headline.margin_deg == pytest.approx(2)
    for name in ("wrist_bend", "wrist_side"):
        assert m.joints[name].margin_deg is None and m.joints[name].effort_share is None


def test_a_limit_at_neutral_is_not_a_margin():
    # shoulder_lift's lower limit (0) is its neutral, where the arm hangs: the margin is to the upper limit (150).
    m = measure_bite(sim, found(np.stack([Q(shoulder_lift=0, elbow_bend=80)]))).joints["shoulder_lift"]
    assert m.margin_deg == pytest.approx(150)
    # A joint whose both limits are its neutral has no margin.
    s = build(**{"joint.forearm_rotation.range_min": 0, "joint.forearm_rotation.range_max": 0.0000000001})
    assert s.free[JOINTS.index("forearm_rotation")]
    assert measure_bite(s, found(np.stack([Q(s, elbow_bend=80)]), s)).joints["forearm_rotation"].margin_deg is None


def test_effort_share_uses_the_strength_limit():
    r = found(np.stack([Q(shoulder_plane=90, shoulder_lift=90)])); h = measure_bite(sim, r).headline
    assert h.effort_joint.startswith("shoulder") and 0 < h.effort_share < 1


def test_headline_effort_is_over_the_arm_joints_only():
    m = measure_bite(sim, found(np.stack([Q(neck_bend=40, trunk_lean_forward=20, elbow_bend=30)])))
    shares = {name: j.effort_share for name, j in m.joints.items() if j.effort_share is not None}
    assert max(shares, key=shares.get) in ("neck_bend", "trunk_lean_forward")      # largest of all: not the arm
    arm = {name: share for name, share in shares.items() if name in ARM_JOINTS}
    assert m.headline.effort_joint == max(arm, key=arm.get) in ARM_JOINTS
    assert m.headline.effort_share == arm[m.headline.effort_joint] < max(shares.values())


def test_headline_effort_with_every_arm_joint_locked():
    s = build(**{f"joint.{name}.locked_at": 0 for name in ARM_JOINTS})
    h = measure_bite(s, found(np.stack([Q(s, neck_bend=40)]), s)).headline
    assert (h.effort_share, h.effort_joint) == (0.0, "")


def test_effort_share_is_the_strength_rule_in_each_direction():
    r = found(np.stack([Q(shoulder_plane=90, shoulder_lift=90), Q(elbow_bend=90, shoulder_lift=20)]))
    m = measure_bite(sim, r)
    for i, name in enumerate(JOINTS):
        tau = r.torques[:, i]
        expected = max(0.0, float(np.max(np.maximum(tau / sim.cap_pos[i], -tau / sim.cap_neg[i]))))
        assert m.joints[name].effort_share == pytest.approx(expected)
    weak = build(**{"joint.shoulder_lift.strength_scale": 0.5})
    assert measure_bite(weak, found(r.Q, weak)).joints["shoulder_lift"].effort_share == pytest.approx(
        2 * m.joints["shoulder_lift"].effort_share)


def test_score_and_rula_of_a_bite():
    calm = Q(shoulder_plane=90, shoulder_lift=10, elbow_bend=80)
    m = measure_bite(sim, found(np.stack([calm])))
    assert m.score == found(np.stack([calm])).cost.total and m.rula == 1
    # The bite's RULA is its worst row: a trunk leaning 59 degrees forward (trunk 3) in one row gives
    # Table B [1][3] = 3 and Table C [1][3] = 3.
    leaning = calm.copy(); leaning[JOINTS.index("trunk_lean_forward")] = math.radians(59)
    assert measure_bite(sim, found(np.stack([calm, leaning, calm]))).rula == 3


def test_not_found_cannot_be_measured():
    with pytest.raises(ValueError):
        measure_bite(sim, not_found_result)


def test_worst_and_dominates():
    a = Headline(30, 3, 5, 18, "elbow_bend", 0.3, "shoulder_lift"); b = Headline(60, 10, 9, 2, "wrist_side", 0.6, "shoulder_lift")
    w = worst([a, b]); assert (w.shoulder_lift_deg, w.margin_deg, w.margin_joint) == (60, 2, "wrist_side")
    assert dominates(a, b) and not dominates(b, a) and not dominates(a, a)
    trade = replace(a, shoulder_lift_deg=10, trunk_lean_deg=20)        # better on one, worse on another
    assert not dominates(a, trade) and not dominates(trade, a)


def test_worst_takes_each_measure_with_its_own_joint():
    a = Headline(30, 3, 5, 2, "elbow_bend", 0.7, "elbow_bend"); b = Headline(60, 10, 9, 18, "wrist_side", 0.6, "shoulder_lift")
    assert worst([a, b]) == Headline(60, 10, 9, 2, "elbow_bend", 0.7, "elbow_bend")
    with pytest.raises(ValueError):
        worst([])
