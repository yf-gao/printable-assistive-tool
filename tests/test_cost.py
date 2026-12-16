from types import SimpleNamespace

import casadi as cs
import numpy as np
import pytest

from conftest import Qn, build
from easybite.condition import JOINTS, apply_conditions
from easybite.cost import CostParts, cost_expression, movement_cost, posture_cost, posture_expression
from easybite.model import build_sim
from easybite.person import Person
from easybite.utensil import example_utensil
from easybite.values import ConfigError, Sourced, load_defaults, with_overrides

D = load_defaults()
sim = build()


def test_posture_cost_is_zero_at_neutral():
    assert posture_cost(sim, sim.neutral_q(), D) == pytest.approx(np.zeros(11))
def test_posture_cost_is_u_shaped_and_steep_at_the_limit():
    i = JOINTS.index("elbow_bend"); c = lambda deg: posture_cost(sim, Qn(elbow_bend=deg), D)[i]
    assert c(80) < c(110) < c(140) < c(150) and c(150) - c(140) > c(140) - c(130)
    assert c(150) == pytest.approx(1 * (((150 - 80) / 150) ** 2 + 1.0))
def test_weights_multiply():
    assert posture_cost(sim, Qn(trunk_lean_forward=20), D)[0] == pytest.approx(4 * (20 / 85) ** 2)
def test_locked_joint_costs_nothing():
    s = build(conditions=["wrist-fixed-angle"]); assert posture_cost(s, s.neutral_q(), D)[JOINTS.index("wrist_bend")] == 0
def test_holding_still_at_neutral_costs_nothing():
    t = np.linspace(0, 2, 21); Qs = np.tile(sim.neutral_q(), (21, 1)); Z = np.zeros_like(Qs)
    assert movement_cost(sim, t, Qs, Z, Z, D) == CostParts(0, 0, 0, 0, 0)
def test_smoothness_of_a_steady_ramp():
    t = np.linspace(0, 2, 201); Qs = np.tile(sim.neutral_q(), (201, 1)); i = JOINTS.index("elbow_bend")
    Qs[:, i] += np.radians(15) * t / 2; Qd = np.zeros_like(Qs); Qd[:, i] = np.radians(15) / 2
    c = movement_cost(sim, t, Qs, Qd, np.zeros_like(Qs), D)
    assert c.smoothness == pytest.approx((15 / 150) ** 2 / 2, rel=1e-6)
    assert c.total == pytest.approx(1.0 * c.posture + 1.0 * c.effort + 0.1 * c.smoothness) and c.spoon_jerk == 0
def test_effort_is_torque_share_squared():
    t = np.linspace(0, 1, 11); Qs = np.tile(sim.neutral_q(), (11, 1)); Tq = np.zeros_like(Qs); i = JOINTS.index("shoulder_lift")
    Tq[:, i] = 0.5 * sim.cap_pos[i]; assert movement_cost(sim, t, Qs, np.zeros_like(Qs), Tq, D).effort == pytest.approx(0.25)
def test_spoon_jerk_counts_only_when_switched_on():
    DJ = with_overrides(D, {"cost.balance_spoon_jerk": 1.0}); t = np.linspace(0, 1, 101)
    wp = np.stack([np.sin(8 * t), 0 * t, 0 * t], axis=1); Qs = np.tile(sim.neutral_q(), (101, 1)); Z = np.zeros_like(Qs)
    assert movement_cost(sim, t, Qs, Z, Z, D, wp).spoon_jerk == 0 and movement_cost(sim, t, Qs, Z, Z, DJ, wp).spoon_jerk > 0


# --- beyond the brief ---------------------------------------------------------------------------

def test_shoulder_lift_costs_nothing_at_its_neutral_on_the_lower_limit():
    """Neutral shoulder_lift (0°) is also its lower limit; the limit zone never reaches past neutral."""
    i = JOINTS.index("shoulder_lift"); c = lambda deg: posture_cost(sim, Qn(shoulder_lift=deg), D)[i]
    assert sim.lo[i] == sim.neutral[i] == 0
    assert c(0) == 0 and 0 < c(10) < c(30) < c(60)


def _sim_with_cap_neg(joint: str, cap: float):
    """A model of its own whose ``joint`` has strength ``cap`` (N·m) against its positive direction only.

    No override sets one direction alone (``strength_scale`` scales both), so the
    model is built from defaults whose healthy value is changed.
    """
    defaults = load_defaults(); defaults["joints"][joint]["strength_neg"] = Sourced(cap, "user")
    return build_sim(Person(), apply_conditions(defaults, []), sim.setup, example_utensil("spoon"), defaults)


def test_effort_uses_the_cap_of_the_torque_direction():
    i = JOINTS.index("shoulder_lift"); s = _sim_with_cap_neg("shoulder_lift", 25.0)
    assert s.cap_neg[i] == 25.0 and s.cap_pos[i] != 25.0
    t = np.linspace(0, 1, 11); Qs = np.tile(s.neutral_q(), (11, 1))
    Z = np.zeros_like(Qs); up, down = Z.copy(), Z.copy()
    up[:, i] = 25.0; down[:, i] = -25.0
    assert movement_cost(s, t, Qs, Z, up, D).effort == pytest.approx((25 / s.cap_pos[i]) ** 2)
    assert movement_cost(s, t, Qs, Z, down, D).effort == pytest.approx(1.0)


def test_neutral_outside_the_range_is_refused():
    """``apply_conditions`` keeps neutral in range; a model that breaks this is refused, not silently costed."""
    i = JOINTS.index("elbow_bend"); neutral = sim.neutral.copy(); neutral[i] = sim.lo[i] - 0.1
    broken = SimpleNamespace(lo=sim.lo, hi=sim.hi, neutral=neutral, weight=sim.weight, free=sim.free)
    with pytest.raises(ValueError, match="elbow_bend"):
        posture_expression(broken, cs.SX.sym("q", 11), D)


def test_locked_joint_adds_no_effort_or_smoothness():
    s = build(conditions=["wrist-fixed-angle"]); i = JOINTS.index("wrist_bend"); assert not s.free[i]
    t = np.linspace(0, 1, 11); Qs = np.tile(s.neutral_q(), (11, 1)); X = np.zeros_like(Qs); X[:, i] = 3.0
    c = movement_cost(s, t, Qs, X, X, D)
    assert c.effort == 0 and c.smoothness == 0


def test_spoon_jerk_of_a_cubic_path():
    """p = t³ along x has jerk 6, so ∫ ‖jerk‖² over the jerk's instants is 36 times their span."""
    DJ = with_overrides(D, {"cost.balance_spoon_jerk": 1.0}); t = np.linspace(0, 1, 101)
    wp = np.stack([t**3, 0 * t, 0 * t], axis=1); Qs = np.tile(sim.neutral_q(), (101, 1)); Z = np.zeros_like(Qs)
    c = movement_cost(sim, t, Qs, Z, Z, DJ, wp)
    assert c.spoon_jerk == pytest.approx(36 * (1 - 3 * 0.01), rel=1e-6) and c.total == pytest.approx(c.spoon_jerk)


def test_movement_cost_matches_the_expression():
    """The numeric cost and the symbolic one, evaluated at the same numbers, agree."""
    DJ = with_overrides(D, {"cost.balance_spoon_jerk": 0.5}); rng = np.random.default_rng(1)
    t = np.sort(np.concatenate([[0.0, 2.0], rng.uniform(0, 2, 6)])); N = len(t)
    Qs = rng.uniform(sim.lo, sim.hi, (N, 11)); Qd = rng.normal(0, 1, (N, 11))
    Tq = rng.normal(0, 20, (N, 11)); wp = rng.normal(0, 0.1, (N, 3))
    q = [cs.SX.sym(f"q{k}", 11) for k in range(N)]; qd = [cs.SX.sym(f"qd{k}", 11) for k in range(N)]
    tq = [cs.SX.sym(f"tq{k}", 11) for k in range(N)]; p = [cs.SX.sym(f"p{k}", 3) for k in range(N)]
    parts = cost_expression(sim, t, q, qd, tq, DJ, p)
    assert set(parts) == {"posture", "effort", "smoothness", "spoon_jerk", "total"}
    fn = cs.Function("cost", [*q, *qd, *tq, *p], [parts[k] for k in CostParts.__dataclass_fields__])
    expected = [float(v) for v in fn(*Qs, *Qd, *Tq, *wp)]
    got = movement_cost(sim, t, Qs, Qd, Tq, DJ, wp)
    assert [got.posture, got.effort, got.smoothness, got.spoon_jerk, got.total] == pytest.approx(expected, rel=1e-12)
    assert got.posture > 0 and got.effort > 0 and got.smoothness > 0 and got.spoon_jerk > 0


def test_cost_numbers_are_checked():
    t = np.linspace(0, 1, 5); Qs = np.tile(sim.neutral_q(), (5, 1)); Z = np.zeros_like(Qs)
    for key, bad in (("cost.limit_zone", 0.0), ("cost.balance_effort", -1.0), ("cost.limit_penalty", float("nan"))):
        with pytest.raises(ConfigError, match=key):
            movement_cost(sim, t, Qs, Z, Z, with_overrides(D, {key: bad}))


def test_times_must_increase_and_rows_must_match():
    Qs = np.tile(sim.neutral_q(), (3, 1)); Z = np.zeros_like(Qs)
    with pytest.raises(ValueError):
        movement_cost(sim, np.array([0.0, 1.0, 1.0]), Qs, Z, Z, D)
    with pytest.raises(ValueError):
        movement_cost(sim, np.array([0.0, 1.0]), Qs, Z, Z, D)
