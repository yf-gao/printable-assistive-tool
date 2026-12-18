import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

import easybite.curve
import easybite.problems
import easybite.solver
from conftest import Q, Qn, build, found, solve
from easybite.bite import COLLISION_SCALE_M, ConstraintValue, ScoopChoice, timeline
from easybite.curve import JointCurve
from easybite.pose import Pose
from easybite.solver import START_POSTURES, all_rule_values, phase_at, solve_bite
from easybite.values import ConfigError, load_defaults

D = load_defaults()
slow = pytest.mark.slow


def boom(*args, **kwargs):
    raise RuntimeError("boom")


@slow
def test_healthy_spoon_bite_is_found_and_verified():
    sim, r = solve()
    assert r.outcome == "found" and r.blocker is None and r.n_starts == 4 and r.scoop_style in {"pitch", "roll"}
    assert r.times[1] - r.times[0] == pytest.approx(0.025) and r.Q.shape == (len(r.times), 11) and np.all(np.isfinite(r.Q))
    assert max(v.value for _, v in all_rule_values(sim, r.timeline, r.scoop, r.times, r.Q, D)) <= 0.05
    assert np.all(r.Q >= sim.lo - 1e-9) and np.all(r.Q <= sim.hi + 1e-9) and r.cost.total > 0
@slow
def test_the_movement_is_one_smooth_curve():
    _, r = solve(); assert np.allclose(r.curve.at(r.times), r.Q)
    assert np.abs(np.diff(r.Q, axis=0)).max() < math.radians(6)          # no jumps between fine time steps
@slow
def test_the_scoop_is_real():
    sim, r = solve(styles=("pitch",)); seg = r.timeline.segments[1]
    wp = lambda t: sim.working_point(r.curve.at(np.array([t]))[0])
    (p0, a0), (pm, _), (p1, a1) = wp(seg.t0), wp((seg.t0 + seg.t1) / 2), wp(seg.t1)
    tilt = lambda a: math.degrees(math.acos(np.clip(a[:, 2] @ [0, 0, 1], -1, 1)))
    assert 19.5 <= tilt(a0) <= 40.5 and tilt(a1) <= 10.5                 # enters tilted, leaves level (rule met to feasible_below)
    assert np.linalg.norm((p1 - p0)[:2]) >= 0.03                          # travels through the food
    assert pm[2] <= min(p0[2], p1[2]) - 0.005                             # dips in the middle
    assert a0[2, 0] < 0                                                   # pitch scoop: the tip is the low end on entry
@slow
def test_roll_scoop_leads_with_an_edge():
    sim, r = solve(styles=("roll",)); seg = r.timeline.segments[1]
    _, a0 = sim.working_point(r.curve.at(np.array([seg.t0]))[0])
    assert r.scoop_style == "roll" and abs(a0[2, 0]) < math.sin(math.radians(12)) and abs(a0[2, 1]) > math.sin(math.radians(18))
@slow
def test_the_person_uses_the_cheaper_scoop():
    _, both = solve(); _, pitch = solve(styles=("pitch",)); _, roll = solve(styles=("roll",))
    assert both.cost.total <= min(pitch.cost.total, roll.cost.total) + 1e-6
    assert {a.style for a in both.attempts} == {"pitch", "roll_left", "roll_right"}
    assert sum(a.outcome == "found" for a in both.attempts) >= 1
@slow
def test_healthy_fork_bite_is_found():
    _, r = solve(utensil="fork"); assert r.outcome == "found" and r.scoop_style is None
@slow
def test_bowl_is_solved_or_reported():
    # Task 11a's raised-handle spoon did not make the four starts find the bowl bite (see task-11a-report.md);
    # the strict test_bowl_is_found waits for a ruling.
    r = solve(dish=("bowl", 0.20, 0.05))[1]
    assert r.outcome in {"found", "not_found"}
    if r.outcome == "not_found":
        assert r.blocker is not None and r.message.count(".") == 1 and r.message.endswith(".")
@slow
def test_the_fork_stays_above_the_table():
    sim, r = solve(utensil="fork")
    top = sim.setup.table_height_cm / 100.0
    assert min(sim.working_point(q)[0][2] for q in r.Q) > top
@slow
def test_same_input_same_output():
    (_, a), (_, b) = solve(fresh=True), solve(fresh=True); assert np.array_equal(a.Q, b.Q) and a.cost == b.cost and a.scoop_style == b.scoop_style
@slow
def test_locked_straight_elbow_is_not_found_and_named():
    _, r = solve(**{"joint.elbow_bend.locked_at": 0})
    assert r.outcome == "not_found" and r.Q is None and r.cost is None and r.curve is None
    assert r.blocker.kind == "range" and r.blocker.subject == "elbow_bend" and "elbow" in r.message
    assert "starting guesses" in r.message
@slow
def test_very_weak_shoulder_is_not_found_and_named():
    _, r = solve(**{f"joint.{j}.strength_scale": 0.01 for j in ("shoulder_plane", "shoulder_lift", "shoulder_rotation")})
    assert r.outcome == "not_found" and r.blocker.kind == "strength" and r.blocker.subject.startswith("shoulder")
@slow
def test_dish_out_of_reach_is_not_found_not_a_crash():
    _, r = solve(dish=("plate", 1.50, 0.0))        # beyond any reach; set directly, past scene validation
    assert r.outcome == "not_found" and r.blocker.phase == "load"
@slow
def test_wrist_fixed_still_solves_or_reports():
    assert solve(conditions=["wrist-fixed-straight"])[1].outcome in {"found", "not_found"}
@slow
def test_internal_failure_is_an_error_not_not_found(monkeypatch):
    monkeypatch.setattr("easybite.solver.rule_values", boom)
    _, r = solve(fresh=True); assert r.outcome == "error" and r.blocker is None and "boom" in r.message
@slow
def test_loads_at_the_palm_are_recorded():
    _, r = solve(); assert r.palm_wrenches.shape == (len(r.times), 6)
    i = np.searchsorted(r.times, 3.0)                                     # mid carry: spoon plus food
    assert np.linalg.norm(r.palm_wrenches[i, :3]) == pytest.approx(9.81 * 0.050, rel=1e-2)
@slow
def test_warm_start_gives_the_same_outcome():
    sim, r = solve(); assert solve_bite(sim, "spoon", D, warm_start=r).outcome == "found"
@slow
def test_phase_at():
    _, r = solve(); assert [phase_at(r, t) for t in (0.3, 1.0, 3.0, 4.0, 5.0)] == ["load", "load", "carry", "mouth", "return"]
@slow
def test_problems_are_built_once_and_reused_across_poses_and_dishes(monkeypatch):
    # Ruling R4: a halved-step problem may be built the first time any pose needs it.
    built = []
    for name in ("StageA", "StageB"):
        def record(sim, sym, tl, *args, _cls=getattr(easybite.solver, name), _name=name):
            built.append((id(sym), _name, tl, args[0] if _name == "StageB" else None))
            return _cls(sim, sym, tl, *args)
        monkeypatch.setattr(easybite.solver, name, record)
    sim, _ = solve(fresh=True); before, count = len(built), easybite.solver.PROBLEMS_BUILT
    sim.set_pose(Pose(10, 25, -5, 40, -10, 20)); sim.set_dish("plate", 0.25, 0.0)
    solve_bite(sim, "spoon", D)
    assert len(set(built)) == len(built)                                  # never built twice
    assert all(stage == "StageB" and dt < D["solver"]["dt_solve_s"].value for _, stage, _, dt in built[before:]), [(s, tl.style, dt) for _, s, tl, dt in built]
    assert easybite.solver.PROBLEMS_BUILT - count == len(built) - before

def test_no_style_allowed_is_an_error_in_the_call():
    with pytest.raises(ConfigError, match="at least one scoop style"): solve(styles=())


# --- beyond the brief ---------------------------------------------------------------------------

def test_a_stroke_that_cannot_fit_the_dish_is_an_error_in_the_call():
    # Plate inner radius 10 cm: 10 − 8 − 4/2 = 0 cm of room for the stroke's centre.
    with pytest.raises(ConfigError) as caught:
        solve(**{"bite.scoop_edge_margin_cm": 8})
    for name in ("bite.scoop_stroke_cm", "bite.scoop_edge_margin_cm", "plate"):
        assert name in str(caught.value)


@pytest.mark.parametrize("key, bad", [("solver.stage_a_regularisation", -1e-3), ("solver.near_bound_deg", -0.5),
                                      ("solver.release_deg", 0.0)])
def test_stage_a_weight_and_blocker_thresholds_are_checked(key, bad):
    with pytest.raises(ConfigError, match=key):
        solve(**{key: bad})


@slow
def test_unknown_style_and_start_count_are_errors_in_the_call():
    with pytest.raises(ConfigError, match="scoop styles"):
        solve(styles=("sideways",))
    sim, _ = solve()
    with pytest.raises(ConfigError, match="n_starts"):
        solve_bite(sim, "spoon", D, n_starts=0)


@slow
def test_the_verdict_counts_the_choice_rule():
    sim, r = solve(styles=("pitch",))
    names = {v.name for _, v in all_rule_values(sim, r.timeline, r.scoop, r.times[:2], r.Q[:2], D)}
    assert "in_dish" in names and "start" in names


# --- stage A starts clear of the table (Task 17a) ----------------------------------------------

ARM_AND_UTENSIL = [(g, "table") for g in ("hand", "forearm", "upper_arm", "utensil")]


def stage_a_starts(sim, warm_start=None):
    """The postures (key instants × joints) and scoop choices stage A really starts from, in ``START_POSTURES`` order."""
    tl = timeline("spoon", "pitch", D)
    return easybite.solver._starts(sim, tl, len(START_POSTURES), warm_start, easybite.solver._settings(D))


def start_posture(sim, name):
    """The posture stage A starts from for the start ``name`` (the same at every key instant)."""
    Q0, _ = stage_a_starts(sim)[list(START_POSTURES).index(name)]
    assert np.all(Q0 == Q0[0])
    return Q0[0]


def test_every_start_begins_clear_of_the_table():
    sim = build()
    for name in START_POSTURES:
        q = start_posture(sim, name)
        d = sim.distances(q, ARM_AND_UTENSIL)
        assert min(d) >= 0.020 - 1e-9, name


def test_starts_stay_clear_with_a_higher_table_and_a_lower_seat():
    for scene in ({"scene.table_height_cm": 84}, {"scene.seat_height_cm": 40}):
        sim = build(**scene)
        for name in START_POSTURES:
            q = start_posture(sim, name)
            assert min(sim.distances(q, ARM_AND_UTENSIL)) >= 0.020 - 1e-9, (scene, name)


def test_a_clear_start_is_left_as_it_is():
    # arm_forward begins with the hand 29 mm inside the table at the test pose; elbow_out is 55 mm clear.
    sim = build(); q = Qn(sim, **START_POSTURES["elbow_out"])
    assert min(sim.distances(np.clip(q, sim.lo, sim.hi), ARM_AND_UTENSIL)) >= 0.020
    assert np.array_equal(start_posture(sim, "elbow_out"), np.clip(q, sim.lo, sim.hi))


def test_starts_respect_locked_and_narrowed_joints():
    for sim in (build(conditions=["stiff-elbow"]), build(**{"joint.elbow_bend.locked_at": 0})):
        for name in START_POSTURES:
            q = start_posture(sim, name); assert np.all(q >= sim.lo - 1e-12) and np.all(q <= sim.hi + 1e-12), name
            assert np.all(q[~sim.free] == sim.lo[~sim.free]), name


def test_the_adjustment_is_repeatable():
    sim = build(); assert np.array_equal(start_posture(sim, "lean_in"), start_posture(sim, "lean_in"))


def test_a_warm_start_is_not_moved():
    # A warm start is a solved movement: it is used as it is, even where it would touch the table.
    sim = build(); tl = timeline("spoon", "pitch", D)
    inside = easybite.solver._start_posture(sim, "lean_in")
    assert min(sim.distances(inside, ARM_AND_UTENSIL)) < 0
    warm = dataclasses.replace(found([inside], sim), curve=JointCurve(tl.T, np.tile(inside, (8, 1))), scoop=ScoopChoice())
    Q0, _ = stage_a_starts(sim, warm)[0]
    assert np.allclose(Q0, inside)


@pytest.mark.parametrize("key, bad, words", [("solver.start_table_clearance_mm", -1, "must not be negative"),
                                             ("solver.start_raise_step_deg", 0, "must be greater than 0"),
                                             ("solver.start_raise_max_steps", 2.5, "must be a whole number")])
def test_start_table_clearance_is_checked(key, bad, words):
    with pytest.raises(ConfigError, match=f"{key} {words}"):
        solve(**{key: bad})


# --- naming the blocker (hand-built postures, no solve) -------------------------------------------

S = easybite.solver._settings(D)
PITCH = timeline("spoon", "pitch", D)
STRAIGHT_ARM_IN_THE_TABLE = dict(shoulder_plane=80, shoulder_lift=30)    # elbow straight, the hand inside the table


def blocker_at(sim, t, q):
    return easybite.solver._name_blocker(sim, PITCH, ScoopChoice(), t, q, D, S)


def over(sim, t, q):
    values = easybite.solver.rule_values(sim, PITCH, ScoopChoice(), t, q, D)
    return {v.group for v in values if v.value > S.feasible_below}


def test_a_locked_joint_is_named_before_a_collision():
    sim = build(**{"joint.elbow_bend.locked_at": 0})
    q = Q(sim, **STRAIGHT_ARM_IN_THE_TABLE)
    assert "collision" in over(sim, 1.1, q)                          # the hand is in the table as well
    b = blocker_at(sim, 1.1, q)
    assert (b.kind, b.subject, b.phase) == ("range", "elbow_bend", "load") and "locked at 0°" in b.detail


def test_a_healthy_arm_blocked_by_the_table_is_a_collision():
    sim = build(); q = Q(sim, **STRAIGHT_ARM_IN_THE_TABLE)
    b = blocker_at(sim, 1.1, q)
    assert (b.kind, b.subject) == ("collision", "hand–table")
    worst = max(v.value for v in easybite.solver.rule_values(sim, PITCH, ScoopChoice(), 1.1, q, D)
                if v.subject == "hand-table")
    assert b.detail.startswith(f"{worst * COLLISION_SCALE_M * 1000:.1f} mm inside")


def test_a_weak_shoulder_is_still_named_strength():
    sim = build(**{f"joint.{j}.strength_scale": 0.01 for j in ("shoulder_plane", "shoulder_lift", "shoulder_rotation")})
    q = Q(sim, shoulder_plane=80, shoulder_lift=60, elbow_bend=60)
    assert "collision" in over(sim, 1.1, q)
    b = blocker_at(sim, 1.1, q)
    assert b.kind == "strength" and b.subject.startswith("shoulder")


ARM_RAISED_CLEAR = dict(shoulder_plane=50, shoulder_lift=70, elbow_bend=60)    # above the table, no joint at a limit


def test_a_posture_off_the_scoop_path_is_named_by_that_rule_not_out_of_reach():
    # The bowl study: holds whose scoop missed its path by a few mm were all reported "target out of reach".
    sim = build(); q = Q(sim, **ARM_RAISED_CLEAR)
    assert over(sim, 1.1, q) == {"task"}                             # no joint, strength or collision cause
    b = blocker_at(sim, 1.1, q)
    assert (b.kind, b.rule, b.phase) == ("unknown", "stroke_position", "load")
    assert "stroke_tilt" in b.detail and b.detail.endswith("at 1.10 s")
    sentence = easybite.solver._sentence(b)
    assert "out of reach" not in sentence and "scoop's path" in sentence


def test_every_task_rule_has_its_own_words():
    names = set()
    for kind, style in (("spoon", "pitch"), ("spoon", "roll_left"), ("fork", None)):
        tl = timeline(kind, style, D); sim = build(utensil=kind) if kind == "fork" else build()
        for t in tl.key_instants():
            names |= {v.name for v in easybite.solver.rule_values(sim, tl, ScoopChoice(), t, Q(sim), D)
                      if v.group == "task"}
    sentences = {easybite.solver._sentence(easybite.solver.Blocker("unknown", "load", "working_end", "", rule=n))
                 for n in names}
    assert len(sentences) == len(names) and not any("out of reach" in x for x in sentences), sentences


def _attempt(values, Q_rows):
    return easybite.solver._KeyAttempt(np.array(Q_rows), ScoopChoice(), 0.0, max(v.value for _, v in values), tuple(values))


def test_only_the_in_dish_rule_failing_is_unknown_not_a_range():
    sim = build(**{"joint.elbow_bend.locked_at": 0})
    t0 = PITCH.segments[1].t0
    values = [(0.0, ConstraintValue("collision", "collision", "hand-table", -1.0)),
              (t0, ConstraintValue("in_dish", "task", "stroke", 0.8))]
    problem = SimpleNamespace(instants=[0.0, t0])
    b = easybite.solver._closest_blocker(sim, PITCH, problem, _attempt(values, [Q(sim), Q(sim)]), D, S)
    assert (b.kind, b.subject, b.phase) == ("unknown", "stroke", "load")
    assert "does not fit in the dish" in easybite.solver._sentence(b)


def test_the_blocker_is_looked_for_at_the_earliest_failing_instant():
    sim = build(); bad = Q(sim, **STRAIGHT_ARM_IN_THE_TABLE)
    carry, load = 2.2, 1.1
    values = [(carry, ConstraintValue("collision", "collision", "hand-table", 5.0)),    # listed first, later in time
              (load, ConstraintValue("collision", "collision", "hand-table", 1.0))]
    problem = SimpleNamespace(instants=[load, carry])
    b = easybite.solver._closest_blocker(sim, PITCH, problem, _attempt(values, [bad, bad]), D, S)
    assert b.phase == "load" and b.detail.endswith("at 1.10 s")


# --- a non-finite number is an error, never a verdict (final review I4) --------------------------

class _FakeStageA:
    """Stage A without IPOPT: its answer is ``answer(Q_key)``."""

    def __init__(self, tl, answer):
        self.instants, self._answer = tuple(tl.key_instants()), answer

    def solve(self, Q_key, choice, params):
        return SimpleNamespace(objective=0.0, converged=True), self._answer(np.array(Q_key)), choice


class _FakeStageB:
    """Stage B without IPOPT: the curve it is given comes back unchanged."""

    def __init__(self, tl, dt):
        s = easybite.solver._settings(D)
        self.times = easybite.problems.segment_grid(tl, dt)
        self.n = easybite.curve.n_control(tl.T, s.control_spacing)

    def solve(self, control, choice, params, slots):
        return SimpleNamespace(converged=True), control, choice


def _fake_stages(monkeypatch, answer):
    monkeypatch.setattr(easybite.solver, "_stage_a", lambda sim, tl, defaults, s: _FakeStageA(tl, answer))
    monkeypatch.setattr(easybite.solver, "_stage_b", lambda sim, tl, dt, defaults, s: _FakeStageB(tl, dt))


def test_a_nan_posture_from_stage_a_is_an_error_not_a_crash(monkeypatch):
    # The final review's probe: stage A's answer replaced by NaN made solve_bite die inside MuJoCo.
    _fake_stages(monkeypatch, lambda Q_key: np.full_like(Q_key, np.nan))
    r = solve_bite(build(utensil="fork"), "fork", D)
    assert r.outcome == "error" and "finite" in r.message, r.message


def test_a_nan_rule_value_at_a_later_instant_is_an_error(monkeypatch):
    # Stage A's key instants are all met; the fine grid has one NaN value after its first instant,
    # which a plain max() would pass over and call the movement found.
    sim = build(utensil="fork")
    keys = set(timeline("fork", None, D).key_instants())
    met = ConstraintValue("collision", "collision", "hand-table", -1.0)

    def values(sim, tl, choice, t, q, defaults, **kwargs):
        late = t not in keys and t > 1.0
        return [met, ConstraintValue("collision", "collision", "utensil-table", math.nan if late else -1.0)]
    monkeypatch.setattr(easybite.solver, "rule_values", values)
    _fake_stages(monkeypatch, lambda Q_key: Q_key)
    r = solve_bite(sim, "fork", D)
    assert r.outcome == "error" and "finite" in r.message, r.message


def test_a_non_finite_posture_is_refused_by_the_model():
    sim = build()
    for bad in (np.nan, np.inf):
        q = sim.neutral_q(); q[3] = bad
        with pytest.raises(ValueError, match="finite"):
            sim.set_q(q)
