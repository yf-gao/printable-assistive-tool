import math
from dataclasses import replace

import numpy as np
import pytest

import easybite.evaluate
from conftest import TEST_POSE, StandInSolver
from easybite.condition import JOINTS, load_condition
from easybite.evaluate import RunConfig, as_dict, build, config_from_dict, config_to_dict, evaluate_pose, \
    run_settings
from easybite.person import Person
from easybite.pose import Pose
from easybite.scene import SceneSetup, dish_points
from easybite.solver import Blocker
from easybite.values import ConfigError, load_defaults, with_overrides

slow = pytest.mark.slow
THROUGH_THE_PALM = Pose(0, -15, 0, 0, 0, 0)


def boom(*args, **kwargs):
    raise RuntimeError("boom")


@pytest.fixture
def stand_in(monkeypatch):
    solver = StandInSolver()
    monkeypatch.setattr("easybite.evaluate.solve_bite", solver)
    return solver


def failing_on_call(n, inner):
    """A solve_bite stand-in whose n-th call reports "not found"; every other call goes to ``inner``."""
    calls = []

    def stand_in(sim, kind, defaults, **kw):
        calls.append(1)
        r = inner(sim, kind, defaults, **kw)
        if len(calls) != n:
            return r
        return replace(r, outcome="not_found", curve=None, times=None, Q=None, torques=None, palm_wrenches=None,
                       cost=None, scoop_style=None, blocker=Blocker("range", "carry", "elbow_bend", ""),
                       message="No movement found: test.")
    return stand_in


# --- with the stand-in solver ---------------------------------------------------------------------

def test_seven_points_per_dish(stand_in):
    r = evaluate_pose(RunConfig(), TEST_POSE)
    assert r.status == "feasible" and len(r.points) == 7 and r.points[0].sideways_m == pytest.approx(0.05)


def test_both_dishes(stand_in):
    r = evaluate_pose(RunConfig(scene=SceneSetup(dishes=("plate", "bowl"))), TEST_POSE)
    assert [p.dish for p in r.points] == ["plate"] * 7 + ["bowl"] * 7


def test_worst_is_worst_over_points(stand_in):
    r = evaluate_pose(RunConfig(), TEST_POSE)
    assert r.worst.shoulder_lift_deg == max(p.measures.headline.shoulder_lift_deg for p in r.points)
    assert r.worst.margin_deg == min(p.measures.headline.margin_deg for p in r.points)
    assert r.score == max(p.measures.score for p in r.points)
    assert r.rula == max(p.measures.rula for p in r.points)
    assert len({p.measures.headline.shoulder_lift_deg for p in r.points}) > 1      # the points differ


def test_one_failed_point_makes_the_pose_infeasible(monkeypatch):
    monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(3, StandInSolver()))
    r = evaluate_pose(RunConfig(), TEST_POSE)
    assert r.status == "infeasible" and r.worst is None and r.score is None and len(r.points) == 7
    assert "plate" in r.reason and "No movement found" in r.reason
    assert r.reason == "No movement found: test, with the plate 22.5 cm from the table edge and 9.3 cm sideways."
    assert r.rula is None and r.points[2].measures is None


def test_stop_at_first_failure(monkeypatch):
    monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(3, StandInSolver()))
    assert len(evaluate_pose(RunConfig(), TEST_POSE, stop_at_first_failure=True).points) == 3


def test_an_error_point_makes_the_pose_an_error(monkeypatch):
    def erroring(sim, kind, defaults, **kw):
        r = StandInSolver()(sim, kind, defaults, **kw)
        return replace(r, outcome="error", Q=None, torques=None, cost=None, message="The solver failed: boom.")
    monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(2, StandInSolver()))
    assert evaluate_pose(RunConfig(), TEST_POSE).status == "infeasible"
    monkeypatch.setattr("easybite.evaluate.solve_bite", erroring)
    r = evaluate_pose(RunConfig(), TEST_POSE)
    assert r.status == "error" and r.worst is None and "The solver failed" in r.reason


def test_rejected_pose_solves_nothing(stand_in):
    r = evaluate_pose(RunConfig(), THROUGH_THE_PALM)
    assert r.status == "rejected" and r.points == () and "passes through the hand" in r.reason
    assert stand_in.calls == []


def test_check_hand_off(stand_in):
    assert evaluate_pose(RunConfig(check_hand=False), THROUGH_THE_PALM).status != "rejected"


def test_the_overlap_allowed_is_a_default(stand_in):
    assert load_defaults()["search"]["hand_overlap_mm"].value == 2
    loose = RunConfig(overrides=(("search.hand_overlap_mm", 20.0),))
    assert evaluate_pose(loose, THROUGH_THE_PALM).status == "feasible"        # about 14 mm through the palm


def test_repeatable(stand_in):
    assert as_dict(evaluate_pose(RunConfig(), TEST_POSE)) == as_dict(evaluate_pose(RunConfig(), TEST_POSE))


def test_as_dict_is_plain_data(stand_in):
    d = as_dict(evaluate_pose(RunConfig(), TEST_POSE))
    point = d["points"][0]
    assert d["status"] == "feasible" and d["pose"]["out_of_palm_mm"] == 15
    assert point["dish"] == "plate" and isinstance(point["bite"]["Q"][0][0], float)
    assert len(point["bite"]["Q"][0]) == len(JOINTS) and point["measures"]["headline"]["margin_joint"]

    def walk(x):
        if isinstance(x, dict):
            assert all(isinstance(k, str) for k in x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        else:
            assert x is None or type(x) in (str, int, float, bool), type(x)
    walk(d)


def test_ring_points_are_warm_started_from_the_centre(stand_in):
    evaluate_pose(RunConfig(scene=SceneSetup(dishes=("plate", "bowl"))), TEST_POSE)
    calls, results = stand_in.calls, stand_in.results
    assert len(calls) == 14
    for first in (0, 7):
        assert calls[first]["warm_start"] is None
        assert all(c["warm_start"] is results[first] for c in calls[first + 1:first + 7])


def test_points_are_solved_in_dish_points_order(stand_in):
    scene = SceneSetup(dishes=("bowl", "plate"), from_edge_cm=25, sideways_cm=-3, radius_cm=4)
    evaluate_pose(RunConfig(scene=scene), TEST_POSE)
    expected = [(dish, *p) for dish in ("bowl", "plate") for p in dish_points(scene, load_defaults())]
    seen = [(c["dish"], c["from_edge_m"], c["sideways_m"]) for c in stand_in.calls]
    assert [d for d, _, _ in seen] == [d for d, _, _ in expected]
    assert np.allclose([s[1:] for s in seen], [e[1:] for e in expected], atol=1e-12)


def test_the_solver_gets_the_run_settings(stand_in):
    cfg = RunConfig(n_starts=2, scoop_styles=("roll",))
    r = evaluate_pose(cfg, TEST_POSE)
    assert {(c["kind"], c["styles"], c["n_starts"]) for c in stand_in.calls} == {("spoon", ("roll",), 2)}
    assert r.scoops_used == ("pitch",)                    # the stand-in always scoops with a pitch


def dish_state(sim):
    return sim.active_dish, {kind: tuple(sim.model.body_pos[sim.model.body(kind).id]) for kind in ("plate", "bowl")}


TWO_DISHES = RunConfig(scene=SceneSetup(dishes=("bowl", "plate"), from_edge_cm=22, sideways_cm=3, radius_cm=4))


def test_a_given_model_is_used_and_its_dish_put_back(stand_in):
    sim = build(TWO_DISHES)
    built = dish_state(sim)
    assert built[0] == "bowl"
    r = evaluate_pose(TWO_DISHES, TEST_POSE, sim)
    assert r.status == "feasible" and len(r.points) == 14 and sim.pose == TEST_POSE
    assert {c["dish"] for c in stand_in.calls} == {"bowl", "plate"}       # both dishes were moved about
    assert dish_state(sim) == built


def test_the_dish_is_put_back_on_a_rejected_pose(stand_in):
    sim = build(TWO_DISHES)
    built = dish_state(sim)
    sim.set_dish("plate", 0.30, -0.1)                     # left elsewhere by something earlier
    assert evaluate_pose(TWO_DISHES, THROUGH_THE_PALM, sim).status == "rejected"
    assert dish_state(sim) == built


def test_the_dish_is_put_back_after_stopping_early(monkeypatch):
    monkeypatch.setattr("easybite.evaluate.solve_bite", failing_on_call(9, StandInSolver()))   # the plate's 2nd point
    sim = build(TWO_DISHES)
    built = dish_state(sim)
    r = evaluate_pose(TWO_DISHES, TEST_POSE, sim, stop_at_first_failure=True)
    assert len(r.points) == 9 and r.points[-1].dish == "plate" and dish_state(sim) == built


def test_no_scoop_style_is_refused(stand_in):
    with pytest.raises(ConfigError, match="at least one scoop style"):
        evaluate_pose(RunConfig(scoop_styles=()), TEST_POSE)


def test_overrides_reach_their_destination(stand_in):
    joint = build(RunConfig(overrides=(("joint.elbow_bend.range_max", 100.0),)))
    assert joint.hi[JOINTS.index("elbow_bend")] == pytest.approx(math.radians(100))
    assert build(RunConfig(overrides=(("hand_posture", "flat"),))).settings.hand_posture == "flat"

    cfg = RunConfig(overrides=(("bite.food_mass_g", 400.0), ("cost.balance_effort", 3.0),
                               ("solver.ipopt_max_iter", 50.0), ("scene.ring_points", 3.0)))
    r = evaluate_pose(cfg, TEST_POSE)
    assert len(r.points) == 4
    given = stand_in.calls[0]["defaults"]
    assert given["bite"]["food_mass_g"].value == 400 and given["cost"]["balance_effort"].value == 3
    assert given["solver"]["ipopt_max_iter"].value == 50

    plain = evaluate_pose(RunConfig(), TEST_POSE).rula
    snapped = evaluate_pose(RunConfig(overrides=(("rula.neutral_deg", 90.0),)), TEST_POSE).rula
    assert snapped != plain


def test_scene_setup_fields_are_not_overrides():
    with pytest.raises(ConfigError, match="scene setup"):
        build(RunConfig(overrides=(("scene.table_height_cm", 80.0),)))


def test_holder_settings_are_not_run_overrides():
    # A holder setting never changes a run: it goes to ``easybite holder`` or the interface's Holder group.
    cfg = RunConfig(overrides=(("holder.wall_mm", 3.0),))
    with pytest.raises(ConfigError, match=r"holder\.wall_mm.*easybite holder.*Holder group"):
        easybite.evaluate.run_defaults(cfg)
    with pytest.raises(ConfigError, match="holder.wall_mm"):
        build(cfg)


def test_an_override_given_twice_is_refused():
    with pytest.raises(ConfigError, match="twice"):
        build(RunConfig(overrides=(("bite.food_mass_g", 10.0), ("bite.food_mass_g", 20.0))))


def test_build_follows_the_config():
    sim = build(RunConfig(person=Person(height_cm=160), conditions=("stiff-elbow",), utensil="fork",
                          scene=SceneSetup(table_height_cm=70)))
    assert sim.utensil.kind == "fork" and sim.settings.condition_names == (load_condition("stiff-elbow").name,)
    assert sim.setup.table_height_cm == 70 and sim.dims.upper_arm < build(RunConfig()).dims.upper_arm


def test_run_settings_follow_the_config():
    cfg = RunConfig(conditions=("weak-shoulder",), overrides=(("joint.elbow_bend.range_max", 120.0),))
    s = run_settings(cfg)
    assert s.strength_reduced and s.condition_names == ("Weak shoulder",)
    assert s.joints["elbow_bend"].sources["range_max"] == "user"
    assert math.degrees(s.joints["elbow_bend"].hi) == pytest.approx(120.0)


def test_config_round_trip():
    c = RunConfig(conditions=("stiff-elbow",), overrides=(("joint.elbow_bend.range_max", 100.0),))
    assert config_from_dict(config_to_dict(c)) == c
    full = RunConfig(person=Person(160, 50, "right"), conditions=("healthy", "weak-shoulder"),
                     overrides=(("bite.food_mass_g", 20.0), ("hand_posture", "flat")), utensil="fork",
                     scene=SceneSetup(dishes=("bowl", "plate"), radius_cm=0), n_starts=2, check_hand=False,
                     scoop_styles=("roll",))
    assert config_from_dict(config_to_dict(full)) == full
    assert config_to_dict(full)["utensil"] == "fork" and config_to_dict(full)["overrides"]["hand_posture"] == "flat"


def test_a_saved_level_1_config_is_unchanged():
    assert "no_dish" not in config_to_dict(RunConfig())["scene"]
    assert config_to_dict(RunConfig())["scene"] == {"dishes": ["plate"], "from_edge_cm": 20.0, "sideways_cm": 5.0,
                                                    "radius_cm": 5.0, "seat_height_cm": 45.0,
                                                    "table_height_cm": 74.0, "edge_distance_cm": 10.0}
    cfg = RunConfig(scene=SceneSetup(no_dish=True))
    assert config_to_dict(cfg)["scene"]["no_dish"] is True
    assert config_from_dict(config_to_dict(cfg)) == cfg


def test_config_from_dict_fills_defaults_and_refuses_unknown_keys():
    assert config_from_dict({}) == RunConfig()
    with pytest.raises(ConfigError, match="colour"):
        config_from_dict({"colour": "red"})
    with pytest.raises(ConfigError, match="scene"):
        config_from_dict({"scene": {"height": 3}})


# --- with the real solver -------------------------------------------------------------------------

_real: dict = {}


@pytest.fixture(scope="module")
def real():
    """``evaluate_pose(cfg, TEST_POSE)`` with the real solver, each distinct config solved once per test run."""
    def evaluate(cfg):
        if cfg not in _real:
            _real[cfg] = evaluate_pose(cfg, TEST_POSE)
        return _real[cfg]
    return evaluate


CENTRE = RunConfig(scene=SceneSetup(radius_cm=0))


@slow
def test_scoops_used_and_restriction(real):
    r = real(CENTRE)
    assert r.scoops_used in {("pitch",), ("roll",)}
    only = real(replace(CENTRE, scoop_styles=("roll",)))
    assert only.scoops_used in {("roll",), ()} and (only.status != "feasible" or only.score >= r.score - 1e-6)
    with pytest.raises(ConfigError, match="at least one scoop style"):
        evaluate_pose(RunConfig(scoop_styles=()), TEST_POSE)


@slow
def test_bite_and_cost_values_can_be_overridden(real):
    heavy = real(replace(CENTRE, overrides=(("bite.food_mass_g", 400.0),)))
    light = real(CENTRE)
    assert heavy.status != "feasible" or heavy.worst.effort_share > light.worst.effort_share


@slow
def test_a_real_ring_is_solved_and_consistent(real):
    cfg = RunConfig(overrides=(("scene.ring_points", 1.0),))          # the fewest ring points: one
    r = real(cfg)
    points = dish_points(cfg.scene, with_overrides(load_defaults(), {"scene.ring_points": 1.0}))
    assert len(r.points) == len(points) == 2
    assert [(p.from_edge_m, p.sideways_m) for p in r.points] == points
    outcomes = [p.bite.outcome for p in r.points]
    assert set(outcomes) <= {"found", "not_found"}, [p.bite.message for p in r.points]
    assert (r.status == "feasible") == (outcomes == ["found", "found"])
    if r.status == "feasible":
        assert r.worst.shoulder_lift_deg == max(p.measures.headline.shoulder_lift_deg for p in r.points)
        assert r.worst.margin_deg == min(p.measures.headline.margin_deg for p in r.points)
        assert r.score == max(p.measures.score for p in r.points)
        assert r.rula == max(p.measures.rula for p in r.points)
    else:
        first = next(p for p in r.points if p.bite.outcome != "found")
        assert r.worst is None and r.reason.startswith(first.bite.message.rstrip(". ") + ", with the plate ")


def test_error_is_kept_apart(monkeypatch):
    monkeypatch.setattr("easybite.solver.rule_values", boom)
    r = evaluate_pose(CENTRE, TEST_POSE)
    assert r.status == "error" and "boom" in r.reason
