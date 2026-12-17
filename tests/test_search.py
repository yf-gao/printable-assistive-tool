import multiprocessing
import os
import re
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from conftest import TEST_POSE
from easybite.evaluate import RunConfig, as_dict, build, evaluate_pose
from easybite.pose import POSE_FIELDS, Pose, pose_matrix
from easybite.report import check_words
from easybite.scene import SceneSetup
from easybite.search import Robustness, SearchSettings, _round2_poses, check_pose_error, nondominated, sample_poses, \
    search, search_settings, thin
from easybite.threads import THREAD_VARIABLES
from easybite.values import ConfigError, load_defaults, with_overrides
from standins import CALL_LOG, FIRST_POSE, NEAR_LIMIT_S, crashing_evaluate, environment_evaluate, fake, \
    logging_evaluate, near_limit_evaluate, never_ready, nothing_found_evaluate, raising_evaluate, sleeping_evaluate, \
    spread_of_ten, stand_in_evaluate, stops_at_start

slow = pytest.mark.slow
D = load_defaults()
CFG = RunConfig()
SMALL = SearchSettings(n_round1=16, n_round2=8, shortlist=3, workers=2)
BOUNDS = np.array([D["search"][name].value for name in POSE_FIELDS], dtype=float)


def stand_in_search(cfg=CFG, settings=SMALL, evaluate=stand_in_evaluate, **kw):
    return search(cfg, settings, evaluate=evaluate, **kw)


def as_array(pose: Pose) -> np.ndarray:
    return np.array([getattr(pose, name) for name in POSE_FIELDS])


@pytest.fixture(autouse=True)
def no_worker_is_left_running():
    yield
    assert multiprocessing.active_children() == []


# --- settings -------------------------------------------------------------------------------------

def test_settings_come_from_the_defaults():
    s = search_settings(D)
    assert (s.n_round1, s.n_round2, s.shortlist, s.workers, s.timeout_s, s.start_timeout_s) == \
        (200, 100, 5, None, 900.0, 120.0)
    assert SearchSettings() == s
    assert search_settings(with_overrides(D, {"search.n_round1": 7})).n_round1 == 7
    assert SearchSettings(n_round1=16, n_round2=8, shortlist=3, workers=2).timeout_s == 900.0


@pytest.mark.parametrize("bad", [{"n_round1": 0}, {"n_round2": -1}, {"shortlist": 0}, {"workers": 0},
                                 {"timeout_s": 0.0}, {"timeout_s": float("nan")}, {"n_round1": 2.5},
                                 {"workers": True}, {"start_timeout_s": 0.0}])
def test_bad_settings_are_refused(bad):
    name = next(iter(bad))
    with pytest.raises(ConfigError, match=name):
        replace(SMALL, **bad)


def test_search_without_settings_uses_the_runs_defaults():
    cfg = RunConfig(overrides=(("search.n_round1", 4.0), ("search.n_round2", 2.0), ("search.shortlist", 1.0)))
    r = stand_in_search(cfg, None)
    assert r.tried == 6 and len(r.shortlist) <= 1


# --- sampling, nondominated, thinning --------------------------------------------------------------

def test_samples_are_repeatable_and_in_bounds():
    a = sample_poses(50, D)
    assert a == sample_poses(50, D)
    assert all(5 <= p.out_of_palm_mm <= 50 and -90 <= p.roll_deg <= 90 for p in a)
    assert all(np.all((BOUNDS[:, 0] <= as_array(p)) & (as_array(p) <= BOUNDS[:, 1])) for p in a)
    assert len(set(a)) == 50
    assert sample_poses(24, D)[:16] == sample_poses(16, D)
    assert sample_poses(16, D, seed=1) != sample_poses(16, D)


def test_no_searched_pose_points_the_utensil_back_toward_the_wrist():
    # The handle's direction in the palm frame is the first column; its x part is positive toward the fingers.
    back = Pose(1.8, 37.3, -22.6, -50.3, -28.5, 13.0)              # the owner checkpoint's pose B
    assert pose_matrix(back)[0, 0] < -0.5
    edge = fake(30, 3, pose=Pose(0, 15, 20, 0, 0, 0))              # round 2 moves this one either way
    for p in sample_poses(300, D) + _round2_poses([edge], 200, 100, D):
        assert pose_matrix(p)[0, 0] >= -1e-9


def test_nondominated_and_thin():
    rs = [fake(30, 3), fake(60, 1), fake(70, 5), fake(31, 3.1)]      # fake(shoulder, trunk), rest equal
    assert {id(r) for r in nondominated(rs)} == {id(rs[0]), id(rs[1])}
    assert len(thin(spread_of_ten, 5, D)) == 5 and thin(spread_of_ten, 5, D)[0] is min(spread_of_ten,
                                                                                       key=lambda r: r.score)
    assert thin(rs[:1], 5, D) == rs[:1]


def test_nondominated_keeps_only_feasible_results_and_their_order():
    rs = [fake(30, 3), fake(60, 1)]
    infeasible = replace(fake(10, 0), status="infeasible", worst=None, score=None, rula=None)
    assert nondominated([rs[1], infeasible, rs[0]]) == [rs[1], rs[0]]
    assert thin([infeasible], 5, D) == []


def test_thin_adds_the_pose_farthest_from_those_chosen():
    # Offsets count in 100 mm, angles in 90°: 90° of swing is as far as 100 mm of offset.
    near = fake(30, 3, pose=Pose(0, 15, 0, 0, 0, 0), score=1.0)
    by_offset = fake(30, 3, pose=Pose(99, 15, 0, 0, 0, 0), score=3.0)
    by_angle = fake(30, 3, pose=Pose(0, 15, 0, 91, 0, 0), score=2.0)
    assert thin([by_offset, near, by_angle], 2, D) == [near, by_angle]
    assert thin([by_offset, near, by_angle], 3, D) == [near, by_angle, by_offset]
    wide = with_overrides(D, {"search.thin_unit_deg": 180})
    assert thin([by_offset, near, by_angle], 2, wide) == [near, by_offset]


# --- the search, with a stand-in evaluator -----------------------------------------------------------

def test_search_end_to_end():
    r = stand_in_search(RunConfig(conditions=("wrist-fixed-straight",)), baseline=TEST_POSE)
    assert r.tried == 24 and sum(r.counts.values()) == 24 and r.baseline.pose == TEST_POSE
    assert 1 <= len(r.shortlist) <= 3 and all(p.status == "feasible" for p in r.shortlist)
    assert len(r.robustness) == len(r.shortlist) and r.robustness[0].n_tried == 12
    assert r.caveat == "24 poses were tried. A better pose outside those tried may exist."
    assert not r.cancelled and len(r.all_results) == 24
    assert r.counts == {s: sum(p.status == s for p in r.all_results)
                        for s in ("feasible", "infeasible", "rejected", "error")}
    assert r.counts["feasible"] > 0 and r.counts["infeasible"] > 0 and r.counts["rejected"] > 0
    front = nondominated(r.all_results)
    assert {p.pose for p in r.shortlist} <= {p.pose for p in front}
    assert r.shortlist[0].score == min(p.score for p in front)


def test_search_is_repeatable_and_independent_of_workers():
    a = stand_in_search(settings=replace(SMALL, workers=1))
    b = stand_in_search(settings=replace(SMALL, workers=3))
    assert [p.pose for p in a.shortlist] == [p.pose for p in b.shortlist]
    assert [p.score for p in a.all_results] == [p.score for p in b.all_results]
    assert [p.pose for p in a.all_results] == [p.pose for p in b.all_results]
    assert a.robustness == b.robustness


def test_no_feasible_pose_gives_an_empty_shortlist():
    r = stand_in_search(RunConfig(overrides=(("joint.elbow_bend.locked_at", 0.0),)),
                        evaluate=nothing_found_evaluate)
    assert r.shortlist == () and r.robustness == () and r.counts.get("feasible", 0) == 0 and r.counts["infeasible"] > 0


def test_round_two_perturbs_the_round_one_front():
    r = stand_in_search()
    round1, round2 = [p.pose for p in r.all_results[:16]], [p.pose for p in r.all_results[16:]]
    assert round1 == sample_poses(16, D) and len(round2) == 8
    assert all(np.all((BOUNDS[:, 0] <= as_array(p)) & (as_array(p) <= BOUNDS[:, 1])) for p in round2)
    assert not set(round2) & set(round1)
    front = nondominated(r.all_results[:16])
    sd = 0.1 * (BOUNDS[:, 1] - BOUNDS[:, 0])
    assert all(np.all(np.abs(as_array(p) - as_array(front[j % len(front)].pose)) <= 5 * sd)
               for j, p in enumerate(round2))

    nothing = stand_in_search(evaluate=nothing_found_evaluate)
    assert [p.pose for p in nothing.all_results] == sample_poses(24, D)


def test_screening_stops_at_the_first_failure_the_baseline_is_scored_in_full_and_no_pose_twice(
        monkeypatch, tmp_path):
    log = tmp_path / "calls.txt"
    monkeypatch.setenv(CALL_LOG, str(log))
    r = stand_in_search(baseline=TEST_POSE, evaluate=logging_evaluate)
    calls = log.read_text().splitlines()
    assert {p.reason for p in r.all_results} == {"stand-in, stop_at_first_failure=True"}
    assert r.baseline.reason == "stand-in, stop_at_first_failure=False"
    # The short list is the screening results themselves, not a second scoring.
    assert all(any(p is t for t in r.all_results) for p in r.shortlist) and r.shortlist
    assert len(calls) == len(set(calls)) == 24 + 1 + 12 * len(r.shortlist)
    assert calls.count(repr((TEST_POSE, False))) == 1
    assert sum(c.endswith(", False)") for c in calls) == 1
    for p in (*r.all_results, *r.shortlist):
        assert calls.count(repr((p.pose, True))) == 1


def test_each_worker_builds_one_model_and_runs_single_threaded(monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    r = stand_in_search(evaluate=environment_evaluate)
    reasons = [p.reason.split() for p in (*r.all_results, *r.shortlist)]
    models: dict[str, set[str]] = {}
    for pid, sim, thread_values in reasons:
        models.setdefault(pid, set()).add(sim)
        assert sim.startswith("sim=SimModel:")
        assert thread_values == "threads=" + ",".join("1" for _ in THREAD_VARIABLES)
    assert 1 <= len(models) <= 2 and all(len(s) == 1 for s in models.values())   # instant poses may all go to one
    assert not any(name in os.environ for name in THREAD_VARIABLES)


def test_progress_is_reported():
    seen = []
    r = stand_in_search(progress=seen.append)
    assert seen[-1].done == seen[-1].total and [s.done for s in seen] == sorted(s.done for s in seen)
    assert seen[-1].total == 24 + 12 * len(r.shortlist) and [s.done for s in seen] == list(range(1, len(seen) + 1))
    assert all(s.latest is not None for s in seen)


def test_cancel_returns_what_was_solved():
    ev = threading.Event()
    search_started = lambda s: ev.set() if s.done >= 3 else None      # noqa: E731
    r = stand_in_search(progress=search_started, cancel=ev)
    assert r.cancelled and 3 <= r.tried < 24 and r.caveat.endswith("cancelled before it finished.")
    assert r.caveat == f"{r.tried} poses were tried. A better pose outside those tried may exist. " \
                       f"The search was cancelled before it finished."
    assert len(r.robustness) == len(r.shortlist) and all(not rb.holds for rb in r.robustness)
    # Cancelled before the checks began: each is "not checked", never a failed check (final review I7).
    assert all(rb.n_tried == 0 and rb.n_expected == 12 for rb in r.robustness)
    assert {check_words(rb) for rb in r.robustness} <= {"not checked"}


def test_a_check_cut_short_says_how_far_it_got():
    ev = threading.Event()
    rounds = SMALL.n_round1 + SMALL.n_round2
    r = stand_in_search(progress=lambda s: ev.set() if s.done >= rounds + 3 else None, cancel=ev)
    assert r.cancelled and r.shortlist
    words = [check_words(rb) for rb in r.robustness]
    assert any(re.fullmatch(r"checked (\d+) of 12, cancelled", w) for w in words), words
    assert all(w == "not checked" or re.fullmatch(r"checked \d+ of 12, cancelled", w) or w.startswith(("held 12/12",
               "did not hold: ")) for w in words), words


def test_cancel_does_not_wait_for_running_poses():
    ev = threading.Event()
    started = time.monotonic()
    r = stand_in_search(evaluate=sleeping_evaluate, progress=lambda s: ev.set() if s.done >= 3 else None, cancel=ev)
    assert r.cancelled and FIRST_POSE not in {p.pose for p in r.all_results}
    assert time.monotonic() - started < 20


def test_a_pose_that_times_out_is_an_error():
    started = time.monotonic()
    r = stand_in_search(settings=replace(SMALL, timeout_s=1.0), evaluate=sleeping_evaluate)
    assert r.counts.get("error", 0) > 0 and r.counts.get("infeasible", 0) == 0
    timed_out = [p for p in r.all_results if p.status == "error"]
    assert [p.pose for p in timed_out] == [FIRST_POSE] and timed_out[0].reason == "Error: timed out after 1 s"
    assert r.tried == 24 and r.counts["feasible"] == 23           # the other poses all finished
    assert time.monotonic() - started < 30                        # the sleeping worker was stopped, not waited for


def test_a_worker_that_stops_or_raises_gives_an_error():
    stopped = stand_in_search(evaluate=crashing_evaluate)
    raised = stand_in_search(evaluate=raising_evaluate)
    for r in (stopped, raised):
        assert r.tried == 24 and r.counts["error"] == 1 and r.counts["feasible"] == 23
        assert next(p for p in r.all_results if p.status == "error").pose == FIRST_POSE
    assert next(p for p in stopped.all_results if p.status == "error").reason.startswith(
        "Error: the worker process stopped")
    assert next(p for p in raised.all_results if p.status == "error").reason == \
        "Error: RuntimeError: a hand-built failure"


def test_a_result_that_arrives_during_a_slow_progress_callback_is_not_a_timeout():
    # FIRST_POSE takes NEAR_LIMIT_S (0.5 s) of a 2 s limit, so a loaded machine has 1.5 s to spare (deferred
    # [192]: it had 0.2 s). While it runs, the other worker's results come in and each slow callback runs past
    # the limit, after FIRST_POSE's result has reached the pipe.
    def slow(s):
        if s.done < 4:
            time.sleep(LIMIT_S + 0.2)

    LIMIT_S = 2.0
    assert LIMIT_S - NEAR_LIMIT_S >= 1.5
    r = stand_in_search(settings=replace(SMALL, timeout_s=LIMIT_S), evaluate=near_limit_evaluate, progress=slow)
    assert r.counts["error"] == 0 and r.counts["feasible"] == 24
    assert next(p for p in r.all_results if p.pose == FIRST_POSE).status == "feasible"


def test_a_worker_that_never_gets_ready_stops_the_search_naming_both_causes(monkeypatch):
    monkeypatch.setattr("easybite.search._worker_main", never_ready)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match=r"not ready within 1 s: either the model could not be built, "
                                           r"or the program .* starts again inside each worker .*__main__"):
        stand_in_search(settings=replace(SMALL, start_timeout_s=1.0))
    assert time.monotonic() - started < 15


def test_a_worker_that_stops_at_start_names_both_causes(monkeypatch):
    monkeypatch.setattr("easybite.search._worker_main", stops_at_start)
    with pytest.raises(RuntimeError, match=r"stopped before it was ready \(exit code 1\): either the model "
                                           r"could not be built, or the program .*__main__"):
        stand_in_search()


def test_searches_in_two_threads_leave_the_environment_as_it_was(monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")         # a user's own value comes back after the search
    results = []
    threads = [threading.Thread(target=lambda: results.append(stand_in_search(settings=replace(SMALL, workers=3))))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 2 and results[0].all_results == results[1].all_results
    assert os.environ["OPENBLAS_NUM_THREADS"] == "8"
    assert not any(name in os.environ for name in THREAD_VARIABLES if name != "OPENBLAS_NUM_THREADS")


def test_a_configuration_mistake_is_raised_before_any_pose_is_tried():
    with pytest.raises(ConfigError, match="nope"):
        stand_in_search(RunConfig(conditions=("nope",)))
    with pytest.raises(ConfigError, match=r"search\.roll_deg: the lowest value must be below the highest"):
        stand_in_search(RunConfig(overrides=(("search.roll_deg", (90.0, -90.0)),)))


@pytest.mark.parametrize("key, bad", [("search.shift_mm", 0), ("search.shift_deg", -5), ("search.round2_spread", 0),
                                      ("search.thin_unit_mm", 0), ("search.thin_unit_deg", -90),
                                      ("search.hand_overlap_mm", -1), ("search.n_round2", 2.5)])
def test_every_search_number_is_checked_before_any_pose_is_scored(monkeypatch, tmp_path, key, bad):
    # Final review I5: shift_mm was read only after rounds 1 and 2, round2_spread after round 1.
    log = tmp_path / "calls.txt"
    monkeypatch.setenv(CALL_LOG, str(log))
    with pytest.raises(ConfigError, match=key.replace(".", r"\.")):
        stand_in_search(RunConfig(overrides=((key, bad),)), evaluate=logging_evaluate)
    assert not log.exists()


def test_a_model_that_cannot_be_built_in_a_worker_raises_its_configuration_error():
    seen = []
    with pytest.raises(ConfigError, match=r"description file .*utensil\.toml not found"):
        stand_in_search(RunConfig(utensil="/no/such/utensil.stl"), progress=seen.append)
    assert seen == []


def test_a_failing_progress_callback_leaves_no_worker_running():
    def fail(s):
        raise KeyError("from the callback")

    with pytest.raises(KeyError):
        stand_in_search(progress=fail)


def test_pose_error_check_shifts_each_number_both_ways():
    rb = check_pose_error(RunConfig(), TEST_POSE, D, settings=SMALL, evaluate=stand_in_evaluate)
    assert rb.n_tried == 12 and rb.holds == (rb.n_feasible == 12)
    # TEST_POSE = (0, 15, 20, 20, 0, 0): the worst shoulder is at toward_fingers +5, the worst trunk at -5
    # (or tilt ±5); a swing of 25° gives a lower shoulder than toward_fingers +5.
    assert rb.holds and rb.worst.shoulder_lift_deg == pytest.approx(50 + 0.3 * 5 + 0.1 * 20)
    assert rb.worst.trunk_lean_deg == pytest.approx(10 + 0.05 * 5)
    # Out of the palm 12 - 5 = 7 mm is rejected, a roll of 28 + 5 = 33° is infeasible.
    edge = check_pose_error(RunConfig(), Pose(0, 12, 20, 20, 0, 28), D, settings=SMALL, evaluate=stand_in_evaluate)
    assert edge == Robustness(holds=False, n_feasible=10, n_tried=12, n_expected=12, worst=edge.worst)
    assert edge.worst is not None


# --- one real search ---------------------------------------------------------------------------------

@slow
def test_a_small_real_search_runs():
    cfg = RunConfig(scene=SceneSetup(radius_cm=0))
    r = search(cfg, SearchSettings(n_round1=4, n_round2=2, shortlist=1, workers=6), baseline=TEST_POSE)
    assert r.tried == 6 and sum(r.counts.values()) == 6 and r.counts.get("error", 0) == 0
    assert all(p.status != "error" for p in (*r.all_results, *r.shortlist, r.baseline))
    assert r.baseline.pose == TEST_POSE
    assert all(p.status == "feasible" for p in r.shortlist) and len(r.robustness) == len(r.shortlist)
    assert r.caveat == "6 poses were tried. A better pose outside those tried may exist."


@slow
def test_a_reused_model_gives_the_same_result_as_a_fresh_one():
    # The search relies on this: a worker scores many poses on one model, and which poses a worker gets
    # depends on the number of workers.
    cfg = RunConfig(utensil="fork", scene=SceneSetup(radius_cm=0))
    a, b = TEST_POSE, Pose(0, 20, 20, 25, -5, 5)
    fresh = evaluate_pose(cfg, b, build(cfg))
    reused = build(cfg)
    first = evaluate_pose(cfg, a, reused)
    again = evaluate_pose(cfg, b, reused)
    assert len(first.points) == 1 and len(fresh.points) == 1      # both solved for real, not rejected
    assert as_dict(again) == as_dict(fresh)
