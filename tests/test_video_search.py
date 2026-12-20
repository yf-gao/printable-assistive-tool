"""The video search: many poses along a recorded movement, screened, refined, judged and thinned to a short list."""

from __future__ import annotations

import itertools
import threading

import numpy as np
import pytest

from easybite.pose import pose_matrix
from easybite.values import load_defaults
from easybite.video.optimize import prepare
from easybite.video.run import tracked_config
from easybite.video.search import NOTHING_CLEARS_THE_HAND, _cut, search
from easybite.video.track import make_track
from video_standins import KNOWN_POSE, standard_raw


@pytest.fixture(scope="module")
def synthetic_track():
    """The standard synthetic clip's track at 170 cm, right arm, made once for this module."""
    return make_track(standard_raw(), 170.0, "right", load_defaults())


@pytest.fixture(scope="module")
def prepared(synthetic_track):
    return prepare(synthetic_track, tracked_config(synthetic_track))


@pytest.fixture(scope="module")
def searched(prepared):
    """One search of the synthetic track, with every progress call it made."""
    calls = []
    out = search(prepared, progress=lambda done, total, words: calls.append((done, total, words)))
    return out, calls


@pytest.fixture
def prepared_fist(prepared, monkeypatch):
    """The same track on a hand that every utensil passes 50 mm into, wherever it is held."""
    monkeypatch.setattr(prepared.sim, "hand_clearance", lambda: -0.050)
    return prepared


def test_the_search_finds_the_known_working_end(prepared, searched):
    out, _ = searched
    best = out.shortlist[0]
    assert best.status == "feasible" and best.change.max_deg < 1.0
    wp = lambda p: pose_matrix(p)[:3, :3] @ prepared.sim.utensil.working_point + pose_matrix(p)[:3, 3]
    assert np.linalg.norm(wp(best.pose) - wp(KNOWN_POSE)) < 0.005
    assert 1 <= len(out.shortlist) <= 5 and all(r.status != "rejected" for r in out.shortlist)


def test_two_searches_are_identical(prepared, searched):
    a, b = searched[0], search(prepared)
    assert [r.pose for r in a.shortlist] == [r.pose for r in b.shortlist]


def test_the_baseline_is_scored_beside_the_list(prepared):
    assert search(prepared, baseline=KNOWN_POSE).baseline.status == "feasible"


def test_nothing_clears_a_fist(prepared_fist):
    out = search(prepared_fist)
    assert out.shortlist == () and out.message == NOTHING_CLEARS_THE_HAND


@pytest.fixture
def prepared_hand_after_screen(prepared, monkeypatch):
    """The same track on a hand that every screened pose clears and every later pose passes 50 mm into.

    The screen asks ``hand_clearance`` once for each of the ``n_hand_screen`` cheapest poses; every later call
    (the refinement and the full judgement) answers an overlap, so every refined pose is rejected.
    """
    calls = itertools.count()
    screened = int(prepared.defaults["video"]["n_hand_screen"].value)
    monkeypatch.setattr(prepared.sim, "hand_clearance", lambda: 0.010 if next(calls) < screened else -0.050)
    return prepared


def test_every_refined_pose_through_the_hand_says_so(prepared_hand_after_screen):
    out = search(prepared_hand_after_screen)
    assert out.n_hand_rejected == 0
    assert out.shortlist == () and out.message == NOTHING_CLEARS_THE_HAND


def test_a_cancelled_search_returns_none(prepared):
    stop = threading.Event()
    stop.set()
    assert search(prepared, cancel=stop) is None


def test_the_short_list_is_best_first(searched):
    order = {"feasible": 0, "needs_adjustment": 1, "infeasible": 2}
    keys = [(order[r.status], r.change.rms_deg, r.cost) for r in searched[0].shortlist]
    assert keys == sorted(keys)


def test_the_cut_never_lets_a_worse_status_displace_a_better_one():
    rows = np.array([[d, 0, 0, 0, 0, 0] for d in (0, 1, 2, 3, 4, 5, 30)], dtype=float)
    statuses = ["feasible"] * 6 + ["infeasible"]
    chosen = _cut(rows, statuses, 5, np.ones(6))
    assert len(chosen) == 5 and 6 not in chosen and chosen == sorted(chosen)


def test_the_cut_fills_the_free_places_from_the_next_statuses_in_order():
    rows = np.array([[d, 0, 0, 0, 0, 0] for d in (0, 1, 10, 11, 50, 20, 40)], dtype=float)
    statuses = ["feasible", "feasible", "needs_adjustment", "needs_adjustment", "infeasible", "infeasible",
                "infeasible"]
    assert _cut(rows, statuses, 5, np.ones(6)) == [0, 1, 2, 3, 4]   # the infeasible row farthest from those chosen
    assert _cut(rows, statuses, 3, np.ones(6)) == [0, 1, 3]         # the farther needs_adjustment row


def test_progress_after_the_sweep_the_screen_and_each_refinement(prepared, searched):
    out, calls = searched
    n_starts = int(prepared.defaults["video"]["n_refine_starts"].value)
    assert out.n_sampled == int(prepared.defaults["video"]["n_sobol"].value) and out.message == ""
    assert [done for done, _, _ in calls] == list(range(1, len(calls) + 1))
    assert 3 <= len(calls) <= 2 + n_starts and calls[-1][0] == calls[-1][1]
    assert all(isinstance(words, str) and words for _, _, words in calls)
