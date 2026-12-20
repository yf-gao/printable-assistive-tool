"""The video search: many utensil poses tried along one recorded movement, and a short list of the best.

Spec 5.8, stage 1 steps 2 to 5. The recorded movement stays fixed; only the
pose changes. A pose is the six numbers of ``POSE_FIELDS``, millimetres and
degrees; distances are measured in metres by MuJoCo and compared in
millimetres, as the settings' names say.

1. **Sweep.** ``[video] n_sobol`` poses from level 1's ``sample_poses`` (a
   scrambled Sobol sequence over the ``[search]`` bounds, ``ROUND1_SEED``),
   each given stage 1's cost (``optimize.path_cost``) and sorted by it.
2. **Hand screen.** The ``n_hand_screen`` cheapest are tested with
   ``SimModel.hand_clearance``; a pose whose utensil passes into the hand by
   more than ``[search] hand_overlap_mm`` is dropped (the rule ``score_pose``
   rejects by). Without ``cfg.check_hand`` every screened pose passes. When
   none passes, the short list is empty and the message is
   ``NOTHING_CLEARS_THE_HAND``: nothing is refined.
3. **Starts.** The poses that pass are thinned to ``n_refine_starts`` by
   level 1's thinning rule: the cheapest first, then again and again the
   pose farthest from those chosen, offsets in ``[search] thin_unit_mm`` and
   angles in ``thin_unit_deg``; ties go to the cheaper.
4. **Refinement.** Each start is refined by Powell's method
   (``[video.cost] refine_max_iterations``, ``refine_ftol``, ``refine_xtol``)
   on stage 1's cost of the pose clipped to the bounds, plus
   ``hand_weight·(max(0, hand_target_mm − hand clearance)/hand_target_mm)²``
   (with ``cfg.check_hand``), plus ``body_weight·((body_target_mm − d)/body_scale_mm)²``
   for every exact utensil-to-trunk, -table and -head distance ``d`` under
   ``body_target_mm`` at ``[video] collision_sample_frames`` evenly spaced
   instants and the load and mouth instants (the head only where
   ``optimize.head_counts`` says it counts for that pose), plus
   ``bounds_weight·`` the squared fraction of each bound's width by which the
   pose leaves it. The refined pose is clipped to the bounds.
5. **Short list.** Refined poses within ``merge_distance`` of each other, in
   thinning units, are one (the lower refined cost is kept); each that is
   left is judged by ``score_pose``; a rejected pose is dropped (when every
   one is, the list is empty and the message is again
   ``NOTHING_CLEARS_THE_HAND``, the only way the list can be empty); the rest are
   sorted by status (feasible, needs adjustment, infeasible), then by stage
   2's RMS change, then by stage 1's cost, and cut to ``[search] shortlist``
   one status at a time (``_cut``): each status fills the places still free,
   its best pose first if nothing is chosen yet, then again and again its
   pose farthest from every pose already chosen, of this status or a better
   one. A worse status never takes a place while a better one has a pose
   left. The short list is best first: by status, then by rank.

``progress(done, total, words)`` is called after the sweep, after the hand
screen and after each refinement; ``cancel`` is looked at at the same points
and a cancelled search returns ``None``. Everything runs in this thread, in
a fixed order, so the same prepared track gives the same short list.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from easybite.pose import Pose
from easybite.search import _bounds, _per_field, _pose, _vector, sample_poses
from easybite.values import ConfigError, number
from easybite.video.optimize import (BODY_PAIRS, HEAD_PAIR, Prepared, TrackedPoseResult, head_counts, path_cost,
                                     score_pose)

NOTHING_CLEARS_THE_HAND = ("Every pose tried passes through the hand. If the fingers were wrapped round a utensil "
                           "in the clip, try the default hand posture (--hand-posture default).")
_MM_PER_M = 1000.0
_STATUS_ORDER = {"feasible": 0, "needs_adjustment": 1, "infeasible": 2}


@dataclass(frozen=True, eq=False)
class TrackedSearchResult:
    shortlist: tuple[TrackedPoseResult, ...]      # best first; never a rejected pose
    baseline: TrackedPoseResult | None
    n_sampled: int
    n_hand_rejected: int                           # of the screened poses
    message: str                                   # "" or NOTHING_CLEARS_THE_HAND


@dataclass(frozen=True, eq=False)
class _Settings:
    n_sobol: int
    n_hand_screen: int
    n_refine_starts: int
    collision_sample_frames: int
    shortlist: int
    hand_overlap_mm: float
    hand_weight: float
    hand_target_mm: float
    body_weight: float
    body_target_mm: float
    body_scale_mm: float
    bounds_weight: float
    max_iterations: int
    ftol: float
    xtol: float
    merge_distance: float
    bounds: np.ndarray             # (6, 2): lowest, highest
    units: np.ndarray              # (6,): the thinning unit of each pose number


def _whole(defaults: dict, table: str, key: str) -> int:
    value = number(defaults, table, key, least="positive")
    if not value.is_integer():
        raise ConfigError(f"{table}.{key} must be a whole number, got {value:g}")
    return int(value)


def _settings(defaults: dict) -> _Settings:
    table = {"video.cost": defaults["video"].get("cost")}     # number() reads one level of tables

    def cost(key: str, least: str = "zero") -> float:
        return number(table, "video.cost", key, least=least)

    return _Settings(
        n_sobol=_whole(defaults, "video", "n_sobol"), n_hand_screen=_whole(defaults, "video", "n_hand_screen"),
        n_refine_starts=_whole(defaults, "video", "n_refine_starts"),
        collision_sample_frames=_whole(defaults, "video", "collision_sample_frames"),
        shortlist=_whole(defaults, "search", "shortlist"),
        hand_overlap_mm=number(defaults, "search", "hand_overlap_mm", least="zero"),
        hand_weight=cost("hand_weight"), hand_target_mm=cost("hand_target_mm", "positive"),
        body_weight=cost("body_weight"), body_target_mm=cost("body_target_mm"),
        body_scale_mm=cost("body_scale_mm", "positive"), bounds_weight=cost("bounds_weight"),
        max_iterations=_whole(table, "video.cost", "refine_max_iterations"),
        ftol=cost("refine_ftol", "positive"), xtol=cost("refine_xtol", "positive"),
        merge_distance=cost("merge_distance"),
        bounds=_bounds(defaults), units=_per_field(defaults, "thin_unit_mm", "thin_unit_deg"))


# --- the steps --------------------------------------------------------------------------------------------------

def _sweep(prepared: Prepared, s: _Settings) -> np.ndarray:
    """The sampled poses (n, 6), cheapest first by stage 1's cost; equal costs keep the sampling order."""
    X = np.array([_vector(p) for p in sample_poses(s.n_sobol, prepared.defaults)]).reshape(-1, len(s.units))
    costs = np.array([path_cost(prepared, x) for x in X])
    order = np.argsort(costs, kind="stable")
    return X[order]


def _hand_screen(prepared: Prepared, s: _Settings, X: np.ndarray) -> tuple[np.ndarray, int]:
    """The poses among the first ``n_hand_screen`` of ``X`` that clear the hand, in order, and how many did not."""
    screened = X[:s.n_hand_screen]
    if not prepared.cfg.check_hand:
        return screened, 0
    sim = prepared.sim
    keep = []
    for x in screened:
        sim.set_pose(_pose(x))
        keep.append(not _MM_PER_M * sim.hand_clearance() < -s.hand_overlap_mm)
    return screened[np.array(keep, dtype=bool)], len(screened) - int(np.sum(keep))


def _thin(X: np.ndarray, k: int, units: np.ndarray) -> list[int]:
    """Indices of at most ``k`` rows of ``X`` (best first): the first, then again and again the farthest from those
    chosen, distances over the rows divided by ``units``; ties go to the earlier row."""
    if k <= 0 or len(X) == 0:
        return []
    x = X / units
    chosen = [0]
    nearest = np.linalg.norm(x - x[0], axis=1)
    while len(chosen) < min(k, len(x)):
        nearest[chosen] = -np.inf
        i = int(np.argmax(nearest))
        chosen.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(x - x[i], axis=1))
    return chosen


def _cut(X: np.ndarray, statuses: list[str], k: int, units: np.ndarray) -> list[int]:
    """Indices of at most ``k`` rows of ``X``, one status at a time from the best, in rank order.

    ``X`` holds the poses (n, 6) sorted by status, then by rank, ``statuses``
    their statuses. Each status fills the places still free: its first row
    when nothing is chosen yet, then again and again its row farthest from
    every row chosen so far, distances divided by ``units``; ties go to the
    earlier row.
    """
    x, chosen = X / units, []
    for status in sorted(set(statuses), key=_STATUS_ORDER.get):
        tier = [i for i, st in enumerate(statuses) if st == status]
        while tier and len(chosen) < k:
            if chosen:
                nearest = [min(np.linalg.norm(x[i] - x[j]) for j in chosen) for i in tier]
                i = tier[int(np.argmax(nearest))]
            else:
                i = tier[0]
            chosen.append(i)
            tier.remove(i)
    return sorted(chosen)


def _refinement_cost(prepared: Prepared, s: _Settings) -> Callable[[np.ndarray], float]:
    """The refinement's cost of six pose numbers: stage 1's cost and the hand, body and bounds penalties."""
    sim, Q = prepared.sim, np.asarray(prepared.track.retarget.Q, dtype=float)
    frames = sorted(set(np.linspace(0, len(Q) - 1, s.collision_sample_frames, dtype=int).tolist())
                    | {prepared.plan.load, prepared.plan.mouth})
    lo, hi = s.bounds[:, 0], s.bounds[:, 1]

    def cost(x_raw: np.ndarray) -> float:
        x = np.clip(x_raw, lo, hi)
        pose = _pose(x)
        total = path_cost(prepared, x) + s.bounds_weight * float(np.sum(((x_raw - x) / (hi - lo)) ** 2))
        sim.set_pose(pose)
        if prepared.cfg.check_hand:
            hand_mm = _MM_PER_M * sim.hand_clearance()
            total += s.hand_weight * (max(0.0, s.hand_target_mm - hand_mm) / s.hand_target_mm) ** 2
        head = head_counts(prepared, pose)
        for i in frames:
            d = _MM_PER_M * sim.distances(Q[i], BODY_PAIRS + HEAD_PAIR if head[i] else BODY_PAIRS)
            under = d[d < s.body_target_mm]
            total += s.body_weight * float(np.sum(((s.body_target_mm - under) / s.body_scale_mm) ** 2))
        return total

    return cost


def _refine(cost: Callable[[np.ndarray], float], s: _Settings, x0: np.ndarray) -> tuple[np.ndarray, float]:
    """The pose Powell's method reaches from ``x0``, clipped to the bounds, and its refined cost."""
    sol = minimize(cost, x0, method="Powell",
                   options={"maxiter": s.max_iterations, "ftol": s.ftol, "xtol": s.xtol})
    return np.clip(sol.x, s.bounds[:, 0], s.bounds[:, 1]), float(sol.fun)


def _merged(refined: list[tuple[np.ndarray, float]], s: _Settings) -> list[np.ndarray]:
    """The refined poses, cheapest first, without those within ``merge_distance`` of a cheaper one."""
    kept: list[np.ndarray] = []
    for x, _ in sorted(refined, key=lambda item: item[1]):
        if all(np.linalg.norm((x - k) / s.units) > s.merge_distance for k in kept):
            kept.append(x)
    return kept


def _rank(r: TrackedPoseResult) -> tuple[int, float, float]:
    return _STATUS_ORDER[r.status], r.change.rms_deg, r.cost


# --- the search ---------------------------------------------------------------------------------------------------

def search(prepared: Prepared, *, baseline: Pose | None = None,
           progress: Callable[[int, int, str], None] | None = None,
           cancel: threading.Event | None = None) -> TrackedSearchResult | None:
    """The short list of poses for ``prepared``'s recorded movement, and ``baseline`` scored beside it.

    See the module docstring for the steps. ``None`` when ``cancel`` is set.
    """
    s = _settings(prepared.defaults)

    def stopped() -> bool:
        return cancel is not None and cancel.is_set()

    def report(done: int, total: int, words: str) -> None:
        if progress is not None:
            progress(done, total, words)

    X = _sweep(prepared, s)
    report(1, 2 + s.n_refine_starts, f"Scored {len(X)} poses along the recorded movement.")
    if stopped():
        return None

    passed, n_hand_rejected = _hand_screen(prepared, s, X)
    starts = [passed[i] for i in _thin(passed, s.n_refine_starts, s.units)]
    total = 2 + len(starts)
    report(2, total, f"{len(passed)} of the {min(len(X), s.n_hand_screen)} cheapest poses clear the hand.")
    if stopped():
        return None

    cost = _refinement_cost(prepared, s)
    refined = []
    for k, x0 in enumerate(starts):
        refined.append(_refine(cost, s, x0))
        report(3 + k, total, f"Refined start {k + 1} of {len(starts)}.")
        if stopped():
            return None

    judged = [r for r in (score_pose(prepared, _pose(x)) for x in _merged(refined, s)) if r.status != "rejected"]
    ranked = sorted(judged, key=_rank)
    X_ranked = np.array([_vector(r.pose) for r in ranked]).reshape(-1, len(s.units))
    shortlist = tuple(ranked[i] for i in _cut(X_ranked, [r.status for r in ranked], s.shortlist, s.units))
    baseline_result = score_pose(prepared, baseline) if baseline is not None else None
    # Every count is at least 1 and score_pose drops a pose only for the hand, so an empty list means the hand.
    return TrackedSearchResult(shortlist=shortlist, baseline=baseline_result, n_sampled=len(X),
                               n_hand_rejected=n_hand_rejected, message="" if shortlist else NOTHING_CLEARS_THE_HAND)
