"""The pose search: sample poses, keep those no other beats, thin them to a short list, check each for pose errors.

**Rounds.** Round 1 scores ``n_round1`` poses from a scrambled Sobol
sequence (``sample_poses``) spread over the ``[search]`` bounds of the six
pose numbers. Round 2 scores ``n_round2`` poses made by perturbing the round 1
poses that no other beats (``nondominated``), in turn: each number moves by a
normal random amount (``numpy.random.default_rng(ROUND2_SEED)``) whose
standard deviation is ``round2_spread`` times the width of its bounds, and is
clipped to them. When round 1 has no feasible pose, round 2 takes the next
``n_round2`` points of round 1's Sobol sequence instead. Both rounds score a
pose with ``stop_at_first_failure=True``; those ``tried`` results make up
``all_results`` and ``counts``.

**Short list.** The feasible poses that no other tried pose beats on every
headline measure (``measures.dominates`` on ``PoseResult.worst``) are
thinned to ``shortlist`` poses (``thin``): the lowest score first, then
again and again the pose farthest from those already chosen, offsets
counted in ``thin_unit_mm`` and angles in ``thin_unit_deg``. Each short-listed
pose is scored again in full (every point solved), and is dropped should that
full result not be feasible. A pose that is not feasible never enters the
short list.

**Pose errors.** ``check_pose_error`` scores a pose shifted by ``+shift`` and
``-shift`` (``shift_mm`` or ``shift_deg``, as the number's name says), one
number at a time: twelve poses, each with ``stop_at_first_failure=True``,
and not clipped to the bounds (a hand sits where it sits). The pose holds
when all twelve are feasible; ``Robustness.worst`` is the worst headline over
the shifted poses that are feasible, ``None`` when none is.

**Baseline.** A baseline pose, when given, is scored in full beside round 1.
It is not counted in ``tried`` and never enters the short list.

**Workers.** Poses are scored in worker processes, at most ``workers`` of
them (default: the CPU count minus 2, at least 1), each started with
``spawn`` and ``OMP_NUM_THREADS=1`` in its environment, so no built CasADi or
MuJoCo object of the parent is copied into it. Each worker builds the model
once (``evaluate.build``) and passes it to the evaluator for every pose it
is given, so the solver's problems are built once per worker. The pool is
this module's own rather than ``concurrent.futures.ProcessPoolExecutor``,
because a pose that runs past ``timeout_s`` must be stopped on its own: its
worker is killed and replaced, its pose becomes an ``error`` result with
reason ``Error: timed out after {timeout_s:g} s``, and the poses running in
the other workers go on. The timeout counts from when the pose is handed to
a worker whose model is built. A worker that stops while scoring a pose
gives that pose an ``error`` result; an evaluator that raises gives an
``error`` result naming the exception, except ``ConfigError``, which is
raised. Results are stored by pose index, so neither the order in which poses
finish nor the number of workers reaches a result. Time is read only to
apply the timeout.

**Cancelling.** When ``cancel`` is set the search stops handing out poses,
kills the workers without waiting for running poses, and builds its result
from the poses that finished. A short list chosen before its pose-error
checks finished keeps its screening results, each with a ``Robustness``
counting only the shifted poses that finished, which never holds. No worker
process outlives ``search`` or ``check_pose_error``, whether they return or
raise.
"""

from __future__ import annotations

import functools
import math
import multiprocessing
import numbers
import os
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait

import numpy as np
from scipy.stats import qmc

from easybite.evaluate import PoseResult, RunConfig, build, evaluate_pose, run_defaults, run_settings
from easybite.measures import Headline, dominates, worst
from easybite.model import SimModel
from easybite.pose import POSE_FIELDS, Pose, shifted
from easybite.scene import validate_scene
from easybite.values import ConfigError, Sourced, load_defaults, number

ROUND1_SEED = 0               # scrambles round 1's Sobol sequence (and its continuation in round 2)
ROUND2_SEED = 1               # seeds round 2's perturbations
STATUSES = ("feasible", "infeasible", "rejected", "error")
_POLL_S = 0.1                 # the longest a waiting search goes without looking at ``cancel``
_EXIT_WAIT_S = 1.0            # how long a terminated worker is given to exit before it is killed

Evaluate = Callable[..., PoseResult]


# --- settings and results -----------------------------------------------------------------------------

@functools.cache
def _packaged() -> SearchSettings:
    return search_settings(load_defaults())


def _from_defaults(name: str):
    return field(default_factory=lambda: getattr(_packaged(), name))


def _check_count(name: str, value: object, least: int) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < least:
        raise ConfigError(f"search {name}: must be a whole number of at least {least}, got {value!r}")


@dataclass(frozen=True)
class SearchSettings:
    """How much to search. A field not given takes its ``[search]`` value; ``workers`` None means CPU count − 2."""

    n_round1: int = _from_defaults("n_round1")
    n_round2: int = _from_defaults("n_round2")
    shortlist: int = _from_defaults("shortlist")
    workers: int | None = None
    timeout_s: float = _from_defaults("timeout_s")

    def __post_init__(self) -> None:
        _check_count("n_round1", self.n_round1, 1)
        _check_count("n_round2", self.n_round2, 0)
        _check_count("shortlist", self.shortlist, 1)
        if self.workers is not None:
            _check_count("workers", self.workers, 1)
        t = self.timeout_s
        if isinstance(t, bool) or not isinstance(t, numbers.Real) or not math.isfinite(t) or t <= 0:
            raise ConfigError(f"search timeout_s: must be a number of seconds above 0, got {t!r}")


def _whole(defaults: dict, key: str) -> int:
    value = number(defaults, "search", key)
    if not value.is_integer():
        raise ConfigError(f"search.{key} must be a whole number, got {value:g}")
    return int(value)


def search_settings(defaults: dict) -> SearchSettings:
    """``SearchSettings`` from ``[search]``: ``n_round1``, ``n_round2``, ``shortlist`` and ``pose_timeout_s``."""
    return SearchSettings(n_round1=_whole(defaults, "n_round1"), n_round2=_whole(defaults, "n_round2"),
                          shortlist=_whole(defaults, "shortlist"), workers=None,
                          timeout_s=number(defaults, "search", "pose_timeout_s", least="positive"))


@dataclass(frozen=True)
class Robustness:
    holds: bool                    # every shifted pose was tried and is feasible
    n_feasible: int
    n_tried: int
    worst: Headline | None         # the worst headline over the feasible shifted poses; None if none is


@dataclass(frozen=True)
class SearchProgress:
    done: int
    total: int                     # grows when the short list is known and its checks are added
    latest: PoseResult | None


@dataclass(frozen=True)
class SearchResult:
    tried: int
    counts: dict[str, int]         # the tried poses by status, every status named
    shortlist: tuple[PoseResult, ...]
    robustness: tuple[Robustness, ...]
    baseline: PoseResult | None
    all_results: tuple[PoseResult, ...]
    cancelled: bool
    caveat: str


# --- sampling, nondominated, thinning -------------------------------------------------------------------

def _bounds(defaults: dict) -> np.ndarray:
    """The ``[search]`` bounds of the pose numbers as rows ``(lowest, highest)``, in ``POSE_FIELDS`` order."""
    section = defaults.get("search")
    rows = []
    for name in POSE_FIELDS:
        entry = section.get(name) if isinstance(section, dict) else None
        if not isinstance(entry, Sourced) or not isinstance(entry.value, tuple) or len(entry.value) != 2:
            raise ConfigError(f"search.{name}: missing or not a pair [lowest, highest]")
        lo, hi = (float(v) for v in entry.value)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ConfigError(f"search.{name}: the lowest value must be below the highest, got {list(entry.value)}")
        rows.append((lo, hi))
    return np.array(rows)


def _per_field(defaults: dict, mm_key: str, deg_key: str) -> np.ndarray:
    mm = number(defaults, "search", mm_key, least="positive")
    deg = number(defaults, "search", deg_key, least="positive")
    return np.array([mm if name.endswith("_mm") else deg for name in POSE_FIELDS])


def _pose(x: np.ndarray) -> Pose:
    return Pose(*(float(v) for v in x))


def _vector(pose: Pose) -> np.ndarray:
    return np.array([getattr(pose, name) for name in POSE_FIELDS], dtype=float)


def sample_poses(n: int, defaults: dict, seed: int = ROUND1_SEED) -> list[Pose]:
    """The first ``n`` points of a scrambled Sobol sequence (``seed``), scaled to the ``[search]`` bounds.

    The first ``n`` of ``sample_poses(m)`` are ``sample_poses(n)`` for any ``m ≥ n``.
    """
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 0:
        raise ValueError(f"the number of poses must be a whole number of at least 0, got {n!r}")
    bounds = _bounds(defaults)
    if n == 0:
        return []
    # A power of two keeps the sequence balanced (and SciPy quiet); the first n points are the same either way.
    unit = qmc.Sobol(d=len(POSE_FIELDS), seed=seed).random_base2((n - 1).bit_length())[:n]
    return [_pose(bounds[:, 0] + u * (bounds[:, 1] - bounds[:, 0])) for u in unit]


def nondominated(results: Sequence[PoseResult]) -> list[PoseResult]:
    """The feasible results whose worst headline no other feasible result dominates, in the given order."""
    feasible = [r for r in results if r.status == "feasible"]
    return [r for r in feasible if not any(dominates(o.worst, r.worst) for o in feasible if o is not r)]


def thin(results: Sequence[PoseResult], k: int, defaults: dict) -> list[PoseResult]:
    """At most ``k`` of the feasible ``results`` that differ noticeably from each other.

    The lowest score comes first; then, again and again, the result whose pose
    is farthest from every pose already chosen (the smallest distance to one
    of them is the largest). Distance is Euclidean over the six pose numbers,
    offsets divided by ``[search] thin_unit_mm`` and angles by
    ``thin_unit_deg``. Ties go to the earlier result.
    """
    pool = [r for r in results if r.status == "feasible"]
    if k <= 0 or not pool:
        return []
    x = np.array([_vector(r.pose) for r in pool]) / _per_field(defaults, "thin_unit_mm", "thin_unit_deg")
    chosen = [min(range(len(pool)), key=lambda i: pool[i].score)]
    nearest = np.linalg.norm(x - x[chosen[0]], axis=1)
    while len(chosen) < min(k, len(pool)):
        nearest[chosen] = -np.inf
        i = int(np.argmax(nearest))
        chosen.append(i)
        nearest = np.minimum(nearest, np.linalg.norm(x - x[i], axis=1))
    return [pool[i] for i in chosen]


def _round2_poses(front: Sequence[PoseResult], n_round1: int, n_round2: int, defaults: dict) -> list[Pose]:
    if not front:
        return sample_poses(n_round1 + n_round2, defaults)[n_round1:]
    bounds = _bounds(defaults)
    sd = number(defaults, "search", "round2_spread", least="positive") * (bounds[:, 1] - bounds[:, 0])
    rng = np.random.default_rng(ROUND2_SEED)
    poses = []
    for j in range(n_round2):
        x = _vector(front[j % len(front)].pose) + rng.normal(0.0, sd)
        poses.append(_pose(np.clip(x, bounds[:, 0], bounds[:, 1])))
    return poses


def _pose_error_poses(pose: Pose, defaults: dict) -> list[Pose]:
    shift = _per_field(defaults, "shift_mm", "shift_deg")
    return [shifted(pose, name, sign * float(s)) for name, s in zip(POSE_FIELDS, shift) for sign in (1.0, -1.0)]


def _robustness(results: Sequence[PoseResult], n_expected: int) -> Robustness:
    feasible = [r for r in results if r.status == "feasible"]
    return Robustness(holds=len(results) == n_expected and len(feasible) == n_expected,
                      n_feasible=len(feasible), n_tried=len(results),
                      worst=worst([r.worst for r in feasible]) if feasible else None)


# --- worker processes -----------------------------------------------------------------------------------

def _error(pose: Pose, reason: str) -> PoseResult:
    return PoseResult(pose, "error", (), None, None, None, reason, ())


def _describe(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def _worker_main(conn: Connection, cfg: RunConfig, evaluate: Evaluate) -> None:
    """A worker: build the model once, then score each ``(pose, stop_at_first_failure)`` it is sent until ``None``."""
    try:
        sim: SimModel = build(cfg)
    except Exception as e:
        is_config = isinstance(e, ConfigError)
        conn.send(("build_failed", is_config, str(e) if is_config else _describe(e), traceback.format_exc()))
        return
    conn.send(("ready",))
    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        pose, stop = task
        try:
            result = evaluate(cfg, pose, sim, stop_at_first_failure=stop)
        except ConfigError as e:
            conn.send(("config_error", str(e)))
            continue
        except Exception as e:
            result = _error(pose, f"Error: {_describe(e)}")
        conn.send(("done", result))


@contextmanager
def _single_threaded_children() -> Iterator[None]:
    """``OMP_NUM_THREADS=1`` in this process's environment while a worker is started, so the worker inherits it."""
    old = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old


@dataclass(eq=False)
class _Worker:
    process: multiprocessing.process.BaseProcess
    conn: Connection
    ready: bool = False            # its model is built
    task: int | None = None        # the index of the pose it is scoring
    sent_at: float = 0.0           # time.monotonic() when that pose was sent; used for the timeout only


class _Pool:
    """Worker processes for one search, each with its own model of ``cfg``; see the module docstring."""

    def __init__(self, cfg: RunConfig, evaluate: Evaluate, settings: SearchSettings,
                 cancel: threading.Event | None) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._cfg, self._evaluate, self._cancel = cfg, evaluate, cancel
        self._size = settings.workers if settings.workers is not None else max(1, (os.cpu_count() or 1) - 2)
        self._timeout_s = float(settings.timeout_s)
        self._workers: list[_Worker] = []

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def cancelled(self) -> bool:
        return self._cancel is not None and self._cancel.is_set()

    def close(self) -> None:
        """Stop every worker at once, running or not."""
        workers, self._workers = self._workers, []
        for w in workers:
            if w.process.is_alive():
                w.process.terminate()
        for w in workers:
            w.process.join(_EXIT_WAIT_S)
            if w.process.is_alive():
                w.process.kill()
                w.process.join()
            w.conn.close()
            w.process.close()

    def _start(self) -> None:
        parent, child = self._ctx.Pipe()
        process = self._ctx.Process(target=_worker_main, args=(child, self._cfg, self._evaluate), daemon=True)
        with _single_threaded_children():
            process.start()
        child.close()
        self._workers.append(_Worker(process, parent))

    def _stop(self, w: _Worker) -> None:
        self._workers.remove(w)
        w.process.kill()
        w.process.join()
        w.conn.close()
        w.process.close()

    def run(self, tasks: Sequence[tuple[Pose, bool]],
            on_result: Callable[[PoseResult], None]) -> tuple[dict[int, PoseResult], bool]:
        """Score every ``(pose, stop_at_first_failure)``; the results by task index, and whether it was cancelled.

        ``on_result`` is called with each result as it arrives. When cancelled,
        the results are those that arrived before.
        """
        results: dict[int, PoseResult] = {}
        pending = deque(range(len(tasks)))

        def finish(i: int, result: PoseResult) -> None:
            results[i] = result
            on_result(result)

        while pending or any(w.task is not None for w in self._workers):
            if self.cancelled:
                return results, True
            busy = sum(w.task is not None for w in self._workers)
            while len(self._workers) < min(self._size, len(pending) + busy):
                self._start()
            for w in list(self._workers):
                if w.ready and w.task is None and pending:
                    i = pending.popleft()
                    try:
                        w.conn.send(tasks[i])
                    except OSError:                 # the worker stopped while idle: hand the pose to another
                        pending.appendleft(i)
                        self._lost(w, tasks, finish)
                        continue
                    w.task, w.sent_at = i, time.monotonic()
            if self._receive(tasks, finish):
                return results, True
        return results, False

    def _receive(self, tasks: Sequence[tuple[Pose, bool]], finish: Callable[[int, PoseResult], None]) -> bool:
        """Wait a little for messages and act on them, then stop poses past the timeout. True when cancelled."""
        now = time.monotonic()
        wait_s = min([_POLL_S] + [max(0.0, w.sent_at + self._timeout_s - now)
                                  for w in self._workers if w.task is not None])
        ready = set(wait([w.conn for w in self._workers] + [w.process.sentinel for w in self._workers], wait_s))
        for w in list(self._workers):
            if w.conn in ready:
                try:
                    message = w.conn.recv()
                except (EOFError, OSError):
                    message = None
                if message is not None:
                    self._handle(w, message, finish)
                    if self.cancelled:
                        return True
                    continue
            if w.conn in ready or w.process.sentinel in ready:
                self._lost(w, tasks, finish)
                if self.cancelled:
                    return True
        now = time.monotonic()
        for w in list(self._workers):
            if w.task is not None and now - w.sent_at > self._timeout_s:
                i = w.task
                self._stop(w)
                finish(i, _error(tasks[i][0], f"Error: timed out after {self._timeout_s:g} s"))
                if self.cancelled:
                    return True
        return False

    def _handle(self, w: _Worker, message: tuple, finish: Callable[[int, PoseResult], None]) -> None:
        kind = message[0]
        if kind == "ready":
            w.ready = True
        elif kind == "done":
            i, w.task = w.task, None
            finish(i, message[1])
        elif kind == "config_error":
            raise ConfigError(message[1])
        elif kind == "build_failed":
            _, is_config, text, trace = message
            if is_config:
                raise ConfigError(text)
            raise RuntimeError(f"a worker process could not build the model: {text}\n{trace}")
        else:
            raise RuntimeError(f"unexpected message from a worker process: {message!r}")

    def _lost(self, w: _Worker, tasks: Sequence[tuple[Pose, bool]], finish: Callable[[int, PoseResult], None]) -> None:
        """A worker that stopped by itself: its pose, if it had one, is an error."""
        w.process.join(_EXIT_WAIT_S)
        code = w.process.exitcode
        if not w.ready:
            raise RuntimeError(f"a worker process stopped while building the model (exit code {code})")
        i = w.task
        self._stop(w)
        if i is not None:
            finish(i, _error(tasks[i][0], f"Error: the worker process stopped (exit code {code})"))


# --- the search -------------------------------------------------------------------------------------------

def _checked_defaults(cfg: RunConfig) -> dict:
    """``run_defaults(cfg)`` after the checks that would otherwise fail in every worker."""
    defaults = run_defaults(cfg)
    validate_scene(cfg.scene, defaults)
    run_settings(cfg, defaults)
    _bounds(defaults)
    return defaults


class _Progress:
    def __init__(self, callback: Callable[[SearchProgress], None] | None, total: int) -> None:
        self.callback, self.total, self.done = callback, total, 0

    def __call__(self, result: PoseResult) -> None:
        self.done += 1
        if self.callback is not None:
            self.callback(SearchProgress(self.done, self.total, result))


def check_pose_error(cfg: RunConfig, pose: Pose, defaults: dict, *, settings: SearchSettings | None = None,
                     evaluate: Evaluate = evaluate_pose) -> Robustness:
    """Whether ``pose`` stays feasible when each of its six numbers is shifted by ``±shift``, one at a time.

    ``defaults`` gives ``[search] shift_mm`` and ``shift_deg``. ``settings``
    gives the number of workers and the timeout (``search_settings(defaults)``
    when ``None``). ``evaluate`` replaces ``evaluate_pose`` in the workers (for tests).
    """
    _checked_defaults(cfg)
    poses = _pose_error_poses(pose, defaults)
    settings = search_settings(defaults) if settings is None else settings
    with _Pool(cfg, evaluate, settings, None) as pool:
        got, _ = pool.run([(p, True) for p in poses], lambda result: None)
    return _robustness([got[i] for i in sorted(got)], len(poses))


def search(cfg: RunConfig, settings: SearchSettings | None = None, *, baseline: Pose | None = None,
           progress: Callable[[SearchProgress], None] | None = None,
           cancel: threading.Event | None = None, evaluate: Evaluate = evaluate_pose) -> SearchResult:
    """Search poses for ``cfg`` and return the short list, each with its pose-error check; see the module docstring.

    ``settings`` None takes ``search_settings`` of the run's defaults (its
    overrides applied). ``progress`` is called after every scored pose.
    ``cancel`` stops the search early. ``evaluate`` replaces
    ``evaluate_pose`` in the workers (for tests). Configuration mistakes raise
    ``ConfigError`` before any pose is scored.
    """
    defaults = _checked_defaults(cfg)
    settings = search_settings(defaults) if settings is None else settings
    n1, n2 = settings.n_round1, settings.n_round2
    n_errors = 2 * len(POSE_FIELDS)
    tracker = _Progress(progress, n1 + n2 + (baseline is not None))
    round2: list[PoseResult] = []
    with _Pool(cfg, evaluate, settings, cancel) as pool:
        # The baseline goes first, so its full scoring overlaps round 1.
        first = ([(baseline, False)] if baseline is not None else []) + [(p, True) for p in sample_poses(n1, defaults)]
        got, cancelled = pool.run(first, tracker)
        offset = 1 if baseline is not None else 0
        baseline_result = got.get(0) if baseline is not None else None
        round1 = [got[i] for i in range(offset, offset + n1) if i in got]
        if not cancelled and n2 > 0:
            poses = _round2_poses(nondominated(round1), n1, n2, defaults)
            got, cancelled = pool.run([(p, True) for p in poses], tracker)
            round2 = [got[i] for i in sorted(got)]
        tried = round1 + round2
        shortlist = thin(nondominated(tried), settings.shortlist, defaults)
        checks: dict[int, PoseResult] = {}       # per short-listed pose: its full result, then its shifted poses
        if not cancelled and shortlist:
            tracker.total += len(shortlist) * (1 + n_errors)
            tasks = []
            for r in shortlist:
                tasks += [(r.pose, False)] + [(p, True) for p in _pose_error_poses(r.pose, defaults)]
            checks, cancelled = pool.run(tasks, tracker)
    final: list[PoseResult] = []
    robustness: list[Robustness] = []
    for j, screened in enumerate(shortlist):
        start = j * (1 + n_errors)
        full = checks.get(start, screened)
        if full.status != "feasible":
            continue
        final.append(full)
        shifted_results = [checks[i] for i in range(start + 1, start + 1 + n_errors) if i in checks]
        robustness.append(_robustness(shifted_results, n_errors))
    caveat = f"{len(tried)} poses were tried. A better pose outside those tried may exist."
    if cancelled:
        caveat += " The search was cancelled before it finished."
    return SearchResult(tried=len(tried), counts={s: sum(r.status == s for r in tried) for s in STATUSES},
                        shortlist=tuple(final), robustness=tuple(robustness), baseline=baseline_result,
                        all_results=tuple(tried), cancelled=cancelled, caveat=caveat)
