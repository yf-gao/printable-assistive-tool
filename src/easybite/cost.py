"""The movement cost of a bite, integrated over time.

**The formulas** are written once, as CasADi expressions, in
``posture_expression`` and ``cost_expression``. ``posture_cost`` and
``movement_cost`` evaluate those same expressions at numbers.

For joint j with range ``r = hi − lo``:

- posture: ``weight · (Δ² + limit_penalty · (low² + high²))`` with
  ``Δ = (q − neutral) / r``, ``low = max(0, 1 − ((q − lo) / r) / z_lo)`` and
  ``high = max(0, 1 − ((hi − q) / r) / z_hi)``. The limit zones
  ``z_lo = min(limit_zone, (neutral − lo) / r)`` and
  ``z_hi = min(limit_zone, (hi − neutral) / r)`` never reach past neutral, so
  posture costs nothing at neutral even where neutral sits on a limit; a side
  whose zone is 0 adds nothing. Neutral lies inside ``[lo, hi]`` for every
  free joint (``condition.apply_conditions`` moves it there), so no zone is
  below 0.
- effort: ``(max(τ, 0) / cap_pos)² + (max(−τ, 0) / cap_neg)²``.
- smoothness: ``(q̇ / r)²``.

Locked joints (``hi == lo``) add nothing to any of them. Over the times
given, with ``∫`` the trapezoid rule and ``T`` the time they span:
``posture = (1/T) ∫ Σ posture_j``, ``effort = (1/T) ∫ Σ effort_j``,
``smoothness = ∫ Σ smoothness_j``. ``spoon_jerk = ∫ ‖d³p/dt³‖²`` of the
working end ``p``, by divided differences (each difference sits midway
between the instants it comes from) and the trapezoid rule over the jerk's
instants; it is computed only when ``balance_spoon_jerk > 0`` and working
points are given, else 0. ``total`` adds the four, each times its balance.

All numbers come from ``[cost]`` of the defaults each call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import casadi as cs
import numpy as np

from easybite.condition import JOINTS
from easybite.model import SimModel
from easybite.values import Sourced, number

PARTS: tuple[str, ...] = ("posture", "effort", "smoothness", "spoon_jerk", "total")


@dataclass(frozen=True)
class CostParts:
    posture: float
    effort: float
    smoothness: float
    spoon_jerk: float
    total: float


# --- numbers from [cost] -----------------------------------------------------------------------

def _cost(defaults: dict, key: str, *, positive: bool = False) -> float:
    return number(defaults, "cost", key, least="positive" if positive else "zero")


# --- per-joint constants -------------------------------------------------------------------------

def _range(sim: SimModel) -> np.ndarray:
    """``hi − lo`` for free joints, 1 for locked ones (whose terms are all switched off)."""
    return np.where(sim.free, sim.hi - sim.lo, 1.0)


def _limit_side(zone: np.ndarray, sim: SimModel) -> tuple[np.ndarray, np.ndarray]:
    """A side's zone, made safe to divide by, and 1 where the side counts (free joint, zone not 0), else 0."""
    on = sim.free & (zone != 0)
    return np.where(on, zone, 1.0), on.astype(float)


def _check_neutral(sim: SimModel) -> None:
    outside = sim.free & ((sim.neutral < sim.lo) | (sim.neutral > sim.hi))
    if np.any(outside):
        names = ", ".join(name for name, out in zip(JOINTS, outside) if out)
        raise ValueError(f"neutral lies outside the joint range for {names}")


# --- the formulas, written once ------------------------------------------------------------------

def posture_expression(sim: SimModel, q: cs.SX, defaults: dict) -> cs.SX:
    """Each joint's weighted posture cost at posture ``q``, an (11,) expression; 0 for locked joints."""
    _check_neutral(sim)
    zone, penalty = _cost(defaults, "limit_zone", positive=True), _cost(defaults, "limit_penalty")
    r = _range(sim)
    z_lo, lo_on = _limit_side(np.minimum(zone, (sim.neutral - sim.lo) / r), sim)
    z_hi, hi_on = _limit_side(np.minimum(zone, (sim.hi - sim.neutral) / r), sim)
    lo, hi, neutral, r = (cs.DM(a) for a in (sim.lo, sim.hi, sim.neutral, r))
    delta = (q - neutral) / r
    low = cs.fmax(0, 1 - ((q - lo) / r) / cs.DM(z_lo))
    high = cs.fmax(0, 1 - ((hi - q) / r) / cs.DM(z_hi))
    limit = cs.DM(lo_on) * low**2 + cs.DM(hi_on) * high**2
    return cs.DM(sim.weight * sim.free) * (delta**2 + penalty * limit)


def _effort(sim: SimModel, tau) -> cs.SX:
    cap_pos = cs.DM(np.where(sim.free, sim.cap_pos, 1.0))
    cap_neg = cs.DM(np.where(sim.free, sim.cap_neg, 1.0))
    share = (cs.fmax(tau, 0) / cap_pos) ** 2 + (cs.fmax(-tau, 0) / cap_neg) ** 2
    return cs.dot(cs.DM(sim.free.astype(float)), share)


def _smoothness(sim: SimModel, qdot) -> cs.SX:
    return cs.dot(cs.DM(sim.free.astype(float)), (qdot / cs.DM(_range(sim))) ** 2)


def _check_times(times) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError(f"times must be a 1-D array of at least 2 instants, got shape {times.shape}")
    if not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("times must be finite and strictly increasing")
    return times


def _integral(times: np.ndarray, values: Sequence) -> cs.SX:
    """``∫ values dt`` by the trapezoid rule over ``times``."""
    dt = np.diff(times)
    weights = np.concatenate([[dt[0]], dt[:-1] + dt[1:], [dt[-1]]]) / 2
    return sum(float(w) * v for w, v in zip(weights, values))


def _jerk_integral(times: np.ndarray, points: Sequence) -> cs.SX:
    """``∫ ‖d³p/dt³‖² dt`` by divided differences, each placed midway between the instants it comes from."""
    if len(times) < 4:
        raise ValueError(f"spoon jerk needs at least 4 instants, got {len(times)}")
    at, values = times, list(points)
    for _ in range(3):      # velocity, acceleration, jerk; each pass divides by the gaps of the previous instants
        values = [(values[k + 1] - values[k]) / float(at[k + 1] - at[k]) for k in range(len(values) - 1)]
        at = (at[:-1] + at[1:]) / 2
    return _integral(at, [cs.sumsqr(v) for v in values])


def cost_expression(sim: SimModel, times: np.ndarray, Q: Sequence[cs.SX], Qdot: Sequence[cs.SX],
                    torques: Sequence[cs.SX], defaults: dict,
                    working_points: Sequence[cs.SX] | None = None) -> dict[str, cs.SX]:
    """The movement cost of postures ``Q``, velocities ``Qdot`` and torques at ``times``, as expressions.

    Each sequence has one entry per time; ``working_points`` are the working
    end's world positions (3,). Keys: posture, effort, smoothness, spoon_jerk, total.
    """
    times = _check_times(times)
    for name, rows in (("Q", Q), ("Qdot", Qdot), ("torques", torques)):
        if len(rows) != len(times):
            raise ValueError(f"{name} has {len(rows)} entries for {len(times)} times")
    balance = {part: _cost(defaults, f"balance_{part}") for part in PARTS[:4]}
    span = float(times[-1] - times[0])
    parts = {
        "posture": _integral(times, [cs.sum1(posture_expression(sim, q, defaults)) for q in Q]) / span,
        "effort": _integral(times, [_effort(sim, tau) for tau in torques]) / span,
        "smoothness": _integral(times, [_smoothness(sim, qdot) for qdot in Qdot]),
        "spoon_jerk": cs.DM(0.0),
    }
    if balance["spoon_jerk"] > 0 and working_points is not None:
        if len(working_points) != len(times):
            raise ValueError(f"working_points has {len(working_points)} entries for {len(times)} times")
        parts["spoon_jerk"] = _jerk_integral(times, working_points)
    parts["total"] = sum(balance[part] * parts[part] for part in PARTS[:4])
    return parts


# --- the same formulas at numbers --------------------------------------------------------------

def _posture_function(sim: SimModel, defaults: dict) -> cs.Function:
    """``posture_expression`` as a function of q, built once per [cost] numbers and remembered on ``sim``.

    The cache key holds only the [cost] numbers: a ``SimModel``'s joint arrays
    (``lo``, ``hi``, ``neutral``, ``weight``, ``free``, caps) are fixed once it is
    built, and must not be changed afterwards.
    """
    key = ("cost.posture", tuple(sorted((k, v.value) for k, v in defaults.get("cost", {}).items()
                                        if isinstance(v, Sourced))))
    if key not in sim.derived:
        q = cs.SX.sym("q", len(JOINTS))
        sim.derived[key] = cs.Function("posture_cost", [q], [posture_expression(sim, q, defaults)])
    return sim.derived[key]


def posture_cost(sim: SimModel, q: np.ndarray, defaults: dict) -> np.ndarray:
    """Each joint's weighted posture cost at posture ``q`` (radians), shape (11,)."""
    q = np.asarray(q, dtype=float)
    if q.shape != (len(JOINTS),):
        raise ValueError(f"a posture has {len(JOINTS)} joint angles, got shape {q.shape}")
    return _posture_function(sim, defaults)(q).full().ravel()


def _rows(name: str, a, n_times: int, width: int) -> list[cs.DM]:
    a = np.asarray(a, dtype=float)
    if a.shape != (n_times, width):
        raise ValueError(f"{name} must be ({n_times}, {width}), one row per time, got shape {a.shape}")
    return [cs.DM(row) for row in a]


def movement_cost(sim: SimModel, times: np.ndarray, Q: np.ndarray, Qdot: np.ndarray, torques: np.ndarray,
                  defaults: dict, working_points: np.ndarray | None = None) -> CostParts:
    """The movement cost at numbers: arrays with one row per time, evaluated through ``cost_expression``."""
    times = _check_times(times)
    n, J = len(times), len(JOINTS)
    points = None if working_points is None else _rows("working_points", working_points, n, 3)
    parts = cost_expression(sim, times, _rows("Q", Q, n, J), _rows("Qdot", Qdot, n, J),
                            _rows("torques", torques, n, J), defaults, points)
    return CostParts(*(float(parts[part]) for part in PARTS))
