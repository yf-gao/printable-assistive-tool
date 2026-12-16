"""Smooth joint curves: one clamped uniform cubic B-spline per joint, all sharing one set of knots.

A bite of length ``T`` seconds is covered by ``n`` control points per
joint. The knots are clamped (the curve starts on the first control point
and ends on the last) and uniform in between. The basis matrices are plain
numbers, so the solver can multiply symbolic control points by them.

A B-spline lies inside the range of its control points, so bounding every
control point of a joint by that joint's range keeps the whole curve in
range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from easybite.condition import JOINTS

DEGREE = 3
_TIME_EPS = 1e-9          # times this far outside [0, T] are taken as the end they are next to


def n_control(T: float, spacing_s: float) -> int:
    """How many control points cover ``T`` seconds with about ``spacing_s`` between them (at least 6)."""
    if not T > 0 or not spacing_s > 0:
        raise ValueError(f"T and spacing_s must be greater than 0, got T = {T:g}, spacing_s = {spacing_s:g}")
    return max(6, round(T / spacing_s) + 3)


def _knots(T: float, n: int) -> np.ndarray:
    if not T > 0:
        raise ValueError(f"T must be greater than 0, got {T:g}")
    if n < DEGREE + 1:
        raise ValueError(f"a cubic B-spline needs at least {DEGREE + 1} control points, got {n}")
    return np.concatenate([np.zeros(DEGREE), np.linspace(0.0, T, n - DEGREE + 1), np.full(DEGREE, T)])


def _times(T: float, times) -> np.ndarray:
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if times.ndim != 1:
        raise ValueError(f"times must be a 1-D array, got shape {times.shape}")
    if not np.all(np.isfinite(times)) or np.any(times < -_TIME_EPS) or np.any(times > T + _TIME_EPS):
        raise ValueError(f"every time must lie in [0, {T:g}] s")
    return np.clip(times, 0.0, T)


def basis(T: float, n: int, times: np.ndarray) -> np.ndarray:
    """The B-spline basis at ``times``, shape ``(len(times), n)``: curve values are ``basis @ control``."""
    times = _times(T, times)
    return BSpline.design_matrix(times, _knots(T, n), DEGREE).toarray()


def basis_derivative(T: float, n: int, times: np.ndarray) -> np.ndarray:
    """The time derivative of the basis at ``times`` (per second), shape ``(len(times), n)``."""
    times = _times(T, times)
    return BSpline(_knots(T, n), np.eye(n), DEGREE).derivative()(times)


@dataclass(frozen=True, eq=False)
class JointCurve:
    """Every joint's curve over a bite of ``T`` seconds; ``control`` is ``(n, 11)``, radians, in ``JOINTS`` order.

    ``control`` is a read-only copy of the array given. Curves compare by identity.
    """

    T: float
    control: np.ndarray

    def __post_init__(self) -> None:
        if not math.isfinite(self.T):
            raise ValueError(f"T must be finite, got {self.T!r}")
        control = np.array(self.control, dtype=float)
        if control.ndim != 2 or control.shape[1] != len(JOINTS):
            raise ValueError(f"control points are (n, {len(JOINTS)}), got shape {control.shape}")
        if not np.all(np.isfinite(control)):
            raise ValueError("control points must be finite")
        _knots(self.T, control.shape[0])
        control.flags.writeable = False
        object.__setattr__(self, "control", control)

    def at(self, times: np.ndarray) -> np.ndarray:
        """Postures at ``times``, shape ``(len(times), 11)``."""
        return basis(self.T, len(self.control), times) @ self.control

    def velocity(self, times: np.ndarray) -> np.ndarray:
        """Joint velocities at ``times`` (rad/s), shape ``(len(times), 11)``."""
        return basis_derivative(self.T, len(self.control), times) @ self.control


def fit_curve(T: float, n: int, times: np.ndarray, Q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> JointCurve:
    """The curve whose control points best fit postures ``Q`` at ``times`` (least squares), each clipped to [lo, hi]."""
    B = basis(T, n, times)
    Q = np.asarray(Q, dtype=float)
    if Q.shape != (len(B), len(JOINTS)):
        raise ValueError(f"Q must be ({len(B)}, {len(JOINTS)}), one posture per time, got shape {Q.shape}")
    control, _, rank, _ = np.linalg.lstsq(B, Q, rcond=None)
    if rank < n:
        raise ValueError(f"the times do not pin down {n} control points; give more distinct times")
    return JointCurve(T, np.clip(control, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)))
