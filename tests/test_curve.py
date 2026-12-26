import numpy as np
import pytest

from easybite.curve import JointCurve, basis, basis_derivative, fit_curve, n_control

rng = np.random.default_rng(0)
T = 5.7; n = n_control(T, 0.3); ts = np.linspace(0, T, 400)


def test_n_control(): assert n == 22 and n_control(1.0, 0.3) == 6
def test_basis_is_a_partition_of_unity():
    B = basis(T, n, ts); assert B.shape == (400, n) and np.allclose(B.sum(axis=1), 1) and np.all(B >= -1e-12)
def test_curve_starts_and_ends_on_its_end_control_points():
    c = JointCurve(T, rng.uniform(-1, 1, (n, 11)))
    assert np.allclose(c.at(np.array([0.0]))[0], c.control[0]) and np.allclose(c.at(np.array([T]))[0], c.control[-1])
def test_curve_stays_inside_its_control_points():
    c = JointCurve(T, rng.uniform(-1, 1, (n, 11))); q = c.at(ts)
    assert np.all(q <= c.control.max(axis=0) + 1e-12) and np.all(q >= c.control.min(axis=0) - 1e-12)
def test_velocity_matches_finite_differences():
    c = JointCurve(T, rng.uniform(-1, 1, (n, 11))); h = 1e-5; t = np.array([1.234])
    assert np.allclose(c.velocity(t), (c.at(t + h) - c.at(t - h)) / (2 * h), atol=1e-5)
def test_velocity_is_continuous():
    # A fixed bound on the step (under 0.5 at 400 samples) is not asked for: no cubic B-spline with these knots and
    # control points in [-1, 1] meets it: near the clamped ends the acceleration reaches about 150 rad/s², a step of
    # about 2 rad/s at 400 samples. Continuity is shown instead by the velocity agreeing on both sides of every
    # knot, and by the largest step between samples shrinking with the sample spacing, which a jump would not do.
    c = JointCurve(T, rng.uniform(-1, 1, (n, 11)))
    knots = np.linspace(0, T, n - 2)[1:-1]; e = 1e-9
    assert np.allclose(c.velocity(knots - e), c.velocity(knots + e), atol=1e-6)
    step = lambda N: np.abs(np.diff(c.velocity(np.linspace(0, T, N)), axis=0)).max()
    assert step(6400) < 0.3 * step(1600) < 0.3 * 0.3 * step(400)
def test_fit_reproduces_a_straight_ramp_and_respects_bounds():
    Qs = np.outer(ts / T, np.ones(11)) * 0.5; c = fit_curve(T, n, ts, Qs, -np.ones(11), np.ones(11))
    assert np.allclose(c.at(ts), Qs, atol=1e-6)
    c2 = fit_curve(T, n, ts, Qs, -np.ones(11), 0.3 * np.ones(11)); assert c2.control.max() <= 0.3 + 1e-12


def test_basis_derivative_rows_sum_to_zero():
    """The basis sums to 1 everywhere, so its derivative sums to 0."""
    assert np.allclose(basis_derivative(T, n, ts).sum(axis=1), 0, atol=1e-9)


@pytest.mark.parametrize("t", [-0.01, T + 0.01])
def test_times_outside_the_bite_are_refused(t):
    c = JointCurve(T, np.zeros((n, 11)))
    with pytest.raises(ValueError):
        c.at(np.array([t]))
    with pytest.raises(ValueError):
        c.velocity(np.array([t]))
    with pytest.raises(ValueError):
        basis(T, n, np.array([t]))


def test_control_points_must_have_one_column_per_joint():
    with pytest.raises(ValueError):
        JointCurve(T, np.zeros((n, 10)))


def test_control_points_are_a_read_only_copy():
    given = np.zeros((n, 11)); c = JointCurve(T, given)
    given[0, 0] = 1.0
    assert c.control[0, 0] == 0.0
    with pytest.raises(ValueError):
        c.control[0, 0] = 1.0


def test_curves_compare_by_identity():
    a = JointCurve(T, np.zeros((n, 11))); b = JointCurve(T, np.zeros((n, 11)))
    assert a == a and a != b


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_are_refused(bad):
    with pytest.raises(ValueError):
        JointCurve(bad, np.zeros((n, 11)))
    control = np.zeros((n, 11)); control[3, 4] = bad
    with pytest.raises(ValueError):
        JointCurve(T, control)


def test_fit_needs_enough_times():
    few = np.linspace(0, T, n - 1)
    with pytest.raises(ValueError):
        fit_curve(T, n, few, np.zeros((n - 1, 11)), -np.ones(11), np.ones(11))
