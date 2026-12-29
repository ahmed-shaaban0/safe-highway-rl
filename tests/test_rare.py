"""The rare-event estimators on models whose probability is known."""

import numpy as np
import pytest
from scipy.special import ndtr

from highway.rare import (
    Shift,
    fit_shift,
    importance,
    interval,
    move,
    plan_splitting,
    splitting,
    standard_error,
    summary,
    weights,
)

DIM = 40


def line(z):
    """Event: the scaled sum of all numbers exceeds 4.5."""
    room = 4.5 - z.sum(1) / np.sqrt(z.shape[1])
    return np.where(room <= 0, -np.inf, room), np.ones(len(z))


LINE = float(ndtr(-4.5))  # 3.4e-6


def brake(z):
    """Event: a gap of 40 m and more is too short to brake in.

    What the gap has beyond 40 m is exponential with mean 40 m, the closing
    speed is exponential with mean 2 m/s, and the car brakes at 4 m/s^2. The
    other numbers do nothing.
    """
    gap = 40.0 - 40.0 * np.log(ndtr(z[:, 0]))
    speed = -2.0 * np.log(ndtr(z[:, 1]))
    room = gap - speed**2 / 8.0
    return np.where(room <= 0, -np.inf, room), np.ones(len(z))


def brake_probability():
    """The chance of a too short gap, averaged over the closing speed s."""
    s = (np.arange(400_000) + 0.5) * 2e-4
    short = -np.expm1(-np.maximum(s**2 / 8.0 - 40.0, 0.0) / 40.0)
    return float(np.sum(short * 0.5 * np.exp(-s / 2.0)) * 2e-4)


MODELS = [(line, LINE), (brake, brake_probability())]


@pytest.mark.parametrize("score, truth", MODELS)
def test_splitting_finds_the_known_probability(score, truth):
    plan, _ = plan_splitting(score, DIM, 2000, np.random.default_rng(0))
    values, cost, events, _ = splitting(score, DIM, 40_000, plan,
                                        np.random.default_rng(1))
    error = standard_error(values)
    assert abs(values.mean() - truth) < 3 * error
    assert error < 0.15 * truth
    assert (score(events)[0] == -np.inf).all()


@pytest.mark.parametrize("score, truth", MODELS)
def test_importance_sampling_finds_the_known_probability(score, truth):
    shift, _ = fit_shift(score, DIM, 4000, np.random.default_rng(0))
    values, _, events, _ = importance(score, 40_000, shift,
                                      np.random.default_rng(1))
    error = standard_error(values)
    assert abs(values.mean() - truth) < 3 * error
    assert error < 0.15 * truth
    assert (score(events)[0] == -np.inf).all()


def test_splitting_is_unbiased_and_its_interval_covers():
    """Many small runs, where a bias or a wrong interval would show."""
    plan, _ = plan_splitting(line, DIM, 2000, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    runs = [splitting(line, DIM, 1000, plan, rng)[0] for _ in range(200)]
    means = np.array([values.mean() for values in runs])
    assert abs(means.mean() - LINE) < 3 * standard_error(means)
    # The error taken from the starting rows matches the spread of the runs.
    claimed = np.sqrt(np.mean([standard_error(v) ** 2 for v in runs]))
    assert claimed == pytest.approx(means.std(ddof=1), rel=0.2)
    covered = [low <= LINE <= high
               for _, low, high in (interval(*summary(v)) for v in runs)]
    assert np.mean(covered) > 0.9


def test_weights_average_to_one():
    shift = Shift(np.array([1.5, 0.0, -0.5]), 0.1)
    rng = np.random.default_rng(4)
    values, *_ = importance(
        lambda z: (np.full(len(z), -np.inf), np.ones(len(z))), 100_000, shift,
        rng)
    assert abs(values.mean() - 1.0) < 3 * standard_error(values)
    assert weights(np.zeros((1, 3)), Shift(np.zeros(3), 0.1))[0] == 1.0


def test_interval_matches_known_poisson_limits():
    # Exact 95 % limits of a Poisson mean: 0 events 3.689, 10 events 4.795
    # and 18.39.
    n = 100_000
    high = interval(*summary(np.zeros(n)))[2]
    assert high * n == pytest.approx(3.689, abs=1e-3)
    values = np.zeros(n)
    values[:10] = 1.0
    _, low, high = interval(*summary(values))
    assert low * n == pytest.approx(4.795, abs=1e-3)
    assert high * n == pytest.approx(18.39, abs=1e-2)


def test_moves_keep_the_distribution():
    rng = np.random.default_rng(5)
    z = rng.standard_normal((50_000, 4))
    new = move(z, 0.6, rng, slice(1, 3))
    np.testing.assert_allclose(new.mean(0), 0.0, atol=0.02)
    np.testing.assert_allclose(new.std(0), 1.0, atol=0.02)
    np.testing.assert_allclose(np.cov(new.T), np.eye(4), atol=0.03)
    # About half of the rows move only in the part.
    assert np.mean(new[:, 0] == z[:, 0]) == pytest.approx(0.5, abs=0.02)
    assert (new[:, 1:3] != z[:, 1:3]).all()


def test_splitting_with_a_part_is_unbiased():
    part = slice(0, 2)
    plan, _ = plan_splitting(brake, DIM, 2000, np.random.default_rng(6),
                             part=part)
    values, *_ = splitting(brake, DIM, 40_000, plan,
                           np.random.default_rng(7), part)
    error = standard_error(values)
    assert abs(values.mean() - brake_probability()) < 3 * error
    assert error < 0.15 * brake_probability()
