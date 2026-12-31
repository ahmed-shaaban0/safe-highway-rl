import numpy as np
import pytest

from highway.sim import SPEED_SCALE, VIEW
from highway.track import Tracker


def observation(gaps, rels):
    """One environment with three lanes; gaps in m, relative speeds in m/s."""
    obs = np.zeros((1, 17))
    obs[0, 5::2] = np.asarray(gaps) / VIEW
    obs[0, 6::2] = np.asarray(rels) / SPEED_SCALE
    return obs


def drive(tracker, steps, seed=0):
    """Cars at constant relative speed, seen through noise."""
    rng = np.random.default_rng(seed)
    start = np.array([30.0, 40.0, 50.0, 60.0, 35.0, 45.0])
    rel = np.array([1.0, -1.0, 0.5, -0.5, -1.0, 1.0])
    sign = np.tile([1.0, -1.0], 3)
    errors = []
    for t in range(steps):
        gap = start + sign * rel * 0.5 * t
        seen = observation(
            gap + 2.0 * rng.standard_normal(6),
            rel + 1.0 * rng.standard_normal(6),
        )
        out = tracker.update(seen)
        errors.append((out[0, 5::2] * VIEW - gap, seen[0, 5::2] * VIEW - gap))
    return np.array(errors)


def test_the_filter_reduces_the_noise():
    errors = drive(Tracker(accel_noise=0.1), 20)[5:]
    filtered, raw = np.sqrt((errors**2).mean((0, 2)))
    assert filtered < 0.7 * raw


def test_a_jump_starts_a_new_track():
    tracker = Tracker()
    for _ in range(5):
        tracker.update(observation([50.0] * 6, [0.0] * 6))
    new = observation([10.0] + [50.0] * 5, [0.0] * 6)
    assert tracker.update(new)[0, 5] == pytest.approx(10.0 / VIEW)


def test_empty_slots_and_reset():
    tracker = Tracker()
    empty = observation([VIEW] * 6, [0.0] * 6)
    np.testing.assert_allclose(tracker.update(empty), empty, atol=1e-6)
    near = observation([40.0] * 6, [0.0] * 6)
    np.testing.assert_allclose(tracker.update(near), near, atol=1e-6)
    tracker.reset([0])
    other = observation([43.0] * 6, [0.0] * 6)
    np.testing.assert_allclose(tracker.update(other), other, atol=1e-6)


def test_own_values_are_passed_through():
    obs = observation([40.0] * 6, [0.0] * 6)
    obs[0, :5] = [0.7, 0.0, 1.0, 0.0, 0.0]
    np.testing.assert_allclose(
        Tracker().update(obs)[0, :5], obs[0, :5], atol=1e-6
    )
