"""The traffic model: IDM, MOBIL and safety."""

from dataclasses import replace

import numpy as np
import pytest

from highway import Action, Traffic, VecHighway
from highway.physics import CAR_LENGTH, JAM_GAP
from highway.sim import AGGRESSIVE
from tests.scenes import hold, scene


def test_equilibrium_gap_matches_closed_form():
    """One lane of identical drivers: s = (s0 + v T) / sqrt(1 - (v / v0)^4).

    The agent has its own driver settings, so they are overwritten.
    """
    traffic = Traffic(
        density=25, lanes=1, desired_speed=(30, 30), headway=(1.5, 1.5)
    )
    env = VecHighway(1, traffic, warmup_s=0, episode_s=1e6)
    env.reset()
    env.cars.v0[0, 0], env.cars.headway[0, 0] = 30, 1.5
    for _ in range(1200):  # ten minutes
        env.step_rules()
    x, v = np.sort(env.cars.x[0]), env.cars.v[0]
    gaps = np.diff(x, append=x[0] + traffic.length) - CAR_LENGTH
    np.testing.assert_allclose(v, v.mean(), atol=1e-3)
    np.testing.assert_allclose(
        gaps, traffic.length / 25 - CAR_LENGTH, atol=1e-2
    )
    speed = v.mean()
    expected = (JAM_GAP + speed * 1.5) / np.sqrt(1 - (speed / 30) ** 4)
    np.testing.assert_allclose(gaps, expected, rtol=1e-3)


@pytest.mark.parametrize(
    "traffic",
    [
        Traffic(density=7.5),
        Traffic(),
        Traffic(density=30),
        AGGRESSIVE,
        replace(AGGRESSIVE, density=30),
    ],
    ids=["sparse", "training", "dense", "aggressive", "aggressive-dense"],
)
def test_traffic_alone_never_collides(traffic):
    env = VecHighway(32, traffic, seed=3)
    env.reset()
    for _ in range(360):  # three episodes each
        _, _, terminated, _, info = env.step_rules()
        assert not terminated.any()
        assert info["traffic_crashes"].sum() == 0


@pytest.mark.parametrize(
    "traffic", [Traffic(), AGGRESSIVE], ids=["training", "aggressive"]
)
def test_traffic_copes_with_a_stopped_agent(traffic):
    env = VecHighway(32, traffic, seed=4)
    env.reset()
    for _ in range(360):
        *_, info = env.step(np.full(32, Action.SLOWER))
        assert info["traffic_crashes"].sum() == 0


@pytest.mark.parametrize(
    "car_behind, changes",
    [
        (None, True),  # free lane next to the slow leader
        (95, False),  # a fast car is coming up in that lane
    ],
)
def test_mobil_overtakes_only_when_safe(car_behind, changes):
    other = (500, 25, 2) if car_behind is None else (car_behind, 30, 1)
    env = scene([(600, 20, 2), (100, 25, 0), (135, 10, 0), other])
    hold(env, 2)
    hold(env, 3)
    env.step(np.array([Action.KEEP]))
    assert (env.cars.lane[0, 1] == 1) == changes


def test_braking_uses_the_more_urgent_leader_during_a_change():
    """A near car in the old lane must not hide a stopped one further on."""
    env = scene([(500, 0, 0), (100, 20, 0), (130, 20, 1), (150, 0, 0)])
    for car in (1, 2, 3):
        hold(env, car)
    state = env.cars
    state.lane[0, 1], state.old[0, 1], state.timer[0, 1] = 0, 1, 15
    env.step(np.array([Action.KEEP]))
    assert state.v[0, 1] == pytest.approx(16.0)  # 8 m/s^2 for 0.5 s
