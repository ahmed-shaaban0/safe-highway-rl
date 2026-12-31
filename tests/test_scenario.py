"""Episodes made from normal numbers are the episodes of the simulator."""

import numpy as np
import pytest

from highway import Action, Traffic, VecHighway
from highway.physics import NO_CRASH
from highway.scenario import (
    CRASHED,
    ScenarioRoad,
    crash_causes,
    margins,
    record,
    run_episodes,
)
from highway.sim import AGGRESSIVE
from tests.scenes import scene

ROADS = [Traffic(), Traffic(density=22.5), AGGRESSIVE]


def features(road):
    """Quantities of every start that the driving depends on."""
    cars = road.cars
    obs = road._observe(np.arange(road.n_envs))
    ahead = (cars.x - cars.x[:, :1]) % road.traffic.length
    lanes = [np.sort((cars.lane == k).sum(1)) for k in range(3)]
    return np.column_stack(
        [
            cars.x[:, 0],
            cars.v[:, 0],
            cars.lane[:, 0],
            obs[:, 5:],
            np.sort(ahead, 1)[:, 1:6],
            cars.v0[:, 1],
            cars.headway[:, 2],
            cars.accel[:, 3],
            cars.brake[:, 4],
            cars.polite[:, 5],
            *lanes,
            cars.v.mean(1),
            (cars.lane[:, 1] == cars.lane[:, 0]),
        ]
    )


def largest_gap(a, b):
    """Kolmogorov-Smirnov distance of two samples."""
    points = np.concatenate([a, b])
    one = np.searchsorted(np.sort(a), points, "right") / len(a)
    two = np.searchsorted(np.sort(b), points, "right") / len(b)
    return np.abs(one - two).max()


@pytest.mark.parametrize("traffic", ROADS)
@pytest.mark.parametrize("warmup", [0.0, 10.0])
def test_starts_have_the_distribution_of_the_simulator(traffic, warmup):
    n = 2000
    theirs = VecHighway(n, traffic, seed=5, warmup_s=warmup)
    theirs.reset()
    ours = ScenarioRoad(n, traffic, warmup_s=warmup)
    ours.z = np.random.default_rng(6).standard_normal((n, ours.dim))
    ours._start(np.arange(n))
    # 0.1 % limit of the test, shared among the columns.
    a, b = features(theirs), features(ours)
    limit = np.sqrt(-np.log(0.0005 / a.shape[1]) / n)
    for one, two in zip(a.T, b.T, strict=True):
        assert largest_gap(one, two) < limit


@pytest.mark.parametrize("stop", [False, True])
def test_episodes_repeat_and_do_not_depend_on_the_batch(stop):
    def choose(obs):
        near = obs[:, [5, 9, 13]].min(1)  # the nearest car ahead in any lane
        return np.where(near > 0.1, Action.FASTER, Action.SLOWER)

    z = np.random.default_rng(7).standard_normal((30, ScenarioRoad().dim))
    together = run_episodes(z, choose, stop=stop)
    alone = [run_episodes(z[k : k + 1], choose, stop=stop) for k in range(30)]
    for name, values in together.items():
        np.testing.assert_array_equal(
            values, np.concatenate([a[name] for a in alone])
        )
    crashed = together["cause"] != NO_CRASH
    assert 0 < crashed.sum() < 30
    np.testing.assert_array_equal(together["margin"] == CRASHED, crashed)


def test_a_small_move_is_a_small_change_of_the_start():
    rng = np.random.default_rng(8)
    road = ScenarioRoad(2, warmup_s=0.0)
    z = rng.standard_normal(road.dim)
    road.z = np.stack([z, z + 1e-6 * rng.standard_normal(road.dim)])
    road._start(np.arange(2))
    np.testing.assert_allclose(road.cars.x[0], road.cars.x[1], atol=0.01)
    np.testing.assert_allclose(road.cars.v0[0], road.cars.v0[1], atol=1e-3)


def test_noise_is_refused():
    with pytest.raises(ValueError):
        ScenarioRoad(1, gap_noise=1.0)


def margin_of(cars, wait=np.inf, stop_car=1):
    out = np.full(1, 1000.0)
    margins(
        scene(cars).cars,
        np.arange(1),
        1000.0,
        np.array([stop_car]),
        np.array([wait]),
        out,
    )
    return out[0]


def test_margin_by_hand():
    # 45 m of gap, closing at 8 m/s: 8 m are needed at 4 m/s^2.
    assert margin_of([(0, 28, 1), (50, 20, 1)]) == pytest.approx(37 / 33)
    # A car behind, closing at 8 m/s: 4 m are needed at 8 m/s^2.
    assert margin_of([(50, 20, 1), (0, 28, 1)]) == pytest.approx(41 / 33)
    # Cars in other lanes do not count.
    assert margin_of([(0, 28, 1), (10, 20, 0)]) == 1000.0


def test_margin_with_an_emergency_stop():
    # The agent needs 98 m to stop, the car ahead 25 m.
    cars = [(0, 28, 1), (50, 20, 1)]
    assert margin_of(cars, wait=0.0) == pytest.approx((45 - 73) / 33)
    assert margin_of(cars, wait=2.0) == pytest.approx((45 - 73) / 33 + 0.04)
    assert margin_of(cars, 60.0, 5) == pytest.approx((45 - 73) / 33 + 0.2)


def test_emergency_stop_brakes_fully_and_drives_on():
    road = ScenarioRoad(40)
    z = np.random.default_rng(9).standard_normal((40, road.dim))
    z[:, road.stop_part] = np.random.default_rng(10).uniform(-1, 0.5, (40, 2))
    z[:, road.stop_part.stop - 1] -= 0.5
    rows = np.arange(40)
    found = {}

    def watch(road, running, step):
        found["car"], found["step"] = road.stop_car, road.stop_step
        found.setdefault("v", []).append(
            road.cars.v[rows, road.stop_car].copy()
        )

    outcome = run_episodes(
        z, lambda obs: np.zeros(len(obs), int), stop=True, watch=watch
    )
    assert (found["car"] > 0).all() and len(set(found["car"])) > 5
    assert outcome["others"].sum() == 0
    speed = np.array(found["v"])
    for e, start in enumerate(found["step"]):
        if speed[start, e] < 10:
            continue
        fall = speed[start, e] - speed[start + 2, e]
        assert fall == pytest.approx(8.0)  # 1 s at 8 m/s^2
        stands = start + np.argmax(speed[start:, e] < 0.1)
        assert stands - start <= np.ceil(speed[start, e] / 4.0) + 1


@pytest.mark.parametrize(
    "change, action, cause",
    [
        (None, Action.LEFT, "agent moved in"),
        ("other", Action.KEEP, "other moved in"),
        (None, Action.FASTER, "same lane"),
    ],
)
def test_crash_causes(change, action, cause):
    """Two cars; the one ahead is much slower and in the lane named."""
    lane = {"agent moved in": 1, "other moved in": 1, "same lane": 0}[cause]
    env = scene([(0, 30, 0), (25, 5, lane)])
    states = {name: [] for name in ("x", "v", "lane", "old", "timer")}
    env.cars.cool[0, 1] = 10**6
    for step in range(12):
        if change and step == 1:
            env.cars.lane[0, 1], env.cars.timer[0, 1] = 0, 15
        for name, rows in states.items():
            rows.append(getattr(env.cars, name).copy())
        env._run(
            np.array([action if step == 1 else Action.KEEP]),
            np.arange(1),
            False,
            False,
        )
        if env._out[0, 0]:
            break
    assert env._out[0, 0] > 0
    for _ in range(3):  # the crashed state repeats
        for name, rows in states.items():
            rows.append(getattr(env.cars, name).copy())
    states = {name: np.stack(rows) for name, rows in states.items()}
    partner, since, causes = crash_causes(states, 1000.0)
    assert causes == [cause] and partner[0] == 1


def test_a_recorded_episode_is_the_same_episode():
    def choose(obs):
        return np.full(len(obs), Action.FASTER)

    z = np.random.default_rng(11).standard_normal((20, ScenarioRoad().dim))
    outcome, states = record(z, choose)
    for name, values in run_episodes(z, choose).items():
        np.testing.assert_array_equal(values, outcome[name])
    partner, *_ = crash_causes(states, 1000.0)
    np.testing.assert_array_equal(partner >= 0, outcome["cause"] != NO_CRASH)
    assert (partner >= 0).any()
