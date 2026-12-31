"""The highway-env adapter gives the policy the same view and actions."""

import numpy as np
import pytest
from scenes import scene

from highway import Action
from highway.transfer import HighwayEnvRoad, lane_index

IDMVehicle = pytest.importorskip("highway_env.vehicle.behavior").IDMVehicle

# (position, speed, lane counted from the right); the agent is first.
CARS = [
    (500, 25, 1),
    (540, 20, 1),
    (470, 28, 1),
    (503, 22, 0),
    (430, 30, 0),
    (650, 24, 2),
    (300, 26, 2),
]


def built(cars):
    """A highway-env road with exactly these cars."""
    road = HighwayEnvRoad(0, warmup_s=0)
    road.road.vehicles = [
        IDMVehicle(
            road.road,
            [x, (2 - lane) * 4.0],
            speed=v,
            target_speed=30.0,
            enable_lane_change=False,
        )
        for x, v, lane in cars
    ]
    road.agent = road.road.vehicles[0]
    road._take_over()
    return road


def test_observation_matches_our_simulator():
    ours = scene(CARS)._observe(np.arange(1))[0]
    theirs = built(CARS).observe()
    np.testing.assert_allclose(theirs, ours, atol=1e-6)


@pytest.mark.parametrize("action,lane", [(Action.LEFT, 2), (Action.RIGHT, 0)])
def test_lane_change_goes_the_same_way(action, lane):
    road = built([(500, 25, 1)])
    info = road.step(action)
    assert info["lane_change"]
    obs = road.observe()
    assert obs[1:4].argmax() == lane
    # During the change the sign says which side the old lane is on.
    assert np.sign(obs[4]) == (-1 if action == Action.LEFT else 1)
    for _ in range(6):
        road.step(Action.KEEP)
    assert road.observe()[4] == 0
    assert road.agent.target_lane_index == lane_index(2 - lane)


def test_speed_actions():
    road = built([(500, 25, 1)])
    road.step(Action.SLOWER)
    assert road.agent.speed == pytest.approx(23.0, abs=0.01)
    road.step(Action.FASTER)
    assert road.agent.speed == pytest.approx(24.0, abs=0.01)
