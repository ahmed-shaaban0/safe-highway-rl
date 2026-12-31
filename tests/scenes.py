"""Hand-placed traffic for the tests."""

import numpy as np

from highway import Traffic, VecHighway


def scene(cars, **kwargs):
    """One environment with cars given as (position, speed, lane); agent first.

    No warm-up, and all drivers are alike: desired speed 30 m/s, headway 1.5 s.
    """
    traffic = Traffic(
        density=len(cars) / 3,
        desired_speed=(30, 30),
        headway=(1.5, 1.5),
        politeness=(0, 0),
    )
    env = VecHighway(1, traffic, warmup_s=0, **kwargs)
    env.reset()
    x, v, lane = (np.array(column) for column in zip(*cars, strict=True))
    state = env.cars
    state.x[0], state.v[0] = x, v
    state.lane[0], state.old[0] = lane, lane
    state.order[0] = np.argsort(x, kind="stable")
    return env


def hold(env, car):
    """Stop a driver from changing lanes, to keep a scene as built."""
    env.cars.cool[0, car] = 10**6
