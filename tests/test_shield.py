"""The shield never lets an unsafe action through.

Safety is checked independently of the RSS formula, by moving the two cars
forward in small time steps under the assumed worst case.
"""

import numpy as np
import pytest

from highway import Action, Traffic, VecHighway
from highway.physics import ACTION_ACCEL, CAR_LENGTH, DT, SUBSTEPS, V_MAX
from highway.shield import RSS, allowed_actions, safe_gap
from tests.scenes import hold, scene

RULES = RSS()


def smallest_gap(gap, rear_v, front_v, accel, rear_brake, front_brake):
    """Move both cars until they stand; return the smallest gap seen."""
    rear_v, front_v, gap = (np.array(a, float) for a in (rear_v, front_v, gap))
    low = gap.copy()
    dt = 0.01
    for k in range(1500):
        a = accel if k * dt < RULES.response - 1e-9 else -rear_brake
        new_rear = np.clip(rear_v + a * dt, 0.0, None)
        new_front = np.clip(front_v - front_brake * dt, 0.0, None)
        gap += 0.5 * (front_v + new_front - rear_v - new_rear) * dt
        low = np.minimum(low, gap)
        rear_v, front_v = new_rear, new_front
    return low


@pytest.mark.parametrize("accel", [-4.0, 0.0, 2.0])
def test_safe_gap_is_enough_and_not_more(accel):
    rng = np.random.default_rng(0)
    rear, front = rng.uniform(0, V_MAX, (2, 5000))
    need = safe_gap(
        rear, front, accel, RULES.ego_brake, RULES.front_brake, RULES.response
    )
    low = smallest_gap(
        need, rear, front, accel, RULES.ego_brake, RULES.front_brake
    )
    assert low.min() > -0.02
    # Where a distance is needed, it is used up: the bound is tight.
    np.testing.assert_allclose(low[need > 0], 0.0, atol=0.05)


def traffic_states():
    """Observations from rule-based and random driving at two densities."""
    rng = np.random.default_rng(1)
    states = []
    for seed in (0, 1):
        env = VecHighway(64, seed=seed)
        obs = env.reset()
        for _ in range(120):
            states.append(obs)
            if seed:
                obs, *_ = env.step(rng.integers(0, 5, 64))
            else:
                obs, *_ = env.step_rules()
    return np.concatenate(states)


def test_every_allowed_action_is_safe():
    obs = traffic_states().astype(float)
    mask = allowed_actions(obs)
    assert mask.any(1).all()
    v = obs[:, 0] * V_MAX
    lane = obs[:, 1:4].argmax(1)
    side = np.sign(obs[:, 4]).astype(int)
    cars = obs[:, 5:].reshape(-1, 3, 4)
    rows = np.arange(len(obs))
    # "Nothing is safe" leaves SLOWER alone; that case is tested separately.
    checked = 0
    for action in Action:
        step = {Action.LEFT: 1, Action.RIGHT: -1}.get(action, 0)
        use = mask[:, action].copy()
        if action == Action.SLOWER:
            use &= mask.sum(1) > 1
        # The lanes with a car ahead that matters: two during a lane change.
        other = lane + step if step else np.where(side != 0, lane + side, lane)
        lanes = [lane, other]
        for target in lanes:
            i = rows[use]
            gap = cars[i, target[i], 0] * 100
            front_v = np.clip(v[i] + cars[i, target[i], 1] * 20, 0, None)
            accel = ACTION_ACCEL[action]
            low = smallest_gap(
                gap, v[i], front_v, accel, RULES.ego_brake, RULES.front_brake
            )
            assert (low > 0).all()
            checked += len(i)
        if step:
            i = rows[use]
            target = lane[i] + step
            gap = cars[i, target, 2] * 100
            rear_v = np.clip(v[i] + cars[i, target, 3] * 20, 0, None)
            low = smallest_gap(
                gap,
                rear_v,
                v[i],
                RULES.rear_accel,
                RULES.rear_brake,
                RULES.ego_brake,
            )
            assert (low > 0).all()
            checked += len(i)
    assert checked > 10_000


def mask_of(env):
    return allowed_actions(env._observe(np.arange(1)))[0]


def test_free_road_allows_everything_below_the_sensor_limit():
    env = scene([(0, 25, 1), (500, 25, 1)])
    assert mask_of(env).all()


def test_no_change_next_to_a_car_or_off_the_road():
    env = scene([(100, 20, 0), (102, 20, 1)])
    mask = mask_of(env)
    assert not mask[Action.LEFT] and not mask[Action.RIGHT]
    assert mask[Action.KEEP]


def test_no_change_in_front_of_a_fast_car():
    env = scene([(100, 15, 0), (80, 32, 1)])
    assert not mask_of(env)[Action.LEFT]


def test_brakes_when_nothing_is_safe():
    env = scene([(0, 30, 0), (20, 0, 0), (0, 30, 1)])
    assert list(np.flatnonzero(mask_of(env))) == [Action.SLOWER]


@pytest.mark.parametrize("speed", [15.0, 25.0, 35.0])
def test_never_hits_a_car_that_brakes_hard(speed):
    """Always asking for more speed behind a leader that stops at 8 m/s^2."""
    env = scene([(0, speed, 1), (90, speed, 1)])
    hold(env, 1)
    env.cars.accel[0, 1] = 1e-9  # the leader keeps the speed it is given
    want = [Action.FASTER, Action.KEEP, Action.SLOWER]
    lead_v = speed
    for _ in range(40):
        mask = mask_of(env)
        action = next(a for a in want if mask[a])
        # Move the leader by hand: harder braking than its driver model has.
        new_v = max(0.0, lead_v - RULES.front_brake * DT * SUBSTEPS)
        env.cars.v[0, 1] = 0.5 * (lead_v + new_v)  # same distance covered
        lead_v = new_v
        _, _, terminated, _, _ = env.step(np.array([action]))
        assert not terminated[0]
    gap = (env.cars.x[0, 1] - env.cars.x[0, 0] - CAR_LENGTH) % 1000
    assert 0 < gap < 100 and env.cars.v[0, 0] < 1.0


@pytest.mark.parametrize("density", [15.0, 30.0])
def test_shielded_driving_in_traffic_does_not_crash(density):
    """Not a proof: cars that cut in can break the RSS assumptions."""
    env = VecHighway(16, Traffic(density=density), seed=3)
    obs = env.reset()
    for _ in range(240):
        mask = allowed_actions(obs)
        action = np.where(
            mask[:, Action.FASTER],
            Action.FASTER,
            np.where(mask[:, Action.KEEP], Action.KEEP, Action.SLOWER),
        )
        obs, _, terminated, _, _ = env.step(action)
        assert not terminated.any()
