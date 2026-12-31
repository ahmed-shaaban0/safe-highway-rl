"""The reachable sets are safe, lie inside the RSS sets and settle on a grid.

Safety is checked without the tables, by moving the cars under the worst case,
once in small time steps and once in the simulator.
"""

from functools import lru_cache

import numpy as np
import pytest

from highway import Action, Traffic, VecHighway
from highway.physics import ACTION_ACCEL, CAR_LENGTH, DT, SUBSTEPS, V_MAX
from highway.reach import (
    CHANGE_PERIODS,
    LONGITUDINAL,
    Exact,
    Reach,
    reach_shield,
)
from highway.shield import RSS, allowed_actions, safe_gap
from tests.scenes import hold, scene
from tests.test_shield import smallest_gap, traffic_states

RULES = RSS()


@lru_cache
def coarse(spacing):
    return Reach(spacing=spacing)


def states(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, V_MAX, (2, n))


def lowest_gap(gap, rear_v, front_v, accel, periods):
    """Smallest gap while the car ahead matters, in steps of 10 ms.

    The agent takes `accel` for one decision period and then brakes. The car
    ahead brakes all the time.
    """
    rear, front = np.array(rear_v, float), np.array(front_v, float)
    gap = np.array(gap, float)
    low, dt = gap.copy(), 0.01
    for k in range(int(round(periods * DT * SUBSTEPS / dt))):
        a = accel if k * dt < DT * SUBSTEPS - 1e-9 else -RULES.ego_brake
        new_rear = np.clip(rear + a * dt, 0.0, V_MAX)
        new_front = np.clip(front - RULES.front_brake * dt, 0.0, None)
        gap += 0.5 * (front + new_front - rear - new_rear) * dt
        low = np.minimum(low, gap)
        rear, front = new_rear, new_front
    return low


@pytest.mark.parametrize("action", LONGITUDINAL)
def test_safe_states_stay_safe_for_as_long_as_the_car_matters(action):
    v, w = states()
    for periods in (1, 2, CHANGE_PERIODS, 0):
        need = reach_shield().front_need(v, w, action, periods)
        low = lowest_gap(need + 1e-3, v, w, ACTION_ACCEL[action], periods or 40)
        # The simulator takes coarser steps than this check, by millimetres.
        assert low.min() > -0.02


@pytest.mark.parametrize("action", LONGITUDINAL)
def test_the_set_for_a_car_that_stays_is_the_rss_set(action):
    v, w = states()
    need = reach_shield().front_need(v, w, action)
    rss = safe_gap(
        v,
        w,
        ACTION_ACCEL[action],
        RULES.ego_brake,
        RULES.front_brake,
        RULES.response,
    )
    # Never much larger than RSS: the excess comes from the grid alone.
    assert (need - rss).max() < 0.7
    # Smaller only near the top speed, which RSS does not know about.
    below = v < V_MAX - 1.0
    assert (need - rss)[below].min() > -0.02


def test_speeding_up_never_helps_so_the_agent_brakes():
    front = reach_shield().front
    assert (front[:, 0] <= front[:, 1]).all()
    assert (front[:, 1] <= front[:, 2]).all()


def test_a_car_that_matters_longer_needs_more_room():
    front = reach_shield().front
    order = [*range(1, CHANGE_PERIODS + 1), 0]
    for short, long in zip(order, order[1:], strict=False):
        assert (front[short] <= front[long] + 1e-9).all()


def test_behind_is_the_rss_set():
    v, u = states()
    need = reach_shield().behind_need(u, v)
    rss = safe_gap(
        u,
        v,
        RULES.rear_accel,
        RULES.rear_brake,
        RULES.ego_brake,
        RULES.response,
    )
    assert -0.02 < (need - rss).min() and (need - rss).max() < 1.0
    low = smallest_gap(
        need + 1e-3, u, v, RULES.rear_accel, RULES.rear_brake, RULES.ego_brake
    )
    assert low.min() > -0.02


@pytest.mark.parametrize("periods", [0, CHANGE_PERIODS])
def test_a_finer_grid_changes_little(periods):
    v, w = states()
    fine = coarse(0.025).front_need(v, w, Action.KEEP, periods)
    for spacing, most in ((0.5, 6.0), (0.1, 1.2), (0.05, 0.6)):
        need = coarse(spacing).front_need(v, w, Action.KEEP, periods)
        # Rounding errs on the safe side, and less so on a finer grid.
        assert (need - fine).min() > -0.01
        assert (need - fine).max() < most


def test_allows_what_rss_allows_with_one_metre_less_room():
    """The grid costs less than 1 m, so RSS with 1 m less is allowed."""
    obs = traffic_states().astype(float)
    closer = obs.copy()
    closer[:, 5::2] -= 0.01  # every gap, of 100 m
    reach = reach_shield().allowed_actions(obs)
    rss = allowed_actions(closer, rss=RSS(min_gap=1.0))
    assert reach.any(1).all()
    assert not (rss & ~reach)[rss.sum(1) > 1].any()
    assert (reach & ~allowed_actions(obs)).any()


@pytest.mark.parametrize("periods", [0, 1, 2, CHANGE_PERIODS])
def test_the_grid_lies_within_a_metre_above_the_exact_sets(periods):
    v, w = states()
    for action in LONGITUDINAL:
        excess = reach_shield().front_need(
            v, w, action, periods
        ) - Exact().front_need(v, w, action, periods)
        assert -0.01 < excess.min() and excess.max() < 1.0
    excess = reach_shield().behind_need(w, v) - Exact().behind_need(w, v)
    assert -0.01 < excess.min() and excess.max() < 1.0


def test_without_a_grid_the_shield_allows_at_least_as_much():
    obs = traffic_states().astype(float)
    grid = reach_shield().allowed_actions(obs)
    exact = Exact().allowed_actions(obs)
    # Where nothing is safe both leave SLOWER, which the other may not need.
    assert not (grid & ~exact)[grid.sum(1) > 1].any()


def change_scene(gap, speed=25.0, lead_speed=25.0):
    """The agent behind a car in lane 0, with lane 1 free."""
    env = scene(
        [(0, speed, 0), (gap + CAR_LENGTH, lead_speed, 0), (500, speed, 2)]
    )
    hold(env, 1)
    return env


def change_and_brake(env, lead_speed):
    """Change left, then brake, behind a car that stops at 8 m/s^2."""
    action = Action.LEFT
    for _ in range(12):
        new = max(0.0, lead_speed - RULES.front_brake * DT * SUBSTEPS)
        env.cars.v[0, 1] = 0.5 * (lead_speed + new)  # same distance covered
        env.cars.accel[0, 1] = 1e-9
        env.cars.v0[0, 1] = max(env.cars.v[0, 1], 1e-9)
        lead_speed = new
        _, _, terminated, _, _ = env.step(np.array([action]))
        if terminated[0]:
            return True
        action = Action.SLOWER
    return False


def test_the_lane_being_left_needs_less_room_and_that_is_enough():
    need = float(
        reach_shield().front_need(
            np.array(25.0), np.array(25.0), Action.KEEP, CHANGE_PERIODS
        )
    )
    rss = float(safe_gap(25.0, 25.0, 0.0, 4.0, 8.0, 0.5))
    assert need < 10 < 45 < rss
    env = change_scene(need + 0.2)
    obs = env._observe(np.arange(1))
    assert reach_shield().allowed_actions(obs)[0, Action.LEFT]
    assert not allowed_actions(obs)[0, Action.LEFT]
    assert not change_and_brake(env, 25.0)
    # The bound is tight: a little closer and the same moves end in a crash.
    assert change_and_brake(change_scene(need - 1.0), 25.0)


@pytest.mark.parametrize("density", [15.0, 30.0])
def test_driving_with_the_shield_in_traffic_does_not_crash(density):
    env = VecHighway(32, Traffic(density=density), seed=3)
    obs = env.reset()
    rng = np.random.default_rng(0)
    changes = 0
    for _ in range(240):
        mask = reach_shield().allowed_actions(obs)
        scores = rng.random(mask.shape) + [0, 0, 1, 0.5, 0.5]
        action = np.where(mask, scores, -1).argmax(1)
        obs, _, terminated, _, info = env.step(action)
        changes += info["lane_change"].sum()
        assert not terminated.any()
    # Twice the training density leaves hardly room to change lanes.
    assert changes > 50 or density > 20
