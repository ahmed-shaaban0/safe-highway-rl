"""The environment: actions, lane changes, collisions, batching."""

import numpy as np
import pytest

from highway import Action, Crash, Traffic, VecHighway
from highway.physics import V_MAX
from highway.sim import AGENT_DRIVER
from tests.scenes import hold, scene


def act(env, action):
    return env.step(np.array([action]))


def test_speed_actions():
    env = scene([(0, 20, 1), (500, 20, 0)])
    act(env, Action.FASTER)
    assert env.cars.v[0, 0] == pytest.approx(21.0)
    act(env, Action.KEEP)
    assert env.cars.v[0, 0] == pytest.approx(21.0)
    act(env, Action.SLOWER)
    assert env.cars.v[0, 0] == pytest.approx(19.0)


def test_speed_stays_in_range():
    env = scene([(0, 34.9, 1), (500, 20, 0)])
    act(env, Action.FASTER)
    assert env.cars.v[0, 0] == V_MAX
    env.cars.v[0, 0] = 0.5
    act(env, Action.SLOWER)
    assert env.cars.v[0, 0] == 0.0


def test_lane_change_takes_one_and_a_half_seconds():
    env = scene([(0, 20, 0), (500, 20, 2)])
    hold(env, 1)
    state = env.cars
    act(env, Action.LEFT)
    for left in (10, 5):  # in both lanes after 0.5 s and 1.0 s
        assert (state.old[0, 0], state.lane[0, 0]) == (0, 1)
        assert state.timer[0, 0] == left
        act(env, Action.LEFT)  # ignored while changing
    assert (state.old[0, 0], state.lane[0, 0]) == (1, 1)
    assert state.timer[0, 0] == 0


def test_no_lane_beyond_the_road():
    env = scene([(0, 20, 0), (500, 20, 2)])
    _, reward, *_, info = act(env, Action.RIGHT)
    assert env.cars.lane[0, 0] == 0
    assert not info["lane_change"][0]
    assert reward[0] == pytest.approx(20 / V_MAX)


def test_reward_counts_lane_change_cost():
    env = scene([(0, 21, 0), (500, 20, 2)], lane_change_cost=0.1)
    _, reward, *_, info = act(env, Action.LEFT)
    assert info["lane_change"][0]
    assert reward[0] == pytest.approx(21 / V_MAX - 0.1)
    assert info["distance"][0] == pytest.approx(10.5)


@pytest.mark.parametrize(
    "cars, action, cause",
    [
        ([(0, 30, 0), (12, 5, 0)], Action.KEEP, Crash.REAR_END),
        ([(20, 0, 0), (8, 30, 0)], Action.KEEP, Crash.HIT_FROM_BEHIND),
        ([(100, 20, 0), (102, 20, 1)], Action.LEFT, Crash.LANE_CHANGE),
    ],
    ids=["rear-end", "from-behind", "lane-change"],
)
def test_collision_causes(cars, action, cause):
    env = scene(cars, crash_penalty=3.0)
    hold(env, 1)
    _, reward, terminated, truncated, info = act(env, action)
    assert terminated[0] and not truncated[0]
    assert info["crash"][0] == cause
    assert reward[0] < -2.0
    assert env.steps[0] == 0  # the next episode has started


def test_collision_across_the_end_of_the_ring():
    env = scene([(995, 30, 0), (3, 0, 0)])
    hold(env, 1)
    *_, info = act(env, Action.KEEP)
    assert info["crash"][0] == Crash.REAR_END


def test_observation():
    env = scene([(995, 17.5, 1), (30, 27.5, 1), (965, 7.5, 0), (998, 17.5, 2)])
    obs = env._observe(np.arange(1))[0]
    assert obs.shape == (env.obs_size,) == (17,)
    np.testing.assert_allclose(obs[:5], [0.5, 0, 1, 0, 0])
    right, own, left = obs[5:].reshape(3, 4)
    # Lane 0 has one car, 30 m back one way and 970 m ahead the other.
    np.testing.assert_allclose(right, [1.0, -0.5, 0.25, -0.5], atol=1e-6)
    np.testing.assert_allclose(own, [0.3, 0.5, 1.0, 0.5], atol=1e-6)
    # A car 3 m ahead in lane 2 is alongside: the gap is negative.
    np.testing.assert_allclose(left, [-0.02, 0.0, 1.0, 0.0], atol=1e-6)


def test_time_limit_truncates_and_restarts():
    env = VecHighway(2, episode_s=2.0)
    env.reset()
    for step in range(1, 5):
        obs, _, terminated, truncated, info = env.step_rules()
        assert not terminated.any()
        assert truncated.all() == (step == 4)
    assert (env.steps == 0).all() and (env.episode == 1).all()
    assert not np.array_equal(obs, info["final_obs"])


def rollout(env, actions):
    """Observations and rewards over a sequence of action arrays."""
    records = [env.reset()]
    for action in actions:
        obs, reward, *_ = env.step(action)
        records += [obs, reward[:, None]]
    return records


@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_vectorised_and_single_runs_agree(noise):
    rng = np.random.default_rng(0)
    actions = rng.choice(5, (150, 4), p=[0.1, 0.6, 0.1, 0.1, 0.1])
    options = {"seed": 7, "gap_noise": noise, "speed_noise": noise}
    together = rollout(VecHighway(4, **options), actions)
    for i in range(4):
        alone = rollout(
            VecHighway(1, first_env=i, **options), actions[:, i : i + 1]
        )
        for a, b in zip(together, alone, strict=True):
            np.testing.assert_array_equal(a[i], b[0])


def test_reset_repeats_the_traffic():
    env = VecHighway(3, seed=5)
    first = env.reset()
    for _ in range(10):
        env.step_rules()
    np.testing.assert_array_equal(env.reset(), first)
    assert not np.array_equal(env.reset(seed=6), first)


def test_noise_changes_only_what_is_seen():
    clean = VecHighway(2, seed=1)
    noisy = VecHighway(2, seed=1, gap_noise=2.0, speed_noise=1.0)
    assert not np.array_equal(clean.reset(), noisy.reset())
    np.testing.assert_array_equal(clean.cars.x, noisy.cars.x)


def test_bad_input():
    env = VecHighway(2)
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.array([1]))
    with pytest.raises(ValueError):
        env.step(np.array([1, 5]))
    with pytest.raises(ValueError):
        VecHighway(1, Traffic(density=200))


def test_rule_driver_can_be_kept_in_its_lane():
    env = VecHighway(8, seed=2)
    env.reset()
    lanes = env.cars.lane[:, 0].copy()
    for _ in range(60):
        *_, info = env.step_rules(lane_changes=False)
        assert not info["lane_change"].any()
    np.testing.assert_array_equal(env.cars.lane[:, 0], lanes)


def test_rule_based_agent_keeps_its_braking_limit():
    env = VecHighway(n_envs=4, seed=3, rule_brake=1.0)
    env.reset()
    for _ in range(40):
        before = env.cars.v[:, 0].copy()
        _, _, terminated, truncated, info = env.step_rules()
        running = ~(terminated | truncated)
        assert np.all((before - info["speed"])[running] <= 0.5 + 1e-9)


def test_every_method_starts_in_the_same_state():
    plain = VecHighway(n_envs=4, seed=5)
    tuned = VecHighway(
        n_envs=4,
        seed=5,
        rule_brake=4.0,
        rule_driver={"headway": 0.25, "polite": 0.0},
    )
    assert np.array_equal(plain.reset(), tuned.reset())
    for name in ("x", "v", "lane"):
        assert np.array_equal(
            getattr(plain.cars, name), getattr(tuned.cars, name)
        )
    # The settings hold for the agent alone, and again after a restart.
    for _ in range(121):
        tuned.step_rules()
    assert (tuned.episode > 0).all()
    assert (tuned.cars.headway[:, 0] == 0.25).all()
    assert (tuned.cars.headway[:, 1:] > 0.25).all()
    assert (plain.cars.headway[:, 0] == AGENT_DRIVER["headway"]).all()


def test_the_default_driver_cannot_be_changed():
    with pytest.raises(TypeError):
        AGENT_DRIVER["headway"] = 0.25
