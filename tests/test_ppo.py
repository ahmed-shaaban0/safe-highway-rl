"""PPO against problems with known answers, and checks of its parts."""

import numpy as np
import pytest

from highway.nn import MLP
from highway.ppo import PPO, Config, Policy, gae, log_softmax, policy_loss


class Corridor:
    """Walk right along six cells. Each step costs 0.1, the goal pays 1.

    The best policy always goes right: from the start it takes five steps.
    """

    cells = 6

    def __init__(self, n_envs):
        self.pos = np.zeros(n_envs, np.int64)
        self.steps = np.zeros(n_envs, np.int64)

    def _obs(self):
        return np.eye(self.cells, dtype=np.float32)[self.pos]

    def reset(self):
        self.pos[:] = 0
        self.steps[:] = 0
        return self._obs()

    def step(self, action):
        self.pos = np.clip(self.pos + 2 * action - 1, 0, self.cells - 1)
        self.steps += 1
        terminated = self.pos == self.cells - 1
        truncated = ~terminated & (self.steps >= 30)
        reward = np.where(terminated, 1.0, -0.1)
        info = {"final_obs": self._obs()}
        done = terminated | truncated
        self.pos[done] = 0
        self.steps[done] = 0
        return self._obs(), reward, terminated, truncated, info


class RiskyBandit:
    """Action 1 pays 1 but costs 1; action 0 pays 0.5 and is free.

    With at most `d` cost per decision the best policy takes action 1 with
    probability d.
    """

    def __init__(self, n_envs):
        self.obs = np.ones((n_envs, 1), np.float32)

    def reset(self):
        return self.obs

    def step(self, action):
        ends = np.ones(len(action), bool)
        info = {"final_obs": self.obs, "cost": action.astype(np.float32)}
        reward = np.where(action == 1, 1.0, 0.5)
        return self.obs, reward, ends, ~ends, info


def train(env, agent, updates):
    for k in range(updates):
        data, _ = agent.collect(env)
        agent.update(data, k / updates)


def test_ppo_solves_the_corridor():
    config = Config(n_steps=64, minibatch=128, gamma=0.9, hidden=32, lr=3e-3)
    agent = PPO(6, 2, config, seed=0)
    env = Corridor(8)
    train(env, agent, 60)
    states = np.eye(6, dtype=np.float32)[:5]
    assert (np.exp(log_softmax(agent.actor(states)))[:, 1] > 0.9).all()
    # Value of the start: four steps of -0.1, then 1, discounted by 0.9.
    best = -0.1 * sum(0.9**k for k in range(4)) + 0.9**4
    assert agent.value("reward", states[:1])[0] == pytest.approx(best, abs=0.05)


@pytest.mark.parametrize("limit", [0.2, 0.6])
def test_lagrangian_keeps_the_cost_limit(limit):
    config = Config(
        n_steps=64,
        minibatch=256,
        hidden=16,
        lr=5e-4,
        cost_limit=limit,
        multiplier=0.0,
        multiplier_lr=0.05,
    )
    agent = PPO(1, 2, config, seed=0)
    env = RiskyBandit(16)
    costs, multipliers = [], []
    for k in range(1000):
        data, _ = agent.collect(env)
        agent.update(data, k / 1000)
        costs.append(data["cost"].mean())
        multipliers.append(agent.multiplier)
    # Policy and multiplier circle around the solution, so take averages.
    assert np.mean(costs[-500:]) == pytest.approx(limit, abs=0.05)
    # At the solution the multiplier is the reward gained per unit of cost.
    assert np.mean(multipliers[-500:]) == pytest.approx(0.5, abs=0.1)


def test_gae_by_hand():
    rewards = np.array([[1.0], [2.0], [3.0]])
    values = np.array([[0.5], [1.0], [1.5]])
    next_values = np.array([[1.0], [0.0], [2.0]])  # the second step ends
    done = np.array([[False], [True], [False]])
    adv = gae(rewards, values, next_values, done, 0.9, 0.8)
    last = 3 + 0.9 * 2 - 1.5
    second = 2 - 1.0
    first = 1 + 0.9 * 1.0 - 0.5 + 0.9 * 0.8 * second
    np.testing.assert_allclose(adv[:, 0], [first, second, last])


def test_network_gradients():
    rng = np.random.default_rng(0)
    net = MLP([4, 8, 8, 3], rng, dtype=np.float64)
    x, target = rng.standard_normal((5, 4)), rng.standard_normal((5, 3))

    def loss():
        return 0.5 * ((net(x) - target) ** 2).sum()

    out, inputs = net.forward(x)
    grads = net.backward(inputs, out - target)
    for param, grad in zip(net.params, grads, strict=True):
        for _ in range(3):
            i = tuple(rng.integers(0, s) for s in param.shape)
            param[i] += 1e-6
            up = loss()
            param[i] -= 2e-6
            down = loss()
            param[i] += 1e-6
            assert grad[i] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_policy_loss_gradient_with_mask():
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((6, 5))
    mask = rng.random((6, 5)) < 0.6
    actions = rng.integers(0, 5, 6)
    mask[np.arange(6), actions] = True
    old = log_softmax(logits, mask)[np.arange(6), actions]
    old += rng.uniform(-0.4, 0.4, 6)  # some ratios are clipped
    adv = rng.standard_normal(6)
    args = (mask, actions, old, adv, 0.2, 0.01)
    _, grad = policy_loss(logits, *args)
    numeric = np.zeros_like(logits)
    for i in np.ndindex(logits.shape):
        step = np.zeros_like(logits)
        step[i] = 1e-6
        numeric[i] = (
            policy_loss(logits + step, *args)[0]
            - policy_loss(logits - step, *args)[0]
        ) / 2e-6
    np.testing.assert_allclose(grad, numeric, atol=1e-6)


def test_masked_actions_are_never_chosen():
    rng = np.random.default_rng(2)
    agent = PPO(3, 5, Config(hidden=8), seed=0)
    policy = Policy(agent.actor)
    obs = rng.standard_normal((2000, 3)).astype(np.float32)
    mask = rng.random((2000, 5)) < 0.4
    mask[:, 0] = True
    for chosen in (policy.act(obs, mask), policy.act(obs, mask, rng)):
        assert mask[np.arange(2000), chosen].all()


def test_saved_policy_acts_the_same(tmp_path):
    policy = Policy(PPO(17, 5, seed=3).actor)
    policy.save(tmp_path / "p.npz")
    obs = np.random.default_rng(0).random((50, 17)).astype(np.float32)
    np.testing.assert_array_equal(
        Policy.load(tmp_path / "p.npz").actor(obs), policy.actor(obs)
    )
    assert (tmp_path / "p.npz").stat().st_size < 100_000
