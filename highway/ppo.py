"""PPO with GAE, action masks and an optional Lagrangian cost constraint.

The environment is vectorised: `reset()` returns observations and `step(a)`
returns (obs, reward, terminated, truncated, info) with `info["final_obs"]`.
"""

from dataclasses import dataclass

import numpy as np

from highway.nn import MLP, Adam


@dataclass
class Config:
    n_steps: int = 128  # decisions per environment and update
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 1e-3  # falls linearly to a tenth of this
    gamma: float = 0.99
    lam: float = 0.95  # GAE
    clip: float = 0.2
    entropy: float = 0.01
    hidden: int = 128
    # A crash ends the episode. If True, the value of the next episode is added
    # anyway, so that the crash costs its penalty and nothing else.
    continuing: bool = False
    # Lagrangian: wanted cost per decision, or None for no constraint.
    cost_limit: float | None = None
    multiplier: float = 1.0  # starting value
    multiplier_lr: float = 0.1
    multiplier_max: float = 200.0


def log_softmax(logits, mask=None):
    """Log probabilities; actions outside the mask get probability zero."""
    if mask is not None:
        logits = np.where(mask, logits, -1e9)
    z = logits - logits.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def sample(logp, rng):
    """One action per row of log probabilities."""
    cdf = np.cumsum(np.exp(logp), axis=-1)
    u = rng.random((len(logp), 1)) * cdf[:, -1:]
    return (cdf <= u).sum(-1)


def gae(rewards, values, next_values, done, gamma, lam):
    """Generalised advantage estimates for arrays of shape (steps, envs).

    `next_values[t]` is the value that follows step t (zero after a real end).
    `done[t]` stops the trace at the end of an episode.
    """
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    return adv


def policy_loss(logits, mask, actions, old_logp, adv, clip, entropy_coef):
    """Clipped PPO loss with entropy bonus, and its gradient in the logits."""
    n = len(actions)
    rows = np.arange(n)
    logp_all = log_softmax(logits, mask)
    p = np.exp(logp_all)
    logp = logp_all[rows, actions]
    ratio = np.exp(logp - old_logp)
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    entropy = -(p * logp_all).sum(-1)
    loss = -np.minimum(ratio * adv, clipped * adv).mean()
    loss -= entropy_coef * entropy.mean()

    # The first term has no gradient where the clipped one is smaller.
    active = ratio * adv <= clipped * adv
    d_logp = -(active * ratio * adv) / n
    grad = -d_logp[:, None] * p
    grad[rows, actions] += d_logp
    grad += entropy_coef / n * p * (logp_all + entropy[:, None])
    return loss, grad


class PPO:
    """Actor, critic and, with a cost limit, a second critic for the cost."""

    def __init__(self, obs_size, n_actions, config=None, seed=0):
        self.config = config or Config()
        self.rng = np.random.default_rng(seed)
        h = self.config.hidden
        self.actor = MLP([obs_size, h, h, n_actions], self.rng, out_gain=0.01)
        names = ["reward"]
        if self.config.cost_limit is not None:
            names.append("cost")
        self.critics = {n: MLP([obs_size, h, h, 1], self.rng) for n in names}
        self.actor_opt = Adam(self.actor.params, self.config.lr)
        self.critic_opts = {
            n: Adam(c.params, self.config.lr) for n, c in self.critics.items()
        }
        self.multiplier = self.config.multiplier
        self.obs = None

    def value(self, name, obs):
        """Critic output in units of return; the network works in a smaller
        range."""
        flat = obs.reshape(-1, obs.shape[-1])
        out = self.critics[name](flat)[:, 0] / (1.0 - self.config.gamma)
        return out.reshape(obs.shape[:-1])

    def collect(self, env, mask_fn=None):
        """Run the current policy for n_steps in every environment."""
        if self.obs is None:
            self.obs = env.reset()
        steps, n = self.config.n_steps, len(self.obs)
        size = self.obs.shape[1]
        n_actions = self.actor.biases[-1].size
        data = {
            "obs": np.zeros((steps, n, size), np.float32),
            "next_obs": np.zeros((steps, n, size), np.float32),
            "mask": np.ones((steps, n, n_actions), bool),
            "action": np.zeros((steps, n), np.int64),
            "logp": np.zeros((steps, n), np.float32),
            "reward": np.zeros((steps, n), np.float32),
            "cost": np.zeros((steps, n), np.float32),
            "terminated": np.zeros((steps, n), bool),
            "done": np.zeros((steps, n), bool),
        }
        stats = dict.fromkeys(
            ("distance", "crashes", "lane_changes", "intervened"), 0.0
        )
        for t in range(steps):
            obs = self.obs
            logits = self.actor(obs)
            mask = None
            if mask_fn is not None:
                mask = mask_fn(obs)
                data["mask"][t] = mask
                # The policy's free choice would not have been allowed.
                free = sample(log_softmax(logits), self.rng)
                stats["intervened"] += float((~mask[np.arange(n), free]).sum())
            logp = log_softmax(logits, mask)
            action = sample(logp, self.rng)
            self.obs, reward, terminated, truncated, info = env.step(action)
            data["obs"][t] = obs
            # After a crash in a continuing task the next episode follows.
            next_obs = info["final_obs"]
            if self.config.continuing:
                next_obs = np.where(terminated[:, None], self.obs, next_obs)
            data["next_obs"][t] = next_obs
            data["action"][t] = action
            data["logp"][t] = logp[np.arange(n), action]
            data["reward"][t] = reward
            data["cost"][t] = info.get("cost", info.get("crash", 0) > 0)
            data["terminated"][t] = terminated
            data["done"][t] = terminated | truncated
            if "distance" in info:
                stats["distance"] += float(info["distance"].sum())
                stats["crashes"] += float((info["crash"] > 0).sum())
                stats["lane_changes"] += float(info["lane_change"].sum())
        return data, stats

    def advantages(self, data, name):
        """GAE and value targets of the reward or the cost."""
        c = self.config
        values = self.value(name, data["obs"])
        next_values = self.value(name, data["next_obs"])
        if not c.continuing:
            next_values = next_values * ~data["terminated"]
        adv = gae(data[name], values, next_values, data["done"], c.gamma, c.lam)
        return adv, adv + values

    def update(self, data, progress=0.0):
        """Improve actor and critics on one batch; `progress` runs 0 to 1."""
        c = self.config
        adv, target = self.advantages(data, "reward")
        targets = {"reward": target}
        if c.cost_limit is not None:
            cost_adv, targets["cost"] = self.advantages(data, "cost")
            rate = float(data["cost"].mean())
            # Relative excess over the limit, bounded so early data with many
            # crashes does not throw the multiplier far off.
            excess = np.clip(rate / c.cost_limit - 1.0, -1.0, 3.0)
            self.multiplier = float(
                np.clip(
                    self.multiplier + c.multiplier_lr * excess,
                    0.0,
                    c.multiplier_max,
                )
            )
            adv = adv - self.multiplier * cost_adv

        batch = adv.size
        obs = data["obs"].reshape(batch, -1)
        mask = data["mask"].reshape(batch, -1)
        action, old_logp = data["action"].ravel(), data["logp"].ravel()
        adv = adv.ravel()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        targets = {
            n: (t.ravel() * (1.0 - c.gamma)).astype(np.float32)
            for n, t in targets.items()
        }

        lr = c.lr * (1.0 - 0.9 * progress)
        self.actor_opt.lr = lr
        for opt in self.critic_opts.values():
            opt.lr = lr
        for _ in range(c.epochs):
            order = self.rng.permutation(batch)
            for start in range(0, batch, c.minibatch):
                i = order[start : start + c.minibatch]
                logits, inputs = self.actor.forward(obs[i])
                _, grad = policy_loss(
                    logits,
                    mask[i],
                    action[i],
                    old_logp[i],
                    adv[i],
                    c.clip,
                    c.entropy,
                )
                self.actor_opt.step(
                    self.actor.backward(inputs, grad.astype(np.float32))
                )
                for name, critic in self.critics.items():
                    out, inputs = critic.forward(obs[i])
                    error = out - targets[name][i, None]
                    self.critic_opts[name].step(
                        critic.backward(inputs, error / len(i))
                    )


class Policy:
    """A trained actor that can be saved to and loaded from a small file."""

    def __init__(self, actor):
        self.actor = actor

    def act(self, obs, mask=None, rng=None):
        """Most likely allowed action, or a sampled one if `rng` is given."""
        logp = log_softmax(self.actor(obs), mask)
        if rng is None:
            return logp.argmax(-1)
        return sample(logp, rng)

    def save(self, path):
        arrays = {f"w{k}": w for k, w in enumerate(self.actor.weights)}
        arrays |= {f"b{k}": b for k, b in enumerate(self.actor.biases)}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path) as file:
            layers = len(file.files) // 2
            actor = MLP.__new__(MLP)
            actor.weights = [file[f"w{k}"] for k in range(layers)]
            actor.biases = [file[f"b{k}"] for k in range(layers)]
        return cls(actor)
