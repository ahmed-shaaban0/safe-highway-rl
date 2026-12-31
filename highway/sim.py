"""Vectorised three-lane ring road with one agent among rule-based drivers."""

from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

import numpy as np

from highway import physics
from highway.physics import (
    CAR_LENGTH,
    DT,
    HARD_BRAKE,
    JAM_GAP,
    SUBSTEPS,
    V_MAX,
)

VIEW = 100.0  # gaps in the observation are clipped here, m
SPEED_SCALE = 20.0  # relative speeds are divided by this, m/s


class Action(IntEnum):
    """The five decisions of the agent."""

    SLOWER = 0
    KEEP = 1
    FASTER = 2
    LEFT = 3  # towards the higher lane index
    RIGHT = 4


class Crash(IntEnum):
    """Cause of a collision of the agent."""

    NONE = physics.NO_CRASH
    REAR_END = physics.REAR_END  # the agent ran into the car ahead
    HIT_FROM_BEHIND = physics.HIT_FROM_BEHIND
    LANE_CHANGE = physics.LANE_CHANGE  # one of the two was changing lanes


@dataclass(frozen=True)
class Traffic:
    """Road and drivers. Each (low, high) pair is drawn uniformly per driver."""

    density: float = 15.0  # cars per km and lane, the agent included
    lanes: int = 3
    length: float = 1000.0  # m
    desired_speed: tuple = (22.0, 33.0)  # m/s
    headway: tuple = (1.0, 2.0)  # s
    accel: tuple = (1.5, 1.5)  # m/s^2
    brake: tuple = (2.0, 2.0)  # m/s^2
    politeness: tuple = (0.0, 0.5)

    @property
    def cars(self):
        """Number of cars on the road."""
        return round(self.density * self.lanes * self.length / 1000.0)


AGGRESSIVE = Traffic(
    headway=(0.5, 1.0),
    accel=(2.0, 3.0),
    brake=(3.0, 5.0),
    politeness=(0.0, 0.1),
)

# Driver of the agent in the warm-up, the same for every method, and when the
# rules drive it without other settings. Read-only, so that no script can
# change where the episodes of other methods start.
AGENT_DRIVER = MappingProxyType(
    {"v0": V_MAX, "headway": 1.5, "accel": 1.5, "brake": 2.0, "polite": 0.25}
)


class VecHighway:
    """Many independent ring roads stepped together.

    Episode k of environment i uses traffic drawn from (seed, i, k) only, so
    results do not depend on how many environments run side by side.
    Finished environments restart on their own.
    """

    n_actions = len(Action)

    def __init__(
        self,
        n_envs=1,
        traffic=Traffic(),
        seed=0,
        first_env=0,
        episode_s=60.0,
        warmup_s=10.0,
        crash_penalty=1.0,
        lane_change_cost=0.05,
        gap_noise=0.0,
        speed_noise=0.0,
        rule_brake=HARD_BRAKE,
        rule_driver=None,
    ):
        cars = traffic.cars
        spacing = traffic.length * traffic.lanes / max(cars, 1)
        if spacing < 2 * (CAR_LENGTH + JAM_GAP):
            raise ValueError("too many cars for this road")
        self.n_envs = n_envs
        self.traffic = traffic
        self.seed = seed
        self.first_env = first_env
        self.episode_steps = round(episode_s / (DT * SUBSTEPS))
        self.warmup_steps = round(warmup_s / (DT * SUBSTEPS))
        self.crash_penalty = crash_penalty
        self.lane_change_cost = lane_change_cost
        self.gap_noise = gap_noise
        self.speed_noise = speed_noise
        self.rule_brake = rule_brake  # hardest braking of a rule-based agent
        self.rule_driver = dict(rule_driver or {})  # its own settings, if any
        self.obs_size = 2 + traffic.lanes + 4 * traffic.lanes

        shape = (n_envs, cars)
        floats = {
            name: np.zeros(shape)
            for name in ("x", "v", "v0", "headway", "accel", "brake", "polite")
        }
        ints = {
            name: np.zeros(shape, np.int64)
            for name in ("lane", "old", "timer", "cool", "order")
        }
        self.cars = physics.Cars(**floats, **ints)
        self.steps = np.zeros(n_envs, np.int64)
        self.episode = np.zeros(n_envs, np.int64)
        self._noise_rng = [None] * n_envs
        self._out = np.zeros((n_envs, 6))
        self._all = np.arange(n_envs)

    def reset(self, seed=None):
        """Start episode 0 in every environment and return the observations."""
        if seed is not None:
            self.seed = seed
        self.episode[:] = 0
        self._start(self._all)
        return self._observe(self._all)

    def step(self, actions):
        """Apply one action per environment for 0.5 s.

        Returns (obs, reward, terminated, truncated, info). `terminated` marks
        a crash, `truncated` the time limit. In both cases `obs` already shows
        the next episode and `info["final_obs"]` the end of the old one.
        """
        actions = np.asarray(actions, np.int64)
        if actions.shape != (self.n_envs,):
            raise ValueError("need one action per environment")
        if actions.min() < 0 or actions.max() >= self.n_actions:
            raise ValueError("unknown action")
        return self._advance(actions, rule_agent=False, agent_changes=False)

    def step_rules(self, lane_changes=True):
        """Like step, but the agent drives by IDM and, if asked, MOBIL."""
        actions = np.zeros(self.n_envs, np.int64)
        return self._advance(
            actions, rule_agent=True, agent_changes=lane_changes
        )

    def _advance(self, actions, rule_agent, agent_changes):
        out = self._out
        self._run(actions, self._all, rule_agent, agent_changes)
        self.steps += 1

        cause = out[:, 0].astype(np.int64)
        changed = out[:, 5] > 0
        distance, time = out[:, 2].copy(), out[:, 3].copy()
        terminated = cause != physics.NO_CRASH
        truncated = ~terminated & (self.steps >= self.episode_steps)
        reward = (
            distance / time / V_MAX
            - self.lane_change_cost * changed
            - self.crash_penalty * terminated
        )
        info = {
            "crash": cause,
            "traffic_crashes": out[:, 1].astype(np.int64),
            "distance": distance,  # m
            "time": time,  # s
            "close_time": out[:, 4].copy(),  # s below 1 s headway
            "lane_change": changed,
            "speed": self.cars.v[:, 0].copy(),  # m/s
        }

        obs = self._observe(self._all)
        done = np.flatnonzero(terminated | truncated)
        info["final_obs"] = obs
        if done.size:
            info["final_obs"] = obs.copy()
            self.episode[done] += 1
            self._start(done)
            obs[done] = self._observe(done)
        return obs, reward, terminated, truncated, info

    def _run(self, actions, envs, rule_agent, agent_changes):
        physics.step_envs(
            self.cars,
            actions,
            envs,
            self.traffic.length,
            self.traffic.lanes,
            SUBSTEPS,
            rule_agent,
            agent_changes,
            self.rule_brake,
            self._out,
        )

    def _start(self, envs):
        """Place new traffic in the listed environments and let it settle."""
        for i in envs:
            key = (self.seed, self.first_env + int(i), int(self.episode[i]))
            self._place(i, np.random.default_rng(key))
            if self.gap_noise or self.speed_noise:
                self._noise_rng[i] = np.random.default_rng((*key, 1))
        self.steps[envs] = 0
        # The warm-up uses full braking and AGENT_DRIVER, so that every method
        # starts in the same traffic and at the same place.
        brake, self.rule_brake = self.rule_brake, HARD_BRAKE
        actions = np.zeros(self.n_envs, np.int64)
        for _ in range(self.warmup_steps):
            self._run(actions, envs, True, True)
        self.rule_brake = brake
        for name, value in self.rule_driver.items():
            getattr(self.cars, name)[envs, 0] = value

    def _place(self, e, rng):
        """Spread the cars evenly over the lanes with some random offsets."""
        traffic, cars = self.traffic, self.cars
        n, lanes, length = traffic.cars, traffic.lanes, traffic.length
        counts = np.full(lanes, n // lanes)
        counts[rng.choice(lanes, n % lanes, replace=False)] += 1
        lane = np.repeat(np.arange(lanes), counts)
        x = np.empty(n)
        v = np.empty(n)
        mean_headway = np.mean(traffic.headway)
        start = 0
        for count in counts:
            if count == 0:
                continue
            spacing = length / count
            jitter = 0.3 * max(spacing - CAR_LENGTH - JAM_GAP, 0.0)
            here = slice(start, start + count)
            x[here] = (
                rng.uniform(0, length)
                + spacing * np.arange(count)
                + rng.uniform(-jitter, jitter, count)
            ) % length
            free_gap = spacing - CAR_LENGTH - JAM_GAP
            v[here] = min(free_gap / mean_headway, traffic.desired_speed[0])
            start += count
        shuffle = rng.permutation(n)  # car 0, the agent, can be anywhere
        cars.x[e] = x[shuffle]
        cars.v[e] = v[shuffle]
        cars.lane[e] = lane[shuffle]
        cars.old[e] = cars.lane[e]
        cars.timer[e] = 0
        cars.cool[e] = 0
        cars.order[e] = np.argsort(cars.x[e], kind="stable")
        for name, bounds in (
            ("v0", traffic.desired_speed),
            ("headway", traffic.headway),
            ("accel", traffic.accel),
            ("brake", traffic.brake),
            ("polite", traffic.politeness),
        ):
            values = getattr(cars, name)
            values[e] = rng.uniform(*bounds, n)
            values[e, 0] = AGENT_DRIVER[name]

    def _observe(self, envs):
        """Observations of the listed environments, with noise if asked."""
        cars = self.cars
        if envs.size != self.n_envs:
            cars = physics.Cars(*(field[envs] for field in cars))
        obs = np.empty((envs.size, self.obs_size))
        physics.observe(
            cars,
            self.traffic.length,
            self.traffic.lanes,
            VIEW,
            SPEED_SCALE,
            obs,
        )
        if self.gap_noise or self.speed_noise:
            self._add_noise(obs, envs)
        return obs.astype(np.float32)

    def _add_noise(self, obs, envs):
        first = 2 + self.traffic.lanes
        for row, i in zip(obs, envs, strict=True):
            rng = self._noise_rng[i]
            pairs = row[first:].reshape(-1, 2)
            seen = pairs[:, 0] < 1.0  # a car within view
            noise = rng.standard_normal(pairs.shape)
            pairs[:, 0] += seen * noise[:, 0] * self.gap_noise / VIEW
            pairs[:, 1] += seen * noise[:, 1] * self.speed_noise / SPEED_SCALE
            row[0] += rng.standard_normal() * self.speed_noise / V_MAX
