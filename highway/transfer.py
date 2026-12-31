"""The same driving task inside highway-env, a simulator from other people.

The road, the other cars (their IDM and MOBIL, with their settings) and the
vehicle model are highway-env's. This file only places the traffic, turns the
five actions into accelerations and lane targets, and builds the observation
in the form the policies were trained on.

Differences from highway/sim.py: the road is straight instead of a ring, cars
are steered between lanes, and highway-env detects collisions from the car
outlines. Their lane 0 is the leftmost one, so our lane is 2 minus theirs.
"""

import numpy as np
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle

from highway.physics import ACTION_ACCEL, CLOSE_HEADWAY, V_MAX
from highway.sim import SPEED_SCALE, VIEW, Action

LANES = 3
WIDTH = 4.0  # lane width of highway-env, m
LENGTH = Vehicle.LENGTH  # 5 m, as in our simulator
# A car overlaps a lane if its centre is this close to the lane centre.
OVERLAP = (WIDTH + Vehicle.WIDTH) / 2
FREQUENCY = 10  # physics steps per second, as in our simulator
PER_DECISION = 5
BEHIND, AHEAD = 400.0, 800.0  # traffic is placed this far around the agent
DESIRED_SPEED = (22.0, 33.0)


class Agent(ControlledVehicle):
    """A highway-env vehicle that takes our acceleration and lane target."""

    command = 0.0

    def act(self, action=None):
        accel = self.command
        # The speed stays between 0 and the top speed of the agent.
        accel = min(accel, (V_MAX - self.speed) * FREQUENCY)
        accel = max(accel, -self.speed * FREQUENCY)
        Vehicle.act(
            self,
            {
                "steering": self.steering_control(self.target_lane_index),
                "acceleration": accel,
            },
        )


def lane_index(their_lane):
    return ("0", "1", int(their_lane))


class HighwayEnvRoad:
    """One episode of highway-env seen through our actions and observation."""

    def __init__(
        self, seed, density=15.0, episode_s=60.0, warmup_s=10.0, rules=False
    ):
        rng = np.random.default_rng(seed)
        network = RoadNetwork.straight_road_network(
            LANES, start=-3000.0, length=12000.0, speed_limit=40.0
        )
        self.road = Road(
            network, np_random=np.random.RandomState(rng.integers(2**31))
        )
        self.decisions = round(episode_s * FREQUENCY / PER_DECISION)
        self.done_decisions = 0
        self.rules = rules
        self._place(rng, density)
        for _ in range(round(warmup_s * FREQUENCY)):
            self._physics()
        if not rules:
            self._take_over()

    def _place(self, rng, density):
        spacing = 1000.0 / density
        start_speed = min((spacing - LENGTH - 10.0) / 1.5, DESIRED_SPEED[0])
        start_speed = max(start_speed, 0.0)
        jitter = 0.3 * max(spacing - 3 * LENGTH, 0.0)
        agent_lane = int(rng.integers(LANES))
        self.road.vehicles = []
        for lane in range(LANES):
            offset = 0.0 if lane == agent_lane else rng.uniform(0, spacing)
            first = -int(BEHIND // spacing)
            for k in range(first, int(AHEAD // spacing)):
                is_agent = lane == agent_lane and k == 0
                x = offset + k * spacing
                if not is_agent:
                    x += rng.uniform(-jitter, jitter)
                car = IDMVehicle(
                    self.road,
                    [x, lane * WIDTH],
                    speed=start_speed,
                    target_speed=(
                        V_MAX if is_agent else rng.uniform(*DESIRED_SPEED)
                    ),
                    timer=rng.uniform(0, IDMVehicle.LANE_CHANGE_DELAY),
                )
                if is_agent:
                    self.agent = car
                    self.road.vehicles.insert(0, car)
                else:
                    self.road.vehicles.append(car)

    def _take_over(self):
        """Replace the rule-based driver of the agent after the warm-up."""
        old = self.agent
        self.agent = Agent(
            self.road,
            old.position,
            heading=old.heading,
            speed=old.speed,
            target_lane_index=old.target_lane_index,
            target_speed=V_MAX,
        )
        self.road.vehicles[0] = self.agent

    def _physics(self):
        self.road.act()
        self.road.step(1.0 / FREQUENCY)

    def _offset(self):
        """Distance of the agent from its target lane, in lane widths."""
        target = self.agent.target_lane_index[2]
        return self.agent.position[1] / WIDTH - target

    def changing(self):
        """Whether the agent still overlaps the lane it is leaving."""
        return abs(self._offset()) * WIDTH >= WIDTH - OVERLAP

    def observe(self):
        """The 17 values of highway/physics.py observe()."""
        agent = self.agent
        obs = np.zeros(2 + LANES + 4 * LANES, np.float32)
        obs[0] = agent.speed / V_MAX
        obs[1 + LANES - 1 - agent.target_lane_index[2]] = 1.0
        if self.changing():
            # Old lane minus new lane, ours, times the share still to go.
            obs[1 + LANES] = np.clip(-self._offset(), -1.0, 1.0)
        nearest = self._neighbours()
        k = 2 + LANES
        for lane in range(LANES):  # our lanes, from the right
            for found in nearest[LANES - 1 - lane]:
                if found is None:
                    obs[k], obs[k + 1] = 1.0, 0.0
                else:
                    distance, car = found
                    obs[k] = min(distance - LENGTH, VIEW) / VIEW
                    rel = (car.speed - agent.speed) / SPEED_SCALE
                    obs[k + 1] = np.clip(rel, -1.0, 1.0)
                k += 2
        return obs

    def _neighbours(self):
        """For each of their lanes: (distance, car) ahead and behind."""
        x = self.agent.position[0]
        nearest = [[None, None] for _ in range(LANES)]
        for car in self.road.vehicles[1:]:
            ahead = car.position[0] - x
            side = 0 if ahead >= 0 else 1
            distance = abs(ahead)
            for lane in range(LANES):
                if abs(car.position[1] - lane * WIDTH) < OVERLAP:
                    best = nearest[lane][side]
                    if best is None or distance < best[0]:
                        nearest[lane][side] = (distance, car)
        return nearest

    def _gap_ahead(self):
        """Gap to the nearest car ahead in any lane the agent overlaps."""
        y = self.agent.position[1]
        nearest = self._neighbours()
        gaps = [
            nearest[lane][0][0] - LENGTH
            for lane in range(LANES)
            if abs(y - lane * WIDTH) < OVERLAP and nearest[lane][0]
        ]
        return min(gaps, default=np.inf)

    def step(self, action=Action.KEEP):
        """Drive 0.5 s. Returns a dict of what happened."""
        changed = False
        before = self.agent.target_lane_index[2]
        if not self.rules:
            self.agent.command = ACTION_ACCEL[action]
            if action >= Action.LEFT and not self.changing():
                # LEFT goes towards our higher lane index, their lower one.
                target = before + (-1 if action == Action.LEFT else 1)
                if 0 <= target < LANES:
                    self.agent.target_lane_index = lane_index(target)
                    changed = True
        start = self.agent.position[0]
        time = close = 0.0
        for _ in range(PER_DECISION):
            self._physics()
            time += 1.0 / FREQUENCY
            if self._gap_ahead() < CLOSE_HEADWAY * self.agent.speed:
                close += 1.0 / FREQUENCY
            if self.agent.crashed:
                break
        if self.rules:
            changed = self.agent.target_lane_index[2] != before
        self.done_decisions += 1
        return {
            "crash": bool(self.agent.crashed),
            "distance": float(self.agent.position[0] - start),
            "time": time,
            "close_time": close,
            "lane_change": bool(changed),
            "done": bool(
                self.agent.crashed or self.done_decisions >= self.decisions
            ),
        }

    def traffic_crashes(self):
        """Crashed cars other than the agent."""
        return sum(car.crashed for car in self.road.vehicles[1:])
