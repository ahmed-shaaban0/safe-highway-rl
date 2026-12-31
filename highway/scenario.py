"""Highway episodes as a function of a vector of standard normal numbers.

An episode without sensor noise is fixed by its start: where the cars stand
and what their drivers are like. Here the start is a function of one vector z
of independent standard normal numbers. Its distribution is the one of
VecHighway, and a small change of z is a small change of the start, so that
the estimators in `highway.rare` can move from one episode to a similar one.

If asked, one other car makes an emergency stop: at a random time it brakes
as hard as any car can, stands, and drives on. The traffic of VecHighway never
does this by itself.
"""

import numpy as np
from numba import njit
from scipy.special import ndtr

from highway.physics import (
    CAR_LENGTH,
    DT,
    HARD_BRAKE,
    JAM_GAP,
    NO_CRASH,
    SUBSTEPS,
)
from highway.sim import AGENT_DRIVER, Traffic, VecHighway

AGENT_BRAKE = 4.0  # what a learned driver can do, m/s^2
CRASHED = -np.inf  # margin of an episode with a crash
DRIVER = ("v0", "headway", "accel", "brake", "polite")


class ScenarioRoad(VecHighway):
    """A road whose start comes from `self.z`, one row per environment.

    Layout of a row: which lanes hold one car more, the lane of the agent,
    the car and the time of the emergency stop, then per car, lane by lane
    from the agent forwards, its place, its index among the cars, and the five
    driver parameters.
    """

    def __init__(self, n_envs=1, traffic=Traffic(), **kwargs):
        super().__init__(n_envs, traffic, **kwargs)
        if self.gap_noise or self.speed_noise:
            raise ValueError("sensor noise is not part of the start vector")
        self.dim = 2 * traffic.lanes + 4 + 7 * traffic.cars
        self.z = np.zeros((n_envs, self.dim))
        first = 2 * traffic.lanes + 2
        self.stop_part = slice(first, first + 2)  # its columns in z
        self.stop_car = np.zeros(n_envs, np.int64)
        self.stop_step = np.zeros(n_envs, np.int64)

    def _place(self, e, rng):
        """Same distribution as in VecHighway; `rng` is not used."""
        traffic, cars = self.traffic, self.cars
        n, lanes, length = traffic.cars, traffic.lanes, traffic.length
        parts = np.split(self.z[e], np.cumsum([lanes, 1, 1, lanes, 2, n, n]))
        extra, home, turn, offset, stop, place, index, drivers = parts
        counts = np.full(lanes, n // lanes)
        counts[np.argsort(extra)[: n % lanes]] += 1
        share = np.cumsum(counts) / n
        own = min(int(np.searchsorted(share, ndtr(home[0]))), lanes - 1)
        origin = ndtr(turn[0]) * length

        x, v, lane = np.empty(n), np.empty(n), np.empty(n, np.int64)
        start = 0
        for k in [own] + [k for k in range(lanes) if k != own]:
            count = counts[k]
            if count == 0:
                continue
            here = slice(start, start + count)
            spacing = length / count
            free = spacing - CAR_LENGTH - JAM_GAP
            jitter = 0.3 * max(free, 0.0)
            # The agent stands at the origin; the first car of another lane
            # is anywhere within one spacing ahead of it.
            shift = 0.0 if k == own else ndtr(offset[k]) * spacing
            x[here] = (
                origin
                + shift
                + spacing * np.arange(count)
                + jitter * (2.0 * ndtr(place[here]) - 1.0)
            ) % length
            v[here] = min(
                free / np.mean(traffic.headway), traffic.desired_speed[0]
            )
            lane[here] = k
            start += count
        # Drivers choose their lane changes in the order of their index.
        order = np.concatenate([[0], 1 + np.argsort(index[1:])])
        cars.x[e], cars.v[e], cars.lane[e] = x[order], v[order], lane[order]
        cars.old[e] = cars.lane[e]
        cars.timer[e] = 0
        cars.cool[e] = 0
        cars.order[e] = np.argsort(cars.x[e], kind="stable")
        ranges = (
            traffic.desired_speed,
            traffic.headway,
            traffic.accel,
            traffic.brake,
            traffic.politeness,
        )
        u = ndtr(drivers.reshape(n, 5))[order]
        for k, (name, (low, high)) in enumerate(
            zip(DRIVER, ranges, strict=True)
        ):
            values = getattr(cars, name)
            values[e] = low + (high - low) * u[:, k]
            values[e, 0] = AGENT_DRIVER[name]
        slot = 1 + min(int(ndtr(stop[0]) * (n - 1)), n - 2)
        self.stop_car[e] = np.flatnonzero(order == slot)[0]
        self.stop_step[e] = int(ndtr(stop[1]) * self.episode_steps)


@njit(cache=True)
def margins(cars, envs, length, stop_car, wait, out):
    """How far the agent is from a crash; smaller is closer.

    For every other car in a lane the agent occupies, `room` is the gap left
    if the rear one of the two brakes from now on as hard as it can while the
    front one keeps its speed. The margin is the room divided by the speed of
    the rear car plus 5 m/s, in seconds.

    If there is an emergency stop, the room that is left if the car ahead
    stops now counts too. As only one car stops, and only once, 0.1 is added
    for any other car, and 0.02 per second of `wait` between now and the stop,
    at most 0.1.
    """
    x, v, lane, old = cars.x, cars.v, cars.lane, cars.old
    for e in envs:
        best = length
        for i in range(1, x.shape[1]):
            shared = (
                lane[e, i] == lane[e, 0]
                or lane[e, i] == old[e, 0]
                or old[e, i] == lane[e, 0]
                or old[e, i] == old[e, 0]
            )
            if not shared:
                continue
            ahead = (x[e, i] - x[e, 0]) % length
            for gap, rear, front, brake in (
                (ahead - CAR_LENGTH, v[e, 0], v[e, i], AGENT_BRAKE),
                (length - ahead - CAR_LENGTH, v[e, i], v[e, 0], HARD_BRAKE),
            ):
                needed = max(rear - front, 0.0) ** 2 / (2.0 * brake)
                best = min(best, (gap - needed) / (rear + 5.0))
            if wait[e] < np.inf:
                needed = v[e, 0] ** 2 / (2.0 * AGENT_BRAKE) - v[e, i] ** 2 / (
                    2.0 * HARD_BRAKE
                )
                room = ahead - CAR_LENGTH - max(needed, 0.0)
                missed = min(0.02 * wait[e], 0.1)
                if i != stop_car[e]:
                    missed += 0.1
                best = min(best, room / (v[e, 0] + 5.0) + missed)
        out[e] = min(out[e], best)


class EmergencyStop:
    """Makes one car per environment brake to a stop and drive on."""

    def __init__(self, road):
        self.road = road
        self.rows = np.arange(road.n_envs)
        self.speed = road.cars.v0[self.rows, road.stop_car].copy()
        self.active = np.zeros(road.n_envs, bool)
        self.wait = np.zeros(road.n_envs)  # seconds to or since the stop

    def step(self, step):
        """Call before every decision."""
        road, cars = self.road, self.road.cars
        start = road.stop_step == step
        over = self.active & (cars.v[self.rows, road.stop_car] < 0.1)
        self.active = (self.active | start) & ~over
        self.wait[:] = np.abs(road.stop_step - step) * DT * SUBSTEPS
        self.wait[self.active] = 0.0
        # A desired speed near zero makes the driver model brake fully.
        i = self.rows[start]
        cars.v0[i, road.stop_car[i]] = 1e-3
        cars.cool[i, road.stop_car[i]] = 10**6  # no lane change meanwhile
        i = self.rows[over]
        cars.v0[i, road.stop_car[i]] = self.speed[i]
        cars.cool[i, road.stop_car[i]] = 0


def run_episodes(z, choose, traffic=Traffic(), stop=False, watch=None):
    """Drive one episode per row of z, with an emergency stop if asked.

    `choose` maps observations to actions. Returns the smallest margin
    (CRASHED after a crash), the crash cause, the distance, the time and the
    number of collisions among the other cars.
    `watch(road, running, step)` is called before every decision and once
    more at the end, where crashed cars still stand as they hit.
    """
    road = ScenarioRoad(len(z), traffic)
    road.z = np.asarray(z)
    everything = np.arange(len(z))
    road._start(everything)
    margin = np.full(len(z), traffic.length)
    cause = np.full(len(z), NO_CRASH)
    distance, time, others = np.zeros((3, len(z)))
    actions = np.zeros(len(z), np.int64)
    running = everything
    cars = road.cars
    brake = EmergencyStop(road) if stop else None
    wait = brake.wait if stop else np.full(len(z), np.inf)
    for step in range(road.episode_steps):
        if brake:
            brake.step(step)
        margins(cars, running, traffic.length, road.stop_car, wait, margin)
        if watch:
            watch(road, running, step)
        actions[running] = choose(road._observe(running))
        road._run(actions, running, False, False)
        cause[running] = road._out[running, 0]
        distance[running] += road._out[running, 2]
        time[running] += road._out[running, 3]
        others[running] += road._out[running, 1]
        running = running[cause[running] == NO_CRASH]
        if running.size == 0:
            break
    margins(cars, running, traffic.length, road.stop_car, wait, margin)
    margin[cause != NO_CRASH] = CRASHED
    if watch:
        watch(road, everything, road.episode_steps)
    return {
        "margin": margin,
        "cause": cause,
        "distance": distance,
        "time": time,
        "others": others,
    }


def record(z, choose, traffic=Traffic(), stop=False):
    """Drive the episodes again and keep every state.

    Returns the outcome of `run_episodes` and arrays of shape (states,
    episodes, cars), one state per decision and the last one. After a crash
    the state repeats.
    """
    names = ("x", "v", "lane", "old", "timer")
    states = {name: [] for name in names}

    def watch(road, running, step):
        for name in names:
            states[name].append(getattr(road.cars, name).copy())

    outcome = run_episodes(z, choose, traffic, stop, watch)
    return outcome, {name: np.stack(rows) for name, rows in states.items()}


def crash_causes(states, length, window=10.0):
    """How the two cars of every crash came into the same lane.

    Follows the car the agent touches back in time to where it began to share
    a lane with the agent. Returns, per episode, that car (-1 without a crash),
    the index of that state, and "agent moved in", "other moved in", "both
    moved in", or "same lane" if they shared it for `window` seconds or more.
    """
    lane, old, timer = states["lane"], states["old"], states["timer"]
    shared = (
        (lane == lane[:, :, :1])
        | (lane == old[:, :, :1])
        | (old == lane[:, :, :1])
        | (old == old[:, :, :1])
    )
    ahead = (states["x"][-1] - states["x"][-1][:, :1]) % length
    distance = np.minimum(ahead, length - ahead)
    distance[~shared[-1]] = np.inf
    distance[:, 0] = np.inf
    partners = distance.argmin(1)
    # The states of an episode after its crash are copies of the last one.
    same = np.stack(
        [
            (states["x"] == states["x"][-1]).all(2),
            (states["v"] == states["v"][-1]).all(2),
        ]
    ).all(0)
    since, causes = [], []
    for e, i in enumerate(partners):
        if distance[e, i] >= CAR_LENGTH:
            partners[e] = -1
            since.append(-1)
            causes.append("")
            continue
        crash = int(np.argmax(same[:, e]))
        begin = crash
        while begin > 0 and shared[begin - 1, e, i]:
            begin -= 1
        agent, other = timer[begin, e, 0] > 0, timer[begin, e, i] > 0
        if (crash - begin) * DT * SUBSTEPS >= window or not (agent or other):
            causes.append("same lane")
        elif agent and other:
            causes.append("both moved in")
        else:
            causes.append("agent moved in" if agent else "other moved in")
        since.append(begin)
    return partners, np.array(since), causes
