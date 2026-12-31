"""Compiled physics of the ring road: IDM, MOBIL, lane changes and collisions.

Every function works on arrays of shape (envs, cars). Car 0 of each
environment is the agent. A car that is changing lanes occupies both lanes.
Positions are the front bumpers, in metres along the ring.
"""

from typing import NamedTuple

import numpy as np
from numba import njit

CAR_LENGTH = 5.0
DT = 0.1  # physics step, s
SUBSTEPS = 5  # physics steps per decision
CHANGE_STEPS = 15  # a lane change takes 1.5 s
COOLDOWN_STEPS = 20  # pause before a rule-based driver changes again
JAM_GAP = 2.0  # IDM s0, m
HARD_BRAKE = 8.0  # strongest braking any car can apply, m/s^2
SAFE_BRAKE = 4.0  # MOBIL: largest braking a lane change may force, m/s^2
THRESHOLD = 0.2  # MOBIL: smallest gain worth a lane change, m/s^2
V_MAX = 35.0  # top speed of the agent, m/s
CLOSE_HEADWAY = 1.0  # s
ACTION_ACCEL = (-4.0, 0.0, 2.0, 0.0, 0.0)  # slower, keep, faster, left, right
NO_CRASH, REAR_END, HIT_FROM_BEHIND, LANE_CHANGE = 0, 1, 2, 3


class Cars(NamedTuple):
    """State and driver parameters of all cars."""

    x: np.ndarray  # position, m
    v: np.ndarray  # speed, m/s
    lane: np.ndarray  # lane, or target lane during a change
    old: np.ndarray  # lane being left; equal to lane otherwise
    timer: np.ndarray  # physics steps left in the lane change
    cool: np.ndarray  # physics steps until a new change is allowed
    order: np.ndarray  # car indices sorted by position
    v0: np.ndarray  # desired speed, m/s
    headway: np.ndarray  # desired time headway, s
    accel: np.ndarray  # IDM maximum acceleration, m/s^2
    brake: np.ndarray  # IDM comfortable braking, m/s^2
    polite: np.ndarray  # MOBIL politeness


@njit(cache=True)
def idm(v, v0, headway, accel, brake, gap, lead_v):
    """Acceleration of the Intelligent Driver Model."""
    dynamic = v * headway + v * (v - lead_v) / (2.0 * np.sqrt(accel * brake))
    wanted = JAM_GAP + max(0.0, dynamic)
    free = (v / v0) * (v / v0)
    close = wanted / max(gap, 0.1)
    a = accel * (1.0 - free * free - close * close)
    return max(a, -HARD_BRAKE)


@njit(cache=True)
def car_accel(cars, e, i, gap, lead_v):
    """IDM acceleration of car i in environment e."""
    return idm(
        cars.v[e, i],
        cars.v0[e, i],
        cars.headway[e, i],
        cars.accel[e, i],
        cars.brake[e, i],
        gap,
        lead_v,
    )


@njit(cache=True)
def sort_cars(x, order):
    """Insertion sort of car indices by position; the order rarely changes."""
    for k in range(1, order.size):
        i = order[k]
        j = k - 1
        while j >= 0 and x[order[j]] > x[i]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = i


@njit(cache=True)
def find_leaders(cars, e, length, lead, dist, nearest):
    """Find the car ahead of every car in each lane it occupies.

    lead[i, m] is its index (-1 if none) and dist[i, m] the distance from
    front to front. m = 0 is the lane of car i, m = 1 the lane it is leaving.
    """
    x, order, lane, old = cars.x[e], cars.order[e], cars.lane[e], cars.old[e]
    n = x.size
    nearest[:] = -1
    # The rearmost car of each lane is the leader of the frontmost one.
    for k in range(n - 1, -1, -1):
        i = order[k]
        nearest[lane[i]] = i
        nearest[old[i]] = i
    for k in range(n - 1, -1, -1):
        i = order[k]
        for m in range(2):
            j = nearest[lane[i] if m == 0 else old[i]]
            d = length
            if j >= 0 and j != i:
                d = x[j] - x[i]
                if d < 0.0:
                    d += length
            else:
                j = -1
            lead[i, m] = j
            dist[i, m] = d
        nearest[lane[i]] = i
        nearest[old[i]] = i


@njit(cache=True)
def neighbours(cars, e, i, length, front, front_d, back, back_d):
    """Nearest car ahead of and behind car i in every lane (-1 if none).

    Walks the sorted order outwards from car i until every lane has a car.
    """
    x, lane, old = cars.x[e], cars.lane[e], cars.old[e]
    order = cars.order[e]
    n = order.size
    rank = 0
    while order[rank] != i:
        rank += 1
    for found, found_d, step in ((front, front_d, 1), (back, back_d, n - 1)):
        found[:] = -1
        found_d[:] = length
        missing = found.size
        k = rank
        for _ in range(n - 1):
            k += step
            if k >= n:
                k -= n
            j = order[k]
            d = x[j] - x[i] if step == 1 else x[i] - x[j]
            if d < 0.0:
                d += length
            for m in range(2):
                occupied = lane[j] if m == 0 else old[j]
                if found[occupied] < 0:
                    found[occupied], found_d[occupied] = j, d
                    missing -= 1
            if missing == 0:
                break


@njit(cache=True)
def start_change(cars, e, i, target):
    """Begin moving car i to the target lane."""
    cars.old[e, i] = cars.lane[e, i]
    cars.lane[e, i] = target
    cars.timer[e, i] = CHANGE_STEPS
    cars.cool[e, i] = CHANGE_STEPS + COOLDOWN_STEPS


@njit(cache=True)
def mobil(cars, e, i, length, lanes, front, front_d, back, back_d):
    """Return the lane MOBIL wants for car i (its own lane to stay)."""
    neighbours(cars, e, i, length, front, front_d, back, back_d)
    v = cars.v[e]
    here = cars.lane[e, i]
    lead, old_follower = front[here], back[here]
    lead_v = v[lead] if lead >= 0 else v[i]
    stay = car_accel(cars, e, i, front_d[here] - CAR_LENGTH, lead_v)
    # What the current follower gains if car i leaves.
    old_gain = 0.0
    if old_follower >= 0:
        o = old_follower
        now = car_accel(cars, e, o, back_d[here] - CAR_LENGTH, v[i])
        gap = min(back_d[here] + front_d[here], length) - CAR_LENGTH
        ahead_v = v[lead] if lead >= 0 else v[o]
        old_gain = car_accel(cars, e, o, gap, ahead_v) - now

    best, best_gain = here, THRESHOLD
    for target in (here - 1, here + 1):
        if target < 0 or target >= lanes:
            continue
        lead, follower = front[target], back[target]
        gap = front_d[target] - CAR_LENGTH
        behind = back_d[target] - CAR_LENGTH
        if gap < JAM_GAP or behind < JAM_GAP:
            continue
        lead_v = v[lead] if lead >= 0 else v[i]
        move = car_accel(cars, e, i, gap, lead_v)
        if move < -SAFE_BRAKE:
            continue
        new_gain = 0.0
        if follower >= 0:
            f = follower
            after = car_accel(cars, e, f, behind, v[i])
            if after < -SAFE_BRAKE:
                continue
            total = min(front_d[target] + back_d[target], length) - CAR_LENGTH
            ahead_v = v[lead] if lead >= 0 else v[f]
            new_gain = after - car_accel(cars, e, f, total, ahead_v)
        gain = move - stay + cars.polite[e, i] * (new_gain + old_gain)
        if gain > best_gain:
            best, best_gain = target, gain
    return best


@njit(cache=True)
def lane_decisions(cars, e, first, length, lanes, front, front_d, back, back_d):
    """Let the rule-based drivers from index `first` change lanes, one by one.

    Each driver sees the changes started before it, so two cars never move
    into the same gap.
    """
    for i in range(first, cars.x.shape[1]):
        if cars.cool[e, i] > 0:
            continue
        target = mobil(cars, e, i, length, lanes, front, front_d, back, back_d)
        if target != cars.lane[e, i]:
            start_change(cars, e, i, target)


@njit(cache=True)
def move_cars(cars, e, length, rule_agent, agent_accel, lead, dist, acc):
    """Advance one environment by one physics step."""
    x, v = cars.x[e], cars.v[e]
    n = x.size
    for i in range(n):
        # During a lane change the more restrictive of the two leaders counts.
        lanes_used = 2 if cars.timer[e, i] > 0 else 1
        for m in range(lanes_used):
            j = lead[i, m]
            lead_v = v[j] if j >= 0 else v[i]
            a = car_accel(cars, e, i, dist[i, m] - CAR_LENGTH, lead_v)
            acc[i] = a if m == 0 else min(a, acc[i])
    if rule_agent:
        acc[0] = max(acc[0], agent_accel)  # here the hardest braking allowed
    else:
        acc[0] = agent_accel
    for i in range(n):
        new_v = max(0.0, v[i] + acc[i] * DT)
        if i == 0:
            new_v = min(new_v, V_MAX)
        x[i] += 0.5 * (v[i] + new_v) * DT
        if x[i] >= length:
            x[i] -= length
        v[i] = new_v
        if cars.timer[e, i] > 0:
            cars.timer[e, i] -= 1
            if cars.timer[e, i] == 0:
                cars.old[e, i] = cars.lane[e, i]
        if cars.cool[e, i] > 0:
            cars.cool[e, i] -= 1


@njit(cache=True)
def find_crashes(cars, e, lead, dist):
    """Return (agent crash cause, collisions between other cars)."""
    cause, other = NO_CRASH, 0
    for i in range(cars.x.shape[1]):
        for m in range(2):
            j = lead[i, m]
            if j < 0 or dist[i, m] >= CAR_LENGTH:
                continue
            if m == 1 and j == lead[i, 0]:
                continue
            if i != 0 and j != 0:
                other += 1
            elif cars.timer[e, i] > 0 or cars.timer[e, j] > 0:
                cause = LANE_CHANGE
            elif cause == NO_CRASH:
                cause = REAR_END if i == 0 else HIT_FROM_BEHIND
    return cause, other


@njit(cache=True)
def step_envs(
    cars,
    actions,
    envs,
    length,
    lanes,
    substeps,
    rule_agent,
    agent_changes,
    rule_brake,
    out,
):
    """Advance the listed environments by `substeps` physics steps.

    A rule-based agent brakes with at most `rule_brake`.
    The agent acts first. The other drivers choose their lane changes at the
    end, so the agent sees them before its next decision. An environment stops
    early when the agent crashes. `out` receives, per environment: crash
    cause, traffic collisions, distance, time, close-following time and
    whether the agent started a lane change.
    """
    n = cars.x.shape[1]
    lead = np.empty((n, 2), np.int64)
    dist = np.empty((n, 2))
    acc = np.empty(n)
    nearest = np.empty(lanes, np.int64)
    front = np.empty(lanes, np.int64)
    back = np.empty(lanes, np.int64)
    front_d = np.empty(lanes)
    back_d = np.empty(lanes)
    for e in envs:
        changed = 0
        agent_accel = -rule_brake
        if not rule_agent:
            action = actions[e]
            agent_accel = ACTION_ACCEL[action]
            if action >= 3 and cars.timer[e, 0] == 0:
                target = cars.lane[e, 0] + (1 if action == 3 else -1)
                if 0 <= target < lanes:
                    start_change(cars, e, 0, target)
                    changed = 1
        sort_cars(cars.x[e], cars.order[e])
        find_leaders(cars, e, length, lead, dist, nearest)
        cause, traffic_crashes = NO_CRASH, 0
        travelled, close, done_steps = 0.0, 0.0, 0
        for _ in range(substeps):
            before = cars.x[e, 0]
            move_cars(cars, e, length, rule_agent, agent_accel, lead, dist, acc)
            moved = cars.x[e, 0] - before
            travelled += moved if moved >= 0.0 else moved + length
            done_steps += 1
            sort_cars(cars.x[e], cars.order[e])
            find_leaders(cars, e, length, lead, dist, nearest)
            gap = min(dist[0, 0], dist[0, 1]) - CAR_LENGTH
            if gap < CLOSE_HEADWAY * cars.v[e, 0]:
                close += DT
            cause, other = find_crashes(cars, e, lead, dist)
            traffic_crashes += other
            if cause != NO_CRASH:
                break
        if cause == NO_CRASH:
            first = 0 if rule_agent and agent_changes else 1
            lane_decisions(
                cars, e, first, length, lanes, front, front_d, back, back_d
            )
            if first == 0 and cars.timer[e, 0] == CHANGE_STEPS:
                changed = 1
        out[e, 0] = cause
        out[e, 1] = traffic_crashes
        out[e, 2] = travelled
        out[e, 3] = done_steps * DT
        out[e, 4] = close
        out[e, 5] = changed


@njit(cache=True)
def observe(cars, length, lanes, view, speed_scale, out):
    """Write the agent's observation of every environment into `out`.

    Own speed, lane (one value per lane) and lane change progress, then for
    each lane the gap and relative speed of the nearest car ahead and behind.
    A negative gap is a car alongside.
    """
    front = np.empty(lanes, np.int64)
    back = np.empty(lanes, np.int64)
    front_d = np.empty(lanes)
    back_d = np.empty(lanes)
    for e in range(cars.x.shape[0]):
        v = cars.v[e]
        neighbours(cars, e, 0, length, front, front_d, back, back_d)
        row = out[e]
        row[:] = 0.0
        row[0] = v[0] / V_MAX
        row[1 + cars.lane[e, 0]] = 1.0
        side = cars.old[e, 0] - cars.lane[e, 0]
        row[1 + lanes] = side * cars.timer[e, 0] / CHANGE_STEPS
        k = 2 + lanes
        for lane in range(lanes):
            for car, d in (
                (front[lane], front_d[lane]),
                (back[lane], back_d[lane]),
            ):
                if car < 0:
                    row[k], row[k + 1] = 1.0, 0.0
                else:
                    row[k] = min(d - CAR_LENGTH, view) / view
                    rel = (v[car] - v[0]) / speed_scale
                    row[k + 1] = min(max(rel, -1.0), 1.0)
                k += 2
