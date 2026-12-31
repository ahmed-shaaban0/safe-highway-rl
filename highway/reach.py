"""A shield built on backward reachable sets, computed on a grid.

The assumptions about the other cars are those of the RSS shield. For every
pair of speeds the tables hold the gap from which a crash can still be
avoided. The cars are moved as in the simulator, in physics steps of 0.1 s.

For a car ahead the agent picks the action of every decision period and the
car brakes as hard as assumed (dynamic programming, the discrete form of the
game of Mitchell et al., 2005). The lane being left during a lane change only
matters until the change is over, so its set covers that time only. For a car
behind, the agent is assumed to brake, as in RSS, and nothing is chosen.

Speeds between grid points are rounded to the side that needs more room: the
rear car up, the front car down.
"""

from functools import lru_cache

import numpy as np

from highway.physics import (
    ACTION_ACCEL,
    CHANGE_STEPS,
    DT,
    SUBSTEPS,
    V_MAX,
)
from highway.shield import RSS, read_obs
from highway.sim import Action

SPACING = 0.05  # m/s between grid points
TOP = 60.0  # highest speed of another car in the tables, m/s
SLACK = 1e-4  # m/s, so that a float just beside a grid point is not rounded
CHANGE_PERIODS = CHANGE_STEPS // SUBSTEPS  # decisions a lane change lasts
LONGITUDINAL = (Action.SLOWER, Action.KEEP, Action.FASTER)


def move(rear_v, front_v, rear_accel, front_accel, rear_top, steps=SUBSTEPS):
    """Move two cars for `steps` physics steps.

    Returns how much the gap shrank at most and at the end, and both speeds.
    """
    closed = peak = 0.0
    for _ in range(steps):
        new_rear = np.clip(rear_v + rear_accel * DT, 0.0, rear_top)
        new_front = np.maximum(front_v + front_accel * DT, 0.0)
        closed = closed + 0.5 * (rear_v + new_rear - front_v - new_front) * DT
        peak = np.maximum(peak, closed)
        rear_v, front_v = new_rear, new_front
    return peak, closed, rear_v, front_v


class Reach:
    """Tables of the smallest safe gap for one set of assumptions."""

    def __init__(self, rules=RSS(), spacing=SPACING, min_gap=0.0):
        self.rules = rules
        self.spacing = spacing
        self.min_gap = min_gap  # smallest gap ever accepted, m
        self.speeds = spacing * np.arange(round(V_MAX / spacing) + 1)
        self.others = spacing * np.arange(round(TOP / spacing) + 1)
        self._front()
        self._behind()

    def _front(self):
        """Tables [periods, action] over (own speed, speed of the car ahead).

        `periods` counts the decisions, this one included, for which the car
        ahead matters: 1 to CHANGE_PERIODS, and 0 for ever.
        """
        rules = self.rules
        v, w = self.speeds[:, None], self.speeds[None, :]
        periods = []
        for action in LONGITUDINAL:
            peak, closed, new_v, new_w = move(
                v, w, ACTION_ACCEL[action], -rules.front_brake, V_MAX
            )
            # A faster car ahead counts as one at the top of the table, and
            # speeds between grid points are rounded to the safe side.
            i = np.ceil(new_v / self.spacing - 1e-6).astype(int).ravel()
            j = np.floor(new_w / self.spacing + 1e-6).astype(int).ravel()
            shape = np.broadcast_shapes(v.shape, w.shape)
            periods.append(
                (
                    np.broadcast_to(peak, shape),
                    np.broadcast_to(closed, shape),
                    np.ix_(i, j),
                )
            )

        def one_more(need):
            return np.stack(
                [
                    np.maximum(peak, closed + need[after])
                    for peak, closed, after in periods
                ]
            )

        need = np.zeros((len(self.speeds), len(self.speeds)))
        tables = []
        for _ in range(CHANGE_PERIODS):
            tables.append(one_more(need))
            need = tables[-1].min(0)
        # For ever: go on until one more decision changes nothing.
        for _ in range(1000):
            new = one_more(need).min(0)
            if np.abs(new - need).max() < 1e-9:
                break
            need = new
        else:
            raise RuntimeError("the set did not settle")
        self.front = np.stack([one_more(need), *tables])
        self.front.flags.writeable = False

    def _behind(self):
        """Table over (speed of the car behind, own speed)."""
        rules = self.rules
        u, v = self.others[:, None], self.speeds[None, :]
        steps = round(rules.response / DT)
        peak, closed, u_after, v_after = move(
            u, v, rules.rear_accel, -rules.ego_brake, np.inf, steps
        )
        # Then both brake until both stand.
        longest = max(
            self.others[-1] + rules.rear_accel * rules.response, V_MAX
        ) / min(rules.rear_brake, rules.ego_brake)
        later, _, end_u, end_v = move(
            u_after,
            v_after,
            -rules.rear_brake,
            -rules.ego_brake,
            np.inf,
            int(np.ceil(longest / DT)) + 1,
        )
        assert not end_u.any() and not end_v.any()
        self.behind = np.maximum(peak, closed + later)
        self.behind.flags.writeable = False

    def _up(self, speed, table):
        k = np.ceil((speed - SLACK) / self.spacing).astype(int)
        return np.clip(k, 0, len(table) - 1)

    def _down(self, speed, table):
        k = np.floor((speed + SLACK) / self.spacing).astype(int)
        return np.clip(k, 0, len(table) - 1)

    def front_need(self, v, front_v, action, periods=0):
        """Gap needed to the car ahead if `action` is taken now.

        `periods` is the number of decisions for which that car matters, this
        one included; 0 means for ever.
        """
        i = self._up(v, self.speeds)
        j = self._down(front_v, self.speeds)
        return self.front[periods, LONGITUDINAL.index(action), i, j]

    def behind_need(self, back_v, v):
        """Gap needed to the car behind in a target lane."""
        return self.behind[
            self._up(back_v, self.others), self._down(v, self.speeds)
        ]

    def allowed_actions(self, obs, lanes=3):
        """Like `highway.shield.allowed_actions`, with the reachable sets."""
        n, v, lane, progress, front_gap, back_gap, front_v, back_v = read_obs(
            obs, lanes
        )
        rows = np.arange(n)
        changing = progress != 0
        other = np.clip(lane + np.sign(progress).astype(int), 0, lanes - 1)
        left = np.ceil(np.abs(progress) * CHANGE_PERIODS - 1e-3).astype(int)
        left = np.clip(left, 0, CHANGE_PERIODS)

        def front_safe(target, action, periods=0):
            need = self.front_need(v, front_v[rows, target], action, periods)
            return front_gap[rows, target] > np.maximum(need, self.min_gap)

        mask = np.zeros((n, len(Action)), bool)
        for action in LONGITUDINAL:
            mask[:, action] = front_safe(lane, action) & (
                ~changing | front_safe(other, action, left)
            )
        for action, side in ((Action.LEFT, 1), (Action.RIGHT, -1)):
            target = lane + side
            exists = (target >= 0) & (target < lanes)
            target = np.clip(target, 0, lanes - 1)
            need = self.behind_need(back_v[rows, target], v)
            # The change keeps the speed. The lane being left matters until
            # the change is over, the target lane from then on.
            mask[:, action] = (
                exists
                & ~changing
                & front_safe(lane, Action.KEEP, CHANGE_PERIODS)
                & front_safe(target, Action.KEEP)
                & (back_gap[rows, target] > np.maximum(need, self.min_gap))
            )
        mask[~mask.any(1), Action.SLOWER] = True
        return mask


class Exact(Reach):
    """The same sets without a grid, by moving the cars for every state.

    The best the agent can do after the first decision is to brake, so the
    sets need no search here. This shows what the rounding of `Reach` costs.
    """

    def __init__(self, rules=RSS(), min_gap=0.0):
        self.rules = rules
        self.min_gap = min_gap

    def front_need(self, v, front_v, action, periods=0):
        brake = self.rules.front_brake
        peak, closed, v, front_v = move(
            v, front_v, ACTION_ACCEL[action], -brake, V_MAX
        )
        longest = max(V_MAX / self.rules.ego_brake, TOP / brake)
        forever = int(np.ceil(longest / DT)) + 1  # until both stand

        def braking(steps):
            return move(
                v, front_v, -self.rules.ego_brake, -brake, V_MAX, steps
            )[0]

        # `periods` may differ from row to row, as in the tables.
        later = braking(forever)
        for k in range(1, CHANGE_PERIODS + 1):
            later = np.where(
                np.equal(periods, k), braking((k - 1) * SUBSTEPS), later
            )
        return np.maximum(peak, closed + later)

    def behind_need(self, back_v, v):
        rules = self.rules
        peak, closed, back_v, v = move(
            back_v,
            v,
            rules.rear_accel,
            -rules.ego_brake,
            np.inf,
            round(rules.response / DT),
        )
        longest = TOP / min(rules.rear_brake, rules.ego_brake)
        later = move(
            back_v,
            v,
            -rules.rear_brake,
            -rules.ego_brake,
            np.inf,
            int(np.ceil(longest / DT)) + 1,
        )[0]
        return np.maximum(peak, closed + later)


@lru_cache(maxsize=8)
def reach_shield(front_brake=RSS.front_brake, min_gap=0.0):
    """The tables for one assumed braking of the car ahead, built once."""
    return Reach(RSS(front_brake=front_brake), min_gap=min_gap)
