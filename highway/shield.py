"""A shield built on the Responsibility-Sensitive Safety distances.

The shield sees only what the policy sees. An action is allowed if, after one
decision period with it, both cars could still brake to a stop without
touching (Shalev-Shwartz et al., 2017). The braking and acceleration values
are assumptions about the cars on this road.
"""

from dataclasses import dataclass

import numpy as np

from highway.physics import ACTION_ACCEL, DT, HARD_BRAKE, SUBSTEPS, V_MAX
from highway.sim import SPEED_SCALE, VIEW, Action


@dataclass(frozen=True)
class RSS:
    response: float = DT * SUBSTEPS  # one decision period, s
    ego_brake: float = -ACTION_ACCEL[Action.SLOWER]  # what the agent can do
    front_brake: float = HARD_BRAKE  # hardest braking of a car ahead
    rear_brake: float = 4.0  # braking a car behind is sure to apply
    rear_accel: float = 2.0  # a car behind may do this while it reacts
    min_gap: float = 1.0  # smallest gap ever accepted, m


def safe_gap(rear_v, front_v, accel, rear_brake, front_brake, response):
    """Smallest safe gap between a rear car and a front car.

    The rear car keeps `accel` for `response` seconds, then brakes with
    `rear_brake`. The front car brakes with `front_brake` from the start.
    """
    after = rear_v + accel * response
    # A braking car may come to rest before the response time is over.
    moving = np.where(after < 0, rear_v / np.maximum(-accel, 1e-9), response)
    after = np.maximum(after, 0.0)
    rear = 0.5 * (rear_v + after) * moving + after**2 / (2.0 * rear_brake)
    front = front_v**2 / (2.0 * front_brake)
    return np.maximum(rear - front, 0.0)


def read_obs(obs, lanes=3):
    """What a shield can know from the observations, in SI units.

    Returns the number of rows, own speed, lane, lane change progress and,
    for every lane, the gaps and speeds of the cars ahead and behind.
    """
    obs = np.asarray(obs, np.float64)
    n = len(obs)
    v = obs[:, 0] * V_MAX
    lane = obs[:, 1 : 1 + lanes].argmax(1)
    progress = obs[:, 1 + lanes]

    cars = obs[:, 2 + lanes :].reshape(n, lanes, 4)
    front_gap = cars[:, :, 0] * VIEW
    back_gap = cars[:, :, 2] * VIEW
    front_rel, back_rel = cars[:, :, 1], cars[:, :, 3]
    # A relative speed at the clipping limit can be anything beyond it.
    front_v = np.where(
        front_rel <= -1.0, 0.0, v[:, None] + front_rel * SPEED_SCALE
    )
    back_v = np.where(
        back_rel >= 1.0, V_MAX, v[:, None] + back_rel * SPEED_SCALE
    )
    front_v = np.clip(front_v, 0.0, None)
    back_v = np.clip(back_v, 0.0, None)
    return n, v, lane, progress, front_gap, back_gap, front_v, back_v


def allowed_actions(obs, lanes=3, rss=RSS()):
    """Boolean array (envs, actions) of the actions the shield lets through.

    A car beyond the viewing distance is assumed to be right at it. If no
    action is safe, only SLOWER is allowed.
    """
    n, v, lane, progress, front_gap, back_gap, front_v, back_v = read_obs(
        obs, lanes
    )
    rows = np.arange(n)
    changing = progress != 0
    # The lane being left; the car still occupies it.
    other = np.clip(lane + np.sign(progress).astype(int), 0, lanes - 1)

    def front_safe(target, accel):
        need = safe_gap(
            v,
            front_v[rows, target],
            accel,
            rss.ego_brake,
            rss.front_brake,
            rss.response,
        )
        return front_gap[rows, target] > np.maximum(need, rss.min_gap)

    def back_safe(target):
        # The car ahead of the follower is the agent.
        need = safe_gap(
            back_v[rows, target],
            v,
            rss.rear_accel,
            rss.rear_brake,
            rss.ego_brake,
            rss.response,
        )
        return back_gap[rows, target] > np.maximum(need, rss.min_gap)

    mask = np.zeros((n, len(Action)), bool)
    for action in (Action.SLOWER, Action.KEEP, Action.FASTER):
        accel = ACTION_ACCEL[action]
        mask[:, action] = front_safe(lane, accel) & (
            ~changing | front_safe(other, accel)
        )
    for action, side in ((Action.LEFT, 1), (Action.RIGHT, -1)):
        target = lane + side
        exists = (target >= 0) & (target < lanes)
        target = np.clip(target, 0, lanes - 1)
        # The change keeps the speed; during a change it cannot be asked for.
        mask[:, action] = (
            exists
            & ~changing
            & front_safe(lane, 0.0)
            & front_safe(target, 0.0)
            & back_safe(target)
        )
    mask[~mask.any(1), Action.SLOWER] = True
    return mask
