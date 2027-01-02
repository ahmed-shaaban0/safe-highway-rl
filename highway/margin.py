"""Margins that make a noisy observation look less safe.

A shield that reads the widened observation stays on the safe side as long as
the errors of gaps and speeds are no larger than the margins.
"""

from dataclasses import dataclass

import numpy as np

from highway.physics import V_MAX
from highway.sim import SPEED_SCALE, VIEW


@dataclass(frozen=True)
class Margins:
    """How far each value may be off towards the side that looks safer.

    `gap` in m. The speeds in m/s: `own` is how much faster the agent may be
    than measured, `front` how much slower a car ahead and `back` how much
    faster a car behind.
    """

    gap: float = 0.0
    own: float = 0.0
    front: float = 0.0
    back: float = 0.0


def widen(obs, margins, lanes=3):
    """A copy of the observations with every value moved by its margin.

    Relative speeds are written so that the speeds of the other cars move by
    their own margin only, not also by that of the agent. Empty slots stay.
    """
    out = np.array(obs, np.float64)
    out[:, 0] += margins.own / V_MAX
    cars = out[:, 2 + lanes :].reshape(len(out), lanes, 4)  # a view
    seen = cars[:, :, (0, 2)] != 1.0
    for side, gap, other in ((0, 0, -margins.front), (1, 2, margins.back)):
        here = seen[:, :, side]
        cars[:, :, gap] -= here * margins.gap / VIEW
        cars[:, :, gap + 1] += here * (other - margins.own) / SPEED_SCALE
    return out
