"""Kalman filters that follow the neighbours of the agent through the noise.

The observation has one slot for the car ahead and one for the car behind in
every lane. Each slot keeps a filter on gap and relative speed, with a model
of constant relative speed. A measurement far from the prediction belongs to
another car, and the filter starts again from it. The output has the layout
of the input, so a shield or a policy reads it unchanged.
"""

import numpy as np

from highway.physics import DT, SUBSTEPS
from highway.sim import SPEED_SCALE, VIEW


class Tracker:
    """One filter per slot and environment.

    `gap_noise` and `speed_noise` are the standard deviations of the sensor in
    m and m/s. `accel_noise` is the standard deviation of the relative
    acceleration in m/s² that the model allows for. A measurement more than
    `gate` standard deviations from the prediction starts a new track. The own
    speed is passed through unchanged.
    """

    def __init__(
        self,
        gap_noise=2.0,
        speed_noise=1.0,
        accel_noise=1.0,
        gate=4.0,
        lanes=3,
        step=DT * SUBSTEPS,
    ):
        if gap_noise <= 0 or speed_noise <= 0:
            raise ValueError("the sensor noise must be positive")
        self.first = 2 + lanes
        self.gate = gate
        self.R = np.diag([gap_noise**2, speed_noise**2])
        # A gap ahead grows with the relative speed, a gap behind shrinks.
        sign = np.tile([1.0, -1.0], lanes)
        self.F = np.tile(np.eye(2), (len(sign), 1, 1))
        self.F[:, 0, 1] = sign * step
        g = np.stack([sign * step**2 / 2, np.full(len(sign), step)], 1)
        self.Q = accel_noise**2 * g[:, :, None] * g[:, None, :]
        self.x = self.P = self.live = None

    def reset(self, envs=None):
        """Forget the tracks of the given environments, or of all of them."""
        if envs is None:
            self.live = None
        elif self.live is not None:
            self.live[envs] = False

    def update(self, obs):
        """Take one observation per environment and return the filtered one."""
        obs = np.array(obs, np.float64)
        pairs = obs[:, self.first :].reshape(len(obs), -1, 2)  # a view
        z = pairs * [VIEW, SPEED_SCALE]
        seen = pairs[:, :, 0] != 1.0  # exactly 1 marks an empty slot
        if self.live is None:
            self.x = np.zeros_like(z)
            self.P = np.zeros((*z.shape, 2))
            self.live = np.zeros(seen.shape, bool)

        x = np.einsum("sij,nsj->nsi", self.F, self.x)
        P = self.F @ self.P @ self.F.transpose(0, 2, 1) + self.Q
        S = P + self.R
        miss = z - x
        far = (miss**2 / S.diagonal(axis1=-2, axis2=-1) > self.gate**2).any(-1)
        old = self.live & seen & ~far

        K = P @ np.linalg.inv(S)
        keep = old[:, :, None]
        self.x = np.where(keep, x + np.einsum("nsij,nsj->nsi", K, miss), z)
        self.P = np.where(keep[..., None], (np.eye(2) - K) @ P, self.R)
        self.live = seen
        pairs[:] = np.where(
            seen[:, :, None], self.x / [VIEW, SPEED_SCALE], pairs
        )
        return obs.astype(np.float32)
