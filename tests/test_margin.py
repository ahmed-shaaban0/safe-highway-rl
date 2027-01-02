import numpy as np

from highway.margin import Margins, widen
from highway.shield import allowed_actions, read_obs
from highway.sim import SPEED_SCALE, VIEW, VecHighway


def observations():
    env = VecHighway(8, seed=3)
    env.reset()
    return env.step(np.ones(8, np.int64))[0]


def test_no_margin_changes_nothing():
    obs = observations()
    np.testing.assert_allclose(widen(obs, Margins()), obs, atol=1e-7)


def test_margins_move_what_the_shield_reads():
    obs = np.zeros((1, 17))
    obs[0, 0], obs[0, 2] = 0.5, 1.0
    obs[0, 5::2] = np.tile([30.0, 40.0], 3) / VIEW
    obs[0, 6::2] = 2.0 / SPEED_SCALE
    obs[0, 5] = 1.0  # nobody ahead in the first lane
    before = read_obs(obs)
    after = read_obs(widen(obs, Margins(gap=3, own=1, front=2, back=0.5)))
    np.testing.assert_allclose(after[1] - before[1], 1.0)  # own speed
    front_gap, back_gap, front_v, back_v = (
        a - b for a, b in zip(after[4:], before[4:], strict=True)
    )
    np.testing.assert_allclose(front_gap[0], [0, -3, -3])
    np.testing.assert_allclose(back_gap[0], [-3, -3, -3])
    np.testing.assert_allclose(front_v[0, 1:], -2.0)
    np.testing.assert_allclose(back_v[0], 0.5)
    assert after[6][0, 0] - before[6][0, 0] == 1.0  # empty: no change of rel


def test_wider_margins_allow_no_more():
    obs = observations()
    wide = allowed_actions(widen(obs, Margins(3.0, 1.0, 2.0, 2.0)))
    # SLOWER is forced when nothing is safe, so compare the other actions.
    plain = allowed_actions(obs)
    assert not (wide & ~plain)[:, 1:].any()
