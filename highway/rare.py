"""Unbiased estimates of small event probabilities.

An episode is a function of a vector z of independent standard normal
numbers. `score(z)` returns for every row of z a margin, which is -inf if the
event happens and otherwise larger the further away it is, and a cost.

Three estimators give one independent value per starting row, with the
probability as its mean, so one interval fits all of them:

- plain simulation: the value is 1 if the event happens;
- multilevel splitting: rows that come close to the event are continued as
  Markov chains that stay close (Au and Beck, 2001);
- importance sampling from a shifted normal distribution found with the
  cross-entropy method (de Boer et al., 2005).

Levels, chain lengths and shifts come from pilot runs with random numbers of
their own and are fixed afterwards. This is what keeps the estimates unbiased.
"""

from typing import NamedTuple

import numpy as np
from scipy.special import gammaincinv


class Splitting(NamedTuple):
    """Settings of multilevel splitting, one entry per level."""

    levels: tuple  # margins, decreasing
    copies: tuple  # length of the chain that every survivor starts
    steps: tuple  # size of the moves, between 0 and 1


class Shift(NamedTuple):
    """A mixture of the standard normal density and a shifted one."""

    mean: np.ndarray
    keep: float  # share of the unshifted density; weights stay below 1/keep


def move(z, step, rng, part=None):
    """A move that keeps the standard normal distribution unchanged.

    If a `part` of the columns is given, half of the rows move only there.
    """
    new = np.sqrt(1.0 - step**2) * z + step * rng.standard_normal(z.shape)
    if part is not None:
        rows = rng.random(len(z)) < 0.5
        kept = z[rows]
        kept[:, part] = new[rows][:, part]
        new[rows] = kept
    return new


def chains(score, z, margin, level, copies, step, rng, part=None):
    """Continue each row as a chain of `copies` states with margin <= level.

    The row itself is the first state. Returns the states, their margins, the
    cost and the share of accepted moves.
    """
    states, margins, cost, accepted = [z], [margin], 0.0, 0
    for _ in range(copies - 1):
        new = move(z, step, rng, part)
        new_margin, new_cost = score(new)
        ok = new_margin <= level
        z = np.where(ok[:, None], new, z)
        margin = np.where(ok, new_margin, margin)
        states.append(z)
        margins.append(margin)
        cost += float(np.sum(new_cost))
        accepted += int(ok.sum())
    share = accepted / max(1, len(z) * (copies - 1))
    return np.concatenate(states), np.concatenate(margins), cost, share


def splitting(score, dim, n, plan, rng, part=None):
    """Values of n starting rows, the total cost, and the event rows.

    A row that passes a level becomes `copies` rows, each worth 1/copies as
    much, so the value of a starting row is the summed worth of the events
    that descend from it. Chain states are used at a fixed length, never at
    one that depends on how many rows survived: this makes the mean exact.
    """
    z = rng.standard_normal((n, dim))
    margin, cost = score(z)
    cost = float(np.sum(cost))
    root = np.arange(n)
    worth = 1.0
    for level, copies, step in zip(*plan, strict=True):
        passed = margin <= level
        root = np.tile(root[passed], copies)
        z, margin, extra, _ = chains(score, z[passed], margin[passed], level,
                                     copies, step, rng, part)
        cost += extra
        worth /= copies
    event = margin == -np.inf
    values = np.bincount(root[event], minlength=n) * worth
    return values, cost, z[event], root[event]


def plan_splitting(score, dim, n, rng, share=0.2, max_levels=20,
                   min_step=0.1, part=None):
    """Choose levels, chain lengths and step sizes in a pilot run.

    Each level is the margin that a `share` of the rows passes. The step is
    adapted so that about a third of the moves are accepted. No level is added
    once the step would fall below `min_step`: chains with tiny moves only
    repeat their first state. Returns the plan and the cost of the pilot.
    """
    z = rng.standard_normal((n, dim))
    margin, cost = score(z)
    cost = float(np.sum(cost))
    levels, copies, steps = [], [], []
    step = 0.5
    for _ in range(max_levels):
        level = float(np.sort(margin)[int(share * n)])
        if level == -np.inf or (levels and level >= levels[-1]):
            break
        passed = np.flatnonzero(margin <= level)
        count = max(2, round(n / passed.size))
        # Short trial chains set the step, then the real ones follow.
        for _ in range(4):
            tried = passed[rng.integers(0, passed.size, 200)]
            *_, extra, accepted = chains(score, z[tried], margin[tried],
                                         level, 2, step, rng, part)
            cost += extra
            step = float(np.clip(step * np.exp(accepted - 0.33), 0.02, 0.95))
        if step < min_step:
            break
        levels.append(level)
        copies.append(count)
        steps.append(step)
        z, margin, extra, _ = chains(score, z[passed], margin[passed], level,
                                     count, step, rng, part)
        cost += extra
        n = len(z)
    return Splitting(tuple(levels), tuple(copies), tuple(steps)), cost


def weights(z, shift):
    """Standard normal density divided by the density of the mixture."""
    log_ratio = z @ shift.mean - 0.5 * shift.mean @ shift.mean
    return 1.0 / (shift.keep + (1.0 - shift.keep) * np.exp(
        np.minimum(log_ratio, 700.0)))


def draw(n, shift, rng):
    z = rng.standard_normal((n, shift.mean.size))
    moved = rng.random(n) >= shift.keep
    return z + moved[:, None] * shift.mean


def importance(score, n, shift, rng):
    """Values of n rows drawn from the mixture, cost, and the event rows."""
    z = draw(n, shift, rng)
    margin, cost = score(z)
    event = margin == -np.inf
    values = np.where(event, weights(z, shift), 0.0)
    return values, float(np.sum(cost)), z[event], np.flatnonzero(event)


def fit_shift(score, dim, n, rng, share=0.1, rounds=8, keep=0.1, clear=3.0):
    """Find the shift with the cross-entropy method; return it and its cost.

    Each round moves the mean to the weighted mean of the rows closest to the
    event, until a `share` of the rows has the event. Coordinates whose mean
    is within `clear` standard errors of zero are left alone: in many
    dimensions their noise alone would ruin the weights.
    """
    shift = Shift(np.zeros(dim), keep)
    cost = 0.0
    for _ in range(rounds):
        z = draw(n, shift, rng)
        margin, extra = score(z)
        cost += float(np.sum(extra))
        level = np.sort(margin)[int(share * n)]
        near = margin <= level
        w = weights(z[near], shift)
        w /= w.sum()
        mean = w @ z[near]
        error = np.sqrt((w**2) @ (z[near] - mean) ** 2)
        shift = Shift(np.where(np.abs(mean) > clear * error, mean, 0.0), keep)
        if level == -np.inf:
            break
    return shift, cost


def summary(values):
    """The sums an interval needs: count, sum, sum of squares, largest."""
    values = np.asarray(values, float)
    return (values.size, float(values.sum()), float((values**2).sum()),
            float(values.max()))


def interval(n, total, squares, largest, level=0.95):
    """Mean of non-negative values with the interval of Fay and Feuer (1997).

    Takes the numbers of `summary`; those of several runs may be added up. For
    zeros and ones it is the exact Poisson interval, for other values the
    gamma interval for a weighted sum of counts. Without any event the upper
    end holds only for plain simulation: another estimator may have missed a
    way to the event.
    """
    tail = 0.5 * (1.0 - level)
    if total == 0.0:
        return 0.0, 0.0, float(gammaincinv(1.0, 1.0 - tail)) / n
    low = squares / total * gammaincinv(total**2 / squares, tail)
    total_up, squares_up = total + largest, squares + largest**2
    high = squares_up / total_up * gammaincinv(total_up**2 / squares_up,
                                               1.0 - tail)
    return total / n, float(low) / n, float(high) / n


def standard_error(values):
    """Standard error of the mean of independent values."""
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))
