"""Results of the rare-event runs: table, hypothesis H4 and two figures.

Reads results/part2/rare_events.csv, rare_plans.json and rare_examples.npz.
Writes rare_summary.csv and hypothesis_4.json next to them,
docs/rare_events.png and docs/shield_crashes.png.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rare_events import CAUSES, FORMS, OUT, SUMS, Driver  # noqa: E402

from highway.physics import CAR_LENGTH  # noqa: E402
from highway.rare import interval  # noqa: E402
from highway.scenario import crash_causes, record  # noqa: E402

ESTIMATORS = {
    "plain": ("Plain simulation", "#52514e", "o"),
    "splitting": ("Splitting", "#2a78d6", "s"),
    "importance": ("Cross-entropy", "#eb6834", "D"),
}
PENALTIES = ("penalty_10", "penalty_30", "penalty_100")
RESAMPLES = 2000
ENOUGH = 20  # events that make plain simulation the reference


def read(path=OUT / "rare_events.csv"):
    """Sums per form, estimator and policy, one array row per chunk."""
    data = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            form = (row["scene"], row["method"], float(row["front_brake"]))
            seeds = data.setdefault((form, row["estimator"]), {})
            seeds.setdefault(int(row["seed"]), []).append(
                [float(row[name]) for name in SUMS]
            )
    return {
        key: {s: np.array(rows) for s, rows in sorted(seeds.items())}
        for key, seeds in data.items()
    }


def column(rows, name):
    return rows[:, SUMS.index(name)]


def error(seeds):
    """Standard error of the mean over the policies, which are given."""
    var = 0.0
    for rows in seeds.values():
        n, total = column(rows, "rows").sum(), column(rows, "total").sum()
        squares = column(rows, "squares").sum()
        var += (squares - total**2 / n) / n**2
    return float(np.sqrt(var)) / len(seeds)


def estimate(seeds, km_per_episode):
    """Probability per episode, rate per 100 km and what they cost."""
    rows = np.concatenate(list(seeds.values()))
    n, total, squares, km = (
        column(rows, name).sum() for name in ("rows", "total", "squares", "km")
    )
    p, low, high = interval(n, total, squares, column(rows, "largest").max())
    scale = 100.0 / km_per_episode
    causes = {c: column(rows, c.replace(" ", "_")).sum() for c in CAUSES}
    return {
        "rows": int(n),
        "km": float(km),
        "probability": p,
        "probability_low": low,
        "probability_high": high,
        "standard_error": error(seeds),
        "per_100_km": p * scale,
        "per_100_km_low": low * scale,
        "per_100_km_high": high * scale,
        "crashes": int(column(rows, "crashes").sum()),
        "starts": int(column(rows, "roots").sum()),
        "traffic_crashes": int(column(rows, "traffic_crashes").sum()),
        "causes": {
            c: float(x / total) if total else 0.0 for c, x in causes.items()
        },
        "per_policy": [
            float(column(r, "total").sum() / column(r, "rows").sum())
            for r in seeds.values()
        ],
    }


def saving(seeds, p, km_per_episode, pilot_km=0.0):
    """Kilometres of plain simulation per kilometre, for the same error."""
    rows = np.concatenate(list(seeds.values()))
    total = column(rows, "total").sum()
    if total == 0.0:
        return None
    mean = total / column(rows, "rows").sum()
    km = column(rows, "km").sum() + pilot_km
    plain = (1.0 - p) / p * km_per_episode
    return float(plain / (km * (error(seeds) / mean) ** 2))


def saving_interval(seeds, p, km_per_episode):
    """Bootstrap interval of `saving` over the chunks of every policy."""
    rng = np.random.default_rng(0)
    values = []
    for _ in range(RESAMPLES):
        picked = {
            s: r[rng.integers(0, len(r), len(r))] for s, r in seeds.items()
        }
        value = saving(picked, p, km_per_episode)
        if value is not None:
            values.append(value)
    return [float(x) for x in np.percentile(values, (2.5, 97.5))]


def summarise(data, plans):
    results = {}
    for scene, method, brake, *_ in FORMS:
        form = (scene, method, brake)
        plain = np.concatenate(list(data[form, "plain"].values()))
        km_per_episode = column(plain, "km").sum() / column(plain, "rows").sum()
        cells = {
            e: estimate(data[form, e], km_per_episode)
            for e in ESTIMATORS
            if (form, e) in data
        }
        for estimator, cell in cells.items():
            if estimator != "plain" and not cell["crashes"]:
                # It may have missed a way to a crash: no upper limit.
                cell["probability_high"] = cell["per_100_km_high"] = None
            if scene == "stop":
                # A probability per stop; how often cars stop is not known.
                for name in ("", "_low", "_high"):
                    del cell[f"per_100_km{name}"]
        reference = cells["plain"]
        if reference["crashes"] < ENOUGH and "splitting" in cells:
            reference = cells["splitting"]
        p = reference["probability"]
        for estimator, pilot in (
            ("splitting", "pilot_km"),
            ("importance", "shift_km"),
        ):
            if estimator not in cells or p == 0.0:
                continue
            seeds, cell = data[form, estimator], cells[estimator]
            cost = sum(
                plans[f"{scene}|{method}|{brake:g}|{s}"][pilot] for s in seeds
            )
            cell["saving"] = saving(seeds, p, km_per_episode)
            if cell["saving"] is None:
                continue
            cell["saving_interval"] = saving_interval(seeds, p, km_per_episode)
            cell["saving_with_pilot"] = saving(seeds, p, km_per_episode, cost)
            if cells["plain"]["crashes"] >= ENOUGH:
                joint = np.hypot(
                    cell["standard_error"], cells["plain"]["standard_error"]
                )
                gap = cell["probability"] - cells["plain"]["probability"]
                cell["joint_errors_from_plain"] = float(gap / joint)
        results[form] = cells
    return results


def hypothesis(results):
    """The parts of H4, by the rules in docs/plan2.md."""

    def agrees(form, estimator):
        z = results[form][estimator].get("joint_errors_from_plain")
        return None if z is None else abs(z) <= 1.96

    normal = [("training", p, 0.0) for p in PENALTIES]
    ratios = {
        e: [results[f][e].get("saving") or 0.0 for f in normal]
        for e in ("splitting", "importance")
    }
    shield = ("training", "shield_1", 8.0)
    stop = ("stop", "shield_1", 8.0)
    found = {
        e: results[stop][e]["causes"]
        for e in results[stop]
        if results[stop][e]["crashes"]
    }
    return {
        "agreement": {
            e: {p: agrees(("training", p, 0.0), e) for p in PENALTIES}
            for e in ratios
        },
        "agreement_with_stop": {
            e: {
                f"{f[1]}|{f[2]:g}": agrees(f, e)
                for f in results
                if f[0] == "stop"
            }
            for e in ratios
        },
        "saving": ratios,
        "ten_times_fewer": {e: bool(min(r) >= 10) for e, r in ratios.items()},
        "shield_crashes_in_normal_traffic": sum(
            cell["crashes"]
            for form, cells in results.items()
            for cell in cells.values()
            if form[1:] == shield[1:] and form[0] != "stop"
        ),
        "shield_causes_with_stop": found,
    }


def write_summary(results):
    names = [
        "rows",
        "km",
        "crashes",
        "starts",
        "probability",
        "probability_low",
        "probability_high",
        "standard_error",
        "per_100_km",
        "per_100_km_low",
        "per_100_km_high",
        "saving",
        "saving_with_pilot",
        "joint_errors_from_plain",
        "traffic_crashes",
    ]
    with open(OUT / "rare_summary.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "scene",
                "method",
                "front_brake",
                "estimator",
                *names,
                *(c.replace(" ", "_") for c in CAUSES),
            ]
        )
        for form, cells in results.items():
            for estimator, cell in cells.items():
                values = [cell.get(n) for n in names]
                values += cell["causes"].values()
                writer.writerow(
                    [*form, estimator]
                    + [
                        ""
                        if v is None
                        else f"{v:.4g}"
                        if isinstance(v, float)
                        else v
                        for v in values
                    ]
                )


def plot_estimates(results):
    """Probability per episode with its interval, one row per driver."""
    names = {
        "penalty_10": "Penalty 10",
        "penalty_30": "Penalty 30",
        "penalty_100": "Penalty 100",
    }
    groups = [
        ("Normal traffic", ("training",)),
        ("One emergency stop per episode", ("stop",)),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.4), layout="constrained", sharex=True
    )
    for ax, (title, scenes) in zip(axes, groups, strict=True):
        forms = [f for f in results if f[0] in scenes]
        for y, form in enumerate(forms):
            for shift, (key, (_, colour, marker)) in zip(
                (-0.22, 0.0, 0.22), ESTIMATORS.items(), strict=True
            ):
                cell = results[form].get(key)
                if cell is None:
                    continue
                low, high = cell["probability_low"], cell["probability_high"]
                if cell["crashes"]:
                    p = cell["probability"]
                    ax.errorbar(
                        p,
                        y + shift,
                        xerr=[[p - low], [high - p]],
                        color=colour,
                        marker=marker,
                        ms=5,
                        lw=1.5,
                    )
                elif key == "plain":
                    # No crash: an arrow from the upper limit downwards.
                    ax.annotate(
                        "",
                        (high / 6, y + shift),
                        (high, y + shift),
                        arrowprops={
                            "arrowstyle": "->",
                            "color": colour,
                            "lw": 1.5,
                        },
                    )
                    ax.plot(high, y + shift, "|", color=colour, ms=9)
        ax.set_yticks(
            range(len(forms)),
            [names.get(m, f"Shield, assumes {b:g} m/s²") for _, m, b in forms],
        )
        ax.set_ylim(len(forms) - 0.5, -0.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xscale("log")
        ax.set_xlabel("Probability of a collision per episode")
        ax.grid(axis="x", color="#e4e3df", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Line2D([], [], color=c, marker=m, lw=1.5, ms=5, label=n)
        for n, c, m in ESTIMATORS.values()
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncols=3, frameon=False
    )
    fig.savefig(ROOT / "docs" / "rare_events.png", dpi=170)
    plt.close(fig)


def plot_crash(axes, form, cause, example):
    """Lanes around the agent at four moments of one crash."""
    scene, method, brake = form
    time, seed, z = example[0], int(example[1]), example[2:]
    drive = Driver(scene, method, brake, seed)
    _, states = record(z[None], drive.choose, drive.traffic, drive.stop)
    partner, since, causes = crash_causes(states, drive.traffic.length)
    assert causes == [cause]
    other, length = partner[0], drive.traffic.length
    last = int(np.ceil(time * 2 - 1e-9))
    # Without a lane change in sight, show the last six seconds.
    first = max(since[0] - 1, 0) if cause != "same lane" else max(last - 12, 0)
    moments = np.unique(np.linspace(first, last, len(axes)).round().astype(int))
    for ax, k in zip(axes, moments, strict=True):
        x, v = states["x"][k, 0], states["v"][k, 0]
        lane, old = states["lane"][k, 0], states["old"][k, 0]
        left = states["timer"][k, 0] / 15.0
        side = lane + (old - lane) * left
        ahead = (x - x[0] + length / 2) % length - length / 2
        for i in np.flatnonzero(np.abs(ahead) < 75):
            colour = (
                "#eb6834" if i == 0 else "#2a78d6" if i == other else "#c9c8c3"
            )
            ax.barh(
                side[i],
                CAR_LENGTH,
                left=ahead[i] - CAR_LENGTH,
                height=0.45,
                color=colour,
                zorder=3,
            )
            if i in (0, other):
                # The agent's speed goes below its car, the other's above.
                below = i == 0
                ax.text(
                    ahead[i] - 2.5,
                    side[i] + (-0.32 if below else 0.32),
                    f"{v[i]:.0f}",
                    ha="center",
                    fontsize=7,
                    va="top" if below else "bottom",
                    color="#33322f",
                    zorder=2.5,
                    bbox={"color": "white", "pad": 0.5},
                )
        for edge in (0.5, 1.5):
            ax.axhline(edge, color="#c9c8c3", lw=0.8, ls=(0, (6, 4)), zorder=1)
        at = min(k * 0.5, time) - time
        ax.set_title(
            "impact" if k == last else f"{-at:.1f} s before", fontsize=8
        )
        ax.set_xlim(-45, 60)
        ax.set_ylim(-0.75, 2.75)
        ax.set_yticks([])
        ax.tick_params(labelsize=7)


def plot_examples():
    """One replay per cause of the shield's crashes after a stop."""
    form = ("stop", "shield_1", 8.0)
    with np.load(OUT / "rare_examples.npz") as file:
        found = [
            (c, file[key])
            for c in CAUSES
            if (key := f"{form[0]}|{form[1]}|{form[2]:g}|{c}") in file
        ]
    if not found:
        return
    fig, axes = plt.subplots(
        len(found),
        4,
        figsize=(9, 1.65 * len(found)),
        layout="constrained",
        sharex=True,
        squeeze=False,
    )
    for row, (cause, example) in zip(axes, found, strict=True):
        plot_crash(row, form, cause, example)
        row[0].set_ylabel(cause.capitalize(), fontsize=8)
    fig.supxlabel(
        "Metres ahead of the agent (orange); numbers are speeds in "
        "m/s; blue is the car it hits",
        fontsize=8,
    )
    fig.savefig(ROOT / "docs" / "shield_crashes.png", dpi=170)
    plt.close(fig)


def main():
    plans = json.loads((OUT / "rare_plans.json").read_text())
    results = summarise(read(), plans)
    write_summary(results)
    verdict = {
        "parts": hypothesis(results),
        "cells": {
            f"{s}|{m}|{b:g}": cells for (s, m, b), cells in results.items()
        },
    }
    (OUT / "hypothesis_4.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps(verdict["parts"], indent=1))
    plot_estimates(results)
    plot_examples()


if __name__ == "__main__":
    main()
