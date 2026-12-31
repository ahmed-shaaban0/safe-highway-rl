"""Statistics, figures, tables and hypotheses from the result files.

Reads results/experiments.csv and results/transfer.csv. Writes
results/summary.csv, results/hypotheses.json, docs/trade_off.png,
docs/density.png and the tables in README.md between the two markers.
"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESAMPLES = 10_000
START, END = "<!-- results start -->", "<!-- results end -->"

# Rows of the tables: (label, method, shield, front_brake).
ROWS = [
    ("Rule-based (IDM and MOBIL)", "rules", 0, 0),
    ("Rule-based, brakes at most 4 m/s²", "rules_limited", 0, 0),
]
ROWS += [(f"Penalty {p}", f"penalty_{p}", 0, 0) for p in (1, 3, 5, 10, 30, 100)]
ROWS += [
    ("Constraint, target 10", "lagrangian_10", 0, 0),
    ("Constraint, target 2", "lagrangian_2", 0, 0),
    ("Constraint, target 0.5", "lagrangian_05", 0, 0),
    ("Shield in training", "shield_1", 1, 8),
    ("Shield in training, assumes 6 m/s²", "shield_1", 1, 6),
    ("Shield in training, assumes 5 m/s²", "shield_1", 1, 5),
    ("Shield in training, assumes 4 m/s²", "shield_1", 1, 4),
    ("Shield at test time, penalty 1", "penalty_1", 1, 8),
    ("Shield at test time, penalty 30", "penalty_30", 1, 8),
]
SHIELD = ("shield_1", 1, 8)
CONDITIONS = [
    ("density_0.5", "0.5 x density"),
    ("density_1", "training"),
    ("density_1.5", "1.5 x density"),
    ("density_2", "2 x density"),
    ("aggressive", "aggressive"),
    ("noisy", "noisy"),
]
# Curves of the figures: (label, colour, marker, [(point, label), ...]).
CURVES = [
    (
        "Crash penalty",
        "#2a78d6",
        "o",
        [((f"penalty_{p}", 0, 0), str(p)) for p in (1, 3, 5, 10, 30, 100)],
    ),
    (
        "Constraint",
        "#eb6834",
        "s",
        [
            ((f"lagrangian_{t}", 0, 0), n)
            for t, n in (("10", "10"), ("2", "2"), ("05", "0.5"))
        ],
    ),
    (
        "Shield",
        "#1baf7a",
        "D",
        [(("shield_1", 1, b), str(b)) for b in (8, 6, 5, 4)],
    ),
    ("Rule-based", "#52514e", "*", [(("rules", 0, 0), "")]),
]


def read(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def per_seed(rows, key_names):
    """Totals per (key, training seed), then the metrics of every seed."""
    totals = {}
    for row in rows:
        key = tuple(row[k] for k in key_names)
        seeds = totals.setdefault(key, {})
        sums = seeds.setdefault(int(row["seed"]), {})
        for name, value in row.items():
            if name not in (
                *key_names,
                "seed",
                "episode",
                "condition",
                "method",
                "shield",
                "front_brake",
            ):
                sums[name] = sums.get(name, 0.0) + float(value)
    out = {}
    for key, seeds in totals.items():
        s = [seeds[k] for k in sorted(seeds)]
        values = {
            "collisions_per_100_km": [
                t["crashes"] / t["distance"] * 1e5 for t in s
            ],
            "mean_speed_m_s": [t["distance"] / t["time"] for t in s],
            "share_below_1_s": [t["close_time"] / t["time"] for t in s],
            "lane_changes_per_km": [
                t["lane_change"] / t["distance"] * 1e3 for t in s
            ],
            "shield_share": [t["blocked"] / t["decisions"] for t in s],
        }
        out[key] = {n: np.array(v) for n, v in values.items()}
        out[key]["counts"] = {n: sum(t[n] for t in s) for n in s[0]}
    return out


def draws(values):
    """Bootstrap means over training seeds (the same draws on every call)."""
    rng = np.random.default_rng([len(values), int(1e6 * np.abs(values).sum())])
    picks = rng.integers(0, len(values), (RESAMPLES, len(values)))
    return values[picks].mean(1)


def interval(samples):
    return [float(x) for x in np.percentile(samples, (2.5, 97.5))]


def difference(a, b):
    """Mean of a minus mean of b, seeds of the two resampled independently."""
    rng = np.random.default_rng(0)
    one = a[rng.integers(0, len(a), (RESAMPLES, len(a)))].mean(1)
    two = b[rng.integers(0, len(b), (RESAMPLES, len(b)))].mean(1)
    return {
        "difference": float(a.mean() - b.mean()),
        "interval": interval(one - two),
    }


def cell(data, condition, method, shield, brake):
    return data[
        (condition, method, str(shield), str(float(brake) if brake else 0.0))
    ]


def hypothesis_1(data):
    shield = cell(data, "density_1", *SHIELD)
    limit = shield["collisions_per_100_km"].mean() + 1.0
    compared = {}
    for p in (1, 3, 5, 10, 30, 100):
        other = cell(data, "density_1", f"penalty_{p}", 0, 0)
        if other["collisions_per_100_km"].mean() <= limit:
            compared[f"penalty_{p}"] = {
                "collisions_per_100_km": float(
                    other["collisions_per_100_km"].mean()
                ),
                "speed_shield_minus_penalty": difference(
                    shield["mean_speed_m_s"], other["mean_speed_m_s"]
                ),
            }
    speeds = [
        c["speed_shield_minus_penalty"]["interval"] for c in compared.values()
    ]
    if speeds and all(low > 0 for low, _ in speeds):
        verdict = "supported"
    elif any(high < 0 for _, high in speeds):
        verdict = "wrong"
    else:
        verdict = "open"
    return {"verdict": verdict, "compared": compared}


def hypothesis_2(data):
    result = {}
    for density in ("density_1.5", "density_2"):

        def increase(form, density=density):
            return (
                cell(data, density, *form)["collisions_per_100_km"]
                - cell(data, "density_1", *form)["collisions_per_100_km"]
            )

        for method in (
            "penalty_10",
            "penalty_30",
            "penalty_100",
            "lagrangian_10",
            "lagrangian_2",
            "lagrangian_05",
        ):
            result[f"{method} to {density}"] = difference(
                increase((method, 0, 0)), increase(SHIELD)
            )
    above = [r["interval"][0] > 0 for r in result.values()]
    verdict = "supported" if all(above) else "partly" if any(above) else "wrong"
    return {"verdict": verdict, "increase_minus_shield": result}


def hypothesis_3(data):
    late = cell(data, "density_1", "penalty_1", 1, 8)
    trained = cell(data, "density_1", *SHIELD)
    rate = difference(
        late["collisions_per_100_km"], trained["collisions_per_100_km"]
    )
    speed = difference(late["mean_speed_m_s"], trained["mean_speed_m_s"])
    safe = -1 <= rate["interval"][0] and rate["interval"][1] <= 1
    slower = speed["interval"][1] < 0
    return {
        "verdict": "supported" if safe and slower else "wrong",
        "as_safe": safe,
        "slower": slower,
        "collision_rate": rate,
        "speed": speed,
    }


def write_summary(data, transfer):
    names = (
        "collisions_per_100_km",
        "mean_speed_m_s",
        "share_below_1_s",
        "lane_changes_per_km",
        "shield_share",
    )
    with open(RESULTS / "summary.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "simulator",
                "condition",
                "method",
                "shield",
                "front_brake",
                "crashes",
                "km",
            ]
            + [f"{n}{end}" for n in names for end in ("", "_low", "_high")]
        )
        keys = [("ring", k, v) for k, v in sorted(data.items())]
        keys += [
            ("highway-env", ("density_1", *k, ""), v)
            for k, v in sorted(transfer.items())
        ]
        for simulator, key, values in keys:
            counts = values["counts"]
            row = [
                simulator,
                *key,
                int(counts["crashes"]),
                round(counts["distance"] / 1000, 1),
            ]
            for name in names:
                mean = values[name].mean()
                row += [
                    f"{x:.4g}" for x in (mean, *interval(draws(values[name])))
                ]
            writer.writerow(row)


def number(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 0.05 else "0"


def with_interval(values, fmt=number):
    low, high = interval(draws(values))
    return f"{fmt(values.mean())} ({fmt(low)} to {fmt(high)})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main_table(data):
    rows = []
    for label, *form in ROWS:
        c = cell(data, "density_1", *form)
        rows.append(
            [
                label,
                with_interval(c["collisions_per_100_km"]),
                with_interval(c["mean_speed_m_s"], lambda x: f"{x:.1f}"),
                f"{100 * c['share_below_1_s'].mean():.0f} %",
            ]
        )
    return table(
        [
            "Method",
            "Collisions per 100 km",
            "Mean speed (m/s)",
            "Time below 1 s headway",
        ],
        rows,
    )


def condition_table(data):
    rows = []
    for label, *form in ROWS:
        row = [label]
        for condition, _ in CONDITIONS:
            # The rule-based drivers read the true state: no noisy runs.
            if condition == "noisy" and form[0].startswith("rules"):
                row.append("n/a")
                continue
            c = cell(data, condition, *form)
            row.append(
                f"{number(c['collisions_per_100_km'].mean())} / "
                f"{c['mean_speed_m_s'].mean():.1f}"
            )
        rows.append(row)
    return table(["Method"] + [label for _, label in CONDITIONS], rows)


def transfer_table(data, transfer):
    rows = []
    for label, method, shield, brake in ROWS:
        # Only the default shield was run in highway-env.
        if (method, str(shield)) not in transfer or brake not in (0, 8):
            continue
        there = transfer[(method, str(shield))]
        here = cell(data, "density_1", method, shield, brake)
        rows.append(
            [
                label,
                number(here["collisions_per_100_km"].mean()),
                with_interval(there["collisions_per_100_km"]),
                f"{here['mean_speed_m_s'].mean():.1f}",
                f"{there['mean_speed_m_s'].mean():.1f}",
                f"{int(there['counts']['crashes'])} in "
                f"{there['counts']['distance'] / 1000:.0f} km",
            ]
        )
    return table(
        [
            "Method",
            "Collisions per 100 km, ring",
            "Collisions per 100 km, highway-env",
            "Speed, ring",
            "Speed, highway-env",
            "Crashes in highway-env",
        ],
        rows,
    )


def style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e5e5e5",
            "grid.linewidth": 0.6,
        }
    )


def rate_axis(set_scale, set_ticks, set_limits, top, headroom=2):
    """Linear below 1 so that zero collisions can be shown."""
    set_scale("symlog", linthresh=1.0)
    ticks = [t for t in (0, 1, 10, 100, 1000) if t <= top]
    set_ticks(ticks, [str(t) for t in ticks])
    set_limits(-0.4, top * headroom)


def plot_trade_off(data):
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.4))
    for ax, (condition, title) in zip(axes.flat, CONDITIONS, strict=True):
        for label, colour, marker, points in CURVES:
            if condition == "noisy" and label == "Rule-based":
                continue
            cells = [cell(data, condition, *form) for form, _ in points]
            x = np.array([c["collisions_per_100_km"].mean() for c in cells])
            y = np.array([c["mean_speed_m_s"].mean() for c in cells])
            errors = []
            for name, mean in (
                ("collisions_per_100_km", x),
                ("mean_speed_m_s", y),
            ):
                ends = np.array([interval(draws(c[name])) for c in cells]).T
                errors.append(np.abs(ends - mean))
            ax.errorbar(
                x,
                y,
                xerr=errors[0],
                yerr=errors[1],
                color=colour,
                marker=marker,
                markersize=10 if marker == "*" else 5,
                linewidth=1.5,
                elinewidth=0.8,
                label=label,
            )
            # Name the settings in the panel of the training traffic.
            if condition == "density_1" and label != "Rule-based":
                for (_, text), px, py in zip(points, x, y, strict=True):
                    side = {
                        "Shield": (-8, -3),
                        "Crash penalty": (0, 5),
                        "Constraint": (6, -10),
                    }[label]
                    ax.annotate(
                        text,
                        (px, py),
                        textcoords="offset points",
                        xytext=side,
                        fontsize=7,
                        color="#333333",
                        ha="center",
                    )
        ax.set_title(title, fontsize=10)
        rate_axis(ax.set_xscale, ax.set_xticks, ax.set_xlim, 1000)
    for ax in axes[1]:
        ax.set_xlabel("Collisions per 100 km")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean speed (m/s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROOT / "docs" / "trade_off.png", dpi=170)
    plt.close(fig)


def plot_density(data):
    groups = [
        (
            "Crash penalty",
            [
                ("penalty_5", 0, 0, "5", "#86b6ef"),
                ("penalty_10", 0, 0, "10", "#5598e7"),
                ("penalty_30", 0, 0, "30", "#2a78d6"),
                ("penalty_100", 0, 0, "100", "#104281"),
            ],
        ),
        (
            "Constraint",
            [
                ("lagrangian_10", 0, 0, "target 10", "#f0986f"),
                ("lagrangian_2", 0, 0, "target 2", "#eb6834"),
                ("lagrangian_05", 0, 0, "target 0.5", "#8f3511"),
            ],
        ),
        (
            "Shield",
            [
                ("shield_1", 1, 8, "in training", "#1baf7a"),
                ("penalty_30", 1, 8, "at test time", "#0b5c40"),
            ],
        ),
    ]
    x = (7.5, 15, 22.5, 30)
    names = ("density_0.5", "density_1", "density_1.5", "density_2")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), sharey=True)
    for ax, (title, methods) in zip(axes, groups, strict=True):
        for method, shield, brake, label, colour in methods:
            cells = [cell(data, n, method, shield, brake) for n in names]
            values = [c["collisions_per_100_km"] for c in cells]
            ends = np.array([interval(draws(v)) for v in values]).T
            ax.fill_between(x, *ends, color=colour, alpha=0.18, linewidth=0)
            dashed = label == "at test time"
            ax.plot(
                x,
                [v.mean() for v in values],
                color=colour,
                marker="o",
                markersize=4,
                label=label,
                linewidth=1.8,
                linestyle="--" if dashed else "-",
            )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x, ["7.5", "15\n(training)", "22.5", "30"])
        ax.set_xlabel("Cars per km and lane")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    rate_axis(
        axes[0].set_yscale,
        axes[0].set_yticks,
        axes[0].set_ylim,
        1000,
        headroom=40,
    )
    axes[0].set_ylabel("Collisions per 100 km")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "density.png", dpi=170)
    plt.close(fig)


def results_block(data, transfer):
    """The tables of README.md, between the two markers."""
    return "\n\n".join(
        [
            START,
            "### Training density\n\nMeans over five training seeds, 2,000 "
            "episodes per row, 95 % bootstrap intervals over seeds "
            "in brackets.",
            main_table(data),
            "### Other traffic\n\nCollisions per 100 km / mean speed in "
            "m/s. The rule-based drivers read the true state, so noise does "
            "not apply to them.",
            condition_table(data),
            "### In highway-env\n\nTraining density, no retraining, 200 "
            "episodes per row. The ring columns are from the tables above.",
            transfer_table(data, transfer),
            END,
        ]
    )


def main():
    data = per_seed(
        read(RESULTS / "experiments.csv"),
        ("condition", "method", "shield", "front_brake"),
    )
    transfer = per_seed(read(RESULTS / "transfer.csv"), ("method", "shield"))
    write_summary(data, transfer)
    hypotheses = {
        "H1": hypothesis_1(data),
        "H2": hypothesis_2(data),
        "H3": hypothesis_3(data),
    }
    (RESULTS / "hypotheses.json").write_text(
        json.dumps(hypotheses, indent=1) + "\n"
    )
    style()
    plot_trade_off(data)
    plot_density(data)

    text = results_block(data, transfer)
    readme = (ROOT / "README.md").read_text()
    before, after = readme.split(START)[0], readme.split(END)[1]
    (ROOT / "README.md").write_text(before + text + after)
    print(json.dumps({k: v["verdict"] for k, v in hypotheses.items()}))


if __name__ == "__main__":
    main()
