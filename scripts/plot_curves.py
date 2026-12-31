"""Draw the learning curves in results/curves/ to docs/learning_curves.png."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SMOOTH = 15  # updates, about 120,000 decisions

# Column title, then (method, label, colour). Darker means a stricter setting.
GROUPS = [
    (
        "Crash penalty",
        [
            ("penalty_1", "1", "#b7d3f6"),
            ("penalty_3", "3", "#86b6ef"),
            ("penalty_5", "5", "#5598e7"),
            ("penalty_10", "10", "#2a78d6"),
            ("penalty_30", "30", "#1c5cab"),
            ("penalty_100", "100", "#0d366b"),
        ],
    ),
    (
        "Constraint (collisions per 100 km)",
        [
            ("lagrangian_10", "target 10", "#f0986f"),
            ("lagrangian_2", "target 2", "#eb6834"),
            ("lagrangian_05", "target 0.5", "#8f3511"),
        ],
    ),
    ("Shield in training", [("shield_1", "penalty 1", "#00876a")]),
]
ROWS = [
    ("collisions_per_100_km", "Collisions per 100 km"),
    ("mean_speed_m_s", "Mean speed (m/s)"),
]


def load(method, column):
    """Smoothed curves of all seeds: (decisions, array of shape (seeds, n))."""
    runs = []
    for path in sorted((ROOT / "results" / "curves").glob(f"{method}_s*.csv")):
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        x = np.array([float(r["decisions"]) for r in rows])
        y = np.array([float(r[column]) for r in rows])
        runs.append(np.convolve(y, np.ones(SMOOTH) / SMOOTH, mode="valid"))
    return x[SMOOTH - 1 :], np.array(runs)


def main():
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
    fig, axes = plt.subplots(
        2, 3, figsize=(9.6, 5.6), sharex=True, sharey="row"
    )
    for column, (title, methods) in enumerate(GROUPS):
        axes[0, column].set_title(title, fontsize=10)
        for row, (name, ylabel) in enumerate(ROWS):
            ax = axes[row, column]
            for method, label, colour in methods:
                x, runs = load(method, name)
                ax.fill_between(
                    x / 1e6,
                    runs.min(0),
                    runs.max(0),
                    color=colour,
                    alpha=0.18,
                    linewidth=0,
                )
                ax.plot(
                    x / 1e6,
                    runs.mean(0),
                    color=colour,
                    linewidth=1.8,
                    label=label,
                )
            if column == 0:
                ax.set_ylabel(ylabel)
        axes[0, column].legend(
            frameon=False,
            fontsize=7.5,
            ncols=3 if column == 0 else 1,
            handlelength=1.2,
            columnspacing=0.8,
            loc="upper right",
        )
        axes[1, column].set_xlabel("Decisions (millions)")
    # Linear below 1 so that zero collisions can be shown.
    axes[0, 0].set_yscale("symlog", linthresh=1.0)
    axes[0, 0].set_ylim(-0.15, 30000)
    axes[0, 2].annotate(
        "no collisions", (3.0, 0.15), ha="center", fontsize=8, color="#555555"
    )
    axes[1, 0].set_ylim(21, 32)
    axes[0, 0].set_yticks(
        [0, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"]
    )
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "learning_curves.png", dpi=180)


if __name__ == "__main__":
    main()
