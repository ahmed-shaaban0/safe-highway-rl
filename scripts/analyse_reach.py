"""Results of the reachable-set shield: table, hypothesis H5 and a figure.

Reads results/experiments.csv (RSS shield) and, in results/part2/, reach.csv,
reach_safety.csv and rare_events.csv. Writes reach_summary.csv and
hypothesis_5.json there and docs/reach_sets.png.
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

from analyse import difference, draws, interval, per_seed  # noqa: E402
from analyse import read as read_rows  # noqa: E402
from analyse_rare import estimate  # noqa: E402
from analyse_rare import read as read_chunks  # noqa: E402
from rare_events import OUT  # noqa: E402
from run_experiments import (  # noqa: E402
    CONDITIONS,
    N_ENVS,
    RESULTS,
    SEED,
    SEEDS,
)

from highway import Action, VecHighway  # noqa: E402
from highway.physics import ACTION_ACCEL, V_MAX  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.reach import CHANGE_PERIODS, Exact, reach_shield  # noqa: E402
from highway.shield import RSS, allowed_actions, safe_gap  # noqa: E402

KEY = ("condition", "method", "shield", "front_brake")
METRICS = (
    "collisions_per_100_km",
    "mean_speed_m_s",
    "share_below_1_s",
    "lane_changes_per_km",
    "shield_share",
)


def test_runs():
    """Per training seed metrics of every shielded run, old and new."""
    old = [
        dict(r, shield="rss")
        for r in read_rows(RESULTS / "experiments.csv")
        if r["shield"] == "1"
    ]
    new = read_rows(OUT / "reach.csv")
    free = [
        dict(r, shield="none")
        for r in read_rows(RESULTS / "experiments.csv")
        if r["shield"] == "0" and not r["method"].startswith("rules")
    ]
    return per_seed(old + new + free, KEY)


def write_summary(data):
    with open(OUT / "reach_summary.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [*KEY, "crashes", "km"]
            + [f"{n}{end}" for n in METRICS for end in ("", "_low", "_high")]
        )
        for key, values in sorted(data.items()):
            counts = values["counts"]
            row = [
                *key,
                int(counts["crashes"]),
                round(counts["distance"] / 1000, 1),
            ]
            for name in METRICS:
                row += [
                    f"{x:.4g}"
                    for x in (
                        values[name].mean(),
                        *interval(draws(values[name])),
                    )
                ]
            writer.writerow(row)


def paired(a, b):
    """Mean of a minus b over training seeds that drove the same episodes."""
    gain = a - b
    return {"difference": float(gain.mean()), "interval": interval(draws(gain))}


def safety():
    """Plain simulation and splitting for both shields on the same starts."""
    out = {}
    files = {"rss": OUT / "rare_events.csv", "reach": OUT / "reach_safety.csv"}
    for shield, path in files.items():
        data = read_chunks(path)
        for scene in ("training", "dense", "aggressive", "stop"):
            form = (scene, "shield_1", 8.0)
            plain = np.concatenate(list(data[form, "plain"].values()))
            for estimator in ("plain", "splitting"):
                if (form, estimator) not in data:
                    continue
                if estimator == "splitting" and scene != "stop":
                    continue
                # Rows and km are the first and fifth column of a chunk.
                cell = estimate(
                    data[form, estimator], plain[:, 4].sum() / plain[:, 0].sum()
                )
                if scene == "stop":
                    for name in ("", "_low", "_high"):
                        del cell[f"per_100_km{name}"]
                out.setdefault(scene, {}).setdefault(estimator, {})[shield] = (
                    cell
                )
    return out


def allowed_share():
    """How often each shield allows each action, on the same states.

    The states are those of the test traffic at training density, driven with
    the RSS shield.
    """
    shields = {
        "rss": allowed_actions,
        "reach": reach_shield().allowed_actions,
        "exact": Exact().allowed_actions,
    }
    count = {name: np.zeros(len(Action)) for name in shields}
    total, changing = 0, 0
    for seed in SEEDS:
        policy = Policy.load(RESULTS / "policies" / f"shield_1_s{seed}.npz")
        env = VecHighway(
            N_ENVS,
            seed=SEED,
            first_env=seed * N_ENVS,
            **CONDITIONS["density_1"],
        )
        obs = env.reset()
        for _ in range(env.episode_steps):
            masks = {name: f(obs) for name, f in shields.items()}
            for name, mask in masks.items():
                count[name] += mask.sum(0)
            total += len(obs)
            changing += int((obs[:, 4] != 0).sum())
            obs, *_ = env.step(policy.act(obs, masks["rss"]))
    return {
        "states": total,
        "share_changing_lanes": changing / total,
        **{
            name: {a.name.lower(): float(c[a] / total) for a in Action}
            for name, c in count.items()
        },
    }


def hypothesis(data):
    def cell(method, shield, brake=8.0, condition="density_1"):
        return data[(condition, method, shield, str(brake))]

    rss = cell("shield_1", "rss")
    new = cell("shield_1", "reach")
    free = cell("penalty_100", "none", 0.0)
    loss = difference(free["mean_speed_m_s"], rss["mean_speed_m_s"])
    gain = paired(new["mean_speed_m_s"], rss["mean_speed_m_s"])
    rate = paired(new["collisions_per_100_km"], rss["collisions_per_100_km"])
    as_safe = -0.1 <= rate["interval"][0] and rate["interval"][1] <= 0.1
    enough = gain["interval"][0] >= 0.5 * loss["difference"]
    methods = ("shield_1", "penalty_1", "penalty_30", "penalty_100")
    return {
        "verdict": "supported" if as_safe and enough else "wrong",
        "as_safe_on_test_episodes": as_safe,
        "half_of_the_loss_given_back": enough,
        "speed_loss_of_rss": loss,
        "speed_gain": gain,
        "speed_needed": 0.5 * loss["difference"],
        "collision_rate_difference": rate,
        "gain_of_other_policies": {
            m: paired(
                cell(m, "reach")["mean_speed_m_s"],
                cell(m, "rss")["mean_speed_m_s"],
            )
            for m in methods
        },
        "gain_from_the_margin_alone": paired(
            cell("shield_1", "rss_0m")["mean_speed_m_s"], rss["mean_speed_m_s"]
        ),
        "gain_without_a_grid": paired(
            cell("shield_1", "exact")["mean_speed_m_s"], rss["mean_speed_m_s"]
        ),
        "gain_of_the_sets_with_the_margin": paired(
            cell("shield_1", "reach_1m")["mean_speed_m_s"],
            rss["mean_speed_m_s"],
        ),
    }


def style(ax, title):
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Own speed (m/s)")
    ax.grid(color="#e4e3df", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def plot_sets():
    """Smallest safe gap of both shields for three kinds of neighbour."""
    rules, reach = RSS(), reach_shield()
    own = np.linspace(0, V_MAX, 351)
    marks = own[::25]
    colours = ("#104281", "#2a78d6", "#86b6ef")
    fig, axes = plt.subplots(
        1, 3, figsize=(9, 3.2), sharey=True, layout="constrained"
    )
    for speed, colour in zip((0.0, 15.0, 30.0), colours, strict=True):
        rss = np.maximum(
            safe_gap(
                own,
                speed,
                ACTION_ACCEL[Action.KEEP],
                rules.ego_brake,
                rules.front_brake,
                rules.response,
            ),
            rules.min_gap,
        )
        for ax, periods in zip(axes[:2], (0, CHANGE_PERIODS), strict=True):
            ax.plot(own, rss, color=colour, lw=1.3, label=f"{speed:g} m/s")
            need = reach.front_need(
                marks, np.full_like(marks, speed), Action.KEEP, periods
            )
            ax.plot(
                marks,
                need,
                "o" if periods == 0 else "D",
                color=colour,
                ms=4,
                mfc="white",
            )
    for speed, colour in zip((35.0, 25.0, 15.0), colours, strict=True):
        rss = np.maximum(
            safe_gap(
                speed,
                own,
                rules.rear_accel,
                rules.rear_brake,
                rules.ego_brake,
                rules.response,
            ),
            rules.min_gap,
        )
        axes[2].plot(own, rss, color=colour, lw=1.3)
        axes[2].plot(
            marks,
            reach.behind_need(np.full_like(marks, speed), marks),
            "o",
            color=colour,
            ms=4,
            mfc="white",
        )
    style(axes[0], "Car ahead, staying in the lane")
    style(axes[1], "Car ahead in the lane being left")
    style(axes[2], "Car behind in the target lane")
    axes[0].set_ylabel("Smallest safe gap (m)")
    axes[0].set_ylim(-4, 130)
    axes[0].legend(
        title="Speed of the car ahead",
        frameon=False,
        fontsize=7,
        title_fontsize=7,
    )
    # Named on the lines: there is no free corner for a legend.
    for speed, x in ((35.0, 30.0), (25.0, 11.0), (15.0, 7.0)):
        y = safe_gap(
            speed,
            x,
            rules.rear_accel,
            rules.rear_brake,
            rules.ego_brake,
            rules.response,
        )
        axes[2].annotate(
            f"behind at {speed:g} m/s",
            (x, float(y)),
            xytext=(3, 4),
            textcoords="offset points",
            fontsize=7,
        )
    fig.supxlabel(
        "Lines: RSS. Markers: reachable sets. Agent keeps its speed "
        "for 0.5 s; a car ahead brakes at 8 m/s².",
        fontsize=8,
    )
    fig.savefig(ROOT / "docs" / "reach_sets.png", dpi=170)
    plt.close(fig)


def main():
    data = test_runs()
    write_summary(data)
    verdict = {
        **hypothesis(data),
        "safety": safety(),
        "allowed_share": allowed_share(),
    }
    (OUT / "hypothesis_5.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(
        json.dumps(
            {k: v for k, v in verdict.items() if k != "safety"}, indent=1
        )
    )
    plot_sets()


if __name__ == "__main__":
    main()
