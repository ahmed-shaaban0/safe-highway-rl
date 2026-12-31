"""Build paper/report.pdf from paper/report.typ and the result files.

Every number in the report is read from results/report_numbers.json, which
this script collects from the result files and the settings in the code.
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse  # noqa: E402
import run_experiments  # noqa: E402
import run_transfer  # noqa: E402
import train  # noqa: E402

from highway import physics, sim  # noqa: E402
from highway.ppo import Config  # noqa: E402
from highway.shield import RSS  # noqa: E402

RESULTS = ROOT / "results"
NUMBERS = RESULTS / "report_numbers.json"
# Short names for the rows of analyse.ROWS.
FORMS = (
    "rules",
    "rules_limited",
    "p1",
    "p3",
    "p5",
    "p10",
    "p30",
    "p100",
    "c10",
    "c2",
    "c05",
    "sh8",
    "sh6",
    "sh5",
    "sh4",
    "late1",
    "late30",
)


def rows_of(markdown):
    """The cells of a markdown table, header first."""
    lines = markdown.split("\n")
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in lines[:1] + lines[2:]
    ]


def ci(values, fmt):
    low, high = analyse.interval(analyse.draws(values))
    return f"{fmt(low)} to {fmt(high)}"


def one(x):
    return f"{x:.1f}"


def two(x):
    return f"{x:.2f}"


def result_numbers(out):
    data = analyse.per_seed(
        analyse.read(RESULTS / "experiments.csv"),
        ("condition", "method", "shield", "front_brake"),
    )
    transfer = analyse.per_seed(
        analyse.read(RESULTS / "transfer.csv"), ("method", "shield")
    )
    out["table_main"] = rows_of(analyse.main_table(data))
    out["table_conditions"] = rows_of(analyse.condition_table(data))
    out["table_transfer"] = rows_of(analyse.transfer_table(data, transfer))

    km, shares = [], []
    for name, (_, method, shield, brake) in zip(
        FORMS, analyse.ROWS, strict=True
    ):
        for condition, _ in analyse.CONDITIONS:
            if condition == "noisy" and method.startswith("rules"):
                continue
            c = analyse.cell(data, condition, method, shield, brake)
            key = f"{name}.{condition}"
            rate = c["collisions_per_100_km"]
            out[f"rate.{key}"] = analyse.number(rate.mean())
            out[f"speed.{key}"] = one(c["mean_speed_m_s"].mean())
            out[f"close.{key}"] = f"{100 * c['share_below_1_s'].mean():.0f}"
            if condition == "density_1" and shield:
                km.append(c["counts"]["distance"] / 1000)
                shares.append(100 * c["shield_share"].mean())
        if (method, str(shield)) in transfer and brake in (0, 8):
            there = transfer[(method, str(shield))]
            out[f"hw.rate.{name}"] = analyse.number(
                there["collisions_per_100_km"].mean()
            )
            out[f"hw.speed.{name}"] = one(there["mean_speed_m_s"].mean())
            out[f"hw.crashes.{name}"] = f"{there['counts']['crashes']:.0f}"
            out[f"hw.km.{name}"] = f"{there['counts']['distance'] / 1000:.0f}"
    out["km_min"] = f"{min(km):,.0f}"
    out["km_max"] = f"{max(km):,.0f}"
    # Rule of three: 95 % upper bound on a rate after no event.
    out["zero_bound"] = two(300 / min(km))
    out["shield_share_low"] = f"{min(shares):.0f}"
    out["shield_share_high"] = f"{max(shares):.0f}"

    noisy = [
        r
        for r in analyse.read(RESULTS / "experiments.csv")
        if r["condition"] == "noisy" and r["shield"] == "1"
    ]
    crashes = sum(float(r["crashes"]) for r in noisy)
    # The report says that all of them happened during a lane change.
    assert crashes == sum(float(r["lane_change_crash"]) for r in noisy)
    out["noisy_shield.crashes"] = f"{crashes:.0f}"


def hypothesis_numbers(out):
    h = json.loads((RESULTS / "hypotheses.json").read_text())
    for name in h:
        out[f"{name}.verdict"] = h[name]["verdict"]
    # The texts name these two; stop if the rule ever selects others.
    assert set(h["H1"]["compared"]) == {"penalty_30", "penalty_100"}
    for name, key in (
        ("penalty_100", "H1.faster"),
        ("penalty_30", "H1.faster_30"),
    ):
        d = h["H1"]["compared"][name]["speed_shield_minus_penalty"]
        out[key] = two(-d["difference"])
        out[f"{key}_ci"] = (
            f"{two(-d['interval'][1])} to {two(-d['interval'][0])}"
        )
    increases = h["H2"]["increase_minus_shield"]
    out["H2.total"] = str(len(increases))
    out["H2.above"] = str(sum(r["interval"][0] > 0 for r in increases.values()))
    weak = increases["lagrangian_05 to density_1.5"]
    out["H2.weak"] = one(weak["difference"])
    out["H2.weak_ci"] = " to ".join(one(x) for x in weak["interval"])
    d = h["H3"]["speed"]
    out["H3.slower"] = two(-d["difference"])
    out["H3.slower_ci"] = (
        f"{two(-d['interval'][1])} to {two(-d['interval'][0])}"
    )


def setting_numbers(out):
    traffic, rss, config = sim.Traffic(), RSS(), Config()
    aggressive = sim.AGGRESSIVE

    def span(pair):
        return f"{pair[0]:g} to {pair[1]:g}"

    episodes = (
        len(run_experiments.SEEDS)
        * run_experiments.N_ENVS
        * run_experiments.ROUNDS
    )
    noisy = run_experiments.CONDITIONS["noisy"]
    out.update(
        {
            "lanes": f"{traffic.lanes}",
            "length_km": f"{traffic.length / 1000:g}",
            "density": f"{traffic.density:g}",
            "cars": f"{traffic.cars}",
            "physics_hz": f"{1 / physics.DT:g}",
            "decision_hz": f"{1 / (physics.DT * physics.SUBSTEPS):g}",
            "change_s": f"{physics.CHANGE_STEPS * physics.DT:g}",
            "v_max": f"{physics.V_MAX:g}",
            "slower": f"{-physics.ACTION_ACCEL[sim.Action.SLOWER]:g}",
            "faster": f"{physics.ACTION_ACCEL[sim.Action.FASTER]:g}",
            "hard_brake": f"{physics.HARD_BRAKE:g}",
            "close_s": f"{physics.CLOSE_HEADWAY:g}",
            "view": f"{sim.VIEW:g}",
            "obs": f"{sim.VecHighway().obs_size}",
            "episode_s": "60",
            "warmup_s": "10",
            "change_cost": "0.05",
            "full_speed_second": f"{1 / (physics.DT * physics.SUBSTEPS):g}",
            "drivers.speed": span(traffic.desired_speed),
            "drivers.headway": span(traffic.headway),
            "drivers.accel": f"{traffic.accel[0]:g}",
            "drivers.brake": f"{traffic.brake[0]:g}",
            "drivers.polite": span(traffic.politeness),
            "aggressive.headway": span(aggressive.headway),
            "aggressive.accel": span(aggressive.accel),
            "aggressive.brake": span(aggressive.brake),
            "noise.gap": f"{noisy['gap_noise']:g}",
            "noise.speed": f"{noisy['speed_noise']:g}",
            "rss.response": f"{rss.response:g}",
            "rss.ego_brake": f"{rss.ego_brake:g}",
            "rss.front_brake": f"{rss.front_brake:g}",
            "rss.rear_brake": f"{rss.rear_brake:g}",
            "rss.rear_accel": f"{rss.rear_accel:g}",
            "rss.min_gap": f"{rss.min_gap:g}",
            "front_brakes": ", ".join(
                f"{b:g}" for b in run_experiments.FRONT_BRAKES
            ),
            "hidden": f"{config.hidden}",
            "gamma": f"{config.gamma:g}",
            "lam": f"{config.lam:g}",
            "clip": f"{config.clip:g}",
            "entropy": f"{config.entropy:g}",
            "lr": f"{config.lr:g}",
            "epochs": f"{config.epochs}",
            "minibatch": f"{config.minibatch}",
            "batch": f"{config.n_steps * train.N_ENVS}",
            "steps_million": f"{train.STEPS / 1e6:g}",
            "driving_hours": f"{train.STEPS * 0.5 / 3600:.0f}",
            "seeds": f"{len(train.SEEDS)}",
            "penalties": "1, 3, 5, 10, 30 and 100",
            "targets": "0.5, 2 and 10",
            "episodes": f"{episodes:,}",
            "test_seed": f"{run_experiments.SEED}",
            "hw_episodes": f"{len(run_transfer.SEEDS) * run_transfer.EPISODES}",
            "resamples": f"{analyse.RESAMPLES:,}",
            "level": "95",
            "densities": "0.5, 1, 1.5 and 2",
        }
    )
    tuned = json.loads((RESULTS / "rules_tuning.json").read_text())
    for name in ("rules", "rules_limited"):
        for key, value in tuned[name]["chosen"].items():
            out[f"{name}.{key}"] = f"{value:g}"
    seconds = [
        json.loads(p.read_text())["seconds"]
        for p in (RESULTS / "curves").glob("*.json")
    ]
    out["runs"] = f"{len(seconds)}"
    out["train_hours"] = one(sum(seconds) / 4 / 3600)
    with open(RESULTS / "experiments.csv", newline="") as file:
        out["test_runs"] = f"{len(list(csv.DictReader(file)))}"


def numbers():
    out = {}
    setting_numbers(out)
    result_numbers(out)
    hypothesis_numbers(out)
    return out


def main():
    import pypdfium2
    import typst

    NUMBERS.write_text(
        json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n"
    )
    pdf = ROOT / "paper" / "report.pdf"
    typst.compile(
        str(ROOT / "paper" / "report.typ"), output=str(pdf), root=str(ROOT)
    )
    print(len(pypdfium2.PdfDocument(pdf)), "pages")


if __name__ == "__main__":
    main()
