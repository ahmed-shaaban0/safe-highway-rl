"""Compute random rows of the result files again and compare them.

Every row is computed in a fresh process, so a setting that one run leaves
behind for the next shows up as a difference. Usage:

    python scripts/repeat_rows.py [rows per file] [seed]
"""

import csv
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import rare_events  # noqa: E402
import reach_experiments  # noqa: E402
import reach_safety  # noqa: E402
import run_experiments  # noqa: E402


def read(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def repeat_experiment(row):
    job = (
        row["condition"],
        row["method"],
        int(row["shield"]),
        float(row["front_brake"]),
        int(row["seed"]),
    )
    _, totals = run_experiments.run(job)
    return {name: f"{totals[name]:.8g}" for name in run_experiments.TOTALS}


def repeat_reach(row):
    job = (
        row["condition"],
        row["method"],
        row["shield"],
        float(row["front_brake"]),
        int(row["seed"]),
    )
    _, totals = reach_experiments.run(job)
    return {name: f"{totals[name]:.8g}" for name in reach_experiments.TOTALS}


def repeat_safety(row):
    number = next(
        n for n in reach_safety.FORMS if rare_events.FORMS[n][0] == row["scene"]
    )
    plans = json.loads(reach_safety.PLANS.read_text())
    _, sums = reach_safety.run(
        (
            number,
            int(row["seed"]),
            row["estimator"],
            int(row["chunk"]),
            int(row["rows"]),
            plans[row["seed"]],
        )
    )
    return {k: f"{x:.10g}" for k, x in zip(rare_events.SUMS, sums, strict=True)}


def repeat_rare(row):
    form = (row["scene"], row["method"], float(row["front_brake"]))
    number = [f[:3] for f in rare_events.FORMS].index(form)
    plans = json.loads((rare_events.OUT / "rare_plans.json").read_text())
    name = f"{form[0]}|{form[1]}|{form[2]:g}|{row['seed']}"
    _, sums, _ = rare_events.run(
        (
            number,
            int(row["seed"]),
            row["estimator"],
            int(row["chunk"]),
            int(row["rows"]),
            plans.get(name),
        )
    )
    return {k: f"{x:.10g}" for k, x in zip(rare_events.SUMS, sums, strict=True)}


FILES = {
    "experiments.csv": repeat_experiment,
    "part2/rare_events.csv": repeat_rare,
    "part2/reach.csv": repeat_reach,
    "part2/reach_safety.csv": repeat_safety,
}


def check(job):
    name, row = job
    again = FILES[name](row)
    wrong = {k: (row[k], v) for k, v in again.items() if row[k] != v}
    label = " ".join(list(row.values())[:6])
    return f"{name}: {label}: " + (f"differs {wrong}" if wrong else "same")


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    jobs = []
    for name in FILES:
        rows = read(ROOT / "results" / name)
        jobs += [
            (name, rows[k])
            for k in rng.choice(len(rows), min(count, len(rows)), False)
        ]
    with get_context("spawn").Pool(4, maxtasksperchild=1) as pool:
        wrong = False
        for line in pool.imap(check, jobs, chunksize=1):
            print(line, flush=True)
            wrong |= "differs" in line
    sys.exit(wrong)


if __name__ == "__main__":
    main()
