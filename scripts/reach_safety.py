"""How often the reachable-set shield crashes, as in rare_events.py.

The policies of "shield in training" drive with the new shield. Plain
simulation uses the same start vectors as for the RSS shield, so the two are
compared episode by episode. With an emergency stop, splitting is run too.
Writes results/part2/reach_safety.csv and reach_safety_plans.json. Work that
is there already is not done again.
"""

import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import rare_events  # noqa: E402
from rare_events import CHUNK, KEY, OUT, SEEDS, SUMS  # noqa: E402

from highway.rare import (  # noqa: E402
    Shift,
    Splitting,
    importance,
    plan_splitting,
    splitting,
    summary,
)
from highway.reach import reach_shield  # noqa: E402

ROWS = OUT / "reach_safety.csv"
PLANS = OUT / "reach_safety_plans.json"
# The forms of rare_events.py with the default RSS shield; the number of the
# form there gives the random numbers.
FORMS = [
    number
    for number, form in enumerate(rare_events.FORMS)
    if form[1:3] == ("shield_1", 8.0)
]


class Driver(rare_events.Driver):
    def __init__(self, scene, seed):
        super().__init__(scene, "shield_1", 0.0, seed)
        self.shield = reach_shield()

    def choose(self, obs):
        return self.policy.act(obs, self.shield.allowed_actions(obs))


def pilot(job):
    """Settings of splitting for one policy with an emergency stop."""
    number, seed = job
    drive = Driver("stop", seed)
    plan, km = plan_splitting(
        drive,
        drive.dim,
        1500,
        rare_events.random_numbers(number, seed, 0),
        part=drive.part,
    )
    return job, {
        "levels": plan.levels,
        "copies": plan.copies,
        "steps": plan.steps,
        "pilot_km": km,
    }


def run(job):
    number, seed, estimator, chunk, rows, plan = job
    scene = rare_events.FORMS[number][0]
    drive = Driver(scene, seed)
    rng = rare_events.random_numbers(
        number, seed, 2 + list(CHUNK).index(estimator), chunk
    )
    if estimator == "splitting":
        settings = Splitting(plan["levels"], plan["copies"], plan["steps"])
        values, _, z, roots = splitting(
            drive, drive.dim, rows, settings, rng, drive.part
        )
        worth = np.full(len(z), 1.0 / np.prod(settings.copies))
    else:
        shift = Shift(np.zeros(drive.dim), 1.0)
        values, _, z, roots = importance(drive, rows, shift, rng)
        worth = values[roots]
    totals = [
        *summary(values),
        drive.km,
        drive.hours,
        drive.episodes,
        len(z),
        len(np.unique(roots)),
    ]
    others = drive.traffic_crashes
    types, causes, _ = drive.explain(z, worth)
    key = (scene, "shield_1", 8.0, seed, estimator, chunk)
    return key, [*totals, *types, *causes, others]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plans = json.loads(PLANS.read_text()) if PLANS.exists() else {}
    done = set()
    if ROWS.exists():
        with open(ROWS, newline="") as file:
            done = {tuple(r[k] for k in KEY) for r in csv.DictReader(file)}
    stop = next(n for n in FORMS if rare_events.FORMS[n][0] == "stop")

    with Pool(os.cpu_count()) as pool:
        todo = [(stop, s) for s in SEEDS if str(s) not in plans]
        for (_, seed), plan in pool.map(pilot, todo):
            plans[str(seed)] = plan
            PLANS.write_text(json.dumps(plans, indent=1) + "\n")
        jobs = []
        for number in FORMS:
            scene, _, _, plain, starts, _ = rare_events.FORMS[number]
            sizes = {"plain": plain}
            if scene == "stop":
                sizes["splitting"] = starts
            for estimator, rows in sizes.items():
                chunk = CHUNK[estimator]
                for seed in SEEDS:
                    for k in range(rows // chunk):
                        key = (scene, "shield_1", 8.0, seed, estimator, k)
                        if tuple(map(str, key)) not in done:
                            jobs.append(
                                (
                                    number,
                                    seed,
                                    estimator,
                                    k,
                                    chunk,
                                    plans[str(seed)],
                                )
                            )
        print(f"{len(jobs)} chunks to do, {len(done)} done", flush=True)
        new = not ROWS.exists()
        with open(ROWS, "a", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            if new:
                writer.writerow(KEY + SUMS)
            for k, (key, sums) in enumerate(pool.imap_unordered(run, jobs), 1):
                writer.writerow([*key] + [f"{x:.10g}" for x in sums])
                file.flush()
                if k % 10 == 0 or k == len(jobs):
                    print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
