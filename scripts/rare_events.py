"""Collision probabilities by plain simulation and by two rare-event methods.

Writes one row of sums per chunk to results/part2/rare_events.csv, the
settings found in the pilot runs to rare_plans.json and one start vector per
kind of crash to rare_examples.npz. Work that is there already is not done
again. `python scripts/rare_events.py 0.02` makes a short trial in
results/cache.

Every policy (training seed) has its own pilot run. Pilot runs, plain runs and
the two estimators use random numbers of their own.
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

import numpy as np  # noqa: E402

from highway import Traffic  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.rare import (  # noqa: E402
    Shift,
    Splitting,
    fit_shift,
    importance,
    plan_splitting,
    splitting,
    summary,
)
from highway.scenario import (  # noqa: E402
    ScenarioRoad,
    crash_causes,
    record,
    run_episodes,
)
from highway.shield import RSS, allowed_actions  # noqa: E402
from highway.sim import AGGRESSIVE  # noqa: E402

SEED = 3000  # used for nothing else
SEEDS = range(5)
BATCH = 100
OUT = ROOT / "results" / "part2"

SCENES = {
    "training": (Traffic(), False),
    "dense": (Traffic(density=30.0), False),
    "aggressive": (AGGRESSIVE, False),
    "stop": (Traffic(), True),  # one emergency stop per episode
}
# Scene, method, assumed front braking of the shield (0: no shield), and rows
# per policy: plain episodes, starting rows of splitting, rows of importance
# sampling.
FORMS = [
    ("training", "penalty_10", 0.0, 20_000, 6_000, 10_000),
    ("training", "penalty_30", 0.0, 20_000, 6_000, 10_000),
    ("training", "penalty_100", 0.0, 20_000, 6_000, 10_000),
    ("training", "shield_1", 8.0, 40_000, 5_000, 10_000),
    ("dense", "shield_1", 8.0, 20_000, 0, 0),
    ("aggressive", "shield_1", 8.0, 20_000, 0, 0),
    ("stop", "penalty_100", 0.0, 10_000, 5_000, 10_000),
    ("stop", "shield_1", 4.0, 10_000, 5_000, 10_000),
    ("stop", "shield_1", 7.0, 60_000, 10_000, 10_000),
    ("stop", "shield_1", 8.0, 100_000, 40_000, 10_000),
]
CHUNK = {"plain": 10_000, "splitting": 2_500, "importance": 10_000}
CAUSES = ("agent moved in", "other moved in", "both moved in", "same lane")
KEY = ("scene", "method", "front_brake", "seed", "estimator", "chunk")
SUMS = (
    "rows",
    "total",
    "squares",
    "largest",
    "km",
    "hours",
    "episodes",
    "crashes",
    "roots",
    "rear_end",
    "hit_from_behind",
    "lane_change_crash",
    *(c.replace(" ", "_") for c in CAUSES),
    "traffic_crashes",
)


class Driver:
    """Scores start vectors for one policy and counts what it drives."""

    def __init__(self, scene, method, front_brake, seed):
        self.traffic, self.stop = SCENES[scene]
        self.policy = Policy.load(
            ROOT / "results" / "policies" / f"{method}_s{seed}.npz"
        )
        self.rss = RSS(front_brake=front_brake) if front_brake else None
        road = ScenarioRoad(1, self.traffic)
        self.dim = road.dim
        self.part = road.stop_part if self.stop else None
        self.km = self.hours = self.traffic_crashes = 0.0
        self.episodes = 0

    def choose(self, obs):
        mask = allowed_actions(obs, rss=self.rss) if self.rss else None
        return self.policy.act(obs, mask)

    def __call__(self, z):
        margin, km = np.empty(len(z)), np.empty(len(z))
        for k in range(0, len(z), BATCH):
            here = slice(k, k + BATCH)
            out = run_episodes(z[here], self.choose, self.traffic, self.stop)
            margin[here], km[here] = out["margin"], out["distance"] / 1000.0
            self.hours += float(out["time"].sum()) / 3600.0
            self.traffic_crashes += float(out["others"].sum())
        self.km += float(km.sum())
        self.episodes += len(z)
        return margin, km

    def explain(self, z, worth):
        """Worth per crash type and cause, and the earliest crash of each."""
        types, causes, examples = np.zeros(4), dict.fromkeys(CAUSES, 0.0), {}
        # Chains repeat states; each different crash is driven again once.
        z, where = np.unique(z, axis=0, return_inverse=True)
        worth = np.bincount(where.ravel(), worth, len(z))
        for k in range(0, len(z), BATCH):
            rows = z[k : k + BATCH]
            out, states = record(rows, self.choose, self.traffic, self.stop)
            _, _, found = crash_causes(states, self.traffic.length)
            types += np.bincount(out["cause"], worth[k : k + BATCH], 4)
            for e, cause in enumerate(found):
                causes[cause] += worth[k + e]
                best = examples.get(cause)
                if best is None or out["time"][e] < best[0]:
                    examples[cause] = float(out["time"][e]), rows[e]
        return types[1:], list(causes.values()), examples


def random_numbers(form, seed, use, chunk=0):
    return np.random.default_rng((SEED, form, seed, use, chunk))


def pilot(job):
    """Settings of both estimators for one policy, as plain numbers."""
    number, seed, quick = job
    scene, method, brake, *_ = FORMS[number]
    n = 200 if quick else 1500
    drive = Driver(scene, method, brake, seed)
    plan, km = plan_splitting(
        drive, drive.dim, n, random_numbers(number, seed, 0), part=drive.part
    )
    shift, shift_km = fit_shift(
        drive, drive.dim, n, random_numbers(number, seed, 1)
    )
    used = np.flatnonzero(shift.mean)
    return job, {
        "levels": plan.levels,
        "copies": plan.copies,
        "steps": plan.steps,
        "pilot_km": km,
        "shift_km": shift_km,
        "keep": shift.keep,
        "shift": {int(k): float(shift.mean[k]) for k in used},
    }


def run(job):
    number, seed, estimator, chunk, rows, plan = job
    scene, method, brake, *_ = FORMS[number]
    drive = Driver(scene, method, brake, seed)
    rng = random_numbers(number, seed, 2 + list(CHUNK).index(estimator), chunk)
    if estimator == "splitting":
        settings = Splitting(plan["levels"], plan["copies"], plan["steps"])
        values, _, z, roots = splitting(
            drive, drive.dim, rows, settings, rng, drive.part
        )
        worth = np.full(len(z), 1.0 / np.prod(settings.copies))
    else:
        # Plain simulation is sampling without any shift.
        mean, keep = np.zeros(drive.dim), 1.0
        if estimator == "importance":
            keep = plan["keep"]
            for k, value in plan["shift"].items():
                mean[int(k)] = value
        values, _, z, roots = importance(drive, rows, Shift(mean, keep), rng)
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
    types, causes, examples = drive.explain(z, worth)
    key = (scene, method, brake, seed, estimator, chunk)
    return key, [*totals, *types, *causes, others], examples


def keep_examples(path, stored, scene, method, brake, seed, examples):
    """Keep the crash with the earliest impact of each kind."""
    for cause, (time, z) in examples.items():
        name = f"{scene}|{method}|{brake:g}|{cause}"
        if name not in stored or time < stored[name][0]:
            stored[name] = np.concatenate([[time, seed], z])
    np.savez_compressed(path, **stored)


def main():
    quick = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    out = ROOT / "results" / "cache" if quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    plans_path, rows_path = out / "rare_plans.json", out / "rare_events.csv"
    plans = json.loads(plans_path.read_text()) if plans_path.exists() else {}

    def name(number, seed):
        scene, method, brake, *_ = FORMS[number]
        return f"{scene}|{method}|{brake:g}|{seed}"

    done = set()
    if rows_path.exists():
        with open(rows_path, newline="") as file:
            done = {tuple(r[k] for k in KEY) for r in csv.DictReader(file)}
    examples_path = out / "rare_examples.npz"
    stored = {}
    if examples_path.exists():
        with np.load(examples_path) as file:
            stored = dict(file)

    with Pool(os.cpu_count()) as pool:
        todo = [
            (f, s, bool(quick))
            for f, form in enumerate(FORMS)
            for s in SEEDS
            if form[4] and name(f, s) not in plans
        ]
        for (number, seed, _), plan in pool.imap_unordered(pilot, todo):
            plans[name(number, seed)] = plan
            plans_path.write_text(json.dumps(plans, indent=1) + "\n")
            print("pilot", name(number, seed), flush=True)

        jobs = []
        for number, form in enumerate(FORMS):
            sizes = zip(CHUNK.items(), form[3:], strict=True)
            for (estimator, chunk), rows in sizes:
                if quick and rows:
                    rows = chunk = max(200, int(rows * quick))
                for seed in SEEDS:
                    for k in range(rows // chunk):
                        key = (*form[:3], seed, estimator, k)
                        if tuple(map(str, key)) not in done:
                            jobs.append(
                                (
                                    number,
                                    seed,
                                    estimator,
                                    k,
                                    chunk,
                                    plans.get(name(number, seed)),
                                )
                            )
        print(f"{len(jobs)} chunks to do, {len(done)} done", flush=True)
        new = not rows_path.exists()
        with open(rows_path, "a", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            if new:
                writer.writerow(KEY + SUMS)
            for k, (key, sums, examples) in enumerate(
                pool.imap_unordered(run, jobs), start=1
            ):
                writer.writerow([*key] + [f"{x:.10g}" for x in sums])
                file.flush()
                keep_examples(examples_path, stored, *key[:4], examples)
                if k % 20 == 0 or k == len(jobs):
                    print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
