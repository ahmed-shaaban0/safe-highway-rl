"""The reachable-set shield on the test traffic of the first part.

Writes one row of totals per run to results/part2/reach.csv. The episodes are
those of run_experiments.py, whose rows with the RSS shield are not computed
again. Rows that are there already are skipped, so an interrupted job resumes.
"""

import csv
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
from run_experiments import (  # noqa: E402
    CONDITIONS,
    FRONT_BRAKES,
    N_ENVS,
    RESULTS,
    SEED,
    SEEDS,
    TOTALS,
    drive,
)

from highway import VecHighway  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.reach import Exact, reach_shield  # noqa: E402
from highway.shield import RSS, allowed_actions  # noqa: E402

OUT = RESULTS / "part2" / "reach.csv"
KEY = ("condition", "method", "shield", "front_brake", "seed")
METHODS = ("shield_1", "penalty_1", "penalty_30", "penalty_100")
# RSS without its smallest gap, the reachable sets without and with it.
SHIELDS = ("rss_0m", "reach", "reach_1m")
# "exact" has the same sets without a grid. It was added after the first
# results, for the policies of "shield in training" only.


def mask_function(shield, front_brake):
    if shield == "exact":
        return Exact(RSS(front_brake=front_brake)).allowed_actions
    if shield == "rss_0m":
        rss = RSS(front_brake=front_brake, min_gap=0.0)
        return lambda obs: allowed_actions(obs, rss=rss)
    margin = {"reach": 0.0, "reach_1m": 1.0}[shield]
    return reach_shield(front_brake, margin).allowed_actions


def run(job):
    condition, method, shield, front_brake, seed = job
    policy = Policy.load(RESULTS / "policies" / f"{method}_s{seed}.npz")
    allowed = mask_function(shield, front_brake)

    def choose(obs):
        mask = allowed(obs)
        free = policy.act(obs)
        return policy.act(obs, mask), ~mask[np.arange(len(obs)), free]

    env = VecHighway(
        N_ENVS, seed=SEED, first_env=seed * N_ENVS, **CONDITIONS[condition]
    )
    return job, drive(env, choose, False)


def all_jobs():
    forms = [(m, s, 8.0) for m in METHODS for s in SHIELDS]
    forms += [("shield_1", "reach", brake) for brake in FRONT_BRAKES]
    jobs = [
        (c, *form, seed) for c in CONDITIONS for form in forms for seed in SEEDS
    ]
    return jobs + [
        (c, "shield_1", "exact", 8.0, seed)
        for c in CONDITIONS
        for seed in SEEDS
    ]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as file:
            done = {tuple(row[k] for k in KEY) for row in csv.DictReader(file)}
    jobs = [j for j in all_jobs() if tuple(str(x) for x in j) not in done]
    print(f"{len(jobs)} runs to do, {len(done)} done", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as file, Pool(os.cpu_count()) as pool:
        writer = csv.writer(file, lineterminator="\n")
        if new:
            writer.writerow(KEY + TOTALS)
        # In the order of the jobs, so that the file is the same every time.
        for k, (job, totals) in enumerate(pool.imap(run, jobs), start=1):
            writer.writerow([*job] + [f"{totals[n]:.8g}" for n in TOTALS])
            file.flush()
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
