"""Every method in every traffic condition on test traffic.

Writes one row of totals per run to results/experiments.csv. Rows that are
there already are not run again, so an interrupted job resumes.

A run is one trained policy (one training seed) in one condition: 400
episodes, so five seeds give 2,000 per method and condition. The traffic of
a seed and the place where the agent starts are the same for every method.
The policies take their most likely action.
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

from highway import Traffic, VecHighway  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.shield import RSS, allowed_actions  # noqa: E402
from highway.sim import AGGRESSIVE  # noqa: E402

SEED = 2000  # test traffic, used for nothing else
N_ENVS = 100
ROUNDS = 4  # episodes per environment
SEEDS = range(5)
RESULTS = ROOT / "results"
OUT = RESULTS / "experiments.csv"

CONDITIONS = {
    "density_0.5": {"traffic": Traffic(density=7.5)},
    "density_1": {"traffic": Traffic()},
    "density_1.5": {"traffic": Traffic(density=22.5)},
    "density_2": {"traffic": Traffic(density=30.0)},
    "aggressive": {"traffic": AGGRESSIVE},
    "noisy": {"traffic": Traffic(), "gap_noise": 2.0, "speed_noise": 1.0},
}
# Braking the shield assumes for a car ahead, m/s^2. 8 is the setting of the
# shield in training; lower values make it less cautious.
FRONT_BRAKES = (6.0, 5.0, 4.0)

KEY = ("condition", "method", "shield", "front_brake", "seed")
TOTALS = (
    "episodes",
    "crashes",
    "rear_end",
    "hit_from_behind",
    "lane_change_crash",
    "distance",
    "time",
    "close_time",
    "lane_change",
    "blocked",
    "decisions",
    "traffic_crashes",
)


def drive(env, choose, rules):
    """Run ROUNDS episodes in every environment and add up what happened."""
    obs = env.reset()
    totals = dict.fromkeys(TOTALS, 0.0)
    done = np.zeros(env.n_envs, np.int64)
    while (done < ROUNDS).any():
        running = done < ROUNDS
        if rules:
            obs, _, terminated, truncated, info = env.step_rules()
        else:
            action, blocked = choose(obs)
            totals["blocked"] += float(blocked[running].sum())
            obs, _, terminated, truncated, info = env.step(action)
        cause = info["crash"][running]
        totals["crashes"] += float((cause > 0).sum())
        for code, name in enumerate(
            ("rear_end", "hit_from_behind", "lane_change_crash"), start=1
        ):
            totals[name] += float((cause == code).sum())
        for name in (
            "distance",
            "time",
            "close_time",
            "lane_change",
            "traffic_crashes",
        ):
            totals[name] += float(info[name][running].sum())
        totals["decisions"] += float(running.sum())
        done += running & (terminated | truncated)
    totals["episodes"] = float(done.sum())
    return totals


def policy_choice(path, shield, front_brake):
    policy = Policy.load(path)
    rss = RSS(front_brake=front_brake) if shield else None

    def choose(obs):
        if not shield:
            return policy.act(obs), np.zeros(len(obs))
        mask = allowed_actions(obs, rss=rss)
        free = policy.act(obs)
        # The shield steps in when the policy's own choice is not allowed.
        return policy.act(obs, mask), ~mask[np.arange(len(obs)), free]

    return choose


def run(job):
    condition, method, shield, front_brake, seed = job
    rules = {}
    if method.startswith("rules"):
        tuned = json.loads((RESULTS / "rules_tuning.json").read_text())[method]
        rules = {
            "rule_brake": tuned["max_braking_m_s2"],
            "rule_driver": {
                "headway": tuned["chosen"]["headway"],
                "polite": tuned["chosen"]["politeness"],
            },
        }
    env = VecHighway(
        N_ENVS,
        seed=SEED,
        first_env=seed * N_ENVS,
        **CONDITIONS[condition],
        **rules,
    )
    if rules:
        totals = drive(env, None, True)
    else:
        path = RESULTS / "policies" / f"{method}_s{seed}.npz"
        totals = drive(env, policy_choice(path, shield, front_brake), False)
    return job, totals


def all_jobs():
    methods = sorted(
        {
            p.stem.rsplit("_s", 1)[0]
            for p in (RESULTS / "policies").glob("*.npz")
        }
    )
    forms = [("rules", 0, 0.0), ("rules_limited", 0, 0.0)]
    for method in methods:
        if method.startswith("shield"):
            forms += [(method, 1, brake) for brake in (8.0, *FRONT_BRAKES)]
        else:
            forms += [(method, 0, 0.0), (method, 1, 8.0)]
    # The rule-based drivers read the true state, so noise cannot reach them.
    return [
        (c, *form, seed)
        for c in CONDITIONS
        for form in forms
        for seed in SEEDS
        if not (c == "noisy" and form[0].startswith("rules"))
    ]


def main():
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
        for k, (job, totals) in enumerate(
            pool.imap_unordered(run, jobs, chunksize=1), start=1
        ):
            writer.writerow([*job] + [f"{totals[n]:.8g}" for n in TOTALS])
            file.flush()
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
