"""The policies trained on the ring road, driving in highway-env.

No retraining. Writes one row per episode to results/transfer.csv; episodes
that are there already are not run again.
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

from highway.ppo import Policy  # noqa: E402
from highway.shield import allowed_actions  # noqa: E402
from highway.sim import AGENT_DRIVER  # noqa: E402
from highway.transfer import HighwayEnvRoad  # noqa: E402

SEED = 3000  # traffic seeds of the transfer test
EPISODES = 40  # per training seed, 200 per method
SEEDS = range(5)
RESULTS = ROOT / "results"
OUT = RESULTS / "transfer.csv"
# Method and whether the shield is on. The settings with few collisions on
# development traffic, and penalty 1 behind the shield for hypothesis 3.
FORMS = [("rules", 0), ("penalty_10", 0), ("penalty_30", 0),
         ("penalty_100", 0), ("lagrangian_2", 0), ("lagrangian_05", 0),
         ("shield_1", 1), ("penalty_1", 1), ("penalty_30", 1)]
KEY = ("method", "shield", "seed", "episode")
FIELDS = ("crashes", "distance", "time", "close_time", "lane_change",
          "blocked", "decisions", "traffic_crashes")


def run(job):
    method, shield, seed, episode = job
    rules = method == "rules"
    if rules:
        tuned = json.loads((RESULTS / "rules_tuning.json").read_text())
        AGENT_DRIVER["headway"] = tuned["chosen"]["headway"]
    else:
        policy = Policy.load(RESULTS / "policies" / f"{method}_s{seed}.npz")
    # The same traffic for every method.
    road = HighwayEnvRoad((SEED, seed, episode), rules=rules)
    if rules:
        # highway-env's own IDM and MOBIL drive the agent, at its top speed.
        road.agent.TIME_WANTED = AGENT_DRIVER["headway"]
    totals = dict.fromkeys(FIELDS, 0.0)
    done = False
    while not done:
        action = 1
        if not rules:
            obs = road.observe()[None]
            mask = None
            if shield:
                mask = allowed_actions(obs)
                totals["blocked"] += float(not mask[0, policy.act(obs)[0]])
            action = int(policy.act(obs, mask)[0])
        info = road.step(action)
        done = info["done"]
        totals["crashes"] += info["crash"]
        for name in ("distance", "time", "close_time", "lane_change"):
            totals[name] += info[name]
        totals["decisions"] += 1
    totals["traffic_crashes"] = road.traffic_crashes()
    return job, totals


def main():
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as file:
            done = {tuple(row[k] for k in KEY) for row in csv.DictReader(file)}
    # One episode of every method and seed before the next, so that a job
    # that stops early is still balanced.
    jobs = [(*form, seed, episode) for episode in range(EPISODES)
            for seed in SEEDS for form in FORMS]
    jobs = [j for j in jobs if tuple(str(x) for x in j) not in done]
    print(f"{len(jobs)} episodes to do, {len(done)} done", flush=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as file, Pool(os.cpu_count()) as pool:
        writer = csv.writer(file, lineterminator="\n")
        if new:
            writer.writerow(KEY + FIELDS)
        for k, (job, totals) in enumerate(pool.imap(run, jobs), start=1):
            writer.writerow([*job] + [f"{totals[n]:.8g}" for n in FIELDS])
            file.flush()
            if k % 90 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
