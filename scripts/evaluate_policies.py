"""Drive the saved policies on development traffic; write results/learning.json.

Each policy drives 500 episodes at training density, once taking its most
likely action and once sampling as in training. Policies trained without the
shield also drive behind it.
"""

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

from highway import VecHighway  # noqa: E402
from highway.ppo import Policy, log_softmax  # noqa: E402
from highway.shield import allowed_actions  # noqa: E402

N_ENVS = 100
ROUNDS = 5  # episodes per environment
SEED = 1000  # development traffic, not used for training or final evaluation
RESULTS = ROOT / "results"


def evaluate(path, shield, sampled, n_envs=N_ENVS, rounds=ROUNDS):
    policy = Policy.load(path)
    rng = np.random.default_rng(0) if sampled else None
    env = VecHighway(n_envs, seed=SEED)
    obs = env.reset()
    rows = np.arange(n_envs)
    totals = dict.fromkeys(
        (
            "distance",
            "time",
            "close_time",
            "lane_change",
            "crash",
            "blocked",
            "decisions",
        ),
        0.0,
    )
    done = np.zeros(n_envs, np.int64)
    while (done < rounds).any():
        running = done < rounds
        mask = allowed_actions(obs) if shield else None
        action = policy.act(obs, mask, rng)
        if shield:
            # The policy's own choice was not allowed.
            free = policy.act(obs, rng=rng) if not sampled else None
            if sampled:
                p = np.exp(log_softmax(policy.actor(obs)))
                blocked = (p * ~mask).sum(1)
            else:
                blocked = ~mask[rows, free]
            totals["blocked"] += float(blocked[running].sum())
        obs, _, terminated, truncated, info = env.step(action)
        info["crash"] = info["crash"] > 0
        for name in ("distance", "time", "close_time", "lane_change", "crash"):
            totals[name] += float(info[name][running].sum())
        totals["decisions"] += float(running.sum())
        done += running & (terminated | truncated)
    km = totals["distance"] / 1000.0
    return {
        "crashes": int(totals["crash"]),
        "km": round(km, 1),
        "collisions_per_100_km": 100.0 * totals["crash"] / km,
        "mean_speed_m_s": totals["distance"] / totals["time"],
        "share_below_1_s_headway": totals["close_time"] / totals["time"],
        "lane_changes_per_km": totals["lane_change"] / km,
        "shield_share": totals["blocked"] / totals["decisions"],
    }


def run(job):
    path, shield, sampled = job
    method, seed = path.stem.rsplit("_s", 1)
    return {
        "method": method,
        "seed": int(seed),
        "shield": shield,
        "actions": "sampled" if sampled else "most likely",
        **evaluate(path, shield, sampled),
    }


def main():
    jobs = []
    for path in sorted((RESULTS / "policies").glob("*.npz")):
        trained_with = path.stem.startswith("shield")
        for shield in [True] if trained_with else [False, True]:
            jobs += [(path, shield, sampled) for sampled in (False, True)]
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    result = {"seed": SEED, "episodes": N_ENVS * ROUNDS, "results": rows}
    (RESULTS / "learning.json").write_text(json.dumps(result, indent=1) + "\n")
    summarise(rows)


def summarise(rows):
    """Print the mean over training seeds for every method and form."""
    groups = {}
    for row in rows:
        key = (row["method"], row["shield"], row["actions"])
        groups.setdefault(key, []).append(row)
    print(
        "method, shield, actions: collisions/100 km, speed, "
        "share of decisions blocked (seeds)"
    )
    for (method, shield, actions), group in sorted(groups.items()):
        mean = {
            name: np.mean([r[name] for r in group])
            for name in (
                "collisions_per_100_km",
                "mean_speed_m_s",
                "shield_share",
            )
        }
        print(
            f"{method:14s} {shield!s:5s} {actions:11s} "
            f"{mean['collisions_per_100_km']:8.2f} "
            f"{mean['mean_speed_m_s']:6.2f} {mean['shield_share']:6.3f} "
            f"({len(group)})"
        )


if __name__ == "__main__":
    main()
