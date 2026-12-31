"""Train the learned drivers at training density.

    python scripts/train.py                      # every method and seed
    python scripts/train.py penalty_3 --seeds 0  # one run

Policies go to results/policies/, learning curves to results/curves/. A run
that already has its policy is skipped; an interrupted one resumes from
results/cache/.
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# One thread per process; the runs are what goes in parallel.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from highway import VecHighway  # noqa: E402
from highway.ppo import PPO, Config, Policy  # noqa: E402
from highway.shield import allowed_actions  # noqa: E402

N_ENVS = 64
STEPS = 6_000_000  # decisions per run
SEEDS = range(5)
RESULTS = ROOT / "results"

# Collisions per 100 km the constraint asks for, turned into crashes per
# decision with the speed below.
TYPICAL_SPEED = 25.0  # m/s

METHODS = {f"penalty_{p}": {"crash_penalty": p} for p in (1, 3, 5, 10, 30, 100)}
METHODS |= {f"lagrangian_{t}": {"target_per_100_km": t} for t in (2, 10)}
METHODS["lagrangian_05"] = {"target_per_100_km": 0.5}
METHODS["shield_1"] = {"crash_penalty": 1, "shield": True}

FIELDS = (
    "decisions",
    "collisions_per_100_km",
    "mean_speed_m_s",
    "lane_changes_per_km",
    "shield_share",
    "multiplier",
)


def cost_limit(per_100_km):
    """Crashes per decision that give this rate at the typical speed."""
    return per_100_km * TYPICAL_SPEED * 0.5 / 100_000.0


def run(name, seed, steps=STEPS):
    spec = METHODS[name]
    policy_path = RESULTS / "policies" / f"{name}_s{seed}.npz"
    curve_path = RESULTS / "curves" / f"{name}_s{seed}.csv"
    state_path = RESULTS / "cache" / f"{name}_s{seed}.pkl"
    if policy_path.exists():
        return f"{name} seed {seed}: already trained"
    for path in (policy_path, curve_path, state_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    target = spec.get("target_per_100_km")
    config = Config(
        continuing=True,
        cost_limit=None if target is None else cost_limit(target),
    )
    # The constraint takes the place of the penalty.
    penalty = spec.get("crash_penalty", 0.0)
    mask_fn = allowed_actions if spec.get("shield") else None
    updates = steps // (N_ENVS * config.n_steps)

    if state_path.exists():
        agent, rows = pickle.loads(state_path.read_bytes())
        agent.obs = None
    else:
        agent = PPO(17, 5, config, seed=seed)
        rows = []
    # Every update stands on its own traffic after a restart.
    env = VecHighway(
        N_ENVS, seed=seed, crash_penalty=penalty, first_env=len(rows) * N_ENVS
    )
    start = time.time()
    for k in range(len(rows), updates):
        data, stats = agent.collect(env, mask_fn)
        agent.update(data, k / updates)
        km = stats["distance"] / 1000.0
        decisions = data["reward"].size
        rows.append(
            (
                (k + 1) * decisions,
                100.0 * stats["crashes"] / km,
                stats["distance"] / (0.5 * decisions),
                stats["lane_changes"] / km,
                stats["intervened"] / decisions,
                agent.multiplier if target is not None else penalty,
            )
        )
        if (k + 1) % 25 == 0 or k + 1 == updates:
            state_path.write_bytes(pickle.dumps((agent, rows)))
            write_curve(curve_path, rows)
            recent = rows[-10:]
            print(
                f"{name} s{seed} {k + 1}/{updates}",
                " ".join(
                    f"{sum(r[i] for r in recent) / len(recent):.2f}"
                    for i in range(1, 6)
                ),
                f"{time.time() - start:.0f}s",
                flush=True,
            )

    Policy(agent.actor).save(policy_path)
    settings = {
        "method": name,
        "seed": seed,
        "decisions": rows[-1][0],
        "n_envs": N_ENVS,
        **spec,
        **vars(config),
        "seconds": round(time.time() - start),
    }
    curve_path.with_suffix(".json").write_text(
        json.dumps(settings, indent=2) + "\n"
    )
    state_path.unlink()
    return f"{name} seed {seed}: done in {time.time() - start:.0f} s"


def write_curve(path, rows):
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for row in rows:
            writer.writerow([row[0]] + [f"{x:.5g}" for x in row[1:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", default=list(METHODS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    # All methods of one seed first, so partial results can be compared.
    runs = [(m, s, args.steps) for s in args.seeds for m in args.methods]
    with Pool(args.jobs) as pool:
        for message in pool.imap_unordered(run_one, runs):
            print(message, flush=True)


def run_one(job):
    return run(*job)


if __name__ == "__main__":
    main()
