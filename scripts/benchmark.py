"""Measure decisions per second on one CPU core; write results/speed.json."""

import json
import os
import platform
import sys
import time
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from highway import Action, Traffic, VecHighway  # noqa: E402

N_ENVS = 64
STEPS = 2000
REPEATS = 3
SEED = 0


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def measure(density, policy):
    """Median decisions per second, restarts and warm-up included."""
    rng = np.random.default_rng(SEED)
    env = VecHighway(N_ENVS, Traffic(density=density), seed=SEED)
    env.reset()
    if policy == "random":
        actions = rng.integers(0, env.n_actions, (STEPS, N_ENVS))
    else:
        actions = np.full((STEPS, N_ENVS), Action.KEEP)
    rates, episodes = [], 0
    for _ in range(REPEATS):
        start = time.perf_counter()
        for row in actions:
            _, _, terminated, truncated, _ = env.step(row)
            episodes += int((terminated | truncated).sum())
        rates.append(STEPS * N_ENVS / (time.perf_counter() - start))
    return {
        "density": density,
        "cars": env.traffic.cars,
        "policy": policy,
        "decisions_per_second": round(float(np.median(rates))),
        "runs": [round(rate) for rate in rates],
        "mean_episode_decisions": round(REPEATS * STEPS * N_ENVS
                                        / max(episodes, 1), 1),
    }


def main():
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    measure(15.0, "random")  # compile and warm the caches
    rows = [measure(density, policy)
            for density in (7.5, 15.0, 22.5, 30.0)
            for policy in ("keep", "random")]
    result = {
        "cpu": cpu_name(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "envs": N_ENVS,
        "steps_per_run": STEPS,
        "seed": SEED,
        "results": rows,
    }
    (ROOT / "results" / "speed.json").write_text(
        json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(row["density"], row["policy"], row["decisions_per_second"])


if __name__ == "__main__":
    main()
