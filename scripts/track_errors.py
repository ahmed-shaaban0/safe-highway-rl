"""Errors of the raw and the tracked observations on development traffic.

The policies of "shield in training" drive with the shield on the raw noisy
observations. A second simulator without noise gets the same actions and so
gives the true values of the same states. The model's acceleration noise is
chosen on one traffic seed and reported on another. Writes
results/part2/track_errors.csv (about half a minute).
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

import numpy as np  # noqa: E402

from highway import VecHighway  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.shield import allowed_actions  # noqa: E402
from highway.sim import SPEED_SCALE, VIEW  # noqa: E402
from highway.track import Tracker  # noqa: E402

GAP_NOISE, SPEED_NOISE = 2.0, 1.0  # the "noisy" condition of the first part
N_ENVS, DECISIONS = 50, 600  # five episodes of 60 s per environment
CHOICE_SEED, REPORT_SEED = 1000, 4000  # development traffic
ACCEL_NOISE = (0.25, 0.5, 1.0, 2.0, 4.0)
FIRST = 5  # first neighbour value in the observation


def run(job):
    path, seed, accel_noise = job
    policy = Policy.load(path)
    noisy = VecHighway(
        N_ENVS, seed=seed, gap_noise=GAP_NOISE, speed_noise=SPEED_NOISE
    )
    clean = VecHighway(N_ENVS, seed=seed)
    tracker = Tracker(GAP_NOISE, SPEED_NOISE, accel_noise)
    obs, truth = noisy.reset(), clean.reset()
    errors = {"raw": [], "tracked": []}
    for _ in range(DECISIONS):
        tracked = tracker.update(obs)
        seen = truth[:, FIRST::2] < 1.0
        for name, values in (("raw", obs), ("tracked", tracked)):
            gap = (values[:, FIRST::2] - truth[:, FIRST::2]) * VIEW
            rel = values[:, FIRST + 1 :: 2] - truth[:, FIRST + 1 :: 2]
            # Even slots are ahead, odd ones behind. The sign of the speed error
            # is turned so that positive always means "looks safer than it is".
            ahead = np.tile([1.0, -1.0], gap.shape[1] // 2)
            errors[name].append(
                np.stack([gap[seen], (rel * SPEED_SCALE * ahead)[seen]], 1)
            )
        action = policy.act(obs, allowed_actions(obs))
        obs, _, term, trunc, _ = noisy.step(action)
        truth, _, term_clean, _, _ = clean.step(action)
        assert (term == term_clean).all()
        tracker.reset(term | trunc)
    rows = []
    for name, parts in errors.items():
        gap, rel = np.concatenate(parts).T
        rows.append(
            {
                "seed": seed,
                "policy": path.stem,
                "accel_noise": accel_noise,
                "observation": name,
                "values": len(gap),
                "gap_rmse_m": round(float(np.sqrt((gap**2).mean())), 4),
                "rel_rmse_m_s": round(float(np.sqrt((rel**2).mean())), 4),
                "gap_too_large_q99_m": round(float(np.quantile(gap, 0.99)), 3),
                "rel_too_safe_q99_m_s": round(float(np.quantile(rel, 0.99)), 3),
            }
        )
    return rows


def mean_gap_error(rows, accel_noise):
    return np.mean(
        [
            r["gap_rmse_m"]
            for r in rows
            if r["accel_noise"] == accel_noise and r["observation"] == "tracked"
        ]
    )


def main():
    paths = sorted((ROOT / "results" / "policies").glob("shield_1_s*.npz"))
    with Pool(os.cpu_count()) as pool:
        jobs = [(p, CHOICE_SEED, a) for p in paths for a in ACCEL_NOISE]
        rows = sum(pool.map(run, jobs, chunksize=1), [])
        best = min(ACCEL_NOISE, key=lambda a: mean_gap_error(rows, a))
        jobs = [(p, REPORT_SEED, best) for p in paths]
        rows += sum(pool.map(run, jobs, chunksize=1), [])
    out = ROOT / "results" / "part2" / "track_errors.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for seed in (CHOICE_SEED, REPORT_SEED):
        for a in ACCEL_NOISE:
            for name in ("raw", "tracked"):
                part = [
                    r
                    for r in rows
                    if r["seed"] == seed
                    and r["accel_noise"] == a
                    and r["observation"] == name
                ]
                if part:
                    print(
                        seed,
                        a,
                        name,
                        *(
                            f"{np.mean([r[k] for r in part]):.3f}"
                            for k in list(part[0])[5:]
                        ),
                    )


if __name__ == "__main__":
    main()
