"""Margins from tracking errors, and a trial with them on development traffic.

First the policies of "shield in training" drive with the RSS shield on raw
noisy observations, and the quantiles of the tracker's errors are stored as
margins. Then the same policies drive with both shields on noisy observations:
raw, tracked, and tracked with each margin. Writes
results/part2/track_margins.csv and results/part2/track_trial.csv (a few
minutes).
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
from run_experiments import CONDITIONS, RESULTS, SEEDS, drive  # noqa: E402

from highway import VecHighway  # noqa: E402
from highway.margin import Margins, widen  # noqa: E402
from highway.physics import V_MAX  # noqa: E402
from highway.ppo import Policy  # noqa: E402
from highway.reach import reach_shield  # noqa: E402
from highway.shield import allowed_actions, read_obs  # noqa: E402
from highway.track import Tracker  # noqa: E402

NOISE = CONDITIONS["noisy"]
GAP_NOISE, SPEED_NOISE = NOISE["gap_noise"], NOISE["speed_noise"]
SEED = 1000  # development traffic
N_ENVS, DECISIONS = 50, 600  # for the errors
TRIAL_ENVS = 100
LEVELS = (0.9, 0.99, 0.999)
FORMS = ("raw", "tracked") + tuple(f"q{level}" for level in LEVELS)
OUT = RESULTS / "part2"


def policy_of(seed):
    return Policy.load(RESULTS / "policies" / f"shield_1_s{seed}.npz")


def errors(seed):
    """How much safer than the truth each tracked value looks."""
    policy = policy_of(seed)
    noisy = VecHighway(N_ENVS, seed=SEED, first_env=seed * N_ENVS, **NOISE)
    clean = VecHighway(N_ENVS, seed=SEED, first_env=seed * N_ENVS)
    tracker = Tracker(GAP_NOISE, SPEED_NOISE)
    obs, truth = noisy.reset(), clean.reset()
    parts = {name: [] for name in ("gap", "own", "front", "back")}
    for _ in range(DECISIONS):
        _, v, _, _, fg, bg, fv, bv = read_obs(tracker.update(obs))
        _, v0, _, _, fg0, bg0, fv0, bv0 = read_obs(truth)
        front, back = fg0 < 100.0 - 1e-3, bg0 < 100.0 - 1e-3
        parts["gap"].append(
            np.concatenate([(fg - fg0)[front], (bg - bg0)[back]])
        )
        parts["own"].append(v0 - obs[:, 0] * V_MAX)
        parts["front"].append((fv - fv0)[front])
        parts["back"].append((bv0 - bv)[back])
        action = policy.act(obs, allowed_actions(obs))
        obs, _, term, trunc, _ = noisy.step(action)
        truth = clean.step(action)[0]
        tracker.reset(term | trunc)
    return {name: np.concatenate(p) for name, p in parts.items()}


def trial(job):
    shield, form, margins, seed = job
    policy = policy_of(seed)
    allowed = (
        allowed_actions
        if shield == "rss"
        else reach_shield(8.0, 0.0).allowed_actions
    )
    env = VecHighway(
        TRIAL_ENVS, seed=SEED, first_env=seed * TRIAL_ENVS, **NOISE
    )
    tracker = Tracker(GAP_NOISE, SPEED_NOISE)
    ended = np.zeros(TRIAL_ENVS, bool)
    step = env.step

    def watched_step(action):
        out = step(action)
        ended[:] = out[2] | out[3]
        return out

    env.step = watched_step

    def choose(obs):
        if form != "raw":
            tracker.reset(ended)
            obs = tracker.update(obs).astype(np.float32)
        mask = allowed(widen(obs, margins))
        free = policy.act(obs)
        return policy.act(obs, mask), ~mask[np.arange(len(obs)), free]

    return job, drive(env, choose, False)


def write(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with Pool(os.cpu_count()) as pool:
        parts = pool.map(errors, SEEDS)
        all_errors = {
            k: np.concatenate([p[k] for p in parts]) for k in parts[0]
        }
        margins = {"raw": Margins(), "tracked": Margins()}
        for level in LEVELS:
            margins[f"q{level}"] = Margins(
                **{
                    k: round(max(float(np.quantile(v, level)), 0.0), 3)
                    for k, v in all_errors.items()
                }
            )
        write(
            "track_margins.csv",
            [
                {"level": level, **vars(margins[f"q{level}"])}
                for level in LEVELS
            ],
        )
        jobs = [
            (shield, form, margins[form], seed)
            for shield in ("rss", "reach")
            for form in FORMS
            for seed in SEEDS
        ]
        results = pool.map(trial, jobs, chunksize=1)
    rows = [
        {"shield": s, "form": f, "seed": seed, **totals}
        for (s, f, _, seed), totals in results
    ]
    write("track_trial.csv", rows)
    for level in LEVELS:
        print(level, margins[f"q{level}"])
    for shield in ("rss", "reach"):
        for form in FORMS:
            part = [
                r for r in rows if r["shield"] == shield and r["form"] == form
            ]
            km = sum(r["distance"] for r in part) / 1000
            crashes = sum(r["crashes"] for r in part)
            speed = km * 1000 / sum(r["time"] for r in part)
            blocked = sum(r["blocked"] for r in part) / sum(
                r["decisions"] for r in part
            )
            print(
                f"{shield:5} {form:7} {crashes:4.0f} crashes {km:6.0f} km "
                f"{100 * crashes / km:.3f}/100km {speed:.2f} m/s "
                f"blocked {blocked:.2f}"
            )


if __name__ == "__main__":
    main()
