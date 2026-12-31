"""Run the rule-based drivers at training density; write results/rules.json."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from highway import Traffic, VecHighway  # noqa: E402
from highway.physics import HARD_BRAKE  # noqa: E402
from highway.sim import AGENT_DRIVER  # noqa: E402

N_ENVS = 200
ROUNDS = 10  # episodes per environment
SEED = 1000  # development traffic, not used for the final evaluation


def evaluate(lane_changes, brake=HARD_BRAKE, driver=None):
    """Drive N_ENVS * ROUNDS episodes and pool their totals."""
    env = VecHighway(
        N_ENVS, Traffic(), seed=SEED, rule_brake=brake, rule_driver=driver
    )
    env.reset()
    totals = dict.fromkeys(
        (
            "distance",
            "time",
            "close_time",
            "lane_change",
            "crash",
            "traffic_crashes",
        ),
        0.0,
    )
    done = np.zeros(N_ENVS, np.int64)
    while (done < ROUNDS).any():
        running = done < ROUNDS
        _, _, terminated, truncated, info = env.step_rules(lane_changes)
        info["crash"] = info["crash"] > 0
        for name in totals:
            totals[name] += float(info[name][running].sum())
        done += running & (terminated | truncated)
    km = totals["distance"] / 1000.0
    return {
        "driver": "IDM and MOBIL" if lane_changes else "IDM, stays in lane",
        "episodes": N_ENVS * ROUNDS,
        "collisions_per_100_km": 100.0 * totals["crash"] / km,
        "traffic_collisions": int(totals["traffic_crashes"]),
        "mean_speed_m_s": totals["distance"] / totals["time"],
        "share_below_1_s_headway": totals["close_time"] / totals["time"],
        "lane_changes_per_km": totals["lane_change"] / km,
        "km": km,
    }


def main():
    result = {
        "seed": SEED,
        "density": Traffic().density,
        "agent_driver": dict(AGENT_DRIVER),
        "results": [evaluate(False), evaluate(True)],
    }
    (ROOT / "results" / "rules.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for row in result["results"]:
        print(row)


if __name__ == "__main__":
    main()
