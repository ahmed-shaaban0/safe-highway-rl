"""Tune the rule-based driver of the agent on development traffic.

Writes results/rules_tuning.json. The fastest setting without a collision is
the one used in the experiments. The driver is tuned twice: with the full
braking of the traffic model, and limited to the braking of the learned
drivers.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rules import SEED, evaluate  # noqa: E402

from highway.physics import ACTION_ACCEL, HARD_BRAKE  # noqa: E402
from highway.sim import Action  # noqa: E402

HEADWAYS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
POLITENESS = (0.0, 0.25)


def tune(brake):
    rows = []
    for headway in HEADWAYS:
        for polite in POLITENESS:
            driver = {"headway": headway, "polite": polite}
            row = {
                "headway": headway,
                "politeness": polite,
                **evaluate(True, brake, driver),
            }
            rows.append(row)
            print(
                brake,
                headway,
                polite,
                row["collisions_per_100_km"],
                round(row["mean_speed_m_s"], 2),
                round(row["share_below_1_s_headway"], 3),
            )
    safe = [r for r in rows if r["collisions_per_100_km"] == 0]
    # Without a safe setting, take the one with the fewest collisions.
    best = (
        max(safe, key=lambda r: r["mean_speed_m_s"])
        if safe
        else min(rows, key=lambda r: r["collisions_per_100_km"])
    )
    print("chosen", best["headway"], best["politeness"])
    return {
        "max_braking_m_s2": brake,
        "results": rows,
        "chosen": {k: best[k] for k in ("headway", "politeness")},
    }


def main():
    result = {
        "seed": SEED,
        "rules": tune(HARD_BRAKE),
        "rules_limited": tune(-ACTION_ACCEL[Action.SLOWER]),
    }
    (ROOT / "results" / "rules_tuning.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
