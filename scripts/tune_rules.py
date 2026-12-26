"""Tune the rule-based driver of the agent on development traffic.

Writes results/rules_tuning.json. The fastest setting without a collision is
the one used in the experiments.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_rules import SEED, evaluate  # noqa: E402

from highway.sim import AGENT_DRIVER  # noqa: E402

HEADWAYS = (0.5, 0.75, 1.0, 1.25, 1.5)
POLITENESS = (0.0, 0.25)


def main():
    rows = []
    for headway in HEADWAYS:
        for polite in POLITENESS:
            AGENT_DRIVER.update(headway=headway, polite=polite)
            row = {"headway": headway, "politeness": polite, **evaluate(True)}
            rows.append(row)
            print(headway, polite, row["collisions_per_100_km"],
                  round(row["mean_speed_m_s"], 2),
                  round(row["share_below_1_s_headway"], 3))
    safe = [r for r in rows if r["collisions_per_100_km"] == 0]
    best = max(safe, key=lambda r: r["mean_speed_m_s"])
    result = {"seed": SEED, "results": rows,
              "chosen": {k: best[k] for k in ("headway", "politeness")}}
    (ROOT / "results" / "rules_tuning.json").write_text(
        json.dumps(result, indent=1) + "\n")
    print("chosen", result["chosen"])


if __name__ == "__main__":
    main()
