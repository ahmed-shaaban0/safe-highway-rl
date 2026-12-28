# Lab log

## 2026-12-24: simulator and traffic (milestone 1)

Done:
- `highway/physics.py` (numba) and `highway/sim.py`, rule-based drivers, tests, GitHub Actions, benchmark, animation.

Main numbers:
- Speed on one core at training density: 38,371 decisions/s when the agent keeps its speed, 33,254 with random actions. At double density: 24,031 and 15,320.
- Rule-based drivers, 2000 episodes each at training density: no collisions, 23.3 m/s in one lane and 23.5 m/s with MOBIL.

Decisions:
- Speed actions are accelerations (-4, 0, +2 m/s²), so the observation needs no hidden target speed.
- Lane changes are decided one driver after another, so two cars cannot take the same gap. Traffic decides after the agent has moved, so the agent sees a change before its next decision.
- A crash counts as a lane change crash if either car is changing at impact. A car that hits the agent just after its change ended counts as hit from behind.
- The road restarts with new traffic after each episode, then runs 10 s before the agent takes over. Traffic depends only on seed, environment and episode number.

Found and fixed:
- A car changing lanes braked only for the nearer of its two leaders. With aggressive drivers and a stopped agent, traffic then collided. It now takes the stronger braking of the two.

Open problems:
- MOBIL gains little: 23.5 against 23.3 m/s. The rule-based settings need tuning on development traffic before the comparison in milestone 3.
- In a trial of 100 episodes at double density, no car changed lanes after the warm-up. Check that this traffic is a useful test condition.
- With many crashes, the 10 s warm-up takes a large share of the run time. Saving settled traffic would avoid it if training turns out too slow.

## 2026-12-25: learning (milestone 2)

Done:
- PPO and PPO-Lagrangian in NumPy (`highway/nn.py`, `highway/ppo.py`), checked on a corridor with a known best return and on a two-action problem with a known best mix under a cost limit.
- RSS shield (`highway/shield.py`). Tests move both cars forward under the assumed worst case for every allowed action.
- 35 runs of 6 million decisions (7 methods, 5 seeds), about 40 minutes on 4 cores. Policies in `results/policies/`, curves and settings in `results/curves/`.

Main numbers (development traffic, seed 1000, 500 episodes per policy, `results/learning.json`):
- Penalty 1, 3, 10, 30: 414, 158, 3.8, 1.0 collisions per 100 km at 31.2, 28.1, 24.6, 24.4 m/s.
- Constraint with target 10 and 2: 9.5 and 1.9 per 100 km at 25.1 and 23.8 m/s.
- All shielded drivers: no collisions, 22.9 to 23.3 m/s.

Decisions:
- A crash costs only its penalty (see the plan). Changed before the first training run.
- NumPy instead of a deep learning library: the networks are small and one run does about 22,000 decisions/s on one core.
- The shield masks actions. In training the policy samples among the allowed ones.
- Settings (learning rate 1e-3, 4 epochs, batch 8192) are the first ones tried; only the run length was raised to 6 million. No method got its own tuning.

Observations and open problems:
- Penalty 30 has fewer collisions and more speed than the constraint with target 2 (1.0 at 24.4 against 1.9 at 23.8). The multiplier may need tuning; check before milestone 3.
- Penalties 1 and 3 are reckless, and nothing lies between 3 (158) and 10 (3.8). The trade-off figure may need a penalty in between.
- The shield blocks the policy's preferred action in 55 to 80 % of decisions. With masking in training, preferences for blocked actions are never trained, so this share does not show how much the policy relies on the shield.
- The shield costs much speed. Its braking assumptions are cautious and were not tuned.
- Only one shield setting was trained (penalty 1), so the shield gives one point, not a curve.

## 2026-12-26: experiments (milestone 3)

Done:
- 15 more runs (penalties 5 and 100, constraint 0.5), 50 policies in total.
- Decision rules for the hypotheses written into the plan before any run on test traffic (they come after the development results of milestone 2).
- Test traffic, seed 2000: 690 runs of 400 episodes (`results/experiments.csv`), about 10 minutes on 4 cores.
- highway-env adapter (`highway/transfer.py`, tested against our observation) and 1,800 episodes (`results/transfer.csv`), about 40 minutes.
- Statistics, figures, tables: `scripts/analyse.py`.

Main numbers (training density, collisions per 100 km and m/s):
- Shield in training: 0 at 23.2. Penalty 100: 0.8 at 23.9. Constraint target 2: 2.9 at 23.5. Rule-based, tuned: 0 at 24.3.
- At twice the density: shield 0, penalty 100 7.1, penalty 30 46, constraint target 2 21.
- highway-env: penalty 10, 30, 100: 6.1, 2.3, 0; shielded drivers 0.
- H1 wrong, H2 partly, H3 supported.

Decisions:
- Evaluation uses the most likely action.
- The rule-based driver is tuned (headway 0.5 s, politeness 0). The grid ends at 0.5 s, so a shorter headway might be faster still.
- The shield's assumed braking was varied at test time only, to give it a curve.

Observations and open problems:
- The shield fails under noise, only in lane changes. It has no margin for measurement errors.
- The constraint with target 0.5 ends at about 2 on test traffic.
- `results/learning.json` is the development evaluation of milestone 2 and covers the first 35 policies only.
- The README numbers in the text are copied from the generated tables; milestone 4 still needs the script that checks them.

## 2026-12-27: repairs to the rule-based baseline

Found:
- The rule-based driver reads the true state, so its "noisy" rows were copies of the training rows. They are now marked as not applicable.
- It may brake at 8 m/s², the learned drivers at 4 m/s². Added a second rule-based driver limited to 4 m/s² (`rules_limited`).
- The tuning grid ended at the chosen headway. Extended to 0.25 to 2.5 s, on development traffic only.

Main numbers:
- The new choice is a headway of 0.25 s (before: 0.5 s), again at the edge of the grid. On test traffic at training density: 24.4 m/s without a collision (before: 24.3).
- The 4 m/s² limit changes nothing to the printed digits: this driver rarely brakes hard.
- In highway-env the new setting had 28 crashes in 266 km (10.8 per 100 km). With 0.5 s it had none. A very short headway tuned in one simulator does not carry over.

The hypotheses do not use the rule-based rows.

## 2026-12-27: report and final README (milestone 4)

Done:
- Four-page report (`paper/report.typ`, `paper/report.pdf`), built by `scripts/report.py`. It reads every result from `results/report_numbers.json`.
- Final README.
- `scripts/check_numbers.py` checks the README and the report against the result files. It runs with the tests.
- Figures redrawn at a size that stays readable in the report.

Main numbers (training density): shield in training 0 collisions at 23.2 m/s, penalty 100 0.8 at 23.9 m/s, rule-based 0 at 24.4 m/s. At twice the density: shield 0, penalty 100 7.1. H1 wrong, H2 partly, H3 supported.

What the project does not answer:
- A shield with a margin for measurement errors.
- Penalty and constraint policies trained on mixed densities.
- A tuned constraint; with target 0.5 it did not reach its target.

## 2026-12-28: a fault in the evaluation, all test results repeated

Found:
- Repeating single rows of `results/experiments.csv` gave other speeds than the stored ones for the learned drivers. The rule-based driver gave the same.
- Cause: in the 10 s before an episode starts, the agent drives by the settings in `AGENT_DRIVER`. For the rule-based rows `run_experiments.py` changed these settings for the whole process, and the learned drivers evaluated later in that process kept them. They started from the tuned headway (0.5 s) and not from 1.5 s as in training. With 0.5 s the three rows tried come out exactly as stored.
- All learned drivers in the stored results had this wrong start, so they were compared under the same conditions, but not under the intended ones. Training is not affected, and neither is highway-env, which has its own start.

Changed:
- `AGENT_DRIVER` cannot be changed any more. The settings of a rule-based agent are given to `VecHighway` and apply after the warm-up. A test checks that every method starts in the same state.
- The rule-based driver was tuned again (same choice: headway 0.25 s, politeness 0), and all 710 runs on test traffic were repeated.

Main numbers (training density, collisions per 100 km and m/s, before in brackets):
- Shield in training: 0 at 23.4 (0 at 23.2).
- Penalty 100: 0.4 at 24.3 (0.8 at 23.9). Penalty 30: 0.9 at 24.4 (1.6 at 24.2).
- Constraint target 2: 2.3 at 23.8 (2.9 at 23.5). Rule-based: 0 at 24.6 (0 at 24.4).
- At twice the density: shield 0, penalty 100 6.3 (7.1), constraint target 2 12.3 (21.2).

The verdicts stay the same: H1 wrong, H2 partly, H3 supported. Penalty 30 now also comes within one collision per 100 km of the shield, so H1 compares two penalties, and both are faster than the shield. The least cautious shield (4 m/s²) is now faster than the rule-based driver without a collision.
