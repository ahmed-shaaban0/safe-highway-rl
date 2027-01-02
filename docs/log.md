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

## 2026-12-29: rare events (milestone 5)

Done:
- `highway/scenario.py`: an episode as a function of a vector of normal numbers. Tests compare the starts with those of the simulator. The rates of the penalties come out as in the first part.
- `highway/rare.py`: multilevel splitting and importance sampling with the cross-entropy method, tested on two models with a known probability. Levels, chain lengths and shifts come from pilot runs and are fixed afterwards, so both estimates are unbiased.
- `scripts/rare_events.py` (about an hour on 4 cores) and `scripts/analyse_rare.py`. Results in `results/part2/`, figures `docs/rare_events.png` and `docs/shield_crashes.png`.
- `scripts/repeat_rows.py` computes random result rows again in fresh processes. 8 rows of `experiments.csv` and 8 of `rare_events.csv` came out exactly as stored.

Main numbers (training density, collisions per 100 km, plain simulation / splitting / cross-entropy, seed 3000):
- Penalty 10: 3.80 / 3.81 / 3.91. Penalty 30: 0.92 / 0.90 / 0.95. Penalty 100: 0.40 / 0.45 / 0.42. All differences are within the joint interval.
- For the same error splitting needs 1.5 to 2 times as many kilometres as plain simulation, the cross-entropy method about as many. Pilot runs come on top.
- Shield, plain simulation: no collision in 281,000 km at training density, 97,000 km at twice the density and 152,000 km with aggressive drivers. The 95 % upper limits are 0.0013, 0.0038 and 0.0024 per 100 km. Splitting found none either.
- With one emergency stop of a random car per episode, the probability of a collision is 4.8 % for penalty 100, 2.2 % for the shield that assumes 4 m/s², 0.10 % with 7 m/s², and 2.9 in a million (1.0 to 8.1) for the default shield, from splitting. Plain simulation had 1 collision in 500,000 episodes.
- All collisions found for the default shield start with another car that moves into the lane of the agent and brakes to a stop there.

First answer to H4:
- Agreement with plain simulation: holds for both methods.
- Ten times fewer kilometres: wrong. A collision in 0.6 to 5 % of the episodes is not rare enough, and the states of one chain are alike. For the default shield after an emergency stop the factor is 2, with an interval from 1.4 to 10.
- Unseen collisions of the shield: not in the traffic of the first part. They needed the emergency stop, which was added after the trials had shown none. There, the cause is the one H4 expected.

Decisions:
- The measure of closeness was chosen on trial runs. The plain smallest gap failed: the closest cases were cars standing 2 m apart.
- Sensor noise is not part of the start vector, so the estimators cover the noise-free conditions only.

Open problems:
- The default shield's estimate rests on 84 of 200,000 starts. One start gives 42 % of it, so the true value may well differ by a factor of three.
- The cross-entropy method found no collision of the default shield. One shifted normal distribution does not describe the way there.
- After an emergency stop, other cars collided with each other in one splitting run of penalty 100.
- How often real drivers brake to a stop is not known here, so the result per stop is not a rate per 100 km.

## 2026-12-30: the reachable set (milestone 6)

Done:
- `highway/reach.py`: the smallest safe gaps on a grid of speeds (0.05 m/s), with the steps of the simulator. A car ahead that stays: dynamic programming over the agent's actions. The lane being left: the same, for the 1.5 s that the change lasts. A car behind: a table of the RSS worst case. Tests check the safe states without the tables, in small time steps and in the simulator, and compare grids.
- `scripts/reach_experiments.py` (480 runs on test traffic), `scripts/reach_safety.py` (about 40 minutes on 4 cores) and `scripts/analyse_reach.py`. Results in `results/part2/`, figure `docs/reach_sets.png`.
- `scripts/repeat_rows.py` now covers the new files. 8 random rows of each of the four row files came out exactly as stored.

What the sets look like:
- For a car ahead that stays, the set is the RSS set: within 1 cm on the grid points, except near the top speed, where RSS does not know the agent's limit. The best the agent can do is to brake, which is what the RSS formula assumes. The same holds for a car behind, where the agent is taken to brake.
- Only the lane being left differs. At 25 m/s behind a car at the same speed, a change needs 7 m instead of 52 m.

First answer to H5 (training density, policies of "shield in training", by the rules in plan2): wrong.
- Speed: 23.45 against 23.43 m/s with RSS, 0.016 more (0.007 to 0.024). Needed were 0.44, half of the 0.87 that RSS loses against penalty 100.
- Safety holds: no collision on the test episodes, nor in the plain simulation at training density (281,000 km), in dense or aggressive traffic. With an emergency stop the probability per stop is 2.4 in a million (1.0 to 5.1), RSS 2.9 (1.0 to 8.1).
- On the same states a change to the left is allowed in 2.9 % instead of 2.8 %. Speeding up is almost always decided by the car ahead in the own lane, where nothing changed.

Controls:
- The grid rounds to the safe side and so asks for up to 1 m more than the exact set. Followers drive right at the limit, so "keep" is allowed in 82 % of the states instead of 89 %. The same sets without a grid were added after this showed, and gain 0.029 m/s (0.017 to 0.041). The verdict does not depend on the grid. The grid sets do not lie inside the RSS sets by up to that metre; the exact ones do.
- The smallest gap of 1 m of RSS explains 0.001 m/s.

Worse than RSS:
- With noisy sensors the new shield had 2.4 collisions per 100 km against 0.47 (0.93 for RSS without its 1 m, 1.3 for the new shield with it), and with penalty 30 0.25 against 0. Less room is left for errors. This matters for milestone 7, which should try both shields.

Open problems:
- The estimate with an emergency stop rests on 10 starts.
- Changing lanes as a way out of a crash is not part of the sets; that needs the three cars in one state.
- The new shield assumes, like RSS, that the car ahead stays in its lane. A car that moves over while the agent is close behind it is outside both guarantees.


## 2026-12-31: a tracker for the neighbours (milestone 7, first part)

Done:
- `highway/track.py`: a Kalman filter on gap and relative speed for each of the six slots of the observation, with a model of constant relative speed. A measurement more than 4 standard deviations from the prediction starts a new track. Tests in `tests/test_track.py`.
- `scripts/track_errors.py`: the five policies of "shield in training" drive with the shield on noisy observations (gap 2 m, speed 1 m/s), and a second simulator without noise gives the true values of the same states. Results in `results/part2/track_errors.csv`. A second run gave the same file.
- The code is now formatted with `ruff format`, which it had not been (36 files), and the third part of the plan is in `docs/plan3.md`.

On development traffic (seed 4000; the acceleration noise of 1 m/s² was chosen on seed 1000 by the gap error):
- Root mean square error of a gap: 2.00 m raw, 0.96 m tracked. Of a relative speed: 1.00 and 0.83 m/s.
- Error that makes the state look safer, 99 % quantile: gap 4.66 and 2.31 m, relative speed 2.33 and 1.85 m/s.
- The speed gains little. With 0.25 m/s² the filter trusts its model too much and the speed error is no better than raw.

Not done yet: the tracker is not connected to a shield, the margins are not set, and missed detections are not in the simulator. The own speed is noisy too and passes through unfiltered. How H6 is decided is to be written before its test runs.

Next: margins from the tracking errors on development traffic, then collisions under noise with both shields.

## 2027-01-02: margins and a first trial under noise (milestone 7, second part)

Done:
- `highway/margin.py`: widens an observation towards the less safe side (gap, own speed, speed of the car ahead and behind), with tests. Both shields read it unchanged.
- `scripts/track_margins.py` (about half a minute on 4 cores): the margins are quantiles of the tracker's errors, then both shields drive on noisy observations. Results in `results/part2/track_margins.csv` and `track_trial.csv`. A second run gave the same files.
- How H6 is decided is written in the plan.

Trial on development traffic (seed 1000, about 2,700 to 2,800 km per row, collisions per 100 km and mean speed):

| Observation the shield reads | RSS shield | Reachable sets |
|---|---|---|
| raw | 0.54 at 23.34 m/s | 2.77 at 23.37 m/s |
| tracked | 0.18 at 23.35 m/s | 0.79 at 23.35 m/s |
| tracked, 0.9 margins | 0 collisions, 22.87 m/s | 0.07 (2 collisions), 22.87 m/s |
| tracked, 0.99 margins | 0 collisions, 22.42 m/s | 0 collisions, 22.42 m/s |

- Tracking alone is not enough: it removes about two thirds of the collisions and no more.
- The 0.9 margins cost 0.47 m/s, just under the 0.5 that H6 allows. The verdict on the cost may go either way.
- The shield from the reachable sets stays the more fragile one under noise, as seen in milestone 6.

Limits: margins and trial use the same development traffic. A count of 0 in 2,700 km only puts the rate below about 0.11 per 100 km, so the test runs are longer.

Next: the test runs by the rule in the plan, missed detections in the simulator and the tracker, noise at 0.5 and 2 times, then the answer to H6.
