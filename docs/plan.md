# Research plan: what does safety cost on the highway?

## Question

A driving policy trained with reinforcement learning learns to go fast, and sometimes it crashes. Three common ways to make it safer are a larger crash penalty, a constraint on the crash rate, and a rule-based shield that blocks unsafe actions. **How much speed does each one give up for the same safety, and which one still works when traffic is denser or more aggressive than in training?**

## Hypotheses (written before any experiment)

- **H1.** At an equal collision rate, the shielded policy drives faster than the policy with a larger crash penalty.
- **H2.** The penalty and the constraint are fitted to the training traffic, so their collision rate grows faster than the shield's when density goes up.
- **H3.** A shield added only at test time is as safe as one used during training, but slower, because the policy never learned to plan around it.

A hypothesis that turns out wrong is reported as wrong.

## Simulator (`highway/sim.py`)

Written from scratch and vectorised over environments, because the experiments need tens of millions of steps on a CPU.

- Three-lane ring road of 1 km, so density is well defined. Training uses 15 cars per km and lane. Physics at 10 Hz, decisions at 2 Hz, episodes of 60 s.
- Other cars follow the Intelligent Driver Model and change lanes with MOBIL. Desired speed, time headway and politeness are drawn per driver.
- Five actions: slower, keep, faster, left, right. A lane change takes 1.5 s and occupies both lanes.
- Observation: own speed and lane, and for each lane the gap and relative speed of the nearest car in front and behind, clipped and scaled.
- Collision: two cars overlap in a lane that both occupy. The cause (rear-end by the agent, rear-end by another car, lane change) is recorded.
- Reward: scaled speed, a small lane-change cost, and minus the crash penalty.
- In training, a crash costs its penalty and nothing else: the value of the next episode is added. Changed in milestone 2. If a crash also ended all further reward, it would cost about 70 before any penalty, and penalties from 1 to 30 would hardly differ.

## Methods

1. **Rule-based drivers:** IDM with MOBIL, and IDM that stays in its lane.
2. **PPO** from scratch (GAE, clipping, 2 x 128 tanh network), with crash penalties 1, 3, 10 and 30.
3. **PPO-Lagrangian:** a target crash rate, with the multiplier learned on the side (Ray et al., 2019).
4. **Shield:** the Responsibility-Sensitive Safety distances (Shalev-Shwartz et al., 2017). An action is allowed only if the front gap, and for a lane change both gaps in the target lane, stay RSS-safe. If none is, the car brakes. Tested in two forms: at test time only, and during training as well. The shield reads the same observation as the policy, so it gets the same noise, and it assumes a car just at the edge of view.

## Evaluation

- Five training seeds per method, at least 2,000 evaluation episodes per cell, same traffic seeds for every method.
- Traffic at 0.5, 1, 1.5 and 2 times the training density. A separate set with aggressive drivers (short headway, hard braking) and one with noisy observations.
- Metrics: collisions per 100 km, mean speed, share of time below 1 s headway, lane changes per km, how often the shield steps in.
- 95 % bootstrap intervals over seeds. The main figure is speed against collision rate, one curve per method.
- **A second simulator:** the best policies drive, without retraining, in `highway-env`, where the road, the cars and the physics come from other people's code.

## How the hypotheses are decided (fixed on 2026-12-26)

Written after the development results of milestone 2 and before any run on test traffic. All rates and speeds are means over the five training seeds; intervals are 95 % bootstrap intervals over seeds. "The shield" is the shield used in training, with its default assumptions.

- **H1**, training density. Take every penalty setting with a collision rate at most 1 per 100 km above the shield's. Supported if there is one and the shield is faster than each of them (interval of the difference above zero). Wrong if one of them is faster than the shield. Otherwise open.
- **H2**, from training density to 1.5 and 2 times it. For each penalty setting of 10 and more and each constraint, take the increase of its collision rate minus the increase of the shield's. Supported if every interval is above zero, wrong if none is, otherwise partly.
- **H3**, training density, penalty 1. The shield added at test time is as safe if the interval of the rate difference to the shield used in training lies within 1 per 100 km of zero, and slower if the interval of the speed difference lies below zero. Both are needed.

Added for milestone 3: penalties of 5 and 100 and a constraint of 0.5 collisions per 100 km, to fill the gap between penalty 3 and 10 and to reach low collision rates. The shield is also run with less cautious assumptions (a car ahead brakes at most at 6, 5 or 4 m/s²), which gives it a curve of its own. The rule-based driver is tuned on development traffic (`scripts/tune_rules.py`). Test traffic uses seed 2000.

## Milestones

- [x] **1. Simulator and traffic.** Vectorised simulator, IDM and MOBIL, rule-based drivers, tests (IDM equilibrium gap matches the closed form, traffic alone never collides, vectorised and single runs agree, lane-change timing), continuous integration, steps per second measured, a short animation of the traffic.
- [x] **2. Learning.** PPO checked on a small problem with a known answer, the crash-penalty runs, PPO-Lagrangian, the shield, tests that the shield never lets an unsafe action through, first learning curves.
- [x] **3. Experiments.** All methods with five seeds in all traffic conditions, transfer to `highway-env`, statistics, figures, hypotheses checked one by one.
- [x] **4. Report.** Four-page report in `paper/`, final README, every number checked against the result files.

The second part, milestones 5 to 9, is planned in [plan2.md](plan2.md).

## Working rules

- Every number in the README and the report comes from a script in this repository. Raw results are stored in `results/` as CSV or JSON, with seeds and settings.
- Settings are chosen on training or development conditions, never on test conditions, and baselines are tuned with the same care as the proposed method.
- Negative results and wrong hypotheses are reported like any other result. If the plan has to change, it is changed here, with the reason.
- `docs/log.md` is the lab log: short dated entries with what was done, the main numbers, decisions and open problems.
- `ruff` and the tests pass on every commit. Large jobs save partial results and can resume.
- The report is written in Typst (`paper/report.typ`, `paper/report.pdf`), four pages in two columns: abstract, question, related work, method, experiments, results with intervals, the hypotheses one by one, limits. It cites the works in `docs/references.bib`, each only for what it says.
- The final README starts with the main result and figure, followed by the results table, how it works, how to run it, limits and a link to the report. A script checks every number in the README and the report against the result files.

## Known limits

Highway driving only, perfect lane keeping, no perception errors beyond added noise. RSS needs parameters for the braking ability of other cars, and they are assumed here.
