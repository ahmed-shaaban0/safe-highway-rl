# Research plan, part 2: how safe is "no collision in 3,000 km"?

The first part ([plan.md](plan.md)) compared penalties, constraints and a shield. Some rows ended with zero collisions in about 3,000 km. That is not a proof of safety, and the shield paid for it with speed and failed under noise. This part measures very small collision rates, builds a less cautious shield, and makes it work with noisy sensors.

## What the first part left open

- Zero collisions in 3,000 km only says that the rate is probably below 0.1 per 100 km. Real requirements are far stricter.
- The shield uses the RSS distances, which are simple formulas. It blocks 67 to 78 % of the policy's choices and costs about 0.9 m/s against the largest penalty.
- With noisy gaps and speeds the shield had 0.5 collisions per 100 km.
- The learned drivers were trained at one density, and the penalties lost their safety at twice that density.
- The learning maximised the average return, although a crash is a rare event in the tail.

## Questions and hypotheses

Written on 28 December 2026, after the results of the first part and before any experiment of this one. A hypothesis that turns out wrong is reported as wrong.

- **H4, rare events.** An estimator made for rare events agrees with plain simulation where plain simulation can measure the rate, needs at least ten times fewer kilometres for the same relative error, and finds collisions of the shielded driver that the first part never saw. Most of them start with another car changing lane.
- **H5, a less cautious shield.** A shield computed as a backward reachable set, with the same assumptions about other cars as RSS, is as safe as RSS and gives back at least half of the speed that the RSS shield loses against penalty 100.
- **H6, noise.** Tracking the neighbours over time and adding a margin taken from the measured tracking errors brings the shield under noise below 0.1 collisions per 100 km, for less than 0.5 m/s.
- **H7, varied training.** Training with random density and driver types lowers the collision rate at twice the density at least five times, for less than 0.3 m/s at training density.
- **H8, the tail.** Training on the worst share of the outcomes (CVaR of a learned return distribution) gives a better trade-off between speed and collisions than a larger penalty.

## Methods

**Rare events (H4).** Multilevel splitting (subset simulation, Au and Beck, 2001) with a criticality measure as the level, for example the smallest time to collision or the needed braking, and the cross-entropy method (de Boer et al., 2005) on the parameters of the traffic (driver types, start gaps, lane-change times). Both must give an unbiased estimate with an interval, checked on a small model whose rate is known exactly and against plain simulation for the penalties 10, 30 and 100. The crashes found are grouped by cause, and the simplest one of each group is replayed as a figure.

**Reachable set (H5).** For one car ahead the state is gap, own speed and speed of the car ahead. The set of states from which a crash cannot be avoided, if the car ahead brakes as hard as assumed, is computed by dynamic programming on a grid, with the agent's own actions and its decision period (the discrete form of the game in Mitchell et al., 2005). The interpolation must err on the safe side. The same is done for the car behind in a target lane, and for a lane change that occupies two lanes. An action is allowed if the next state stays outside the set. Tests: every state that the set calls safe is safe in simulation against the worst car ahead, the set lies inside the RSS set, and a finer grid changes little.

**Noise (H6).** A small tracker per neighbour (Kalman filter on gap and relative speed, with association by lane and position). The margin is a quantile of the tracker's errors on development traffic, in the spirit of conformal prediction (Lindemann et al., 2023), and it is checked whether the promised share holds in other traffic. Noise at 0.5, 1 and 2 times the present level, and missed detections in 5 and 20 % of the steps.

**Learning (H7, H8).** Same PPO and the same number of decisions as in the first part. Density from 0.5 to 2 times the training density and the share of aggressive drivers are drawn per episode. For H8 the critic learns quantiles of the return (Dabney et al., 2018) and the advantage uses the mean of the worst 5, 10 and 25 % (Chow et al., 2015, for the criterion). Penalties are chosen so that the curves of both methods overlap. Three seeds for development, five for the final comparison.

## Evaluation

- Same traffic seeds, metrics and intervals as in the first part. The rare-event rates are given per 100 km with 95 % intervals, and never as "zero".
- Speeds are compared at training density, and all six conditions of the first part are run for the final methods.
- `highway-env` again as the second simulator, now also at 1.5 times the density and with noise.
- **Judging H4:** agreement within the joint 95 % interval for all three penalties, the ratio of kilometres, and the causes counted. **H5:** the interval of the collision rate difference to RSS lies within 0.1 per 100 km of zero, and the gain in speed. **H6 and H7:** the numbers in the hypothesis, with intervals over seeds. **H8:** speed at equal collision rate, read from the two curves with an interval.

## How H4 is decided (fixed on 29 December 2026)

Written after trial runs on development episodes and before the final runs.

- **What is random.** Without sensor noise an episode of the simulator is fixed by its start, so a rare event is a rare start. The start is written as a function of independent normal numbers. Lane-change times follow from the start and cannot be varied on their own, as the plan had assumed.
- **Agreement.** For the penalties 10, 30 and 100, the five policies are taken as given. The estimate of splitting and that of plain simulation agree if their difference is within 1.96 times the joint standard error. The same is asked of the cross-entropy method, and of both for the drivers with an emergency stop (below).
- **Ratio of kilometres.** For each estimator, kilometres times the squared relative standard error; the ratio of plain simulation to the estimator. It is given with and without the pilot runs. "At least ten times fewer" has to hold for all three penalties; otherwise this part of H4 is wrong, whatever the ratio is for rarer events.
- **Shield.** 200,000 episodes at training density and 100,000 each in dense and aggressive traffic by plain simulation, and splitting at training density.
- **Added: an emergency stop.** In the trials the shielded driver never crashed, and splitting found no way to a crash. No driver of this simulator ever brakes to a stop without a reason, which is the case the shield is built for. A second scenario therefore lets one random car of the 44 others brake at 8 m/s² to a stop at a random time of the episode and then drive on. It is run with penalty 100 and with the shield, which assumes a front car braking at 8, 7 or 4 m/s². Its result is a probability per stop and not a rate per 100 km, because nothing here says how often such stops happen. A collision found only there does not count as a collision in the traffic of the first part.
- **Cause.** The car that the agent hits, or that hits it, is followed back to where the two began to share a lane. If this is less than 10 s before the impact, the cause is the one that changed lane, otherwise "same lane". "Most" means more than half of the estimated probability.

## How H5 is decided (fixed on 30 December 2026)

Written after the sets were computed and after one trial on development traffic (seed 4000, one training seed), which showed almost no gain in speed, and before any run on test traffic.

- **The claim.** At training density, the policies of "shield in training" drive the test episodes of the first part once with the RSS shield (the stored rows) and once with the shield from the reachable sets. No policy is trained again here.
- **Speed.** The loss of the RSS shield is the mean speed of penalty 100 without a shield minus that of "shield in training". H5 asks for at least half of it back.
- **Safety.** The interval over training seeds of the difference in collisions per 100 km lies within 0.1 of zero. Two shields without a collision give an interval of no width, so the new shield also gets the plain simulation of the first answer to H4: the same 200,000 starts at training density and 100,000 each in dense and aggressive traffic. With an emergency stop it gets the same plain starts and splitting; this is reported and is not part of the verdict.
- **Controls.** The RSS shield without its smallest gap of 1 m, and the new shield with that gap, to separate the margin from the sets. Also penalties 1, 30 and 100 under both shields, all six conditions, and assumed braking of 6, 5 and 4 m/s².

## How H6 is decided (fixed on 2 January 2027)

Written after a trial on development traffic (seed 1000, `results/part2/track_trial.csv`) and before any run of the tracker or the margins on test traffic.

- **The method.** The tracker of `highway/track.py` with its present settings. The policy reads the tracked observation, the shield reads it widened by the 0.9 quantiles of the errors in `results/part2/track_margins.csv`. This level is the smallest of 0.9, 0.99 and 0.999 tried, and with it both shields were below 0.1 collisions per 100 km in the trial. Nothing is tuned again.
- **The verdict** is on the RSS shield, the one of the first part. The shield from the reachable sets is run in the same way and reported.
- **Runs.** The five policies of "shield in training", test traffic (seed 2000), noise of the first part (gap 2 m, speed 1 m/s), 4,000 episodes per policy with the method and with the same shield on the raw observation.
- **Rate.** H6 holds only if the upper ends of both 95 % intervals for the method are below 0.1 per 100 km: the one over the five policies and the exact Poisson one for the pooled count (two shields without a collision would otherwise give an interval of no width).
- **Cost.** Mean speed on the raw observation minus mean speed with the method, paired by policy. The upper end of its 95 % interval has to be below 0.5 m/s.
- **Reported, not part of the verdict:** noise at 0.5 and 2 times this level with the same margins and with margins measured there, the share of errors inside the margins on test traffic, and missed detections once the simulator has them.

## Milestones

- [x] **5. Rare events.** Splitting and cross-entropy, tests on a model with a known rate, agreement with plain simulation, the crashes of the shield, first answer to H4.
- [x] **6. The reachable set.** Computation, the new shield, tests, comparison with RSS at test time, picture of both sets, first answer to H5.
- [ ] **7. Noisy sensors.** Tracker, margins, noise levels and missed detections, tests, first answer to H6.
- [ ] **8. Learning again.** Varied training, quantile critic and tail objective, training with the new shield, tests, first answers to H7 and H8.
- [ ] **9. Final runs and second report.** All final methods with five seeds in all conditions and in `highway-env`, rare-event rates for each, a six-page report `paper/report2.typ` and `paper/report2.pdf`, README with both parts, every number checked against the result files.

## Working rules

The rules of [plan.md](plan.md) stay in force. Added after the first part:

- `scripts/repeat_rows.py` draws stored result rows at random, computes them again in a fresh process and compares them. It is run before a result is reported, and its outcome goes into the log. A fault of this kind was found in the first part only by repeating single runs.
- No function changes a setting that another run can see. Settings are passed as arguments.
- New results get their own files (`results/part2/`). The files of the first part are not overwritten.
