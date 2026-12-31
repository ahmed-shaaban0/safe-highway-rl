# Research plan, part 3: real drivers, worst drivers, and proofs

Written on 31 December 2026, before any experiment of this part. Part 1 is in [plan.md](plan.md), part 2 in [plan2.md](plan2.md). Milestones 7 to 9 of part 2 come first. Papers read for this part are in [papers.md](papers.md).

## What is left open

- **The other drivers are invented.** The shield is safe because the simulated cars keep its assumptions. Do real drivers keep them?
- **Nobody tries to break it.** Part 2 looks for rare events in ordinary traffic. A driver that looks for the weak point is a harder test.
- **Counting is not proving.** No collision in so many kilometres says little about the next situation. For a small network some statements can be proved.

## Data

- Simulator, policies and results of parts 1 and 2.
- **Argoverse 2 motion forecasting** (Wilson et al., 2023; licence CC BY-NC-SA 4.0, so only counts and fitted parameters go into this repository): real cars around a test vehicle, 11 s at 10 Hz, with lane maps. No sign-in needed: `https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/<train|val>/<id>/`, list with `?list-type=2&prefix=...`. A scenario has about 0.2 MB. City traffic, so only roads with several lanes in one direction and speeds above 12 m/s are used, and the difference to a motorway is said wherever it matters.
- **The part `val` stays closed until milestone 16.** Everything before uses a random sample of `train`.

## Questions and hypotheses

- **H9, do real drivers keep the assumptions?** Braking harder than the shield assumes happens in fewer than one of 1,000 minutes of following another car. Cutting in with less than the shield's smallest gap is at least ten times as frequent.
- **H10, traffic with real parameters.** With driver parameters fitted to the recordings the policy without a shield collides at least twice as often as in the traffic of part 1. With the shield the rate stays below 0.1 per 100 km, for at most 1 m/s.
- **H11, a driver that wants the crash.** An opponent trained only on critical moments (Feng et al., 2023) needs at least ten times fewer kilometres than plain simulation for the same relative error, and its reweighted estimate agrees with the splitting of part 2. Against the shield it finds crashes only by breaking the assumptions.
- **H12, proofs.** For at least 90 % of the states with a gap shorter than the braking distance, bounds on the network (Xu et al., 2020; Wang et al., 2021) prove that the policy does not accelerate. Policies trained with the shield have a larger proven share than those trained with a penalty.
- **H13, limits instead of prices.** Training with a limit on the expected cost (Stooke et al., 2020) or with a reachability constraint (Yu et al., 2022) gives a better trade-off between speed and collisions than the best fixed penalty and the tail objective of part 2.
- **H14, the final driver.** The best policy with the shield, set with the parameters of real drivers, is faster than a careful rule-based driver with the same shield at the same collision rate.

How each hypothesis is decided is added here, with the date, before its test runs.

## Methods

1. **Recordings.** Reader, lanes, who follows whom, cut-ins, gaps, braking with its measuring error (Punzo et al., 2011, on why speeds and accelerations from positions need care). Rates with intervals over scenarios.
2. **Fitting.** Driver models with a distribution of parameters, not one mean driver; checked by how well following distances and lane changes of other recordings are met.
3. **Opponent.** One of the other cars is controlled by a policy that changes the odds of ordinary actions only in critical moments; every episode keeps its weight. Also adaptive stress testing (Lee et al., 2018; Koren et al., 2019) as the simpler relative.
4. **Proofs.** The policy network exported, boxes of states, bound propagation with splitting. Each box ends as proved, as broken with a real counterexample, or as open. A counterexample is always replayed in the simulator.
5. **Training with limits.** Same number of steps and seeds as the penalties of part 1.
6. **A film and a map.** One page with the worst found crash without shield, the same start with shield, and the proven part of the state space.

## Milestones

- [ ] **10. Real drivers.** Reader, events, rates, first answer to H9.
- [ ] **11. Real traffic.** Fitted drivers, all policies again, first answer to H10.
- [ ] **12. The opponent.** Training on critical moments, weights, comparison with splitting, first answer to H11.
- [ ] **13. Proofs.** Bounds, splitting, counterexamples, first answer to H12.
- [ ] **14. Limits instead of prices.** Two methods, first answer to H13.
- [ ] **15. The final driver.** Best policy, shield with real parameters, rule-based driver, frozen before milestone 16.
- [ ] **16. Final runs and paper.** The closed recordings opened once, H14, statistics, a paper of about eight pages (`paper/paper.typ`, `paper/paper.pdf`) on all three parts, README that a stranger understands in two minutes, every number checked against the result files.

## Small steps

- a paper from [papers.md](papers.md) read and noted, with one of its claims checked in the simulator
- one kind of event counted in 500 recordings, with a picture of three of them
- the proven share for one slice of the state space as a figure
- repeated runs with other seeds for the result with the widest interval; one ablation of the shield
- one crash taken apart second by second: who did what, and which rule would have helped
- faster or simpler code for the slowest module, with a test that the results stay the same
- a figure or table of the README redrawn so that its message is clear without the text

## Working rules

As in [plan2.md](plan2.md).
