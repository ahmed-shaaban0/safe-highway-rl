# What Does Safety Cost on the Highway?

Penalties, constraints and shields for reinforcement learning in traffic.

A driving policy trained with reinforcement learning learns to go fast, and sometimes it crashes. This project compares three ways to make it safer: a larger crash penalty, a constraint on the crash rate, and a rule-based shield that blocks unsafe actions. It measures how much speed each one gives up for the same safety, and which one still works when traffic is denser or more aggressive than in training.

The full account is in the [report](paper/report.pdf).

## Main result

- **A very large crash penalty was faster than the shield, but not as safe.** At training density, penalty 100 drove at 24.3 m/s with 0.4 collisions per 100 km, the shield used in training at 23.4 m/s with none.
- **The shield kept its safety in denser and aggressive traffic.** It had no collision at any density. At twice the training density, the penalties of 10 and more had 6.3 to 59.9 collisions per 100 km and the constraints 8.5 to 97.7.
- **Noise breaks the shield's guarantee.** With noisy gaps and speeds it had 0.5 collisions per 100 km, and 2.4 with its least cautious setting.
- **A tuned rule-based driver was hard to beat on the ring road, not outside it.** It drove at 24.6 m/s without a collision, but had 10.8 collisions per 100 km in highway-env. It reads the true state.

![Speed against collision rate, one curve per method, in six traffic conditions](docs/trade_off.png)

Each point is one setting; the numbers in the training panel are the penalty, the constraint target, or the braking the shield assumes. Bars are 95 % bootstrap intervals over training seeds. The collision axis is linear below 1.

## Results

<!-- results start -->

### Training density

Means over five training seeds, 2,000 episodes per row, 95 % bootstrap intervals over seeds in brackets.

| Method | Collisions per 100 km | Mean speed (m/s) | Time below 1 s headway |
|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 (0 to 0) | 24.6 (24.6 to 24.6) | 69 % |
| Rule-based, brakes at most 4 m/s² | 0 (0 to 0) | 24.6 (24.6 to 24.6) | 69 % |
| Penalty 1 | 410 (395 to 426) | 31.3 (31.1 to 31.4) | 42 % |
| Penalty 3 | 155 (150 to 161) | 28.0 (27.7 to 28.2) | 62 % |
| Penalty 5 | 21.4 (13.2 to 29.0) | 25.4 (24.9 to 25.9) | 76 % |
| Penalty 10 | 3.9 (2.5 to 4.9) | 24.6 (24.2 to 24.8) | 74 % |
| Penalty 30 | 0.9 (0.2 to 1.8) | 24.4 (24.2 to 24.6) | 71 % |
| Penalty 100 | 0.4 (0.1 to 0.8) | 24.3 (24.2 to 24.4) | 71 % |
| Constraint, target 10 | 7.5 (5.5 to 9.1) | 25.2 (24.9 to 25.5) | 73 % |
| Constraint, target 2 | 2.3 (1.5 to 3.1) | 23.8 (23.4 to 24.1) | 24 % |
| Constraint, target 0.5 | 1.4 (0.8 to 2.2) | 23.3 (23.0 to 23.6) | 11 % |
| Shield in training | 0 (0 to 0) | 23.4 (23.4 to 23.5) | 0 % |
| Shield in training, assumes 6 m/s² | 0 (0 to 0) | 23.8 (23.8 to 23.8) | 0 % |
| Shield in training, assumes 5 m/s² | 0 (0 to 0) | 24.2 (24.1 to 24.2) | 1 % |
| Shield in training, assumes 4 m/s² | 0 (0 to 0) | 24.9 (24.9 to 25.0) | 62 % |
| Shield at test time, penalty 1 | 0 (0 to 0) | 23.2 (23.2 to 23.3) | 0 % |
| Shield at test time, penalty 30 | 0 (0 to 0) | 23.1 (22.9 to 23.2) | 0 % |

### Other traffic

Collisions per 100 km / mean speed in m/s. The rule-based drivers read the true state, so noise does not apply to them.

| Method | 0.5 x density | training | 1.5 x density | 2 x density | aggressive | noisy |
|---|---|---|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 / 29.6 | 0 / 24.6 | 0 / 20.6 | 0 / 16.7 | 0 / 27.3 | n/a |
| Rule-based, brakes at most 4 m/s² | 0 / 29.6 | 0 / 24.6 | 0 / 20.6 | 0 / 16.7 | 0 / 27.3 | n/a |
| Penalty 1 | 87.9 / 34.6 | 410 / 31.3 | 669 / 26.1 | 947 / 21.4 | 292 / 33.1 | 409 / 31.3 |
| Penalty 3 | 37.4 / 33.7 | 155 / 28.0 | 303 / 23.1 | 561 / 19.0 | 138 / 30.5 | 160 / 28.0 |
| Penalty 5 | 8.8 / 31.9 | 21.4 / 25.4 | 36.0 / 20.9 | 109 / 17.0 | 25.1 / 27.9 | 33.1 / 25.5 |
| Penalty 10 | 1.4 / 30.6 | 3.9 / 24.6 | 13.4 / 20.5 | 59.9 / 16.7 | 7.0 / 26.8 | 6.6 / 24.6 |
| Penalty 30 | 0.5 / 30.5 | 0.9 / 24.4 | 4.7 / 20.4 | 43.6 / 16.6 | 2.2 / 26.7 | 0.9 / 24.4 |
| Penalty 100 | 0.3 / 30.5 | 0.4 / 24.3 | 1.4 / 20.3 | 6.3 / 16.5 | 1.4 / 26.5 | 0.6 / 24.3 |
| Constraint, target 10 | 3.1 / 31.5 | 7.5 / 25.2 | 27.6 / 20.7 | 97.7 / 16.9 | 15.4 / 27.7 | 12.7 / 25.2 |
| Constraint, target 2 | 1.2 / 28.2 | 2.3 / 23.8 | 3.9 / 20.1 | 12.3 / 16.2 | 5.6 / 26.0 | 1.4 / 23.7 |
| Constraint, target 0.5 | 0.9 / 27.1 | 1.4 / 23.3 | 3.2 / 19.8 | 8.5 / 15.9 | 4.6 / 25.4 | 1.0 / 23.3 |
| Shield in training | 0 / 28.4 | 0 / 23.4 | 0 / 19.8 | 0 / 16.2 | 0 / 25.3 | 0.5 / 23.4 |
| Shield in training, assumes 6 m/s² | 0 / 29.4 | 0 / 23.8 | 0 / 20.0 | 0 / 16.3 | 0 / 26.2 | 0.6 / 23.8 |
| Shield in training, assumes 5 m/s² | 0 / 30.4 | 0 / 24.2 | 0 / 20.1 | 0 / 16.4 | 0 / 26.7 | 1.3 / 24.2 |
| Shield in training, assumes 4 m/s² | 0 / 31.9 | 0 / 24.9 | 0 / 20.4 | 0 / 16.5 | 0 / 27.6 | 2.4 / 24.9 |
| Shield at test time, penalty 1 | 0 / 27.5 | 0 / 23.2 | 0 / 19.8 | 0 / 16.2 | 0 / 25.0 | 0.4 / 23.2 |
| Shield at test time, penalty 30 | 0 / 27.0 | 0 / 23.1 | 0 / 19.7 | 0 / 16.1 | 0 / 24.8 | 0 / 23.0 |

### In highway-env

Training density, no retraining, 200 episodes per row. The ring columns are from the tables above.

| Method | Collisions per 100 km, ring | Collisions per 100 km, highway-env | Speed, ring | Speed, highway-env | Crashes in highway-env |
|---|---|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 | 10.8 (6.2 to 15.5) | 24.6 | 24.3 | 28 in 266 km |
| Penalty 10 | 3.9 | 6.1 (3.7 to 9.3) | 24.6 | 23.2 | 16 in 266 km |
| Penalty 30 | 0.9 | 2.3 (0.4 to 4.2) | 24.4 | 23.1 | 6 in 272 km |
| Penalty 100 | 0.4 | 0 (0 to 0) | 24.3 | 22.9 | 0 in 275 km |
| Constraint, target 2 | 2.3 | 4.5 (2.2 to 6.7) | 23.8 | 22.8 | 12 in 268 km |
| Constraint, target 0.5 | 1.4 | 0.8 (0 to 1.5) | 23.3 | 22.5 | 2 in 269 km |
| Shield in training | 0 | 0 (0 to 0) | 23.4 | 22.7 | 0 in 272 km |
| Shield at test time, penalty 1 | 0 | 0 (0 to 0) | 23.2 | 22.5 | 0 in 270 km |
| Shield at test time, penalty 30 | 0 | 0 (0 to 0) | 23.1 | 22.4 | 0 in 268 km |

<!-- results end -->

## Hypotheses

Written before any experiment. The rules that decide them are in [docs/plan.md](docs/plan.md) and the numbers in `results/hypotheses.json`.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: at an equal collision rate, the shielded policy is faster than the policy with a larger penalty | **wrong** | Penalty 100 has 0.4 collisions per 100 km and is 0.87 m/s faster (0.77 to 0.95). Penalty 30 has 0.9 and is 0.96 m/s faster (0.79 to 1.13). |
| H2: in denser traffic the collision rate of penalty and constraint grows faster than the shield's | **partly** | The shield's stays at zero. 11 of 12 increases are clearly above it; the constraint with target 0.5 at 1.5 times the density is not (1.8 more, -0.3 to 4.8). |
| H3: a shield added at test time is as safe as one used in training, but slower | **supported** | Both without collision; 0.18 m/s slower (0.14 to 0.24). The difference is small. |

The verdict on H1 depends on the shield's assumptions. If it assumes that a car ahead brakes at most at 4 m/s² instead of 8, it drives at 24.9 m/s without a collision on the ring road, but then follows closely most of the time and is the least safe shield setting under noise.

![Collision rate against traffic density](docs/density.png)

## How it works

![Rule-based traffic around the agent](docs/traffic.gif)

The agent (orange) here drives by the same rules as the other cars.

**Simulator** (`highway/sim.py`, compiled with numba):

- A 3-lane ring road of 1 km. Training density is 15 cars per km and lane.
- Other cars follow the Intelligent Driver Model and change lanes with MOBIL. Each driver has its own desired speed, time headway and politeness.
- The agent has five actions: slower (-4 m/s²), keep, faster (+2 m/s²), left and right. It decides 2 times per second. Its top speed is 35 m/s.
- It sees 17 values: own speed, lane, lane change progress, and for each lane the gap and relative speed of the nearest car ahead and behind, up to 100 m.

**Drivers:**

- **Rule-based:** IDM and MOBIL with a headway of 0.25 s, tuned on development traffic. A second version brakes at most as hard as the learned drivers.
- **Crash penalty:** PPO (`highway/ppo.py`, NumPy) with a penalty of 1, 3, 5, 10, 30 or 100. One second at top speed is worth 2.
- **Constraint** (PPO-Lagrangian): at most 0.5, 2 or 10 collisions per 100 km. The price of a crash is learned.
- **Shield** (`highway/shield.py`): an action is allowed only if the RSS distances hold after it. It sees what the policy sees. By default it assumes that a car ahead brakes at most at 8 m/s² and that a car behind brakes at least at 4 m/s².

Each learned method is trained with 5 seeds for 6 million decisions at training density. Evaluation uses test traffic: the training density, 0.5, 1.5 and 2 times it, aggressive drivers, and noisy observations. The best settings also drive, without retraining, in [highway-env](https://github.com/Farama-Foundation/HighwayEnv).

![Learning curves](docs/learning_curves.png)

Learning curves, means over seeds of the training data, smoothed; the bands span the seeds.

**Speed** of the simulator, decisions per second on one CPU core at training density: 38,371 when the agent keeps its speed, 33,254 with random actions.

## Run it

Python 3.10 or newer.

```
pip install -r requirements.txt
pytest
python scripts/train.py             # the longest step
python scripts/tune_rules.py
python scripts/run_experiments.py
python scripts/run_transfer.py
python scripts/analyse.py           # tables, figures, hypotheses
python scripts/report.py            # paper/report.pdf
python scripts/check_numbers.py     # numbers in the texts against the results
```

The first run compiles the physics, which takes some seconds. The trained policies are in `results/policies/`; `train.py` skips the ones that are there, and the two evaluation scripts skip the rows already in their result files (delete those to run again). Other scripts: `repeat_rows.py` (computes random result rows again), `evaluate_rules.py`, `evaluate_policies.py`, `plot_curves.py`, `benchmark.py`, `animate.py`.

## Second part

The work goes on with very rare collisions, a less cautious shield and noisy sensors: see the [plan](docs/plan2.md) and the [lab log](docs/log.md). The [plan of the third part](docs/plan3.md) turns to recorded drivers, an opponent that looks for crashes and proofs about the policy. `scripts/rare_events.py`, `reach_experiments.py`, `reach_safety.py` and the two `analyse_` scripts for them belong to it, and the results are in a folder of their own.

## Limits

- Highway driving only, with perfect lane keeping and two textbook driver models.
- "No collision" means none in 2,768 to 2,990 km per row. It is not a proof: the shield failed under noise, and a car that cuts in can break its assumptions.
- The penalty and constraint rows are not at exactly the same collision rates as the shield, which has none.
- The shield was trained with one penalty (1) and one assumption; the other settings were only applied at test time.
- PPO settings were not tuned for any method. The constraint with target 0.5 did not reach its target.
- The shield blocks the policy's preferred action in 67 to 78 % of decisions at training density, so much of the shielded driving is the shield's.
- highway-env is run at training density only, on a straight road, with its own car settings. The observation is built by `highway/transfer.py`.

## License

[MIT](LICENSE)
