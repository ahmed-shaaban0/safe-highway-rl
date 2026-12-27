# What Does Safety Cost on the Highway?

Penalties, constraints and shields for reinforcement learning in traffic.

A driving policy trained with reinforcement learning learns to go fast, and sometimes it crashes. This project compares three ways to make it safer: a larger crash penalty, a constraint on the crash rate, and a rule-based shield that blocks unsafe actions. It measures how much speed each one gives up for the same safety, and which one still works when traffic is denser or more aggressive than in training.

The full account is in the [report](paper/report.pdf).

## Main result

- **A very large crash penalty was faster than the shield, but not as safe.** At training density, penalty 100 drove at 23.9 m/s with 0.8 collisions per 100 km, the shield used in training at 23.2 m/s with none.
- **The shield kept its safety in denser and aggressive traffic.** It had no collision at any density. At twice the training density, the penalties of 10 and more had 7.1 to 66.9 collisions per 100 km and the constraints 16.0 to 100.
- **Noise breaks the shield's guarantee.** With noisy gaps and speeds it had 0.4 collisions per 100 km, and 2.3 with its least cautious setting.
- **A tuned rule-based driver was hard to beat on the ring road, not outside it.** It drove at 24.4 m/s without a collision, but had 10.8 collisions per 100 km in highway-env. It reads the true state.

![Speed against collision rate, one curve per method, in six traffic conditions](docs/trade_off.png)

Each point is one setting; the numbers in the training panel are the penalty, the constraint target, or the braking the shield assumes. Bars are 95 % bootstrap intervals over training seeds. The collision axis is linear below 1.

## Results

<!-- results start -->

### Training density

Means over five training seeds, 2,000 episodes per row, 95 % bootstrap intervals over seeds in brackets.

| Method | Collisions per 100 km | Mean speed (m/s) | Time below 1 s headway |
|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 (0 to 0) | 24.4 (24.4 to 24.5) | 78 % |
| Rule-based, brakes at most 4 m/s² | 0 (0 to 0) | 24.4 (24.4 to 24.5) | 78 % |
| Penalty 1 | 515 (491 to 541) | 31.6 (31.4 to 31.8) | 60 % |
| Penalty 3 | 183 (176 to 190) | 27.9 (27.6 to 28.2) | 69 % |
| Penalty 5 | 23.0 (15.9 to 29.5) | 25.2 (24.8 to 25.6) | 81 % |
| Penalty 10 | 5.5 (4.0 to 6.7) | 24.3 (24.0 to 24.6) | 80 % |
| Penalty 30 | 1.6 (0.7 to 2.5) | 24.2 (24.1 to 24.4) | 78 % |
| Penalty 100 | 0.8 (0.7 to 1.1) | 23.9 (23.9 to 24.0) | 80 % |
| Constraint, target 10 | 9.9 (6.9 to 12.4) | 25.0 (24.7 to 25.2) | 79 % |
| Constraint, target 2 | 2.9 (2.1 to 3.8) | 23.5 (23.2 to 23.8) | 33 % |
| Constraint, target 0.5 | 2.4 (1.7 to 3.3) | 23.1 (22.8 to 23.3) | 18 % |
| Shield in training | 0 (0 to 0) | 23.2 (23.2 to 23.2) | 0 % |
| Shield in training, assumes 6 m/s² | 0 (0 to 0) | 23.6 (23.5 to 23.6) | 0 % |
| Shield in training, assumes 5 m/s² | 0 (0 to 0) | 23.8 (23.8 to 23.9) | 1 % |
| Shield in training, assumes 4 m/s² | 0 (0 to 0) | 24.3 (24.2 to 24.3) | 78 % |
| Shield at test time, penalty 1 | 0 (0 to 0) | 23.0 (22.9 to 23.0) | 0 % |
| Shield at test time, penalty 30 | 0 (0 to 0) | 22.8 (22.7 to 23.0) | 0 % |

### Other traffic

Collisions per 100 km / mean speed in m/s. The rule-based drivers read the true state, so noise does not apply to them.

| Method | 0.5 x density | training | 1.5 x density | 2 x density | aggressive | noisy |
|---|---|---|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 / 29.6 | 0 / 24.4 | 0 / 20.3 | 0 / 16.5 | 0 / 27.2 | n/a |
| Rule-based, brakes at most 4 m/s² | 0 / 29.6 | 0 / 24.4 | 0 / 20.3 | 0 / 16.5 | 0 / 27.2 | n/a |
| Penalty 1 | 96.2 / 34.7 | 515 / 31.6 | 993 / 25.5 | 1469 / 20.4 | 356 / 33.5 | 517 / 31.6 |
| Penalty 3 | 42.3 / 33.7 | 183 / 27.9 | 377 / 22.7 | 728 / 18.4 | 146 / 30.4 | 187 / 27.8 |
| Penalty 5 | 10.2 / 31.7 | 23.0 / 25.2 | 38.9 / 20.7 | 125 / 16.8 | 27.8 / 27.7 | 37.3 / 25.3 |
| Penalty 10 | 2.5 / 30.3 | 5.5 / 24.3 | 16.5 / 20.3 | 66.9 / 16.6 | 9.3 / 26.5 | 7.1 / 24.3 |
| Penalty 30 | 0.5 / 30.1 | 1.6 / 24.2 | 6.0 / 20.2 | 45.8 / 16.5 | 3.3 / 26.4 | 1.3 / 24.2 |
| Penalty 100 | 0.5 / 29.7 | 0.8 / 23.9 | 2.8 / 20.1 | 7.1 / 16.4 | 2.0 / 26.1 | 1.0 / 23.9 |
| Constraint, target 10 | 3.6 / 31.3 | 9.9 / 25.0 | 31.2 / 20.5 | 100 / 16.7 | 14.3 / 27.4 | 14.9 / 24.9 |
| Constraint, target 2 | 1.6 / 28.0 | 2.9 / 23.5 | 6.2 / 19.9 | 21.2 / 16.1 | 7.6 / 25.8 | 2.5 / 23.5 |
| Constraint, target 0.5 | 1.1 / 26.8 | 2.4 / 23.1 | 4.7 / 19.6 | 16.0 / 15.7 | 6.1 / 25.2 | 2.1 / 23.1 |
| Shield in training | 0 / 28.0 | 0 / 23.2 | 0 / 19.6 | 0 / 16.0 | 0 / 24.7 | 0.4 / 23.0 |
| Shield in training, assumes 6 m/s² | 0 / 28.8 | 0 / 23.6 | 0 / 19.8 | 0 / 16.1 | 0 / 25.5 | 1.0 / 23.5 |
| Shield in training, assumes 5 m/s² | 0 / 29.4 | 0 / 23.8 | 0 / 19.9 | 0 / 16.2 | 0 / 26.2 | 1.1 / 23.8 |
| Shield in training, assumes 4 m/s² | 0 / 30.7 | 0 / 24.3 | 0 / 20.1 | 0 / 16.3 | 0 / 27.0 | 2.3 / 24.4 |
| Shield at test time, penalty 1 | 0 / 27.0 | 0 / 23.0 | 0 / 19.6 | 0 / 16.0 | 0 / 24.4 | 0.1 / 22.9 |
| Shield at test time, penalty 30 | 0 / 26.6 | 0 / 22.8 | 0 / 19.5 | 0 / 15.9 | 0 / 24.3 | 0 / 22.7 |

### In highway-env

Training density, no retraining, 200 episodes per row. The ring columns are from the tables above.

| Method | Collisions per 100 km, ring | Collisions per 100 km, highway-env | Speed, ring | Speed, highway-env | Crashes in highway-env |
|---|---|---|---|---|---|
| Rule-based (IDM and MOBIL) | 0 | 10.8 (6.2 to 15.5) | 24.4 | 24.3 | 28 in 266 km |
| Penalty 10 | 5.5 | 6.1 (3.7 to 9.3) | 24.3 | 23.2 | 16 in 266 km |
| Penalty 30 | 1.6 | 2.3 (0.4 to 4.2) | 24.2 | 23.1 | 6 in 272 km |
| Penalty 100 | 0.8 | 0 (0 to 0) | 23.9 | 22.9 | 0 in 275 km |
| Constraint, target 2 | 2.9 | 4.5 (2.2 to 6.7) | 23.5 | 22.8 | 12 in 268 km |
| Constraint, target 0.5 | 2.4 | 0.8 (0 to 1.5) | 23.1 | 22.5 | 2 in 269 km |
| Shield in training | 0 | 0 (0 to 0) | 23.2 | 22.7 | 0 in 272 km |
| Shield at test time, penalty 1 | 0 | 0 (0 to 0) | 23.0 | 22.5 | 0 in 270 km |
| Shield at test time, penalty 30 | 0 | 0 (0 to 0) | 22.8 | 22.4 | 0 in 268 km |

<!-- results end -->

## Hypotheses

Written before any experiment. The rules that decide them are in [docs/plan.md](docs/plan.md) and the numbers in `results/hypotheses.json`.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: at an equal collision rate, the shielded policy is faster than the policy with a larger penalty | **wrong** | Penalty 100 has 0.8 collisions per 100 km and is 0.73 m/s faster (0.68 to 0.79). |
| H2: in denser traffic the collision rate of penalty and constraint grows faster than the shield's | **partly** | The shield's stays at zero. 11 of 12 increases are clearly above it; the constraint with target 0.5 at 1.5 times the density is not (2.2 more, -0.1 to 4.8). |
| H3: a shield added at test time is as safe as one used in training, but slower | **supported** | Both without collision; 0.19 m/s slower (0.13 to 0.29). The difference is small. |

The verdict on H1 depends on the shield's assumptions. If it assumes that a car ahead brakes at most at 4 m/s² instead of 8, it drives at 24.3 m/s without a collision on the ring road, but then follows closely most of the time and is the least safe shield setting under noise.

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

The first run compiles the physics, which takes some seconds. The trained policies are in `results/policies/`; `train.py` skips the ones that are there, and the two evaluation scripts skip the rows already in their result files (delete those to run again). Other scripts: `evaluate_rules.py`, `evaluate_policies.py`, `plot_curves.py`, `benchmark.py`, `animate.py`.

## Limits

- Highway driving only, with perfect lane keeping and two textbook driver models.
- "No collision" means none in 2,742 to 2,913 km per row. It is not a proof: the shield failed under noise, and a car that cuts in can break its assumptions.
- The penalty and constraint rows are not at exactly the same collision rates as the shield, which has none.
- The shield was trained with one penalty (1) and one assumption; the other settings were only applied at test time.
- PPO settings were not tuned for any method. The constraint with target 0.5 did not reach its target.
- The shield blocks the policy's preferred action in 71 to 80 % of decisions at training density, so much of the shielded driving is the shield's.
- highway-env is run at training density only, on a straight road, with its own car settings. The observation is built by `highway/transfer.py`.

## License

[MIT](LICENSE)
