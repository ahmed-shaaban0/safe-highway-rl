# What Does Safety Cost on the Highway?

Penalties, constraints and shields for reinforcement learning in traffic.

A driving policy trained with reinforcement learning learns to go fast, and sometimes it crashes. This project compares three ways to make it safer: a larger crash penalty, a constraint on the crash rate, and a rule-based shield that blocks unsafe actions. It measures how much speed each one gives up for the same safety, and which one still works when traffic is denser or more aggressive than in training.

**Status:** in progress. The simulator, the traffic, the learning methods and the shield are finished, and 35 policies are trained. The comparison in denser and more aggressive traffic has not been run, so no hypothesis is decided yet. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md). Results are added here as the milestones are finished.

![Rule-based traffic around the agent](docs/traffic.gif)

The agent (orange) here drives by the same rules as the other cars.

## Simulator

- A three-lane ring road of 1 km. Training density is 15 cars per km and lane.
- Other cars follow the Intelligent Driver Model and change lanes with MOBIL. Each driver has its own desired speed, time headway and politeness.
- The agent has five actions: slower (-4 m/s²), keep, faster (+2 m/s²), left and right. It decides twice per second. Its top speed is 35 m/s.
- A lane change takes 1.5 s. The car occupies both lanes meanwhile and brakes for the leader in either one.
- The observation has 17 values: own speed, lane, lane change progress, and for each lane the gap and relative speed of the nearest car ahead and behind.
- The reward is the mean speed divided by 35 m/s, minus 0.05 for starting a lane change, minus the crash penalty.
- An episode lasts 60 s. Before it starts, the traffic runs for 10 s to settle.
- The physics is compiled with numba. Many roads are stepped together on one core.

```python
from highway import Action, VecHighway

env = VecHighway(n_envs=8, seed=0)
obs = env.reset()
obs, reward, terminated, truncated, info = env.step([Action.KEEP] * 8)
```

## Speed

Decisions per second on one core of a cloud machine (Intel Xeon), restarts included. From `results/speed.json`.

| Cars per km and lane | Cars | Agent keeps its speed | Random actions |
|---|---|---|---|
| 7.5 | 22 | 81,701 | 66,900 |
| 15 (training) | 45 | 38,371 | 33,254 |
| 22.5 | 68 | 29,983 | 20,812 |
| 30 | 90 | 24,031 | 15,320 |

Random actions crash often, so more time goes into starting new episodes.

## Rule-based drivers

2000 episodes of 60 s at training density, on development traffic. From `results/rules.json`.

| Driver | Mean speed (m/s) | Collisions per 100 km | Time below 1 s headway | Lane changes per km |
|---|---|---|---|---|
| IDM, stays in lane | 23.3 | 0.0 | 0.00 % | 0.00 |
| IDM and MOBIL | 23.5 | 0.0 | 0.09 % | 0.25 |

The rule-based drivers control their acceleration continuously. The learned policies will choose among the five actions. The settings of the rule-based drivers are not tuned yet.

## Learned drivers

PPO with a 2 x 128 tanh network, written in NumPy (`highway/ppo.py`). Each method is trained with 5 seeds for 6 million decisions (about 830 hours of driving) at training density.

- **Crash penalty** of 1, 3, 10 or 30. One second of driving at top speed is worth 2.
- **Constraint** (PPO-Lagrangian): at most 2 or 10 collisions per 100 km. The price of a crash is learned.
- **Shield** (`highway/shield.py`): an action is allowed only if the RSS distances hold after it. It sees what the policy sees. It assumes that a car ahead brakes at most at 8 m/s² and that a car behind brakes at least at 4 m/s².

A crash costs its penalty and nothing else: the value of the next episode is added to it, so ending an episode early is not a second punishment.

![Learning curves](docs/learning_curves.png)

Curves are means over 5 seeds of the training data, smoothed; the bands span the seeds.

First numbers, on development traffic at training density: 500 episodes per policy, most likely action, mean over 5 seeds with the lowest and highest seed in brackets. From `results/learning.json`.

| Method | Collisions per 100 km | Mean speed (m/s) | Time below 1 s headway |
|---|---|---|---|
| Penalty 1 | 414 (390 to 440) | 31.2 | 42 % |
| Penalty 3 | 158 (144 to 176) | 28.1 | 61 % |
| Penalty 10 | 3.8 (0.8 to 5.2) | 24.6 | 75 % |
| Penalty 30 | 1.0 (0.4 to 2.8) | 24.4 | 72 % |
| Constraint, target 10 | 9.5 (5.3 to 12.6) | 25.1 | 74 % |
| Constraint, target 2 | 1.9 (0.9 to 3.6) | 23.8 | 26 % |
| Shield in training, penalty 1 | 0 | 23.3 | 0.0 % |
| Shield at test time only, penalty 1 | 0 | 23.2 | 0.0 % |
| Shield at test time only, penalty 30 | 0 | 23.0 | 0.1 % |

- The shielded drivers had no collision in about 3,500 km each. This is not a proof: a car that cuts in can break the assumptions.
- The shield is cautious. The shielded drivers are slower than the rule-based driver with lane changes (23.5 m/s).
- Without the shield, the policies with few collisions still follow closely for much of the time.
- The methods have different collision rates, so their speeds cannot be compared directly yet.

## Run it

Python 3.10 or newer.

```
pip install -r requirements.txt
pytest
python scripts/evaluate_rules.py
python scripts/train.py             # about 40 minutes on 4 cores
python scripts/evaluate_policies.py
python scripts/plot_curves.py
python scripts/benchmark.py
python scripts/animate.py
```

The first run compiles the physics, which takes some seconds. The trained policies are in `results/policies/`; `train.py` skips the ones that are there.

## License

[MIT](LICENSE)
