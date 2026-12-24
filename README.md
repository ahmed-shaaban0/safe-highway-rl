# What Does Safety Cost on the Highway?

Penalties, constraints and shields for reinforcement learning in traffic.

A driving policy trained with reinforcement learning learns to go fast, and sometimes it crashes. This project compares three ways to make it safer: a larger crash penalty, a constraint on the crash rate, and a rule-based shield that blocks unsafe actions. It measures how much speed each one gives up for the same safety, and which one still works when traffic is denser or more aggressive than in training.

**Status:** in progress. The simulator and the traffic are finished. No policy has been trained yet. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md). Results are added here as the milestones are finished.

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

## Run it

Python 3.10 or newer.

```
pip install -r requirements.txt
pytest
python scripts/evaluate_rules.py
python scripts/benchmark.py
python scripts/animate.py
```

The first run compiles the physics, which takes some seconds.

## License

[MIT](LICENSE)
