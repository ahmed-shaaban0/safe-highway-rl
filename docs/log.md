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
