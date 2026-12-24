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
