// Numbers are not typed here: they are read from the result files.
// Build with: python scripts/report.py
#let numbers = json("../results/report_numbers.json")
#let v(key) = numbers.at(key)

#set document(title: "What does safety cost on the highway?",
  author: "Ahmed Shaaban")
#set page(paper: "a4", margin: (x: 1.5cm, y: 1.6cm), numbering: "1",
  columns: 2)
#set columns(gutter: 0.6cm)
#set text(font: "Libertinus Serif", size: 9.6pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.1em, below: 0.7em)
#show heading.where(level: 1): set text(size: 11.5pt)
#show heading.where(level: 2): set text(size: 10pt)
#show figure.caption: set text(size: 8.5pt)
#set table(stroke: none, inset: (x: 5pt, y: 1.8pt))

#let results-table(key, widths, size: 7.8pt) = {
  let rows = numbers.at(key)
  set text(size: size)
  set par(justify: false)
  table(
    columns: widths,
    align: (x, y) => if x == 0 { left } else { center },
    table.hline(),
    table.header(..rows.first().map(c => strong(c))),
    table.hline(stroke: 0.5pt),
    ..rows.slice(1).flatten(),
    table.hline(),
  )
}

// body
#place(top + center, scope: "parent", float: true, clearance: 1.4em)[
  #text(size: 17pt, weight: "bold")[What does safety cost on the highway?]

  #text(size: 11pt)[Penalties, constraints and shields for reinforcement
  learning in traffic]

  #text(size: 11pt)[Ahmed Shaaban]
]

#align(center)[*Abstract*]

A driving policy trained with reinforcement learning learns to go fast, and
sometimes it crashes. We compare three ways to make it safer: a larger crash
penalty, a constraint on the crash rate, and a shield built on the
Responsibility-Sensitive Safety (RSS) distances. The test bed is a three-lane
ring road, with a second simulator as a check. At training density a crash
penalty of 100 drove at #v("speed.p100.density_1") m/s with
#v("rate.p100.density_1") collisions per 100 km, and the shield used during
training drove at #v("speed.sh8.density_1") m/s with none. So our first
hypothesis, that the shield is faster at equal safety, was wrong. At twice the
training density the same penalty had #v("rate.p100.density_2") collisions per
100 km and the shield still had none. With noisy measurements the shield's
guarantee no longer held. A tuned rule-based driver was as fast as the careful
learned ones on the ring road, but not safe in the second simulator.

= Question

How much speed does each way of making a learned driver safer give up for the
same safety, and which one still works when traffic is denser or more
aggressive than in training? Three hypotheses were written down before any
experiment:

- *H1.* At an equal collision rate, the shielded policy drives faster than the
  policy with a larger crash penalty.
- *H2.* The penalty and the constraint are fitted to the training traffic, so
  their collision rate grows faster than the shield's when density goes up.
- *H3.* A shield added only at test time is as safe as one used during
  training, but slower, because the policy never learned to plan around it.

= Related work

Our policies are trained with proximal policy optimisation (PPO)
@schulman2017, which limits each update through a clipped objective, and
generalised advantage estimation @schulman2016.

A safety demand can be stated as a limit on an expected cost. Constrained
policy optimisation solves this with a trust region method @achiam2017. A
simpler way is a Lagrange multiplier that puts a learned price on the cost;
PPO with such a multiplier is one of the baselines in the Safety Gym benchmark
@ray2019. Plain multiplier updates can oscillate and overshoot the limit,
which PID control of the multiplier reduces @stooke2020.

A shield instead restricts what the agent can do: it is synthesised from a
specification and corrects or limits actions while the agent learns or runs
@alshiekh2018. A survey of provably safe reinforcement learning groups such
methods into action replacement, projection and masking @krasowski2023. Ours
is a mask. Its rule comes from RSS, which defines safe distances from assumed
response times and braking abilities @shalev2017.

Traffic follows the Intelligent Driver Model (IDM) for speed @treiber2000 and
MOBIL for lane changes @kesting2007. The second simulator is highway-env
@leurent2018. With few training runs, interval estimates say more than point
values @agarwal2021.

= Method

== Road and traffic

The road is a ring of #v("length_km") km with #v("lanes") lanes. At training
density it holds #v("cars") cars, #v("density") per km and lane. Physics runs
at #v("physics_hz") Hz and the agent decides #v("decision_hz") times per
second. Each other driver draws a desired speed of #v("drivers.speed") m/s, a
time headway of #v("drivers.headway") s and a politeness of
#v("drivers.polite"). Maximum acceleration is #v("drivers.accel") m/s² and
comfortable braking #v("drivers.brake") m/s², with at most #v("hard_brake")
m/s² in an emergency. An episode lasts #v("episode_s") s, after
#v("warmup_s") s in which the traffic settles.

The agent has five actions: slower (#v("slower") m/s² of braking), keep,
faster (#v("faster") m/s²), left and right. Its top speed is #v("v_max") m/s.
A lane change takes #v("change_s") s and occupies both lanes meanwhile. It
observes #v("obs") values: its speed, lane and lane change progress, and for
each lane the gap and relative speed of the nearest car ahead and behind,
within #v("view") m. The reward per decision is the mean speed over the top
speed, minus #v("change_cost") for starting a lane change, minus the crash
penalty. One second at top speed is therefore worth #v("full_speed_second").

== Drivers compared

*Rule-based.* The agent drives by IDM and MOBIL. Headway and politeness were
tuned on development traffic: the fastest setting without a collision has a
headway of #v("rules.headway") s, the shortest tried. It reads the true state
of all cars, so measurement noise does not reach it. It may also brake as hard
as the traffic model allows, so a second version is limited to the
#v("slower") m/s² of the learned drivers and tuned in the same way.

*Crash penalty.* PPO with penalties of #v("penalties").

*Constraint.* PPO with no penalty but a learned price on crashes, which rises
while the crash rate is above its target. The targets are #v("targets")
collisions per 100 km.

*Shield.* An action is allowed only if the RSS distances hold after it. For a
rear car at speed $v_r$ that keeps acceleration $a$ for the response time
$rho$ and then brakes with $b_r$, behind a car at speed $v_f$ braking with
$b_f$, the gap must exceed
$ d = v_r rho + 1/2 a rho^2 + (v_r + a rho)^2 / (2 b_r) - v_f^2 / (2 b_f), $
and a minimum of #v("rss.min_gap") m (a car that stops within $rho$ is treated
accordingly). We use $rho$ = #v("rss.response") s. The agent brakes with
#v("rss.ego_brake") m/s². A car ahead is assumed to brake with at most
#v("rss.front_brake") m/s², a car behind to accelerate with up to
#v("rss.rear_accel") m/s² and then brake with at least #v("rss.rear_brake")
m/s². A lane change needs safe gaps ahead in both lanes and behind in the new
one. If nothing is allowed, the agent brakes. The shield reads the same
observation as the policy. It is used in two ways: during training and test
(penalty 1), or added at test time to policies trained without it. Less
cautious versions, assuming the car ahead brakes at most at
#v("front_brakes") m/s², were run at test time.

== Training

The networks have two layers of #v("hidden") tanh units, written in NumPy.
Each method is trained with #v("seeds") seeds for #v("steps_million") million
decisions, about #v("driving_hours") hours of driving, at training density
only. Settings, the same for all methods: discount #v("gamma"), advantage
parameter #v("lam"), clip #v("clip"), entropy weight #v("entropy"), learning
rate #v("lr") falling to a tenth, batches of #v("batch") decisions in
minibatches of #v("minibatch"), #v("epochs") epochs. They were not tuned for
any method. A crash ends the episode but costs only its penalty: the value of
the next episode is added, so that ending early is not a second punishment.
The #v("runs") runs took #v("train_hours") hours on four CPU cores.

= Experiments

*Conditions.* Density #v("densities") times the training value; aggressive
drivers (headway #v("aggressive.headway") s, acceleration
#v("aggressive.accel") m/s², braking #v("aggressive.brake") m/s², little
politeness); and noisy observations (standard deviation #v("noise.gap") m on
gaps and #v("noise.speed") m/s on speeds).

*Protocol.* Policies take their most likely action. Each method and condition
gets #v("episodes") episodes, split over the #v("seeds") training seeds, on
traffic not used before. All methods meet the same traffic. An episode ends at
a crash of the agent. We report collisions per 100 km driven, mean speed and
the share of time below #v("close_s") s headway.

*Statistics.* Intervals are #v("level") % percentile bootstrap intervals over
seeds, with #v("resamples") resamples. With #v("seeds") seeds they are rough.
The rule-based drivers have no training seeds; their intervals show only the
variation between blocks of traffic.

*Decision rules*, fixed after the development results and before any run on
test traffic. H1 compares the shield used in training with every penalty
setting whose collision rate at training density is at most one per 100 km
above the shield's: supported if the shield is faster than each, wrong if one
is faster than the shield. H2 takes, for penalties of 10 and more and each
constraint, the increase in collision rate from training density to one and a half and
twice that, minus the shield's increase: supported if every interval is above
zero, wrong if none is, otherwise partly. H3 compares, for penalty 1, the
shield added at test time with the shield used in training: it must be within
one collision per 100 km and slower.

*Second simulator.* Without retraining, the careful settings drive
#v("hw_episodes") episodes each in highway-env at training density, on a
straight road with its cars and physics. Our code places the traffic, turns
actions into commands and builds the observation.

#place(top, scope: "parent", float: true)[
  #figure(
    image("../docs/trade_off.png", width: 100%),
    caption: [Speed against collision rate in six conditions, one curve per
      method. Numbers in the training panel are the penalty, the target, or
      the braking the shield assumes for a car ahead. Bars are bootstrap
      intervals over seeds. The collision axis is linear below one.],
  ) <trade>
]

= Results

== Training density

@main and @trade show the trade-off. A small penalty buys speed with crashes:
penalty 1 reaches #v("speed.p1.density_1") m/s with #v("rate.p1.density_1")
collisions per 100 km. Penalty 10 brings the rate to
#v("rate.p10.density_1") at #v("speed.p10.density_1") m/s, and penalty 100 brings
it to #v("rate.p100.density_1") at #v("speed.p100.density_1") m/s. Past penalty 10,
safety improves at little cost in speed.

The constraint helped only at its loose target. With target 10 it reached
#v("rate.c10.density_1") collisions per 100 km at #v("speed.c10.density_1") m/s,
slightly above the penalty curve. With target 2 it reached
#v("rate.c2.density_1") at #v("speed.c2.density_1") m/s, which penalty 30
beats on both. With target 0.5 the rate stayed at #v("rate.c05.density_1"),
above the target.

No shielded driver had a collision, over #v("km_min") to #v("km_max") km per
row. That bounds the rate at about #v("zero_bound") per 100 km, not at zero.
The price is speed: with the cautious default the shield drove at
#v("speed.sh8.density_1") m/s. Assuming less hard braking ahead recovers it,
up to #v("speed.sh4.density_1") m/s at #v("rss.rear_brake") m/s², but the
share of time below #v("close_s") s headway then rises from
#v("close.sh8.density_1") % to #v("close.sh4.density_1") %. The shield is not
a small correction: it blocked the policy's preferred action in
#v("shield_share_low") to #v("shield_share_high") % of decisions.

The rule-based driver also had no collision, at
#v("speed.rules.density_1") m/s. Only the least cautious shield was faster
without one. Limiting its braking changed nothing here
(#v("speed.rules_limited.density_1") m/s,
#v("rate.rules_limited.density_1") collisions), because it seldom needs to
brake hard. It does follow closely, #v("close.rules.density_1") % of the time
below #v("close_s") s.

#place(top + center, scope: "parent", float: true)[
  #figure(
    results-table("table_main", (auto,) * 4),
    caption: [Training density. Means over seeds, bootstrap intervals in
      brackets, #v("episodes") episodes per row.],
  ) <main>
]

== Other traffic

@other lists all conditions. Denser traffic is where the learned penalties and
constraints fail (@density). At twice the training density the collisions per 100 km
were #v("rate.p10.density_2") for penalty 10, #v("rate.p30.density_2") for
penalty 30, #v("rate.p100.density_2") for penalty 100 and
#v("rate.c2.density_2") for target 2. The shield had none at any
density. Its speed fell with density as everyone's did, to
#v("speed.sh8.density_2") m/s against #v("speed.p100.density_2") m/s for
penalty 100.

Aggressive drivers raised the rates less than the double density did: to
#v("rate.p100.aggressive") for penalty 100 and #v("rate.c2.aggressive") for
target 2, with the shield still at zero.

Noise is different. It changed the learned drivers without a shield much less
than the double density did (penalty 100: #v("rate.p100.noisy")), but it broke the
shield: #v("rate.sh8.noisy") collisions per 100 km with the default and
#v("rate.sh4.noisy") with the least cautious setting. All
#v("noisy_shield.crashes") crashes of shielded drivers under noise happened
during a lane change. The shield
takes each measurement as exact and keeps no margin for error.

#place(bottom, scope: "parent", float: true)[
  #figure(
    results-table("table_conditions", (2.4fr,) + (1fr,) * 6),
    caption: [All conditions: collisions per 100 km / mean speed in m/s. The
      rule-based drivers read the true state, so noise does not apply.],
  ) <other>
]

#place(top, scope: "parent", float: true)[
  #figure(
    image("../docs/density.png", width: 82%),
    caption: [Collision rate against traffic density. Bands are bootstrap
      intervals over seeds.],
  ) <density>
]

== Second simulator

In highway-env (@env) the shielded drivers again had no collision, and the
penalty and constraint policies kept roughly their order, although they had
never seen these cars. Penalty 100 had no collision in
#v("hw.km.p100") km and was slightly faster than the shield
(#v("hw.speed.p100") against #v("hw.speed.sh8") m/s). The rule-based driver
did not carry over: with the headway tuned on the ring road it had
#v("hw.crashes.rules") collisions in #v("hw.km.rules") km. A rule tuned until
it is just safe in one simulator may have no margin in another. No method was
tuned again for highway-env.

#place(top, scope: "parent", float: true)[
  #figure(
    results-table("table_transfer", (2.4fr,) + (1.2fr,) * 5),
    caption: [highway-env at training density, no retraining,
      #v("hw_episodes") episodes per row.],
  ) <env>
]

= Hypotheses

*H1: #v("H1.verdict").* Two settings come within reach of the shield's
collision rate, and both are faster than the shield: penalty 100 by
#v("H1.faster") m/s (interval #v("H1.faster_ci")) and penalty 30 by
#v("H1.faster_30") m/s (#v("H1.faster_30_ci")). Two things limit this finding.
The rates are close but not equal: the penalty policies still crash and the
shield did not.
And the verdict depends on what the shield assumes. With a car ahead braking
at most at #v("rss.rear_brake") m/s² it drives at
#v("speed.sh4.density_1") m/s without a collision on the ring road, faster
than both, at the price of close following and the worst result of the shields
under noise. That setting was not part of the decision rule.

*H2: #v("H2.verdict").* The shield's collision rate did not rise at all.
#v("H2.above") of #v("H2.total") increases are clearly above it. The exception
is the constraint with target 0.5 at one and a half times the density, with
#v("H2.weak") more collisions per 100 km (interval #v("H2.weak_ci")).

*H3: #v("H3.verdict").* Neither form of the shield had a collision, and the
shield added at test time was #v("H3.slower") m/s slower (interval
#v("H3.slower_ci")). The difference is real by our rule but too small to
matter much: training with the shield is not needed to get its safety.

= Limits

- The road is a simple one: highway only, three lanes, perfect lane keeping,
  and drivers who follow two textbook models. Nothing here says how any of
  these drivers would do in real traffic.
- Zero collisions in a simulation is not a proof. The RSS argument needs its
  assumptions to hold. Noise breaks them, and so can a car that cuts in. Cars
  beyond the viewing distance are taken to move at the agent's speed.
- The shield was trained with one penalty and one braking assumption; the
  other settings were only applied at test time.
- The penalty and constraint rows are not at exactly the shield's collision
  rate, which limits what "equal safety" can mean.
- PPO and the multiplier were not tuned. A better tuned constraint, for
  example with PID control @stooke2020, might reach low targets.
- Policies were trained at one density without noise. Training on a mix of
  conditions might close part of the gap under H2.
- highway-env was run at one density, and #v("seeds") seeds give rough
  intervals.

= Conclusion

At the training density a large crash penalty is a cheap way to a fairly safe
and fast driver, and did better than our constraint at low collision rates. It does not stay safe when
traffic gets denser. The shield does, at some cost in speed, as long as what
it measures is right. It can be added after training at almost the same speed.
A shield with a margin for measurement error is the obvious next step.

#set text(size: 8.4pt)
#bibliography("../docs/references.bib", title: "References")
