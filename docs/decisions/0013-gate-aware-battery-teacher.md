# ADR 0013: A battery teacher that plans what the race gate executes

**Status:** accepted, 2026-12-29. Implemented and tested. The dry-scope world was
rebuilt with the changed code as race-v4e, and its three gates give race-v4d's scores
again. Three seeds were retrained in validation-only mode. Each equals the race gate
alone in every episode of the development races: the network no longer costs time,
and it adds nothing there. No held-out test was run and Race Center keeps race-v3.

## Context

The battery controller of [ADR 0007](0007-battery-energy-research.md) is three parts
in a row.

1. **The teacher** plans the rest of a race and scores each deployment mode in each
   state. It is `expected_action_values` in
   `ml/models/strategy_policy/robust_battery.py`: a backward recursion over the laps,
   the flag of the lap before and the charge of the store. It never sees the flags a
   race actually had. Future flags are averaged over a transition matrix fitted on
   the training rounds.
2. **The network** learns the teacher's preference on synthetic examples, 651,663 of
   them for the 2026 training rounds. From 13 values a car knows at the start of a
   lap it suggests a mode.
3. **The race gate** (`RaceBatteryGate`, gate version race-v3) decides what is
   executed.

Terms. The *modes* are save, balanced and push: a request of 1.2, 2.4 and 3.6 MJ
over a lap. The *store* holds up to 4.0 MJ and starts at 2.0 MJ. *Nominal recovery*
is 2.4 MJ a lap. *Low* is half of it and *high* is one and a half times. The *gate
alone* is the gate with a constant balanced suggestion in place of a network. The
*training races* are the seven dry races among the nine 2026 training rounds, and the
*development races* are the five dry ones among the development rounds. Each is
driven by three drivers. Times are against balanced deployment on every lap, and
negative is faster. Every energy effect here is an assumption of the simulator, not
measured data.

### The gate executes no suggested push

The gate runs a suggested push as balanced deployment. It pushes on two rules of its
own.

- **On the final lap of the race**, whatever is suggested, if the lap before was
  clear, the car does not pit and the store holds at least 1.2 MJ. That is the extra
  energy of a push over balanced deployment.
- **On evidence.** Once a completed lap has recovered at least 2.9 MJ, the gate tries
  one push inside the last 12 laps of a stint and keeps pushing only if the lap times
  of the cars around confirm a gain.

Both are charged to a tyre-risk budget. While the gate holds evidence of high
recovery it also runs a suggested save on a clear lap as balanced deployment,
except late in a stint once its trial push is done. Without that evidence the
network decides one thing: whether to save.

### The teacher planned pushes that never happen

On every later lap the teacher took the cheapest of the three modes. Saved energy
then has a use, because it can be pushed out on a later lap. Behind the gate it has
almost none. At nominal recovery balanced deployment keeps the store at 2.0 MJ, the
final lap can use 1.2 MJ of it, and energy above that is never spent.

The labels show it. Lap 12 of a 57-lap schedule with one stop, a store of 2.0 MJ and
nominal recovery. Each cell is the regret of a save and of balanced deployment, in
seconds, and the lower one is preferred. The second column is the old teacher. The
third is the same plan with the gate's rules in it.

| Lap before | Free pushes: save, balanced | As the gate executes: save, balanced |
|---|---:|---:|
| Clear | 0.066, 0.002 | 0.354, 0.000 |
| Safety car | 0.000, 0.039 | 0.132, 0.000 |
| VSC | 0.006, 0.026 | 0.264, 0.000 |

The old teacher prefers a save on 95% of that schedule's laps after a safety-car lap
and on 91% after a VSC lap.

The networks pay for it. On the development races the gate alone scores -0.374 s at
nominal recovery. With race-v3's network in front of it the score is -0.285 s, and
with the three race-v4d networks -0.221 to -0.336 s
([evaluation](../experiments/2026-12-24-full-season-evaluation.md)). Every lost
hundredth is a save on a lap that follows a safety-car lap. The networks trained
longest follow the teacher most closely and are the slowest: -0.080 to -0.144 s at
epoch 10.

## Decision

`expected_action_values` takes an optional `gate_release_mj`, the store level from
which the gate pushes on the final lap. Without it nothing changes. With it the
teacher follows two rules.

1. **Plan as the gate executes.** A suggested push costs what balanced deployment
   costs. On the final lap of the race, after a clear lap, not on a pit lap and with
   at least `gate_release_mj` in the store, every suggestion costs what a push costs.
   Every earlier lap is planned on those values.
2. **Label only what a network can act on** (`withhold_ungated_modes`). A push is
   never a label. A save is a label only where its regret is lower than balanced
   deployment's by more than 1e-9 s, which is rounding and not a preference. A mode
   that is withheld gets an infinite target, so no label mass falls on it.

`robust_mode_targets` applies both to the regret over the assumed tyre and pace
effects, which `examples` in `ml/pipelines/energy_robust_policy.py` used to compute
inline. `examples` passes `gate_release_mj` through and records the teacher in its
metadata. `scripts/train_race_policy.py` selects the teacher with
`--teacher gate-aware` and passes the gate's own `max_extra_deployment_mj`. The
default is `unrestricted`, so the command that trained race-v3 still builds race-v3's
examples, and the three older battery trainers are unaffected.

### Where the rules come from

Rule 1 is the gate's code read into the plan. Nothing in it is fitted.

Rule 2 came from the training races. Two probe networks were trained on the plan of
rule 1 with every mode labelled, and scored on the 21 training episodes. At nominal
and high recovery they equal the gate alone and never save. At low recovery they are
unstable: +0.283 s at epoch 1 in both seeds, +0.207 s at epoch 5 in one and -0.037 s
at epoch 10. The cause is a tie. After a clear lap, saving and balanced deployment
cost exactly the same when recovery is scarce, because the energy is worth the same
now and later. A tie splits the label, the network learns to save, and a network that
keeps saving strands the 0.8 MJ left after lap 1 (+0.32 s in six of the seven races).
With rule 2 all six probe checkpoints score -0.037 s, and no probe saves after a
clear lap.

No development episode was scored to design either rule.

### What the teacher does not model

- **A yellow or red lap before the final lap.** It blocks the gate's push. The plan
  has three flag states and counts both as clear.
- **Pushes on evidence.** They need the gate's memory of completed laps, which is not
  in the plan's state.
- **The tyre-risk budget.** The final-lap push is planned as always affordable.
- **The gate overriding a save.** It does so only at high recovery, where the fixed
  teacher labels no save in any state.
- **A store between grid points.** The plan's store moves in steps of 0.1 MJ and the
  gate compares the simulated charge with its threshold exactly.

## Alternatives considered

- **Keep the teacher and train longer, or on more seeds.** The mismatch is in the
  labels. In race-v4d the networks trained longest were the slowest.
- **Let the gate execute a suggested push.** The gate exists so that a push needs
  evidence from completed laps. Opening it to the network removes the guard that the
  held-out tests of race-v3 were run with.
- **Plan the gate's pushes on evidence too.** The plan's state would have to carry
  the gate's memory: its witness of high recovery, its two reference laps and its
  spent risk. The gate made no such push on the development races in any assumption,
  and three on the 21 training episodes, all at high recovery.
- **Break ties with a small penalty on saving.** It has the same effect and adds a
  number in seconds that would have to be chosen. The strict rule needs only a
  rounding tolerance.
- **Train on the single best mode in place of soft labels.** A tie still has to be
  broken, and the first index is save.
- **Refuse a save after a clear lap inside the gate.** That changes the gate, and a
  save after a clear lap is right when the lap is the last before a safety car.
- **Drop the network and ship the gate alone.** It may be the right end of this
  line of work, and this decision does not rule it out. It is the user's call and
  needs a held-out comparison.
- **Change the trainer's selection score.** Not needed: with the fixed teacher the
  epochs no longer differ.

## Verification

What the runs should show was written down and checksummed before the world was
rebuilt (`runs/train-v4e/prediction.before-runs.md`). Each run was made once.

**Tests.** 433 tests pass, eleven of them new. They were written first: before the
change the test file did not import. They fix that a suggested push costs what
balanced deployment costs, that the final-lap push needs a clear lap before it, no
pit stop and 1.2 MJ, and that the default plan is the old one. One checks a two-lap
race against the gate's rule by hand, from two store levels. One states the reason
for the change on the fitted flag transitions: the old plan banks energy behind a
safety car, and the new one never prefers a save at 2.0 MJ and nominal recovery.
Three fix the labels: no push, no save on a tie or within rounding, a save behind a
safety car when recovery is scarce, and none with an empty store.

**The default teacher is unchanged.** Built with the code before and after, its
651,663 examples have the same bytes.

**The port equals what was probed.** The probes used a prototype outside `ml/`, so
that the gated world's code fingerprint held while the rule was designed. The ported
function returns the prototype's values exactly, at all three recoveries.

**The labels.** The inputs of the examples are the same and only the targets
change. On average the label is 21% save and 79% balanced. With the old teacher it
was 37% save, 41% balanced and 22% push. A save is still labelled in 24% of the
examples. On the 57-lap schedule those are:

- at low recovery, 97% of the states after a safety-car or VSC lap with anything in
  the store (all but the last laps of the race), and none after a clear lap;
- at nominal recovery, states with less than 1.2 MJ after a safety-car or VSC lap,
  where one save lifts the store to what the final lap can push. The simulated car
  never has less than 2.0 MJ there;
- at high recovery, none.

**The world.** `runs/race-policy-v4e-snapshot` was assembled from the working tree
and its world built once. All three gates pass with race-v4d's scores to the last
digit: 0.8329 (legacy replay, 2024), 0.8267 (policy environment, 2024) and 0.7460
(qualifying-initialized, 2026 development). `gates.json` and the tyre, safety-car,
pit-time and calibration files are byte-identical. The teacher is used by no gate.

**The networks.** Seeds 42, 11 and 23, with race-v3's options and
`--teacher gate-aware`. Development races, 15 episodes:

| Assumption | Gate alone | race-v3 | race-v4d, three seeds | race-v4e, three seeds |
|---|---:|---:|---:|---:|
| Nominal | -0.374 | -0.285 | -0.221, -0.336, -0.336 | -0.374 in each |
| High recovery | -0.374 | -0.374 | -0.374 in each | -0.374 in each |
| No pace benefit | +0.010 | +0.010 | +0.010 in each | +0.010 in each |
| High recovery, no pace benefit | +0.010 | +0.010 | +0.010 in each | +0.010 in each |
| High recovery, triple tyre effect | -0.355 | -0.355 | -0.355 in each | -0.355 in each |
| Low recovery | 0.000 | -0.043 | -0.043, -0.043, 0.000 | 0.000 in each |

The new networks equal the gate alone in every episode, not only on average, and
none saves at nominal recovery. Epochs 1, 5 and 10 score the same in every seed. The
gate alone, race-v3 and race-v4d reproduce their recorded figures exactly.

On the 21 training episodes, scored afterwards, each new network equals the gate
alone in five rows and gains 0.037 s at low recovery. That is round 10, which starts
behind the safety car: -0.256 s for each driver.

## Consequences

- **A network trained on this teacher no longer costs time, and the development
  races show no gain from it.** The policy they can show is the gate's. Its gain is
  the final-lap push: 0.468 s in 12 of 15 episodes.
- **What is left for the network is narrow.** It saves behind a safety car at the
  start of a race when recovery is scarce, and spends the energy on a clear lap. One
  training race has that. It rests on an assumed energy model and on one race.
- **race-v3's low-recovery gain was a tie-break.** On the development races race-v3
  and two race-v4d seeds gain 0.043 s at low recovery. They save on lap 2 after a
  yellow lap 1 and on almost every later lap, and in two races lap 2 is under a VSC.
  On the training races the same habit costs race-v3 0.032 s. The fixed teacher
  labels no save there, so the new networks score 0.000.
- **race-v4e replaces nothing.** No held-out test was run. Race Center keeps
  race-v3, whose network is 0.090 s slower than its own gate alone at nominal
  recovery on the development races.
- **The changed code has its own gated world.** `runs/race-policy-v4e-snapshot` is
  the world for code with this change. race-v4d and race-v4dw stay valid inside
  their own snapshots. Any later change under `ml/` or `services/` needs a new
  snapshot and world before a policy is trained.
- **The older trainers keep the old teacher**, so their recorded runs can be built
  again. `train_energy_adaptive.py`, `train_energy_2023.py` and
  `train_energy_bounded.py` put a gate behind the network that also runs a suggested
  push as balanced deployment, so the same mismatch is in their labels. They were
  not retrained. `ml.pipelines.energy_robust_policy` has no gate, and the old
  teacher is the right one for it.

Known limits, left in place:

- **The comparison is on development races**, which the gates and the earlier
  networks have been scored on many times. The rule was designed on the training
  races only, and the outcome was predicted before the runs.
- **The teacher's push on the final lap is wider than the gate's.** In round 15 the
  last two laps are under yellow and the gate does not push. The plan expects it to.
  It costs nothing on these races, because the plan prefers balanced deployment with
  or without that push.
- **The network still saves where it changes nothing.** At low recovery it saves
  after every safety-car and VSC lap, also with an empty store, where the label says
  balanced deployment and the two modes deliver the same energy.
- **The low-recovery skill is not shown on a development race.** None has a safety
  car or VSC on lap 1.

The scripts and results behind these figures are under `runs/teacher-gate/` and
`runs/train-v4e/`, which are not in the repository.
