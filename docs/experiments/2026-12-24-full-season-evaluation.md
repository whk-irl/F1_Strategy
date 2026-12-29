# Full 2026 season: race-v3 evaluation and race-v4 preparation

Date: December 24, 2026. The 2026 season ended with Abu Dhabi on December 6.
The [Abu Dhabi readiness note](2026-12-05-abu-dhabi-readiness.md) states that race-v3
needs new race outcomes before it can be evaluated. This note supplies them and
prepares the next training iteration.

## Data acquisition

All 23 completed 2026 Grands Prix were acquired from OpenF1 into a separate lake,
`data/lake_2026_full`. The frozen `data/lake`, which stops at round 21 (Las Vegas,
cutoff November 24), is unchanged, so race-v3's world verification still passes.
Cached raw responses were reused. Rounds 1–21 rebuild to DataFrames identical to the
frozen lake. File digests differ only through Parquet writer metadata. Pre-race
qualifying pace for all rounds is under `data/pre_event_pace_2026_full`; rounds 1–21
match the frozen file exactly.

**Ingestion fix.** OpenF1 publishes the winner's cool-down lap as a lap that starts at
the chequered flag, with no lap or sector timing. Acquisition took race distance from
the highest lap number, so it recorded Belgium (R10) as 45 laps instead of 44 and Qatar
(R22) as 58 instead of 57. Only the winner reached the extra lap, so the full-distance
eligibility rule removed every other driver from those races. R10 was one of race-v3's
six training weekends, which means Belgium contributed no simulator episodes to race-v3.
`canonical_laps` now drops laps beyond the last timed lap number, with tests for the
cool-down lap and for a retirement during the final racing lap. After the fix, every
round's distance matches the official classification. Among rounds 1–21, only R10
changes (875 → 874 rows).

**Later rebuilds.** `data/lake_2026_full_v2` carries the red-flag fix described under
the gate investigation. `data/lake_2026_full_v3` carries the decoder repair of
December 25 (ADR 0010). `data/lake_2026_full_v4` adds the accurate-lap rule of
December 27 (ADR 0011), and `data/lake_2026_full_v5` the yellow flags in single
sectors of December 28 (ADR 0012). All three are described in the sections before
the last. Each was built offline from the same retained responses. Every result in
this note was computed on the first lake or on v2, except the gates of December 29
in the last section before Status, which read v5.

## race-v3 on unseen races

`scripts/evaluate_race_policy_2026.py` scores the frozen race-v3 checkpoints on Qatar
and Abu Dhabi. Both races were held after the training snapshot and were never used
for training or checkpoint selection. Before scoring, it checks the following:

- The world is verified against its original frozen inputs.
- The archived source snapshot reproduces the world's `code_sha256`. All executed
  code is byte-identical to that snapshot. The only exceptions are the Race Center UI
  and the OpenF1 fetcher, and the script verifies at runtime that neither is imported.
- Checkpoint digests and the `race-v3` gate version match.
- Race distances match the official classification (57 and 58 laps).

There are 21 paired driver episodes: 8 in Qatar and 13 in Abu Dhabi. The other drivers
were lapped and are therefore outside the full-distance rule. Both races were dry,
with no safety car; Qatar had 2 VSC laps and Abu Dhabi 4. Every episode makes one
compliant stop. Each row below is the event-weighted mean time delta against balanced
deployment. Negative means faster.

| Assumption | race-v3 seed 42 | Previous checkpoint | race-v3 pushes (Q/AD) |
|---|---:|---:|---:|
| Nominal | -0.468 s | -0.468 s | 0/0 |
| Low recovery | 0.000 s | 0.000 s | 0/0 |
| High recovery | -0.468 s | -2.228 s | 0/0 |
| Zero pace benefit | +0.012 s | +0.012 s | 0/0 |
| High recovery, no pace benefit | +0.012 s | +0.168 s | 0/0 |
| High recovery, triple tyre effect | -0.444 s | -1.139 s | 0/0 |
| Intermediate recovery (3.2 MJ) | -1.300 s | -2.228 s | 0/13 |
| Half pace benefit | -0.228 s | -0.228 s | 0/0 |

Seeds 11 and 23 give the same deltas, except low recovery for seed 23 (-0.080 s). The
gate, not the network weights, decides these episodes.

**Reading.** The result matches the regression finding: race-v3 is conservative. Its
worst case on unseen races is +0.012 s. The previous checkpoint loses 0.168 s when
recovery is high and there is no pace benefit. The new result is that race-v3 makes
no exploratory pushes at all at 1.5× recovery (3.6 MJ). It does push at 3.2 MJ in Abu
Dhabi. In this simulator the high-recovery store starts near full and stays there, and
the race-v3 evidence rule deliberately refuses to treat high charge alone as a witness.
That rule costs about 1.8 s against the previous checkpoint, the largest gap in the
table. These are synthetic energy assumptions over two events. They are not measured
battery effects and do not justify promotion.

Report: `runs/race-policy-v3-eval-2026-r22-r23/report.json`.

## race-v4 preparation

`configs/training.energy-v4.json` keeps race-v3's model and policy settings and moves
the 2026 boundaries. Training now covers rounds 1–14, and development covers 15–23.
Sprint weekends stay excluded. With the 2023–2025 sprint holdouts also excluded, there
are 9 training weekends (up from 6) and 8 development races. Rounds 16 and 20 were wet
and fall outside the simulator's dry-tyre scope.

The supporting inputs are staged under `data/race_v4_inputs`:

- official results for the development races;
- speed and throttle proxies for drivers 1 and 3 in the training races;
- the measured pit-lane cache for the training races.

`prepare_training_pit_cache` gained `--source/--target`, so it no longer overwrites the
frozen cache. `scripts/assemble_race_v4_snapshot.py` builds a self-contained directory
for the HPC host. In it, the standard `data/...` paths hold the full-season inputs. It
refuses to write unless every input matches its manifest, covers exactly the configured
training or development rounds, and agrees with the official race distances. The HPC
jobs accept `ENERGY_CONFIG`, and their default is unchanged.

### Simulator gate: blocked

The v4 world was built locally from `runs/race-policy-v4-snapshot`.

| Gate | race-v3 world | race-v4 world |
|---|---:|---:|
| Legacy replay (2024) | 0.833 | 0.839 |
| Policy environment (2024) | 0.826 | 0.828 |
| Qualifying-initialized 2026 development | 0.724 | **0.684** |

The 2026 gate fails the 0.70 threshold, so race-v4 policy training is blocked, as
CLAUDE.md requires. Per-race ρ:

| Round | ρ | Drivers |
|---|---:|---:|
| R15 | 0.79 | 15 |
| R18 | 0.66 | 11 |
| R19 | 0.64 | 17 |
| R21 | 0.79 | 18 |
| R22 Qatar | 0.50 | 8 |
| R23 Abu Dhabi | 0.71 | 13 |

Moving rounds 11, 13 and 14 into training removed two well-ranked development races
(0.84 and 0.79). Qatar adds a weak race with a small sample, and R19 slipped from 0.68
to 0.64 under the refitted boosters.

Moving the split boundary until the gate passes would choose the split by its gate
result. That is not a valid fix. The candidate next steps are:

1. Investigate why pre-race qualifying pace ranks Qatar and Mexico poorly. Possible
   causes are tyre-limited stints, lapped-car exclusion and the prior-form weighting.
2. Assess whether a race with 8 eligible drivers should count fully in an unweighted
   mean.
3. Revisit pace calibration with the larger training set, then rebuild the world in a
   new snapshot.

Any of these changes needs its own note, written before the gate is rerun.

### Gate investigation

A per-driver replay of the gate, using the saved v4 boosters, calibration and pit model,
reproduces ρ 0.684 exactly. For each development race it compares the simulator's
ranking with simpler rankings of the same drivers:

| Round | Drivers | Simulator | Qualifying order | Recorded race time |
|---|---:|---:|---:|---:|
| R15 | 15 | 0.79 | 0.61 | 0.99 |
| R18 | 11 | 0.66 | 0.90 | 1.00 |
| R19 Mexico | 17 | 0.64 | 0.74 | 0.77 |
| R21 | 18 | 0.79 | 0.75 | 0.79 |
| R22 Qatar | 8 | 0.50 | 0.71 | -0.43 |
| R23 Abu Dhabi | 13 | 0.71 | 0.72 | 0.96 |
| Mean | | 0.684 | 0.739 | |

Ranking these drivers by qualifying order alone scores better than the simulator.
"Recorded race time" sums each driver's published lap times. For a clean race it should
come close to 1.0, and where it does not, the data is suspect.

**Red flags were not encoded (bug).** OpenF1's 2026 feed publishes a suspension as
`RED FLAG - RACE SUSPENDED`, with category `Other` and no `flag` field. `canonical_laps`
matched only `flag == "RED"`, so not one 2026 lap carries the red-flag code. The 2025
OpenF1 sprint holdout is encoded correctly, and the FastF1 2022–2025 data is unaffected.
Grands Prix 6, 12, 13 and 19 were suspended, with a 30–40 minute lap for most of the
field. `dry_races` is meant to exclude red-flagged races, because a free tyre change
under suspension is outside the simulator. It therefore kept two v4 training weekends
(R6 and R13) and one development race (R19, Mexico, where lap 46 lasted 2,434 s). R12
is a sprint weekend and is excluded anyway. No 2026 sprint was suspended, so the
held-out sprint test sets are unaffected. race-v3's world shares the defect: its
training included R6, and its passing development gate (0.724) included R13 and R19.
The fix matches messages that begin with `RED FLAG`, so a stewards' note such as
`... RED FLAG INFRINGEMENT` does not match. Tests cover both cases.

**Qatar is a small, close race.** Only eight drivers finished on the lead lap. P2–P5
were separated by 7.7 s, and the winner's race pace was 0.8 s/lap better than the
pre-race estimate.
In this race, ranking drivers by their actual race pace scores only 0.31. OpenF1 also
omits lap 22 for drivers 44, 16 and 6 in its raw feed, which explains the negative
recorded-time correlation. This is an upstream gap, and the simulator does not use
those totals.

**Extra stops are under-rewarded (structural, not fixed).** In R18 the simulator ranks
the three two-stop drivers (16, 3 and 44) two to four places too low. They were
0.6–1.0 s/lap faster than their pre-race estimate, but the calibrated degradation rates
(soft 0.050, medium 0.022, hard 0.026 s/lap) cannot return the extra 23 s pit loss.
Across all 82 gate drivers, one stop more than the race median costs one place on
average in the simulator's ranking, and one stop fewer gains one. With 16 off-median
drivers this is suggestive (Spearman 0.19, p ≈ 0.08), not established.

**Prediction recorded before the rerun.** The rebuild changes only the red-flag codes in
the 2026 lake. R19 then leaves the gate. Holding the other races at their current
values, the mean becomes (0.79 + 0.66 + 0.79 + 0.50 + 0.71) / 5 ≈ 0.69. The red-flagged
R6 and R13 laps change the booster and calibration inputs. Those effects are expected
to be small, so the gate is expected to **still fail**. If it does, race-v4 stays
blocked, and the next candidate is the degradation calibration above. It needs its own
note.

**Rerun result.** `runs/race-policy-v4b-snapshot` was assembled from the corrected lake,
`data/lake_2026_full_v2`. The rebuild changed only the track-status columns of rounds 6,
12, 13 and 19, and no new data was fetched. The gates matched the prediction:

| Gate | race-v4 | race-v4b |
|---|---:|---:|
| Legacy replay (2024) | 0.839 | 0.839 |
| Policy environment (2024) | 0.828 | 0.828 |
| Qualifying-initialized 2026 development | 0.684 | **0.693** |

R19 left the gate, and the five remaining races kept their scores. The calibration was
unchanged: the red-flagged laps were never clean laps. race-v4 remains blocked. The
recorded race-v3 Qatar and Abu Dhabi evaluation is unaffected, because neither race was
suspended.

### Degradation calibration (race-v4c), recorded before the gate run

**Hypothesis.** `fit_stint_trends` takes the median within-stint slope of the lap delta
to the same-lap field median against the driver's own tyre age. The field median is set
by cars whose tyres are also ageing. When their stints overlap the driver's, their wear
cancels from the delta. On the nine training races (rounds 1–14, sprint weekends
excluded), the field's mean tyre age rises 0.70 laps for every lap of a driver's stint,
so the current estimator keeps only a fraction of the wear. The correction regresses
the same delta on the driver's tyre age minus the field's mean tyre age on that lap.
This assumes the field wears its tyres at a similar rate.

| Compound | Current rate (s/lap) | Field-relative rate (s/lap) |
|---|---:|---:|
| Soft | 0.050 | 0.070 |
| Medium | 0.022 | 0.064 |
| Hard | 0.026 | 0.036 |

The corrected rates are ordered soft > medium > hard. The current rates are not.

**Training-race check.** This replays the training races with the v4b boosters, using
the order on the final lap as the outcome. No development race was used. The correction
does what it targets. A driver who made one stop more than the race median is misranked
by 0.18 places on average, against 0.73 before, and the Spearman correlation between
stop count and rank error falls from 0.22 to 0.09. It does not improve ranking overall:
mean training ρ falls from 0.743 to 0.717, mainly in R8 (0.55 → 0.33). Only 11 of the 67
drivers made a different number of stops from their race median.

**Change.** A new configuration field, `tyre_trend_age_reference`, defaults to `own`,
so earlier worlds are unchanged. `configs/training.energy-v4c.json` sets it to
`field_relative`. The 0.3/0.7 booster blend, the cliff model, the boosters and every
other setting are unchanged.

**Prediction and rule.** Ranking did not improve on the training races, so the
development gate is expected to stay near 0.69 and **not pass**. The gate is run once.
Neither the rates, the blend weight nor any other setting will be adjusted in response
to the result. If it fails, race-v4 stays blocked, and the field-relative estimator is
kept only as a documented option.

**Result.** The world in `runs/race-policy-v4c-snapshot` fitted the predicted rates:
0.0697, 0.0644 and 0.0355 s/lap. The 2024 gates were unchanged, at 0.839 and 0.828.
The 2026 development gate scored **0.679** and failed:

| Round | race-v4b | race-v4c |
|---|---:|---:|
| R15 | 0.79 | 0.79 |
| R18 | 0.66 | 0.64 |
| R21 | 0.79 | 0.74 |
| R22 Qatar | 0.50 | 0.52 |
| R23 Abu Dhabi | 0.71 | 0.70 |
| Mean | 0.693 | 0.679 |

R18 motivated the change, yet it did not improve. Correcting the measured wear rate
removes the stop-count bias on training races, but it does not make the simulator rank
drivers better. Under the rule above, nothing is adjusted further. race-v4 stays
blocked, and `field_relative` remains an opt-in option. The default stays `own`, so the
race-v3 and v4b worlds rebuild unchanged.

Across v4, v4b and v4c, the simulator has stayed below the qualifying-order ranking
(0.739). That points at the per-driver pace baseline, rather than tyre wear, as the
larger error source. Another round of tuning on these same six development races would
increasingly fit the simulator to them. A credible next gate needs either a structural
change justified on training races alone or new races from 2027.

### Grid position (training races only; no gate run)

The simulator starts every car at zero elapsed time, and the gate ranks drivers by
simulated race time, so grid position never affects the simulated result. On the
training races, after removing each driver's pre-event pace estimate:

- Each grid slot cost about 0.3 s on lap 1. Six of the seven per-race slopes fall
  between 0.25 and 0.39 s; Belgium's is 1.42 s.
- From lap 6 onward, each slot cost a further 0.03–0.04 s per lap. Cars further back
  stayed slower than their pre-event estimate predicts.

Two additions were checked with leave-one-race-out fits on the seven dry training
races: a lap-1 start loss per grid slot, and a pace baseline with centred grid slot as
a third regressor next to qualifying pace and prior form. The full training fit gives a
start loss of 0.31 s per slot and a grid coefficient of 0.08 s/lap per slot. Mean held-out
training ρ:

| Variant | Mean ρ |
|---|---:|
| Current simulator | 0.743 |
| Start loss only | 0.734 |
| Start loss + grid-aware baseline | 0.752 |
| Qualifying order alone | 0.760 |

A gain of 0.009 is well inside the race-to-race spread: four training races have 5–8
eligible drivers, and single races move by ±0.2. That is not enough evidence to justify a
fourth gate run on the same five development races, so none was made and no code was
changed.

### All-weather scope (race-v4w), recorded before the gate run

The scope was widened at the user's request to cover wet and mixed races
([ADR 0008](../decisions/0008-all-weather-simulator-scope.md)). Recorded stops for
intermediates and wets now replay as stops (pit actions 4 and 5) instead of "no stop".
With `weather_scope: "all"`, the policy-environment and 2026 development gates exclude
only red-flagged races. `configs/training.energy-v4w.json` is the v4b configuration plus
this one change. Tyre-trend calibration stays on `own` age, because v4c's field-relative
rates were not adopted.

The crossover cost of running the wrong tyre for the conditions could not be measured
from the 2022, 2023 and 2025 wet races (see the ADR), so the simulator adds none. That is
acceptable for replaying recorded choices. It rules out training a policy that chooses
intermediates.

New gate races: 2024 R9 (Canada) and R12 (Britain) in the policy-environment gate, and
2026 R16 (damp start) and R20 (São Paulo, 36% of laps on intermediates) in the
development gate. The five dry development races keep their v4b values (mean 0.693), so
the 2026 gate passes only if the two wet races average at least about 0.72. With one
truly mixed race, that is expected to **fail**. The run is made once, and nothing is
adjusted in response to it.

**Result.** The run is in `runs/race-policy-v4w-snapshot`.

| Gate | race-v4b (dry) | race-v4w (all weather) |
|---|---:|---:|
| Legacy gate (2024; already covered wet races) | 0.839 | 0.839 |
| Policy environment (2024) | 0.828 | 0.825 (passes) |
| Qualifying-initialized 2026 development | 0.693 | **0.661** (fails) |

The wet races themselves:

| Race | Conditions | Drivers | ρ |
|---|---|---:|---:|
| 2024 R9 Canada | wet, intermediates for 67% of laps | 14 | 0.64 |
| 2024 R12 Britain | mixed, intermediates for 24% of laps | 12 | 0.98 |
| 2026 R16 | damp start | 19 | 0.76 |
| 2026 R20 São Paulo | mixed, intermediates for 36% of laps | 8 | 0.40 |

With recorded actions, the simulator replays wet races as well as dry ones in the 2024
gate. The 2026 pre-event-initialized gate fails, as predicted. The truly mixed race
ranks poorly, and only 8 drivers finished on the lead lap. Pre-event pace and grid order
explain little in a race decided by when each driver switched tyres. race-v4 remains
blocked under either weather scope. `weather_scope` stays opt-in, with the default
`"dry"`.

### Crossover model (ADR 0009): design recorded before the held-out run, result after

December 25, 2026. [ADR 0009](../decisions/0009-recorded-class-pace-crossover.md)
proposes the crossover model that ADR 0008 asks for. The pace of each tyre class is
measured from the recorded race, lap by lap, and a class nobody ran is charged 30% of a
lap. This section records how the design was reached on training years only, and the
criteria for its one held-out check.

**Corrections to the all-weather section above.** Three statements from December 24
were wrong. All three are corrected in ADR 0008.

- The legacy 2024 gate does not replay recorded lap times. It simulates them from the
  field median, a race-derived baseline and the tyre model, and replays recorded tyre
  states and pit laps. It covered wet races because it has no dry filter.
- The "seven wet races without a red flag" behind ADR 0008's crossover check included
  the 2025 Belgian Grand Prix, which belongs to a held-out sprint weekend, and two
  red-flagged races. The design below uses only the eight training races listed next.
- The check read the stored columns of the legacy gold table, which training does not
  use: training rebuilds them. On the six training races, slicks with 80–100% of the
  field on wet-weather tyres were 1.47 s faster than their dry offset with the stored
  columns, and 0.48 s faster with the rebuilt ones (21 laps either way). The conclusion
  holds: those laps show no penalty, and only 76 of 4,946 clean laps are on the
  minority class.

**Training races.** Eight wet races: 2022 R4 (Imola), R7 (Monaco), R17 (Singapore) and
R18 (Japan); 2023 R6 (Monaco) and R13 (Zandvoort); 2025 R1 (Australia) and R12
(Britain). Monaco 2022, Japan 2022 and Zandvoort 2023 were red-flagged. They are used
for lap-level checks and left out of the environment replay.

**Design path.** Each step was decided on these races.

- Offsets measured against a pooled median were wrong when the field was split evenly
  (Zandvoort 2023, lap 3: ±18.5 s against a true ±10 s). Offsets are now relative to the
  environment's own field median, and exactly zero when one class was measured.
- One car is not evidence. At Monaco 2022, one car is recorded on hard tyres from lap 3
  of a wet race at intermediate pace. Two other drivers are needed for a measurement.
- The assumed deficit first hit recorded laps, such as out-laps under a partial safety
  car. Neutralization now follows the simulated driver's own track status, and a class
  that was run but not measured takes the field's pace. No recorded lap is charged the
  deficit.
- The first complete version replayed the five races at a mean ρ of 0.682. Inspecting
  its bridged laps then showed three weaknesses, which were changed for lap-level
  reasons before the replay was rerun:
  - A whole class pitting on one lap was credited its pace from the lap before. At
    Monaco 2023 (lap 55) that credited slicks 5 to 7 s when the one car that stayed out
    lost 21.5 s. A pace held from the lap before can no longer beat the field's class.
  - A lone runner's own lap was carried to the adjacent pit laps, which spread one slow
    lap (42 s off the field) onto an out-lap. Own laps now apply only to their own lap.
  - The assumed deficit was 20% of a lap, below the largest measured deficit of 24.0%.
    It is now 30%.
- Most races have no timed first lap, so the simulator substitutes 90 s. Bridging no
  longer compares a recorded pace with that substitute. No training lap was affected.
- The validation command first read the legacy gold table as stored. Its track-status
  codes differ from the ones training recomputes on 83 laps of the 2022, 2023 and 2025
  races: the lap on which a virtual safety car ends is stored as clear or yellow. The
  command now rebuilds the table through the function training uses
  (`rebuild_legacy_session`). Eleven laps of the eight races became neutralized. The
  environment replay already used rebuilt frames.

**Lap level** (`ml.pipelines.class_pace_validation`, eight races, all drivers; report in
`runs/class-pace/training.json`). Each racing lap is compared with the field median plus
the driver's usual pace, and the class pace is measured without that driver.

| Racing laps | Laps | Error without offsets (s) | Error with offsets (s) |
|---|---:|---:|---:|
| One class measured | 5,773 | 0.72 | 0.72 |
| Field's class, mixed lap | 519 | 1.46 | 1.33 |
| Minority class, measured | 134 | 3.90 | 1.66 |
| Own lap, read back | 61 | 4.03 | 0.34 |

| Measured laps by race | Laps | Without (s) | With (s) |
|---|---:|---:|---:|
| 2022 R7 Monaco | 50 | 1.30 | 1.56 |
| 2023 R6 Monaco | 31 | 1.71 | 1.83 |
| 2023 R13 Zandvoort | 41 | 8.87 | 1.63 |
| 2025 R1 Australia | 4 | 3.70 | 2.39 |
| 2025 R12 Britain | 8 | 3.29 | 1.39 |

The measured gap helps where it is large and adds a little noise where it is small.
Measured offsets have a median of 0.1% of the field lap, a 95th percentile of 18.6%
and a maximum of 24.0%. Masked bridging: all 44 hidden laps bridged, mean absolute
error 1.26 s, 84% within 2 s, worst 6.0 s, against 3.59 s at the field's pace. Of 7,118
recorded laps outside neutralizations, 6,755 are on the field's class, 204 measured, 61
own laps, 56 bridged and 42 untimed. In 57 dry training races, slick offsets are exactly
zero for every simulated driver (1,224 profiles, about 10 ms each).

**In the environment.** The three wiring changes of ADR 0009 were applied through the
existing hooks in a scratch subclass, with the v4w world models. The table gives the
replay ρ of recorded actions for lead-lap finishers.

| Race | Drivers | Current | Baseline rule only | Offsets only | Offsets and baseline rule | Full design |
|---|---:|---:|---:|---:|---:|---:|
| 2022 R4 | 9 | 0.767 | 0.850 | 0.767 | 0.850 | 0.850 |
| 2022 R17 | 12 | 0.769 | 0.755 | 0.769 | 0.755 | 0.755 |
| 2023 R6 | 8 | 0.619 | 0.643 | 0.619 | 0.643 | 0.643 |
| 2025 R1 | 14 | 0.596 | 0.543 | 0.648 | 0.565 | 0.565 |
| 2025 R12 | 14 | −0.011 | 0.873 | −0.011 | 0.833 | 0.754 |
| Mean | | 0.548 | 0.733 | 0.558 | 0.729 | 0.713 |

The full design also leaves the learned tyre term out for wet compounds. The offsets
barely move the finishing order. The baseline rule does: at Silverstone 2025, three cars
that started on slicks carried baselines of −2.9 to −4.7 s a lap under the usual rule,
and −0.1 to +0.2 s under the new one.

| Racing laps in the environment | Laps | Current: bias, error (s) | Offsets and baseline rule | Full design |
|---|---:|---:|---:|---:|
| Intermediate | 1,347 | −0.67, 1.21 | −0.51, 0.89 | +0.02, 0.71 |
| Slick | 1,234 | −0.06, 1.10 | +0.11, 0.92 | +0.11, 0.92 |

With the learned tyre term, intermediate laps are too fast in all five races (−0.12 to
−1.06 s). Without it, the bias stays within 0.25 s and the error falls in every race.
That term predicts a lap's deviation from the stint's running median, which on a drying
track is track evolution the field median already carries. Left in, it would move a
simulated crossover towards intermediates by about half a second a lap. Removing it
costs 0.08 of ρ at Silverstone 2025 and nothing elsewhere.

**Held-out check: criteria written before the run.** Races: 2024 R9 (Canada) and R12
(Britain), 2026 R16 and R20 (São Paulo). 2024 R21 stays out, as a red-flagged race on a
held-out sprint weekend. The code is frozen at working-tree SHA-256 `e9fdff31c3c441b1`
for `services/simulator/class_pace.py` and `cd793c1141a0fff5` for
`ml/pipelines/class_pace_validation.py`. The run is made once and nothing is adjusted in
response. Pooled over the four races:

1. Minority-class measured laps: error with offsets below error without, and at most
   2.5 s. Inconclusive under 30 laps.
2. Field's class on mixed laps: error with offsets at most 0.10 s above error without.
3. Masked bridging: error at most 2.0 s and below the error at the field's pace.
   Inconclusive under 10 bridged laps.
4. The largest measured deficit stays within the 30% guard.
5. No recorded lap is `UNSUPPORTED` for its own driver.

Prediction: all five hold. Criteria 2 and 3 are the least certain. The in-environment
criteria for the wiring change are listed in the ADR and are not run here.

**Held-out result.** The run was made once, with the command below. The prediction was
wrong: two criteria fail.

```bash
python -m ml.pipelines.class_pace_validation \
    --source data/gold_2022_2025.parquet --races 2024/9,2024/12 \
    --source data/lake_2026_full_v2 --races 2026/16,2026/20 \
    --output runs/class-pace/heldout.json
```

| Criterion | Result | Verdict |
|---|---|---|
| 1. Measured laps on the minority class | 27 laps: 12.86 → 7.71 s | Inconclusive (under 30 laps). The error is three times the 2.5 s bound |
| 2. Field's class on mixed laps | 226 laps: 1.80 → 2.02 s | **Fails** (0.22 s worse; allowance 0.10 s) |
| 3. Masked bridging | 16 of 17 laps bridged: 2.53 s; 5.83 s at the field's pace | **Fails** the 2.0 s bound |
| 4. Largest measured deficit | 18.3% of the field lap | Passes |
| 5. Unsupported recorded laps | None of 4,538 | Passes |

| Race | Measured laps: without → with (s) | Field's class, mixed laps: without → with (s) | Bridged laps: error, at field pace (s) |
|---|---|---|---|
| 2024 R9 Canada | 3 laps: 0.71 → 1.11 | 120 laps: 1.45 → 1.55 | 8 laps: 3.56, 2.02 |
| 2024 R12 Britain | 15 laps: 13.12 → 1.87 | 83 laps: 0.65 → 0.69 | 6 laps: 1.50, 11.21 |
| 2026 R16 | 9 laps: 16.47 → 19.66 | 12 laps: 14.18 → 17.25 | none |
| 2026 R20 São Paulo | none | 11 laps: 0.69 → 0.60 | 2 laps: 1.53, 4.95 |

Criteria 1 and 2 fail on one lap of 2026 R16. Its 21 mixed laps are a single lap of the
race, on which lap times sit 14 to 20 s from the field median plus the driver's usual
pace on either tyre class, and the offsets make the error larger. Criterion 3 fails on
one bridged lap at Canada 2024 that is 16.3 s off; the other 15 average 1.6 s. Median
errors resemble training (2.55 s on measured laps, 1.12 s on bridged laps), so the
failures are in the tails. At Silverstone 2024 the model works as it did at Zandvoort
in training.

Nothing was changed in response.

**Diagnosis.** The two laps were then opened at the user's request, which makes the
four races development data. Both are first laps, and neither measures a tyre.

- 2026 R16, lap 1, ran behind the safety car. The race started with two laps behind it
  and then a standing start, which begins lap 3. The feed never says "SAFETY CAR
  DEPLOYED" for this, so both laps are stored as green, and OpenF1 marks lap 1 accurate
  for all 22 cars. Lap times run from 152 to 216 s against about 110 s at racing pace
  and follow the queue at 3.1 s per position (correlation 0.99). The estimator read the
  queue as a gap between the thirteen cars stored on slicks and the nine on
  intermediates.
- Canada 2024, lap 1, is a standing start under a yellow flag, which makes it a racing
  lap. Two cars started on full wets. The check hid their first lap and bridged it from
  lap 2, but the field median of lap 1 is 12 s slower than that of lap 2, and the bridge
  carries a pace in seconds rather than a gap to the field.

Training races could not show either. Lap 1 was a racing lap in three of the eight
training wet races, always with one tyre class on track. In the 15 training races where
lap 1 is a racing lap for at least five cars and lap 2 is green, its field median is
7.2 s slower than lap 2's. The FastF1 table never marks lap 1 accurate, so it is a
racing lap only under a yellow flag (14 of 56 training races). OpenF1 marks it accurate,
so it is one in eight of the nine 2026 training races.

With lap 1 set aside, the held-out figures resemble training: measured laps
11.05 → 1.74 s (18 laps), the field's class on mixed laps 0.87 → 0.89 s (198 laps) and
bridged laps 1.20 s (14 laps, also without the Canada lap that is bridged from lap 1).
That is a reading after the fact on races that are no longer unseen, not a validation.

**Faults found in the 2026 lake.** Opening 2026 R16 showed three faults in
`services/ingestion/openf1_archive.py` that store neutralized laps as green. They are
measured here on the nine 2026 training races. They were not fixed when this was
written; the repair is described after the outcome below. A lap in this section is one
car's lap.

| Fault | Evidence on the nine 2026 training races |
|---|---|
| Virtual safety cars are missed: the feed says "VSC DEPLOYED", the code looks for "VIRTUAL SAFETY CAR DEPLOYED" | 12 periods; 225 of the 446 laps that overlap one are stored as green, 224 of them as accurate |
| A clear flag for one track sector ends a whole-track neutralization | 127 such flags; up to 174 laps of safety-car and red-flag running stored as green, 134 of them over 15% slower than usual |
| The laps before a standing start are not coded: the feed says "SAFETY CAR LIGHTS ON" and "STANDING START", never "SAFETY CAR DEPLOYED" | The restarts after the red flags of rounds 6 and 13: 58 laps at about twice the usual lap time |

In dry training races, laps on which most of the field ran more than 15% slower than
usual make up 2.3% of green laps in the 2026 lake (215 of 9,425; eight of nine races)
and 0.06% in the FastF1 table (28 of 45,027; two of 48 races). The three faults account
for all 215: 61, 96 and 58 laps, in the order of the table.

All three occur at 2026 R16. About 320 laps were neutralized there, and 86 are stored as
neutralized. The other 234 are stored as green: 44 on the two start laps, 49 under a
virtual safety car on laps 41 to 44, and 141 behind the safety car on laps 10 to 12 and
46 to 51.

The tyre records of 2026 R16 are wrong as well, for laps 2 to 9. The feed gives 21 of
the 22 cars a one-lap stint on lap 1, and the stored compound of 19 cars changes between
laps 1 and 2 with no pit stop. Lap times disagree with the stored compounds. The table
gives the median lap time in seconds:

| Cars, by the stored tyre on lap 1 | Cars | Stored on slicks, laps 4–8 | Lap 3 | Lap 4 | Lap 5 | Lap 6 | Lap 7 | Lap 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Intermediates, no stop before lap 8 | 9 | 8 | 115.0 | 111.8 | 111.6 | 112.2 | 112.9 | 113.5 |
| Slicks, pitted on laps 1–3 | 6 | 6 | pit laps | 111.9 | 111.4 | 112.7 | 114.1 | 115.2 |
| Slicks, no stop before lap 8 | 7 | 7 | 141.5 | 132.8 | 125.8 | 123.0 | 118.2 | 114.3 |

From lap 4 the first two groups run at one steady pace, and all 15 of those cars pit on
laps 8 to 10. The third group closes from 26.5 s to 0.8 s behind them, as slicks do on a
drying track. The reading that fits is that the 15 cars ran intermediates until their
stop and that the feed ends their intermediate stints after a lap or two. The lake holds
no second tyre source to confirm it. If it is right, 2026 R16 contains a real crossover
that the stored classes hide, and its score in the all-weather gate run (0.76) rests on
wrong tyre classes as well as wrong status codes.

Together the two faults explain the race's plain-lap error of 2.59 s. It is 8.4 s on the
171 laps wrongly stored as green, 5.1 s on another 98 laps run on laps 3 to 7, and 0.69 s
on the remaining 654, as in the other three races (0.49 to 0.73 s).

A related inconsistency shows in two training rounds and was not examined further. In
rounds 1 and 6, 88 of 118 later stints start on the lap of the pit record. In the other
seven rounds, 244 of 247 start on the lap after it. Round 1 also has 26 pit records for
32 later stints. The repair below examines it: the feed starts those stints on the
in-lap, and some pit records are filed under the wrong lap or missing.

Every 2026 result in this note was computed on these codes: field medians, the tyre and
safety-car training labels, the pit-loss discount under neutralization, the race-v3
evaluation and the development gate. How much they move is unknown until the lake is
rebuilt.

**Outcome.** The crossover model passes on training races and fails its held-out
check, so it is not validated and stays unwired. The rule in ADR 0008 stands. Both
failures come from first laps that are not racing laps, and the 2026 one also rests on
track status and tyre records that are wrong in the lake. A revised model needs a first
lap that never counts as a racing lap, a bridge that does not carry a pace across a jump
in the field median, a repaired 2026 lake, and wet races that no version of it has seen.

### Ingestion repair (ADR 0010)

Done on December 25, after the diagnosis above. No gate, held-out check or evaluation
was run, so there was no prediction to write.

The three status faults are fixed. Checking the pit and tyre records in the same way
found two more faults. In-laps came from pit records whose lap numbers are unreliable:
v2 flags 339 in-laps for the 364 laps that begin in the pit lane in the nine training
rounds. Tyre sets came from stint records whose lap ranges are unreliable: 142 of the
season's 865 changes of set fall on a lap where the car did not leave the pit lane.
That is the related inconsistency noted above, and it is wider than this note said.
Rounds 1, 5 and 6 start every later stint one lap early. Round 16's stint laps are
wrong for 20 of its 22 cars over the whole race, not only on laps 2 to 9.

The decoder now takes track status from whole-track messages only, in-laps from the
laps that begin in the pit lane, and tyre sets from the feed's order, placed on those
laps. A car whose sets cannot be placed that way is stored with an unknown compound.
The season was rebuilt offline from the retained responses into
`data/lake_2026_full_v3`. `data/lake`, `data/lake_2026_full`, `data/lake_2026_full_v2`
and the sprint hold-outs (`data/sprint_lake`, `data/holdout_2023_sprints` to
`data/holdout_2025_sprints`) are unchanged and keep the old decoding.

| Nine training rounds, 10,621 laps | v2 | v3 |
|---|---:|---:|
| Laps stored as neutralized | 493 | 995 |
| Clear racing laps that most of the field ran over 15% slow | 215 | 0 |
| Timed laps that overlap a VSC or safety-car period, stored clear | 378 | 0 |
| In-laps, for 364 laps that begin in the pit lane | 339 | 364 |
| Changes of tyre set on a lap that does not begin in the pit lane | 75 | 0 |
| Laps with an unknown compound | 35 | 1 |

No lap moved from a neutralization to clear. Of the 212 racing laps that lie wholly
inside a safety-car or VSC period, the median is 39% slower than the driver's usual
clear lap. Of the 9,047 clear racing laps, 99% are within 3.9% of it. Tyre age changed
on 1,735 laps, 1,633 of them in rounds 1 and 6, where every later stint had started
one lap early.

Over the whole season, laps stored as neutralized went from 1,345 to 2,710 of 26,905.
In 2026 R16 they went from 86 to 342 of 1,145, and the compound changed on 522 laps.
The placed tyres agree with the lap-time reading in the table above: nine cars on
intermediates until their stop on laps 8 to 10, six that changed to intermediates on
laps 1 to 3, and seven on slicks, one of which is stored as unknown. On these tyres
the race contains a crossover that the old records hid.

Two limits matter. After a standing start the feed does not mark the moment the
lights go out, so the decoder holds the safety-car code one lap longer than needed
where the cars line up before the timing line. That codes one raced lap as safety car
in 2026 R6 (lap 71) and in 2026 R16 (lap 3). And a tyre change that leaves no lap begun
in the pit lane cannot be placed, so the car is stored with an unknown compound. None
occurs in the 2026 races.

**Sprint hold-outs.** Sprint acquisition uses the same decoder. The 24 retained sprint
feeds of 2023 to 2026 were decoded again in memory, writing nothing, to see what the
stored hold-outs carry. Track status changes in five sprints: 2023 R4, 2025 R6, R19 and
R21, and 2026 R17. In the 2025 R6 sprint 124 laps move from clear to safety car and the
compound changes on 202 laps. Three stored sprints keep untimed laps after the finish,
so their stored distance is one lap too long: 2023 R18, 2024 R21 and 2025 R6. The stint
rule leaves 21 of 490 sprint entries with an unknown compound, 19 of them in the 2023
R12 and 2025 R23 sprints. These lakes are held-out evaluation data and recorded results
carry their checksums, so they were not rebuilt.

Every 2026 result in this note predates the repair: the race-v3 evaluation, the four
development-gate runs, R16's score in the all-weather run, and the crossover checks on
R16 and R20. None has been rerun. (The gates were rerun on December 29; see the
last section before Status.) Each rerun is a gate or held-out run, so its
prediction comes first and it is run once. Before that, `IsAccurate` needs one
definition: the OpenF1 lake infers it from sector sums, and FastF1 years take it from
the timing feed.

### Accurate-lap flag (ADR 0011)

Done on December 27. Again no gate, held-out check or evaluation was run.

The two sources flagged accurate laps by different rules. FastF1 applies five checks
that matter: no pit entry or exit on the lap, only clear or yellow flags during it, a
lap time and three sector times, sectors that add up within 3 ms, and a previous lap
not wholly behind the safety car. Recomputed from the baked 2022 to 2025 table, those
checks give FastF1's stored flag on every one of its 101,290 laps. The OpenF1 decoder
only asked for sectors that add up within 50 ms.

The decoder now applies FastF1's checks, and one more: the opening lap is never
accurate. FastF1 has no first-sector time for a standing start, so it never flags
that lap. OpenF1 publishes one, so the 2026 lake flagged it. The season is rebuilt as
`data/lake_2026_full_v4`. v3 is untouched.

| Nine training rounds, 10,621 laps | v3 | v4 | FastF1 training races |
|---|---:|---:|---:|
| Laps flagged accurate | 98.7% | 84.9% | 85.3% |
| Clean laps: accurate, clear track, not a pit lap | 9,191 | 9,021 | |
| Opening laps among the clean laps | 170 | 0 | 0 |
| Median `lap_time_delta_s` on lap 2 | −7.75 s | none | none |
| Median `lap_time_delta_s` on lap 3 | −4.41 s | −0.43 s | −0.67 s |

Of the 1,467 laps that lose the flag, 659 are pit laps and 615 are neutralized laps.
Every consumer already excluded those. The 170 opening laps are the only laps the
models lose. An opening lap is about 7 s slower than a racing lap, and it was the
first lap of the pace reference of every first stint, which is why laps 2 and 3 read
as 8 s and 4 s faster than expected. Pace features change on 2,589 laps, all before a
car's first stop. Nothing changes in later stints or in 2022 to 2025.

One difference remains, and it belongs to track status. FastF1's yellow status covers
a yellow flag in any sector, and 3.75% of laps in the FastF1 training races carry it
and are therefore not clean laps. The OpenF1 decoder codes yellow from whole-track
messages only, so no 2026 lap is coded yellow. Going by the sector flags in the feed,
179 of 9,593 clear laps in the training rounds (1.9%) ran under a yellow sector and
count as clean laps in 2026 only. The next section changes it.

The sprint hold-outs keep the old flag as well: 405 of the 490 opening laps in the 24
stored sprints are clean laps.

### Yellow flags in single sectors (ADR 0012)

Done on December 28. Again no gate, held-out check or evaluation was run.

FastF1's yellow status is a yellow flag anywhere on the track, and every car on track
carries it. The OpenF1 feed reports yellows by marshalling sector, and the decoder
ignored them. It now codes a yellow while any sector shows one and no safety car,
VSC or red flag is in force. A sector shows a yellow until its own clear. A
whole-track clear and a start or restart end every yellow, because the feed FastF1
reads is clear after each of them. The season is rebuilt as
`data/lake_2026_full_v5`. v4 is untouched.

| | FastF1 training races | 2026 training rounds | 2026 other rounds | 2026 season |
|---|---:|---:|---:|---:|
| Laps | 62,092 | 10,621 | 16,284 | 26,905 |
| Yellow laps: a yellow and no safety car, VSC or red flag | 2,331 | 179 | 1,070 | 1,249 |
| Share of laps | 3.75% | 1.69% | 6.57% | 4.64% |
| Clean laps lost against v4 | | 132 | 887 | 1,019 |
| Clean laps | 82.2% | 83.7% | 77.5% | 80.0% |
| A car's run of yellow laps is one lap | 83% | 97% | 78% | 81% |
| Pace of a yellow lap against the driver's clear median, dry races | 1.003 | 1.007 | 1.001 | 1.002 |

The rule was written on the nine training rounds and on FastF1's own data, and the
other 14 rounds were decoded afterwards without changing it. A second implementation
gives the same status on all 26,905 laps. Between v4 and v5 nothing differs but the
status and the pace features that are read from clean laps. The accurate flag is the
same on every lap.

Three things to know before relying on it.

- **It is checked against FastF1 on older races, not on 2026.** Formula 1's
  live-timing archive was asked for the 2026 status on December 28 and answers 401
  to every request. The check was run the other way: 34 races of 2023 and 2025 were
  decoded from OpenF1 and compared with the FastF1 status on disk
  ([note](2026-12-29-track-status-against-fastf1.md)). The two sources give the same
  code on 99.40% of 38,508 laps, and FastF1 has 96.6% of the decoded yellow laps.
- **Round 20 keeps 184 laps under a yellow that is probably a lost message.** Two
  neighbouring sectors go double yellow in the same second on lap 63. One is cleared
  7 s later and the other never, so every car's last nine or ten laps are yellow
  laps. The rule was fixed before that round was decoded and was left as it was. The
  older races have no such case: no yellow on a clear track lasts longer than 223 s
  there, against 808 s here.
- **The training rounds are the quiet ones.** The other rounds have nearly four
  times their share of yellow laps and lose 6.6% of their clean laps, against 1.5%.

The whole-track clear rule had no example in the training rounds. In round 9 it ends a
double yellow that the feed never clears, which would otherwise cover 151 more laps.

The sprint hold-outs store no yellow lap. Decoded with this rule, 281 of their 9,225
laps would be yellow laps.

### Gates on the repaired lake (race-v4d, race-v4dw), recorded before the runs

December 29. The three gates are rerun on `data/lake_2026_full_v5`, once in each
weather scope, with the configurations of race-v4b (dry) and race-v4w (all weather).
Nothing else changes. The pre-event pace, the pit-lane cache and the official results
are built from raw responses and do not depend on the decoder. race-v4c, the race-v3
evaluation and the crossover check are not rerun.

**What the repair changes in the gate's inputs.** This was measured on lap tables and
on training races, with no development race scored
(`runs/gate-rerun/prediction.md` has the full list).

- The calibration does not move. The tyre rates are 0.0499, 0.0216 and 0.0264 s/lap,
  the pace slope 0.8177, and the form model 0.468 and 0.469.
- The tyre booster's 2026 training targets shrink from a mean size of 2.06 s to
  0.63 s, against 0.58 s for 2025. The old targets carried the neutralized laps
  stored as clear and the opening lap as a pace reference.
- Replayed with race-v4b's boosters, the seven dry training races score 0.753 on v5
  against 0.743 on v2. Single races move between -0.12 and +0.20. With race-v4b's
  pretrain booster, which never saw 2026, they score 0.788.
- The dry development races replay nearly the same stops. Round 21 gains one stop.
  Three of Qatar's 16 stops and one of Abu Dhabi's 22 now fall under a
  neutralization, which discounts the pit loss by about 9 s. The pace baselines keep
  their order in three of the five races.
- Round 16 changes a lot: stops differ for 14 of its 19 drivers. Round 20 replays the
  same stops.

**Prediction.**

| Gate | Before | Predicted |
|---|---:|---|
| Legacy replay (2024) | 0.839 | 0.81 to 0.87, passes |
| Policy environment (2024), dry | 0.828 | 0.80 to 0.86, passes |
| Policy environment (2024), all weather | 0.825 | 0.80 to 0.86, passes |
| 2026 development, dry | 0.693 | 0.67 to 0.74, centre 0.705 |
| 2026 development, all weather | 0.661 | 0.61 to 0.70, fails |

The dry development gate needs +0.007 and is too close to call. The training races
point weakly up, so a pass is put at about 60%. Either way the score is expected
within 0.03 of the threshold, which is less than re-decoding moved single training
races. Qatar is the race most likely to move, in either direction (0.33 to 0.76 from
0.50). The all-weather gate is expected to fail (about 90%): round 20 replays the
same stops as when it scored 0.40. The tyre booster's validation error is expected
to fall from 3.55 s to between 0.48 and 0.62 s.

**Rules.** Each scope is run once and nothing is adjusted in response. No further
lake is built to move the score. A pass by less than 0.03 is a pass by the rule and
weak evidence, because these five races were scored in every earlier run. A score
within 0.01 of the threshold is reported as not robust: one swapped pair at Qatar
moves the mean by 0.005. Training is not started without the user's say.

**Result.** Both runs were made once on December 29, after the text above was
written. Every control held: the splits, the pretrain boosters, the pit model and the
calibration are the expected ones, and both runs fitted the same boosters. All three
gates pass in both scopes.

| Gate | race-v4b | race-v4d | race-v4w | race-v4dw |
|---|---:|---:|---:|---:|
| Lake and weather scope | v2, dry | v5, dry | v2, all | v5, all |
| Legacy replay (2024) | 0.839 | 0.833 | 0.839 | 0.833 |
| Policy environment (2024) | 0.828 | 0.827 | 0.825 | 0.823 |
| Qualifying-initialized 2026 development | 0.693 | **0.746** | 0.661 | **0.702** |

| Round | Drivers | On v2 | On v5 |
|---|---:|---:|---:|
| R15 | 15 | 0.793 | 0.800 |
| R18 | 11 | 0.664 | 0.664 |
| R21 | 18 | 0.794 | 0.794 |
| R22 Qatar | 8 | 0.500 | 0.714 |
| R23 Abu Dhabi | 13 | 0.714 | 0.758 |
| Mean of the dry five | | 0.693 | 0.746 |
| R16, all weather only | 19 | 0.760 | 0.805 |
| R20 São Paulo, all weather only | 8 | 0.405 | 0.381 |
| Mean of all seven | | 0.661 | 0.702 |

**Against the prediction.** The 2024 gates and the tyre booster's validation error
(0.548 s) are inside their ranges, and so is each dry development race. Two
predictions failed. The dry mean is 0.006 above its range. The all-weather gate was
expected to fail and passes, 0.002 above the threshold.

**Where the gain comes from.** This was computed after the runs with the gate's own
function, which reproduces the four gate values.

| Dry development gate | v2 laps | v5 laps |
|---|---:|---:|
| race-v4b models | 0.693 | 0.741 |
| race-v4d models | 0.708 | 0.746 |

The decoding of the development races' own laps gives +0.048, and 0.043 of it is
Qatar. The refitted models give +0.015 on the old laps and about +0.005 on the new.

At Qatar a VSC was deployed at 16:19:29. Its ending was announced 34 s later and the
track was clear after 45 s. Six of the eight lead-lap cars stopped on that lap, lap
11. The old decoder did not read "VSC DEPLOYED", so it knew the neutralization only
from "VSC ENDING". That message fell in lap 11 for three of the six cars and in lap
12 for the other three. The simulator discounts a stop under a neutralization by
40%, so it charged three of six identical stops 9.2 s more than the others. v5 codes
lap 11 as a VSC lap for all eight cars. Qatar then scores 0.714 with either set of
models, the same as ranking its drivers by qualifying order.

**What the pass shows.**

- By the project's rule the gates pass in the dry scope, so the rule no longer
  blocks training a dry-scope race-v4 policy. The margin is 0.046 and no single race
  carries it: leaving any one race out gives 0.73 to 0.77.
- The simulator now ranks these drivers as well as the information it starts from,
  and no better. On the dry five, qualifying order alone scores 0.740 and the
  pre-event pace baseline alone 0.749, against the simulator's 0.746. On v2 the
  simulator was below both (0.693 against 0.740 and 0.741). Round 18 is still ranked
  worse than by qualifying order (0.664 against 0.900): the extra stops that the
  gate investigation found under-rewarded are not fixed.
- The all-weather pass is not robust. One swapped pair in an eight-driver race moves
  the mean by 0.003, and the margin is 0.002. Without round 16 the mean is 0.685, and
  São Paulo still scores 0.38. ADR 0008's rule is unchanged: no crossover cost is
  modelled, so no policy chooses wet tyres.
- These races are development data, scored in six runs by now. Nothing was fitted to
  them in this step: the decoder rules came from the training rounds and from
  FastF1's seasons, and were checked on 34 older races.
- The safety-car booster has no skill on the 2026 validation rounds. Its area under
  the curve is 0.40 on 165 laps, 20 of them positive, and was 0.52 on the old labels.
  It keeps one fine-tune tree. It does not enter simulated lap times.

Not rerun: race-v4c, the race-v3 evaluation on Qatar and Abu Dhabi, and the crossover
checks. The gated worlds are in `runs/race-policy-v4d-snapshot` and
`runs/race-policy-v4dw-snapshot`. No policy was trained in this step. The sprint
hold-outs that would test one keep the old decoding.

### Policy training on the gated world (race-v4d), recorded before the runs

December 29. Three seeds of the battery controller are trained on
`runs/race-policy-world-v4d` with the script and options that trained race-v3: 10
epochs, probe window 12, pace threshold 0.30, risk budget 3.6 and monitor threshold
0.06. The runs are validation-only. A checkpoint is selected on the development races
and the held-out sprints stay closed.

**A fix came first.** The world was built on Windows and records its hold-out paths
with backslashes. `scripts/train_race_policy.py` compared them as forward-slash
strings and would have refused to start, although the checksums match. It now accepts
either spelling, with a test. `ml/` and `services/` are unchanged, so their
fingerprint still equals the gated world's. `train_energy_2023.py` and
`train_energy_bounded.py` carry the same comparison and were not changed.

**What the controller can do.** The race gate authorizes every push. The network
only chooses between saving and balanced deployment, and the gate passes a save
through. Before training, the gate was scored alone on the seven dry training races
(21 episodes), with a constant balanced suggestion in place of the network, next to
the race-v3 checkpoint. Negative is faster than balanced deployment.

| Assumption | Gate alone | race-v3 network and gate |
|---|---:|---:|
| Nominal | -0.423 s | -0.268 s |
| High recovery | -0.708 s | -0.708 s |
| No pace benefit | +0.011 s | +0.011 s |
| High recovery, no pace benefit | +0.045 s | +0.045 s |
| High recovery, triple tyre effect | -0.546 s | -0.546 s |
| Low recovery | 0.000 s | +0.032 s |

On these races the network changes nothing or loses time. The loss is in round 3,
where it saves on every lap that follows a safety-car lap. The gate never lets the
saved energy be spent, apart from 1.2 MJ on the final lap.

**What the repair changes.** A VSC period now lasts about two laps in the training
rounds. The fitted chance that a VSC lap follows a VSC lap is 0.53, and was 0.10 in
race-v3's fit. With the new fit, the teacher that labels the training examples
prefers saving after a VSC lap when the store holds 2.0 MJ or less. With the old fit
it preferred balanced deployment.

**Prediction.** `runs/train-v4d/prediction.md` has the full text.

- The gate alone scores -0.374 s in the nominal assumption on the 15 validation
  episodes (5 dry development races, 3 drivers each). Four races push on the final
  lap. Round 15 cannot, because its last two laps are under yellow.
- No race-v4d checkpoint beats the gate alone by more than 0.02 s in the nominal,
  no-benefit or high-recovery rows (90%). In the nominal row each is worse than the
  gate alone by more than 0.05 s (85%).
- At epoch 10 the network saves after VSC laps in at least two of three seeds (70%).
  One save in each race, after its first safety-car or VSC lap, gives -0.080 s in
  the nominal row.
- Against the race-v3 checkpoint on the same episodes, race-v4d is worse in the
  nominal row by more than 0.05 s (65%), within 0.05 s (20%) or better by more than
  0.05 s (15%).

**Rules.** Each seed is trained once and nothing is retrained in response. The
comparison is run once. No result on these 15 development episodes supports
promoting a policy, and Race Center keeps race-v3 whatever the outcome.

**Result.** All three runs completed on December 29, in under two minutes each. Each
used 651,663 examples from 20 schedules. The comparison reproduces every kept
checkpoint's validation deltas exactly.

| Assumption | Gate alone | race-v3 | v4d seed 42 | v4d seed 11 | v4d seed 23 |
|---|---:|---:|---:|---:|---:|
| Nominal | -0.374 | -0.285 | -0.221 | -0.336 | -0.336 |
| High recovery | -0.374 | -0.374 | -0.374 | -0.374 | -0.374 |
| No pace benefit | +0.010 | +0.010 | +0.010 | +0.010 | +0.010 |
| High recovery, no pace benefit | +0.010 | +0.010 | +0.010 | +0.010 | +0.010 |
| High recovery, triple tyre effect | -0.355 | -0.355 | -0.355 | -0.355 | -0.355 |
| Low recovery | 0.000 | -0.043 | -0.043 | -0.043 | 0.000 |
| Kept epoch | | 1 | 1 | 5 | 5 |

- **The gain is the gate's final-lap push.** It is worth 0.468 s and is made in 12 of
  the 15 episodes, in every assumption but low recovery, where it is made in none.
  The gate makes no exploratory push in any episode under any assumption, so
  assuming high recovery changes nothing on these races.
- **No network beats the gate alone**, except in the low-recovery row, where race-v3
  and two of the new seeds gain 0.043 s. In the nominal row every network is slower
  than the gate alone, by 0.038 to 0.154 s. All of that is saving on laps that
  follow a safety-car lap, in rounds 15 and 21.
- **These races do not rank race-v4d against race-v3.** Seeds 11 and 23 are 0.051 s
  faster in the nominal row and seed 42 is 0.064 s slower. One save on a safety-car
  lap costs 0.096 s, and one on a green lap costs 0.48 s. Each difference is a
  handful of such laps in round 21, where race-v3 saves on seven laps for one
  driver.
- **The fully trained networks are the slowest.** At epoch 10 the nominal row is
  -0.080 s for seeds 42 and 23 and -0.144 s for seed 11. In every seed that is the
  worst, or equal worst, of the three epochs scored. The first figure is exactly
  the one worked out beforehand for one save in each race, after its first
  safety-car or VSC lap. The trainer kept earlier epochs, and in the nominal row no
  kept checkpoint saves after a VSC lap. The epoch-10 networks were not stored, so
  their saves are read from the deltas and not from their laps.

**Against the prediction.** The gate's three exact rows and the race-v3 row held.
The call that the fully trained networks save after VSC laps agrees with their
deltas but cannot be confirmed. Four calls failed:

- The example count is below its range (0.65 million against 0.70 to 0.76).
- The gate was expected to make exploratory pushes under high recovery and made
  none.
- Only seed 42 is worse than the gate alone by more than 0.05 s. The other two are
  worse by 0.038 s.
- race-v4d was expected to be worse than race-v3. That holds for one seed of three.

Scored afterwards on the 21 training episodes (not a prediction), the new checkpoints
give -0.268, -0.339 and -0.396 s in the nominal row against the gate's -0.423 s. The
other rows match the gate, except low recovery, where they range from -0.037 to
+0.002 s.

**Reading.** Retraining on the repaired season gives no battery policy that these
races show to be better than race-v3. The network has no say in four of the six
assumptions, costs time in the nominal one and gains at most 0.04 s in the
low-recovery one. That gain was later traced to a tie-break that loses time on the
training races (next section). The teacher plans pushes that the gate never
authorizes, so the network that follows the teacher most closely does worst. The
checkpoints are in `runs/race-policy-v4d-snapshot/runs/race-policy-v4d-seed-*`. No
held-out data was opened, and Race Center still uses race-v3.

### A teacher that follows the gate (race-v4e), recorded before the runs

December 29. The teacher is the planner that labels the synthetic examples the
battery controller learns from. On every later lap it took the cheapest of saving,
balanced deployment and pushing. The race gate runs a suggested push as balanced
deployment and pushes on its own rules, so the teacher banked energy for pushes that
never happen. [ADR 0013](../decisions/0013-gate-aware-battery-teacher.md) adds a
teacher that plans what the gate executes. The race trainer selects it with
`--teacher gate-aware`. The default is the old teacher, and its 651,663 examples are
byte-identical before and after the change.

**The change.** With the option the teacher does two things.

- It plans as the gate executes. A suggested push costs what balanced deployment
  costs. On the final lap of the race the gate pushes whatever is suggested, if the
  lap before was clear, the car does not pit and the store holds 1.2 MJ.
- It labels only what a network can act on. A push is never a label. A save is a
  label only where it is strictly better than balanced deployment.

The second rule was not in the plan. A probe on the training races showed it is
needed.

**What the labels show.** Lap 12 of a 57-lap schedule with one stop, a store of
2.0 MJ and nominal recovery. Each cell is the regret of a save and of balanced
deployment, in seconds. The lower one is preferred.

| Lap before | Old teacher: save, balanced | Gate-aware plan: save, balanced |
|---|---:|---:|
| Clear | 0.066, 0.002 | 0.354, 0.000 |
| Safety car | 0.000, 0.039 | 0.132, 0.000 |
| VSC | 0.006, 0.026 | 0.264, 0.000 |

The old teacher prefers a save on 95% of that schedule's laps after a safety-car lap
and on 91% after a VSC lap. The gate-aware plan prefers it on none: at nominal
recovery balanced deployment keeps the store at 2.0 MJ, and energy above the 1.2 MJ
that the final lap can use is never spent. At half the recovery both teachers prefer
a save after a safety-car or VSC lap while the store is not empty, by 0.06 to 0.22 s.
After a clear lap, and with an empty store, a save and balanced deployment cost
exactly the same.

**Two probes on the training races.** Probe networks were trained with seeds 7 and 8
and scored on the 21 training episodes. No development episode was scored to design
the change. In the five rows other than low recovery every probe equals the gate
alone, with no save in the nominal row. The low-recovery row, where the gate alone
scores 0.000:

| Labels | Seed 7, epochs 1, 5, 10 | Seed 8, epochs 1, 5, 10 |
|---|---:|---:|
| Gate-aware plan, every mode labelled | +0.283, -0.037, -0.037 | +0.283, +0.207, -0.037 |
| Gate-aware plan, strict labels | -0.037, -0.037, -0.037 | -0.037, -0.037, -0.037 |

With every mode labelled, a tie between saving and balanced deployment splits the
label, and the network keeps saving after clear laps. At low recovery that strands
the 0.8 MJ left after lap 1: +0.32 s in six of the seven races. With strict labels
the saves after clear laps are gone. The -0.037 s is round 10, which starts behind
the safety car: -0.256 s for each driver, and 0.000 in every other race.

**The low-recovery gain recorded above was a tie-break.** The recorded race-v4d
comparison was read again, without scoring anything. The 0.043 s that race-v3 and
two race-v4d seeds gain on the development races is round 23 and one driver of round
18. Both open with a yellow lap and a VSC on lap 2. Those networks save on lap 2 and
on almost every later lap, which happens to move 0.8 MJ off the VSC lap. On the
training races the same habit loses time: race-v3 scores +0.032 s there. The fixed
teacher labels no save after a clear or yellow lap, so that gain should disappear.

**Prediction.** `runs/train-v4e/prediction.md` has the full text.

- The rebuilt world passes its three gates with race-v4d's scores to every digit, and
  its tyre, safety-car, pit-time and calibration models have the same checksums
  (95%). The teacher is used by no gate.
- Each new checkpoint equals the gate alone within 0.005 s on the 15 validation
  episodes: -0.374 s in the nominal row (85%), 0.000 in the low-recovery row (80%)
  and the gate's figure in the other four (90%). No development race has a safety
  car or VSC on lap 1.
- Epochs 1, 5 and 10 get the same score, so the trainer keeps epoch 1 in every seed
  (70%).
- Against race-v3 the new checkpoints are 0.090 s faster in the nominal row and
  0.043 s slower in the low-recovery row. The second is the tie-break going away and
  is not read as a regression.
- Scored afterwards on the 21 training episodes, each new checkpoint equals the gate
  alone in five rows and gains 0.037 s at low recovery (80%).

**Rules.** The world is built once and used only if its gates pass. Each seed is
trained once with race-v3's options and nothing is retrained in response. Each
comparison is run once. The held-out sprints stay closed, no result on these
development episodes supports promoting a policy, and Race Center keeps race-v3.

**Result.** The world was built once and passes its three gates with race-v4d's
scores to the last digit: 0.833, 0.827 and 0.746. Its `gates.json` and its tyre,
safety-car, pit-time and calibration files are byte-identical to race-v4d's. Each
seed trained in under two minutes on 651,663 examples from 20 schedules. The
comparison was run once, for the gate alone and seven networks. Where a cell has
three figures they are seeds 42, 11 and 23.

| Assumption | Gate alone | race-v3 | race-v4d | race-v4e |
|---|---:|---:|---:|---:|
| Nominal | -0.374 | -0.285 | -0.221, -0.336, -0.336 | -0.374, -0.374, -0.374 |
| High recovery | -0.374 | -0.374 | -0.374 in each | -0.374 in each |
| No pace benefit | +0.010 | +0.010 | +0.010 in each | +0.010 in each |
| High recovery, no pace benefit | +0.010 | +0.010 | +0.010 in each | +0.010 in each |
| High recovery, triple tyre effect | -0.355 | -0.355 | -0.355 in each | -0.355 in each |
| Low recovery | 0.000 | -0.043 | -0.043, -0.043, 0.000 | 0.000, 0.000, 0.000 |
| Kept epoch | | 1 | 1, 5, 5 | 1, 1, 1 |

- **Each new network equals the gate alone in every episode of every row.** None
  saves in the nominal row. There race-v3 saves on 10 laps that follow a safety-car
  lap, and the race-v4d seeds on 12, 6 and 6.
- **The earlier figures reproduce exactly.** The gate alone, race-v3 and the three
  race-v4d checkpoints give the recorded race-v4d comparison again, episode for
  episode. The rebuilt world is the same world.
- **The low-recovery tie-break is gone.** In that row each new network saves 72
  times: after 47 safety-car laps and 25 VSC laps, and never after a clear or yellow
  lap. All of it is with an empty store, where a save and balanced deployment
  deliver the same energy. race-v3 saves on 678 laps that follow a clear or yellow
  lap, and race-v4d seed 42 on 707.
- **Training longer no longer changes the result.** Epochs 1, 5 and 10 get the same
  score in every seed, the gate's own -0.0356, so the trainer keeps epoch 1. In
  race-v4d the networks trained longest were the slowest.
- **On the training races**, scored afterwards as announced, each new network equals
  the gate alone in five rows and gains 0.037 s at low recovery. That is round 10,
  which starts behind the safety car: -0.256 s for each driver.

**Against the prediction.** All of it held, and every figure that was named exactly
came out exactly. The two probes on the training races had shown the behaviour
beforehand. What the runs add is that the change was ported correctly and that it
carries over to races it was not designed on.

**Reading.** The teacher is fixed. A network trained on it no longer loses time
against the gate. It also gains nothing on the development races: the policy these
races can show is the gate's, and all of its gain is the final-lap push, 0.468 s in
12 of 15 episodes. What the network can still add is a save behind a safety car at
the very start of a race when recovery is scarce. One training race has that and no
development race does, and the energy model is assumed, so it is no evidence that
the network is worth keeping. The race-v3 network that Race Center uses is 0.090 s
slower than its own gate alone at nominal recovery on these races. The checkpoints
are in `runs/race-policy-v4e-snapshot/runs/race-policy-v4e-seed-*`. No held-out data
was opened, nothing was promoted and Race Center still uses race-v3.

## Status

race-v3 remains the experimental candidate in Race Center. The race-v4 inputs,
configuration and snapshot tooling are ready. On the lakes before the decoder repair
the 2026 development gate failed four times (v4, v4b, v4c and v4w). On the repaired
lake all three gates pass (December 29): the development gate scores 0.746 in the dry
scope and 0.702 in all weather, and the all-weather margin is not robust. The gated
worlds are race-v4d and race-v4dw. The simulator ranks the development drivers as
well as their pre-event pace does, and no better.

Three race-v4d seeds of the battery controller were trained on December 29, in
validation-only mode. They show no improvement on race-v3. At nominal recovery every
network is slower than the race gate on its own, because the teacher that labels
the training examples planned pushes the gate never executes. The teacher was then
changed to plan what the gate executes (ADR 0013), the world was rebuilt as race-v4e
with the same gate scores, and three seeds were trained on it. They equal the gate
alone in every episode of the development races. The network no longer costs time
and adds nothing there: the gain is the gate's final-lap push. No held-out test was
run and Race Center keeps race-v3.

The OpenF1 red-flag mapping is fixed. The simulator and gates can replay wet and
mixed races (ADR 0008). The field-relative tyre calibration was tested once on the
old lake and failed the gate (0.679). A fresh independent test needs 2027 races.
Qatar and Abu Dhabi are now development data for any v4 world.

A wet-tyre crossover model is proposed in ADR 0009, with its estimator and a lap-level
validation command. It passes on training races and failed two of five held-out
criteria, so it is not wired into any environment and no policy chooses wet tyres.

The OpenF1 decoder is repaired (ADR 0010), flags accurate laps by FastF1's rule
(ADR 0011) and decodes yellow flags in single sectors (ADR 0012). The season is
rebuilt as `data/lake_2026_full_v5`. The repair covers virtual safety cars,
safety-car periods cut short by sector flags, the laps before a standing start,
in-laps, tyre stints, the opening lap and laps under yellow. The gates were rerun on
it on December 29. The race-v3 evaluation, the race-v4c run and the crossover checks
still predate it. The older lakes, the frozen `data/lake` and the sprint hold-outs
among them, keep the old decoding.

The decoder was compared with FastF1 on 34 races of 2023 and 2025
([note](2026-12-29-track-status-against-fastf1.md)). The yellow rule holds there. Three
cases are not decoded as FastF1 has them, and none is fixed: a slippery-surface flag
that replaces a sector's yellow, a restart behind the safety car after a red flag,
and a car's last lap into the pit lane. The first two change no lap of the 2026
season. The third was not counted there.
