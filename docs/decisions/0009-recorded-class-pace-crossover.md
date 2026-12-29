# ADR 0009: Recorded tyre-class pace as the wet crossover model

**Status:** proposed, 2026-12-25; not validated. The estimator and its lap-level
validation are implemented and tested, and the model passes its checks on training
races. It failed two of the five held-out criteria below. Both failures were traced to
the first lap of a race, and the 2026 one also to track status and tyre records that
were wrong in the lake it ran on. [ADR 0010](0010-openf1-race-state-decoding.md)
repairs those records; the check has not been rerun. Nothing is wired into the
environments, so ADR 0008's rule stands: no compound-choosing policy is trained on wet
races.

## Context

ADR 0008 lets the simulator replay recorded stops for intermediates and wets. It adds no
crossover cost, and it blocks any policy that chooses those tyres until a crossover
model exists that states its assumptions and is validated on its own.

The crossover cost is the lap-time difference between tyre classes (slick, intermediate,
wet) on the same lap. The simulator builds a lap from the recorded field median, a
driver baseline and tyre terms. The field median describes whatever most of the field
was running. A car on another class gets the same lap, so the wrong tyre costs nothing
and the right tyre, fitted early, gains nothing.

A general cost, in seconds as a function of how wet the track is, cannot be fitted. The
data holds no wetness measurement, and ADR 0008 found the laps on the minority tyre too
few and too self-selected. Each recorded race does hold its own measurement, though: on
a lap where several cars ran each class, the gap between them is on record for exactly
those conditions.

## Decision

Measure the class gap from the recorded race, lap by lap, and charge an assumed deficit
wherever the race holds no evidence. `services/simulator/class_pace.py` returns, for one
race and one simulated driver, the seconds to add to the field-median lap for each tyre
class on each lap. The offsets belong to the recorded environment. They use the whole
race, including laps after a decision, so they are never a policy observation.

Terms:

- **Racing lap.** Timed, not a pit lap, and either green and accurate or under yellow.
- **Field class.** The class with the most racing laps on that lap. Without any, the
  class most cars are on. A tie keeps the previous lap's class.
- **Driver effect.** A driver's median gap to the per-lap median of racing laps on the
  field class, taken without the simulated driver's laps. It needs five laps; a driver
  without one provides no measurement.
- **Class pace.** The median, over the other drivers, of racing laps with each driver's
  effect removed. The offset is the class pace minus the field median.

| Evidence for a class on a lap | Offset | Support |
|---|---|---|
| The field's class, no other class measured | exactly 0 | `FIELD` |
| The field's class, another class also measured | class pace − field median | `FIELD` |
| Racing laps by at least two other drivers | class pace − field median | `MEASURED` |
| Fewer, but the simulated driver set a racing lap on it | pace including that lap − field median | `OWN_LAP` |
| On track but untimed (pit laps), with a measured lap next to it | that lap's pace − field median | `BRIDGED` |
| Run by two other cars or by the simulated driver, nothing measured next to it | the field class's offset | `UNTIMED` |
| Safety car, virtual safety car or red flag | 0 for every class | `NEUTRALIZED` |
| None | the field class's offset + 30% of the field-median lap | `UNSUPPORTED` |

The three numbers behind these rules (two drivers, one lap of bridging, 30%) are the
defaults of `ClassPaceAssumptions`.

### Assumptions

Each was set on training years only (2022, 2023 and 2025, without the held-out sprint
weekends). The evidence is in the Validation section.

1. **Classes, not compounds.** Soft, medium and hard share one class and keep the
   existing tyre model. The offsets describe the gap between classes only.
2. **One pace per class and lap.** With each driver's usual pace removed, every car on
   a class laps at the same pace on a given lap.
3. **Two drivers make a measurement; one does not.** At Monaco 2022, one car is recorded
   on hard tyres from lap 3 of a wet race, at intermediate pace. That is almost
   certainly a labelling error, and as single-car evidence it would have made slicks 2 s
   a lap faster than wets. Compound labels are otherwise taken as recorded.
4. **A lone runner keeps their own lap.** When fewer than two others ran a class, the
   simulated driver's own racing lap is included. That reads the recorded outcome back
   rather than measuring anything. It covers 61 of 7,118 recorded laps (0.9%), is never
   evidence for another driver, and is never carried to another lap.
5. **Untimed laps are bridged by one lap.** An out-lap or in-lap takes the class pace
   of the adjacent lap, provided at least two other drivers measured it. Between two
   measured laps the pace is interpolated.
6. **A pace held from the lap before cannot beat the field.** When a class has no
   measurement after a lap, its cars are usually all pitting because it just got worse.
   The held pace may then be slower than the field's class, never faster.
7. **Run but unmeasured means the field's pace.** This is the neutral fallback. It
   also lets a simulated driver join a change the field made on untimed laps.
8. **Nobody ran it: 30% of the lap.** The largest deficit measured on racing laps is
   24.0% of the field lap (slicks in rain, Zandvoort 2023). Conditions that no two cars
   ran are no kinder than conditions some did, so the guard sits above that. It keeps
   counterfactual choices inside the recorded evidence and is not a pace estimate. A
   recorded driver's own class is always at least `UNTIMED`, so replaying recorded
   actions never incurs it.
9. **Neutralized laps carry no offset.** The simulated driver's own recorded track
   status decides, because lap boundaries differ between cars.
10. **No field median, no bridge.** Most races have no timed first lap, and the
    simulator substitutes 90 s there. A pace from another lap is not compared with it.

### Wiring, once a model is validated

The estimator stands alone. Wiring it into the environments needs three changes
together, behind an option that defaults to off.

- **Offset.** Add `offset_s(compound, lap)` to the simulated lap, from a profile built
  for the simulated driver.
- **Baseline.** In a race with more than one tyre class, take the base environment's
  driver baseline from `class_consistent_baseline`: the driver's first ten clean laps on
  which the field median alone describes their class. The usual rule averages the clean
  laps among the first ten of the race. If those were run on another class, the class
  gap enters the baseline and is charged on every lap. Single-class races keep the
  usual rule, and the energy environment keeps its pre-event baseline.
- **Tyre term.** For intermediate and wet compounds, leave out the learned tyre term
  and keep the synthetic wear term. The learned term predicts a lap's deviation from the
  stint's running median. On a drying track that is track evolution, which the field
  median already carries.

## Validation

### Training years

Eight wet races: 2022 Imola, Monaco, Singapore and Japan; 2023 Monaco and Zandvoort;
2025 Australia and Britain. `ml.pipelines.class_pace_validation` reproduces the
lap-level figures. It reads races the way training does: the legacy gold table is
rebuilt by `rebuild_legacy_session`, because its stored track-status codes differ from
the ones training recomputes.

**Leave one driver out.** Each racing lap is compared with the field median plus the
driver's usual pace. The class pace is measured without that driver.

| Racing laps | Laps | Mean absolute error without offsets (s) | With offsets (s) |
|---|---:|---:|---:|
| One class measured | 5,773 | 0.72 | 0.72 (unchanged by construction) |
| Field's class, mixed lap | 519 | 1.46 | 1.33 |
| Minority class, measured | 134 | 3.90 | 1.66 |

Measured laps improve where the gap is large (Zandvoort 2023: 8.87 → 1.63 s) and get
slightly worse where it is small (Monaco 2022: 1.30 → 1.56 s; Monaco 2023: 1.71 →
1.83 s).

**Bridging.** Hiding one measured lap at a time and bridging it gives a mean absolute
error of 1.26 s (all 44 hidden laps bridged, 84% within 2 s, worst 6.0 s), against
3.59 s with the lap left at the field's pace. Bridging two-lap gaps has a worst error of
9.3 s, hence the one-lap reach. Three training laps show a whole class pitting together.
At Monaco 2023 (lap 55) the one car that stayed out lost 21.5 s, while the held pace
credited slicks 5 to 7 s. In-lap times at Zandvoort 2023 (lap 61) point the same way,
and those at Silverstone 2025 (lap 10) point the other way. Assumption 6 sides with the
first two. It raises the masked error from 1.16 to 1.26 s.

**Support.** Of 7,118 recorded laps outside neutralizations, 6,755 are on the field's
class, 204 measured, 61 own laps, 56 bridged, 42 untimed and none unsupported. In 57 dry
training races, slick offsets are exactly zero for every simulated driver.

**In the environment.** The three wiring changes were applied through the existing
hooks in a scratch subclass, on the five training wet races without a red flag. Replay
used recorded actions and lead-lap finishers.

| | Current simulator | Baseline rule only | Offsets only | Full design |
|---|---:|---:|---:|---:|
| Mean Spearman ρ, five races | 0.548 | 0.733 | 0.558 | 0.713 |
| Intermediate laps: bias, error (s) | −0.67, 1.21 | −0.53, 0.91 | | +0.02, 0.71 |
| Slick laps: bias, error (s) | −0.06, 1.10 | +0.12, 0.94 | | +0.11, 0.92 |

The learned tyre term makes intermediate laps too fast in all five races (−0.12 to
−1.06 s). Without it the bias stays within 0.25 s and the error falls in every race.

### Held-out protocol, written before the run

Held-out wet races: 2024 Canada (R9) and Britain (R12) from the gate year, and 2026 R16
and R20 from the development gate. 2024 São Paulo stays out: it was red-flagged and
belongs to a held-out sprint weekend. None of the four informed any choice above. The
code was frozen first, the run is made once, and nothing is adjusted in response.

Lap-level criteria, pooled over the four races and read from the validation report:

1. Minority-class measured laps: the error with offsets is below the error without,
   and at most 2.5 s. Inconclusive under 30 laps.
2. Field's class on mixed laps: the error with offsets is at most 0.10 s above the
   error without.
3. Masked bridging: the error is at most 2.0 s and below the error at the field's
   pace. Inconclusive under 10 bridged laps.
4. The largest measured deficit stays within the 30% guard.
5. No recorded lap is `UNSUPPORTED` for its own driver. This holds by construction, so
   a violation is a bug.

Prediction: all five hold, with criteria 2 and 3 the least certain.

In-environment criteria, for a wiring change. They apply only to a model that has
passed the lap-level criteria. Each is run once, after the wired environment reproduces
the training replay (0.850, 0.755, 0.643, 0.565 and 0.754):

- Dry races score identically with the option on.
- The 2024 policy-environment gate under `weather_scope: "all"` still passes, with R9
  and R12 within 0.15 of their current 0.64 and 0.98.
- The 2026 development gate still fails near 0.661, with R16 and R20 within 0.15 of
  0.76 and 0.40. That environment keeps its pre-event baseline, so only the offsets and
  the tyre-term change act on it.

These reference values were measured on the lake before the decoder repair. On the
repaired lake the all-weather development gate scores 0.702, with R16 at 0.81 and
R20 at 0.38 ([season note](../experiments/2026-12-24-full-season-evaluation.md), December 29). The
criteria have to be restated on those values before any wired run.
- Intermediate racing laps in the four races are biased by less than 0.3 s.

### Held-out result

Run once on 2026-12-25 with the frozen code. The report is in
`runs/class-pace/heldout.json`. The prediction was wrong: two criteria fail.

| Criterion | Result | Verdict |
|---|---|---|
| 1. Measured laps on the minority class | 27 laps: 12.86 → 7.71 s | Inconclusive (under 30 laps). The error is three times the 2.5 s bound |
| 2. Field's class on mixed laps | 226 laps: 1.80 → 2.02 s | **Fails**: 0.22 s worse, against an allowance of 0.10 s |
| 3. Masked bridging | 16 of 17 laps bridged: 2.53 s, against 5.83 s at the field's pace | **Fails** the 2.0 s bound |
| 4. Largest measured deficit | 18.3% of the field lap | Passes |
| 5. Unsupported recorded laps | None of 4,538 | Passes |

The same run, split by race:

| Race | Measured laps: without → with (s) | Field's class, mixed laps: without → with (s) | Bridged laps: error, at field pace (s) |
|---|---|---|---|
| 2024 R9 Canada | 3 laps: 0.71 → 1.11 | 120 laps: 1.45 → 1.55 | 8 laps: 3.56, 2.02 |
| 2024 R12 Britain | 15 laps: 13.12 → 1.87 | 83 laps: 0.65 → 0.69 | 6 laps: 1.50, 11.21 |
| 2026 R16 | 9 laps: 16.47 → 19.66 | 12 laps: 14.18 → 17.25 | none |
| 2026 R20 São Paulo | none | 11 laps: 0.69 → 0.60 | 2 laps: 1.53, 4.95 |

- **Where it works.** At Silverstone 2024 the model does what it did at Zandvoort in
  training: an error of 13 s falls below 2 s.
- **Criteria 1 and 2 fail on one lap of 2026 R16.** Its 21 mixed laps come from 21
  different drivers, so they are a single lap of the race. On it, lap times sit 14 to
  20 s away from the field median plus the driver's usual pace, on either tyre class.
  One pace per class and lap (assumption 2) does not hold there, and the offsets make
  the error larger. Plain laps of that race are also less regular than elsewhere
  (2.59 s, against 0.49 to 0.73 s in the other three).
- **Criterion 3 fails on one bridged lap at Canada 2024,** which is 16.3 s off. The
  other 15 average 1.6 s. In that race, bridging did worse than leaving the lap at the
  field's pace.
- **The errors are heavy-tailed.** Median errors resemble training (2.55 s on measured
  laps, 1.12 s on bridged laps). The means do not, and a model that prices tyre
  decisions is exposed to exactly those laps.

Nothing was changed in response.

### Diagnosis of the two failures

The two laps were opened afterwards, on 2026-12-25, at the user's request. From here on
the four races are development data. The estimator is unchanged.

Both failures are first laps, and neither measures a tyre.

- **2026 R16, lap 1, ran behind the safety car.** The race started with two laps behind
  it and then a standing start, which begins lap 3. The feed announces this as
  "FORMATION LAP(S) BEHIND SAFETY CAR" and "SAFETY CAR LIGHTS ON", never as "SAFETY CAR
  DEPLOYED", so ingestion stores both laps as green. OpenF1 also marks lap 1 accurate
  for all 22 cars. Lap times run from 152 to 216 s against about 110 s at racing pace,
  and they follow the queue: 3.1 s per position, with a correlation of 0.99. Thirteen
  cars are stored on slicks and nine on intermediates, and the estimator read the queue
  as a class gap.
- **Canada 2024, lap 1, is a standing start under a yellow flag,** which makes it a
  racing lap. Two cars started on full wets. The check hid their first lap and bridged
  it from lap 2. The field median of lap 1 is 12 s slower than that of lap 2, and the
  bridge carries a pace in seconds, not a gap to the field. The same jump put 7.5 s of
  error on the hidden lap 2.

The training races could not show either. Lap 1 was a racing lap in three of the eight
training wet races, each time with one tyre class on track. In the 15 training races
where lap 1 is a racing lap for at least five cars and lap 2 is green, its field median
is 7.2 s slower than lap 2's (4.3 to 11.6 s). The two sources also treat it differently.
OpenF1 marks lap 1 accurate, so it is a racing lap in eight of the nine 2026 training
races. The FastF1 table never does, so it is one only under a yellow flag.

With lap 1 set aside, the held-out figures resemble training:

| | Laps | Without offsets (s) | With offsets (s) |
|---|---:|---:|---:|
| Measured laps on the minority class | 18 | 11.05 | 1.74 |
| Field's class on mixed laps | 198 | 0.87 | 0.89 |
| Bridged laps (at the field's pace: 6.35 s) | 14 | | 1.20 |

The bridged row also leaves out the hidden lap 2 at Canada, which is bridged from
lap 1. This is a reading after the fact, on races that are no longer unseen. It is not a
validation.

### Faults in the 2026 lake

Opening 2026 R16 showed that the lake's track status cannot be trusted, and neither can
that race's tyre records. The evidence is in the
[season note](../experiments/2026-12-24-full-season-evaluation.md). Nothing here is
fixed by this ADR. [ADR 0010](0010-openf1-race-state-decoding.md) repairs the decoder
and rebuilds the season as `data/lake_2026_full_v3`. This section describes the lake as
it was, `data/lake_2026_full_v2`. Counts below are laps of one car.

Three faults in `services/ingestion/openf1_archive.py` store neutralized laps as green.
They are measured on the nine 2026 training races.

1. **Virtual safety cars are missed.** The feed says "VSC DEPLOYED" and the code looks
   for "VIRTUAL SAFETY CAR DEPLOYED". Only "VSC ENDING" is coded. Of the 446 laps that
   overlap one of the 12 periods, 225 are stored as green.
2. **A clear flag for one track sector ends a whole-track neutralization.** There are
   127 such flags. They cut safety-car and red-flag periods short on up to 174 laps, of
   which 134 ran more than 15% slower than the driver's usual lap.
3. **The laps before a standing start are not coded.** The feed announces laps behind
   the safety car and extra formation laps with "SAFETY CAR LIGHTS ON" and "STANDING
   START", never with "SAFETY CAR DEPLOYED". In training races this happens at the
   restart after a red flag: 58 laps in rounds 6 and 13, at about twice the usual lap
   time.

In dry training races, laps on which most of the field ran more than 15% slower than
usual make up 2.3% of green laps in the lake (215 of 9,425) and 0.06% in the FastF1
table (28 of 45,027). The three faults account for all 215.

All three occur at 2026 R16. About 320 laps were neutralized there, and 86 are stored as
neutralized.

The tyre records of 2026 R16 are wrong as well, for laps 2 to 9. The feed gives 21 of
the 22 cars a one-lap stint on lap 1, and the stored compound of 19 cars changes between
laps 1 and 2 with no pit stop. By lap time, 15 cars ran at one steady pace from lap 4
until they pitted on laps 8 to 10, and 14 of them are stored on slicks. The seven cars that started
on slicks and stayed out were 26.5 s slower on lap 3 and 0.8 s slower on lap 8, as slicks
are on a drying track. The reading that fits is that the 15 cars ran intermediates until
their stop. The lake holds no second tyre source to confirm it. If it is right, the race
contains a real crossover that the stored classes hide.

ADR 0010 found the tyre fault wider than this paragraph says. The feed's stint laps
are wrong for 20 of that race's 22 cars over the whole race, and in rounds 1, 5 and 6
every later stint starts one lap early. Placing each car's sets on the laps it left the
pit lane gives the reading above for all three groups of cars.

Together the two faults explain that race's plain-lap error of 2.59 s. It is 8.4 s on
the 171 laps wrongly stored as green, 5.1 s on another 98 laps run on laps 3 to 7, and
0.69 s on the remaining 654, as in the other three races (0.49 to 0.73 s).

Field medians, the tyre and safety-car training labels, the pit-loss discount under
neutralization and the 2026 development gate all read the status codes.

## Consequences

- **Not validated, so not wired.** The model stays an unwired proposal. A revision
  needs three things. The first lap must never count as a racing lap, and a bridge must
  not carry a pace across a jump in the field median. The 2026 status codes and the 2026
  R16 tyre records must be corrected before any 2026 wet race is used, which ADR 0010
  now does. And the result
  needs wet races that no version of the model has seen: the four used here are
  development data now.
- **The 2026 data is repaired; the results are not rerun.** ADR 0010 fixes the
  ingestion faults and rebuilds the lake. Every 2026 figure in this ADR was computed
  before that, on laps wrongly stored as green and on wrong tyre records. That includes
  the failing development gate and this model's held-out check on 2026 R16 and R20.
  [ADR 0011](0011-accurate-laps-by-fastf1-rule.md) then gave OpenF1 laps FastF1's
  accurate-lap rule, under which no opening lap is accurate in either source.
  [ADR 0012](0012-sector-yellows-as-fastf1-yellow-status.md) decoded yellow flags in
  single sectors, so 2026 has laps under yellow as the other years do. This model
  takes such a lap as a racing lap.
- **What the model can price.** A tyre class has a price on a lap only where recorded
  cars ran it: measured when two other cars set racing laps, bridged from the adjacent
  lap when they were on pit laps, and the field's pace when two ran it with nothing
  measured nearby. On every other lap it costs 30% of a lap. A policy can learn to move
  with the early or the late movers. It cannot be rewarded for a change nobody made, and
  a first mover is credited only when the agent replays that driver.
- **What it does not improve.** The offsets leave finishing-order correlation where it
  was. The baseline rule raises it. The offsets buy lap-time accuracy on the laps a tyre
  decision turns on.
- **Wet-race replay stays weaker than the gate average:** 0.71 on the five training wet
  races, against 0.825 for the 2024 policy-environment gate, which is mostly dry races.
- **Thin evidence where it matters most.** Tyre changes happen on pit laps, which are
  untimed. Bridged and untimed laps are assumptions, and a slow lap by a lone runner is
  read back as class pace for that driver (Monaco 2023, car 20, lap 58: 42 s off the
  field on full wets).
- **Still blocked.** A compound-choosing policy needs a crossover model that passes its
  held-out check, the wiring change, both all-weather gates run with it, and
  observations that carry the conditions. The 2026 development gate fails with or
  without this model (0.661), so no RL is trained on the 2026 world either way.
  That last sentence held on the lake of December 25. On the repaired lake the gate
  passes without this model, by 0.002 in all weather and by 0.046 in the dry scope.
  The rest of this bullet stands.
