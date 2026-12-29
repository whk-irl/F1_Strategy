# ADR 0010: Decode OpenF1 race state from lap starts, pit-lane laps and whole-track messages

**Status:** accepted, 2026-12-25. Implemented and tested. The 2026 season is rebuilt
from its retained responses as `data/lake_2026_full_v3`. No gate, held-out check or
policy evaluation has been rerun on it.
[ADR 0011](0011-accurate-laps-by-fastf1-rule.md) later changed the accurate-lap flag
and rebuilt the season again as `data/lake_2026_full_v4`.
[ADR 0012](0012-sector-yellows-as-fastf1-yellow-status.md) then decoded yellow flags
in single sectors and rebuilt it as `data/lake_2026_full_v5`. The decoder was then
compared with FastF1 on 34 races of 2023 and 2025
([note](../experiments/2026-12-29-track-status-against-fastf1.md)).

## Context

The 2026 lake is built from OpenF1 by `services/ingestion/openf1_archive.py`. OpenF1
publishes no track-status stream, and the lap numbers on its pit and tyre-stint records
are not always right. The module therefore works out three things itself: the track
status of each lap, the laps on which a car pitted, and the tyres it was on.
[ADR 0009](0009-recorded-class-pace-crossover.md) found the first of these wrong and
the tyre records of one race unusable. Checking the rest found the pit and tyre faults
below. This ADR records the repair.

Terms. A *lap* is one car's lap. A *neutralization* is a safety car, a virtual safety
car (VSC) or a red flag. A *whole-track* message is one the feed scopes to the track,
not to a sector or a driver. A *pit-exit lap* is a lap the feed marks `is_pit_out_lap`:
the car began it in the pit lane. The *in-lap* is the lap before it. "v2" is the lake
as it was, `data/lake_2026_full_v2`, and "v3" is the rebuilt one. Counts are on the
nine 2026 training rounds (1, 3, 6, 7, 8, 10, 11, 13 and 14) unless a round is named.

### Track status

The old decoding stored neutralized laps as clear, for three reasons.

1. **Virtual safety cars were missed.** The 2026 feed says "VSC DEPLOYED". The code
   looked for "VIRTUAL SAFETY CAR DEPLOYED".
2. **A clear flag for one sector ended a whole-track neutralization.** Marshals clear
   sectors while the safety car is still out, and while a race is suspended. The code
   took a clear or green flag of any scope as the end.
3. **The laps before a standing start were not coded.** After a red flag the cars
   leave the pit lane behind the safety car and then start from the grid. The feed
   announces this with "SESSION STARTED" and "STANDING START". It never says "SAFETY
   CAR DEPLOYED".

The 2026 feed is regular enough to decode without guessing. In all 23 rounds:

- Safety-car messages have four wordings, each at the start of the message: "VSC
  DEPLOYED" (28 times), "VSC ENDING" (27), "SAFETY CAR DEPLOYED" (16) and "SAFETY CAR
  IN THIS LAP" (13). Stewards' notes quote the same words further into a message.
- Every VSC ends with a whole-track "TRACK CLEAR" 10 to 15 s after "VSC ENDING". Every
  safety car that came in is followed by one before the leader starts the next lap.
  One "SAFETY CAR IN THIS LAP" (round 9) was withdrawn by a new deployment 8 s later,
  and that race finished under the safety car.
- A red flag appears as "SESSION ABORTED" and "RED FLAG - RACE SUSPENDED" (rounds 6,
  12, 13 and 19), and the restart as "SESSION STARTED". Every restart in 2026 was a
  standing start.

### Pit laps

In-laps were taken from the feed's pit records, by the lap number on the record. That
number is not reliable. Round 1 has 26 pit records for 32 pit-exit laps, and seven of
the in-laps they produced are not followed by a pit-exit lap. Round 6 has 86 pit
records and 86 pit-exit laps, but only 71 in-laps came out of them. In the nine rounds
v2 flags 339 in-laps for 364 pit-exit laps.

The pit-exit flag is reliable. The date of every pit record in the season falls inside
a pit-exit lap of the same car. The only exceptions are nine records dated before the
start of round 19.

### Tyre stints

Compound and tyre age were read from the feed's stint records by their lap ranges. A
car can change tyres only in the pit lane, so a set can start only on the car's first
lap or on a pit-exit lap. In v2, 142 of the season's 865 changes of set fall on other
laps:

| Round | Changes of set off a pit-exit lap | What the feed does |
|---|---:|---|
| 1 | 31 of 31 | Starts each later stint on the in-lap |
| 5 | 32 of 32 | The same |
| 6 | 42 of 49 | The same |
| 16 | 26 of 73 | Scrambled lap ranges; 21 of 22 cars get a one-lap stint on lap 1 |
| Eight other rounds | 11 | Single stints, one to three a round |

The feed does list each car's sets in race order. The season has 504 race entries, an
entry being one car in one race. For all but two of them the feed lists exactly one set
for each lap a set can start on, once sets listed for the cool-down lap and sets that
end before they start are left out.

Laps past the end of a car's last listed stint had no compound and no stint number:
84 laps in the season.

## Decision

Race state is rebuilt from the three things the feed records reliably: when each car
began each lap, which laps began in the pit lane, and whole-track race-control
messages. The rules are in `services/ingestion/openf1_race_state.py`.

**Track status.**

1. A message counts by the words it starts with, so a quoted "SAFETY CAR" in a
   steward's note changes nothing. Both the short and the long VSC wordings count.
2. A safety car or VSC lasts until the next whole-track clear or green flag. A flag
   for one sector changes nothing.
3. A red flag lasts until "SESSION STARTED", or until a whole-track green flag in a
   feed without that message. Nothing cleared in between ends it.
4. When a standing start is announced after a start or restart, the laps since that
   start or restart are coded safety car. The feed does not mark the moment the lights
   go out. The code is therefore held until the first car begins the second lap after
   the last announcement.
5. A whole-track yellow is kept, as before, but never replaces a neutralization. "VSC
   ENDING" counts only while a VSC is in force. Start-procedure messages before lap 1
   are ignored. Yellows in single sectors were left out here and are decoded since
   ADR 0012.

As before, a lap carries every code in force during it, and the gold column keeps the
most severe.

Rule 4 is exact where the cars cross the timing line before they line up, because the
wait on the grid then falls in the lap after the announcement (round 13, lap 6: 70%
slower than usual). Where they line up before reaching the line, the wait falls in the
lap of the announcement and the next lap is raced. That lap is coded safety car all the
same: round 6 lap 71, which was 13% slower than usual, and round 16 lap 3. The feed
gives no way to tell the two cases apart. Coding one raced lap as neutralized costs a
lap of pace data. Coding a lap with a standing wait as clear would put a lap about
twice the usual length into field medians and tyre labels.

**Pit laps.** The in-lap is the lap before a pit-exit lap. Pit records are no longer
read for this.

**Tyre stints.** Each car's sets are placed on the laps a set can start on: its first
lap and its pit-exit laps. When the feed lists exactly one set for each of those laps,
the sets go on them in order. Otherwise the car's compound is stored as unknown. A set
now lasts until the next pit-exit lap or the car's last lap, so a lap past the feed's
last stint end keeps its tyres. Stint numbers count pit-exit laps and are never empty.
A new bronze column, `StintSource`, says for each lap what happened:

| `StintSource` | Meaning | Race entries in 2026 |
|---|---|---:|
| `feed` | The feed's stint laps already fall on those laps | 413 |
| `pit_exit` | Same sets, moved to those laps | 89 |
| `unresolved` | The number of sets does not match; compound unknown | 1 |
| `missing` | The feed lists no stint for the car; compound unknown | 1 |

**Record of the decoding.** Each OpenF1 session in a lake manifest now carries
`decoder_version` (2 for these rules; absent in older lakes) and a `quality` block:
cars by `StintSource`, pit-exit laps against pit records, and two counts that compare
the coded status with the pace the field ran. `clear_laps_at_neutral_pace` are clear
laps that most of the field ran more than 15% off its usual pace. In a dry race they
mean a missed neutralization. `neutral_laps_at_racing_pace` are neutralized laps that
most of the cars so coded ran within 5% of their usual pace. A few are normal. Hundreds
would mean a period that never ended, which is how rule 2 fails if a feed ever omits
the whole-track clear. Since ADR 0012 a lap under yellow is in neither count, and the
block counts the yellow laps as well.

**Rebuild.** `python -m services.ingestion.openf1_archive --root <lake>` re-derives
every OpenF1 race of a lake from the responses it retains, without the network. The
whole season takes about 15 s. Every race is decoded before any is written, so a
failure leaves the lake as it was. A lake that holds OpenF1 sessions other than races
is refused. A rebuild changes the lake's partition checksums, so anything verified
against the old build stops verifying. Rebuild a copy, not the original.

### What the rules were designed on

The rules were designed and tested on the nine training rounds and on round 16, which
has been development data since ADR 0009. Message wording and order, lap start times,
and counts of stints, pit records and pit-exit laps were read for all 23 rounds, and
they shaped the decoder: the start-procedure messages before lap 1, for example, are in
rounds 5 and 12. After the rules were fixed, status codes and lap pace were compared
for every round as an integrity check. The retained sprint feeds of 2023 to 2026, which
are held-out data, were then decoded in memory for the same check. For the cars whose
stints did not resolve there, the stint lists, the pit flags and the first three lap
times were read to find out why. No rule changed after either check. Lake-wide and
sprint figures in this ADR come from them. They say whether the data is decoded
correctly. They were not used to design or select a model.

## Alternatives considered

- **Keep the feed's stint lap numbers.** They put 142 changes of set on laps where no
  change is possible.
- **Drop round 16.** It is one of the four wet races ADR 0009 checks the crossover
  model on. Its tyres are not guessed: for 21 of its 22 cars the feed lists exactly one
  set for each lap a set can start on. The car where that fails is stored as unknown.
- **Detect the launch of a standing start from lap pace.** It would remove rule 4's
  extra lap. It would also put a pace threshold into the decoder, and the status codes
  would then depend on the lap times they are used to explain.
- **Fallback ends for a neutralization with no whole-track clear**, such as a time
  limit. No 2026 period needs one, so a fallback could not be tested. The manifest
  count shows the failure instead.
- **Raise `FEATURE_VERSION`.** `load_dataset` rejects a lake with another feature
  version. The frozen `data/lake` could then no longer be loaded, and race-v3's world
  is verified against it. `decoder_version` records the change without that effect.
- **Rebuild `data/lake` in place.** The gated race-v3 world is verified against that
  lake's partition checksums.

## Verification

Tests came first. Of the 18 scenario tests written before the fix, each a cut-down copy
of a sequence in the 2026 feed, 15 failed on the old decoder. The suite now has 375
tests and meets the 80% coverage gate. `openf1_race_state.py` is fully covered, lines
and branches.

**Track status, nine training rounds, 10,621 laps.** 502 laps moved from clear to a
neutralization. None moved the other way. Stored neutralized laps went from 493 to 995.

| Laps recoded from clear | Laps | Fault |
|---|---:|---:|
| Under a VSC | 230 | 1 |
| Under a safety car that a sector clear had ended | 151 | 2 |
| Begun during a suspension that a sector clear had ended | 30 | 2 |
| Behind the safety car before the standing restarts of rounds 6 and 13 | 90 | 3 |
| Lap-1 record of a car that did not start, dated at a restart | 1 | none |

Against the periods the messages define, from a deployment to the next whole-track
clear or red flag, v2 stored as clear 228 of the 467 timed laps that overlap a VSC
period and 150 of the 404 that overlap a safety-car period. v3 stores none of them as
clear.

Pace agrees with the new codes. The laps compared are racing laps: timed, not lap 1,
not a pit lap. Pace is relative to the driver's median clear lap.

| Laps in v3 | Laps | Pace |
|---|---:|---|
| Wholly inside a safety-car or VSC period | 212 | Median 39% slower; fastest lap 1% slower |
| Clear, outside every period | 9,047 | 99% within 3.9%; 99.9% within 9.6%; 3 more than 15% slower (v2: 70) |
| `clear_laps_at_neutral_pace` | 0 | v2: 215 of 9,425 clear racing laps |
| `neutral_laps_at_racing_pace` | 27 | v2: 13 |

The 27 are laps that a period touched only briefly, and laps run at speed in round 6
while the safety car was still out, after lapped cars were released to overtake it.

**Whole season, 26,905 laps.** Stored neutralized laps went from 1,345 to 2,710, and
in round 16 from 86 to 342 of 1,145. `clear_laps_at_neutral_pace` went from 701 to 18.
All 18 are in round 20, a wet race without a neutralization, where the count was 18
before as well.

**Pit laps.** v3 flags 937 in-laps in the season, one before each of the 937 pit-exit
laps after lap 1. v2 flagged 901, seven of them on the wrong lap. In the nine training
rounds the count went from 339 to 364: round 1 from 24 to 32, round 6 from 71 to 86,
and rounds 3 and 10 gained one each.

**Tyre stints.** In v3 every one of the season's 866 changes of set is on a pit-exit
lap (v2: 142 of 865 were not). Laps with an unknown compound went from 86 to 12: the
two cars in the table above (round 16 car 77, eight laps; round 1 car 81, one lap) and
three laps of round 19 car 18 where the feed itself gives no compound. In the nine
training rounds the tyre age changed on 1,735 laps, 1,633 of them in rounds 1 and 6,
and the compound on 103. In round 16 the compound changed on 522 laps.

Round 16's placement was checked against lap times, which the placement does not use.
ADR 0009 read the tyres of three groups of cars from their pace on laps 3 to 8. The
placed tyres agree for all three: nine cars on intermediates until their stop on laps
8 to 10, six that changed from slicks to intermediates on laps 1 to 3, and seven that
stayed on slicks. One of the seven is the car stored as unknown.

**Older feeds.** Sprint acquisition uses the same decoder, so it was also run on the 24
retained sprint feeds of 2023 to 2026, in memory and writing nothing.

- The status rules hold. `clear_laps_at_neutral_pace` falls to zero in the four sprints
  where it was not (18, 103, 80 and 14 laps), and `neutral_laps_at_racing_pace` is zero
  in all 24.
- The pit rule holds. Every pit record is dated inside a pit-exit lap of its car. One
  2023 sprint has four pit-exit laps and no pit records at all.
- The stint rule leaves 21 of 490 entries unresolved, and 19 of those are in two
  sprints. In both, the feed lists a second set from lap 2 for cars that have no
  pit-exit lap. In the 2023 round 12 sprint (10 cars) lap times show the cars stopped
  during lap 1, which no flag or pit record shows. The feed's lap ranges were right
  there from lap 2, and the rule loses them. In the 2025 round 23 sprint (9 cars) the
  cars never stopped, so one of the two listed sets was not raced, and unknown is the
  honest answer.

The scripts behind these figures are under `runs/ingestion-repair/`.

## Consequences

- **Every 2026 result so far predates the repair.** That covers the race-v3 evaluation
  on rounds 22 and 23, the four development-gate runs (v4, v4b, v4c and v4w), round
  16's score in the all-weather run, and ADR 0009's lap-level checks on rounds 16 and
  20. Field medians, tyre and safety-car training labels, the pit-loss discount under
  neutralization and replayed pit stops all read the corrected columns. How far each
  figure moves is unknown until it is rerun. Each rerun is a gate or held-out run, so
  its prediction is written first and it is run once.
- **The gates were rerun on December 29, on v5.** All three pass in both weather
  scopes. The 2026 development gate scores 0.746 in the dry scope (0.693 before) and
  0.702 in all weather (0.661). Decoding the development races' own laps gives
  +0.048 of the dry gate's +0.053. Most of it is one VSC in round 22: six cars
  stopped on the lap it was deployed, and without "VSC DEPLOYED" the old decoder
  coded that lap as neutralized for three of them only. The prediction, the result
  and its limits are in the [season note](../experiments/2026-12-24-full-season-evaluation.md).
  The race-v3 evaluation, race-v4c and ADR 0009's checks have not been rerun.
  Three seeds of the battery controller were then trained on the dry-scope world,
  in validation-only mode. They show no improvement on race-v3, and no held-out
  test was run. [ADR 0013](0013-gate-aware-battery-teacher.md) traces that to the
  teacher behind the training examples and changes it.
- **Older years are not re-decoded.** 2022 to 2025 come from FastF1, which has its own
  track-status stream. The 2024 gate races are unchanged. Their scores can still move,
  through the 2026 training rounds in the fitted world.
- **Older lakes keep the old decoding and still load.** `data/lake`,
  `data/lake_2026_full` and `data/lake_2026_full_v2` are untouched. Nothing stops a
  run from reading them: `FEATURE_VERSION` is unchanged. `decoder_version` in the
  manifest tells the builds apart. `configs/training.2026-full.json` and the race-v4
  snapshot script now default to v3, to v4 since ADR 0011 and to v5 since ADR 0012.
  `scripts/evaluate_race_policy_2026.py` still defaults to the lake race-v3 was
  evaluated on.
- **race-v3's world was fitted on `data/lake`**, which carries the old decoding. A
  rebuilt `data/lake` would fix its inputs and would also make it a different world.
- **The sprint hold-outs are not rebuilt.** `data/sprint_lake` (2026) and
  `data/holdout_2023_sprints`, `data/holdout_2024_sprints` and
  `data/holdout_2025_sprints` hold 24 sprint races decoded by the same function before
  the repair. Decoded again, track status changes in five of them: 2023 round 4, 2025
  rounds 6, 19 and 21, and 2026 round 17. In the 2025 round 6 sprint, 124 laps move
  from clear to safety car and the compound changes on 202 laps. Three stored sprints
  also keep untimed laps after the finish, which the decoder has dropped since the
  cool-down-lap fix, so their stored distance is one lap too long: 2023 round 18, 2024
  round 21 and 2025 round 6. Existing policy results record these lakes' manifest
  checksums, so they were left as they are. `acquire_sprints` applies the new rules
  when it is next run.
- **Round 16's tyres rest on two feeds agreeing**, the stint list and the pit-exit
  flags, and on the lap-time check above. The lake holds no second tyre source.
- **Status codes are not checked against a second source either.** They are checked
  against lap pace only. They have since been compared with FastF1's on 34 races of
  2023 and 2025
  ([note](../experiments/2026-12-29-track-status-against-fastf1.md)): safety car, VSC
  or red flag against none agrees on 99.63% of 38,508 laps, and the pit entries the
  decoder finds are all FastF1's.
- **`IsAccurate` still differs between sources.** The OpenF1 lake infers it from
  sector sums and FastF1 years take it from the timing feed. That is unchanged here
  and should be settled before the reruns. ADR 0011 has since settled it.

Known limits, left in place:

- A raced lap after a standing start is coded safety car where the cars line up before
  the timing line (rule 4): 16 laps in the training rounds, 22 more in round 16.
  FastF1 codes that lap clear. In two races of 2023 it counts 31 such laps as clean,
  at a median 35% over the driver's clean pace.
- A rolling restart would be coded clear from "SESSION STARTED". None occurs in 2026.
  It would show in `clear_laps_at_neutral_pace`. 2023 round 13 has one: FastF1 has
  the safety car on both laps behind it, and the decoder counts 17 of those laps as
  clean.
- A car's last lap into the pit lane is not an in-lap, because no pit-exit lap follows
  it. FastF1 has 36 such pit entries in the 34 older races, and 17 of the laps are
  clean laps in the decoder. They were not counted for 2026.
- Round 19 marks lap 1 as a pit-exit lap for all 22 cars. The flags are stored as fed.
  No in-lap or change of set results from them.
- When a car passes through the pit lane without changing tyres, the feed lists a new
  stint entry, and in the rounds where sets were moved its tyre age can be one lap off.
- A tyre change that leaves no pit-exit lap cannot be placed, and the car comes out
  unresolved. A stop during lap 1 is the case seen (2023 round 12 sprint). None occurs
  in the 2026 races.
- The pit-time model reads raw pit records with its own lap-flag check. It is not
  affected and was not changed.
