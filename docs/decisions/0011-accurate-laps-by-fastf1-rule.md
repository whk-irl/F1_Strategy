# ADR 0011: Flag accurate laps in OpenF1 races by FastF1's rule

**Status:** accepted, 2026-12-27. Implemented and tested. The 2026 season is rebuilt
from its retained responses as `data/lake_2026_full_v4`. No gate, held-out check or
policy evaluation has been rerun on it.
[ADR 0012](0012-sector-yellows-as-fastf1-yellow-status.md) later decoded yellow flags
in single sectors and rebuilt the season again as `data/lake_2026_full_v5`. On 34
races of 2023 and 2025 decoded from OpenF1, the flag is FastF1's on 99.62% of 38,508
laps ([note](../experiments/2026-12-29-track-status-against-fastf1.md)).

## Context

Every lap carries an accuracy flag: `IsAccurate` in bronze, `is_accurate` from silver
on. The tyre, pace and energy models, the field median and the simulator all read pace
from *clean laps* only: laps that are accurate, on a clear track, and neither into nor
out of the pit lane. The flag came from two different rules.

- 2022 to 2025 come from FastF1, which computes the flag itself.
- 2026 comes from OpenF1, which has no such flag. `openf1_archive.py` set it wherever
  the three sector times added up to the lap time within 50 ms.

[ADR 0010](0010-openf1-race-state-decoding.md) repaired the 2026 track status, pit
laps and tyres. It left this difference in place and said it should be settled before
any 2026 result is rerun. This ADR settles it.

Terms. A *lap* is one car's lap. The *opening lap* is lap 1, begun on the grid. "v3"
is the lake of ADR 0010, `data/lake_2026_full_v3`, and "v4" is the one rebuilt here.
The *FastF1 training races* are the 56 races of 2022, 2023 and 2025 that are not held
out. Counts for 2026 are on its nine training rounds (1, 3, 6, 7, 8, 10, 11, 13 and
14) unless the whole season is named.

### What FastF1's flag is

FastF1 3.8.3, the installed version, calls a lap accurate when all of these hold
(`Session._check_lap_accuracy`):

1. The car has no pit-entry time and no pit-exit time on the lap.
2. FastF1 did not generate the lap itself.
3. Only clear and yellow statuses were in force during the lap: its status string is
   "1", "2", "12" or "21".
4. The lap has a lap time and three sector times.
5. The sector times add up to the lap time within 3 ms.
6. The lap before it is not coded "4" alone, which is a lap run wholly behind the
   safety car.
7. The lap time equals the time from the end of the lap before to the end of this
   lap, within 3 ms.

The baked table `data/gold_2022_2025.parquet` keeps what checks 1, 3, 4, 5 and 6 need.
On the FastF1 training races those five checks give the stored flag for every lap:
62,092 laps, 52,936 of them accurate, and none on which the two differ. Checks 2 and 7
therefore decided no lap there. Nor did checks 5 and 6: every lap with three sector
times adds up to the millisecond, and no lap that passes the other checks follows a
lap coded "4".

One thing that looks like a rule is a property of FastF1's data. FastF1 has no
first-sector time for the opening lap, so check 4 fails it. None of the 1,112 opening
laps in those races is accurate.

### What the old OpenF1 rule let through

| Nine 2026 training rounds, 10,621 laps | Old rule (v3) | FastF1's rule (v4) |
|---|---:|---:|
| Laps flagged accurate | 10,488 | 9,021 |
| Share of all laps | 98.7% | 84.9% |
| Share by race, lowest to highest | 95.1% to 99.7% | 80.0% to 91.2% |

In the FastF1 training races the share is 85.3%, and 60.1% to 94.7% by race.

The old rule flagged 1,467 laps that FastF1's rule does not. Each is counted once,
under the first reason that applies. No lap goes the other way.

| Why FastF1's rule rejects the lap | Laps |
|---|---:|
| Opening lap | 193 |
| Into or out of the pit lane | 659 |
| Touched by a safety car, a virtual safety car or a red flag | 615 |

The last two groups never reached a model, because every consumer also asks for a
clear track and no pit lap. The opening laps did. OpenF1 publishes a first-sector time
for the opening lap, on 193 of 198 of them, so the old rule passed it, and 170 opening
laps were clean laps. An opening lap is a standing start. In the median race it is
6.8 s slower than laps 5 to 15.

The damage is in the pace reference. `lap_time_delta_s` measures a clean lap against
the median of the clean laps before it in the stint. With the opening lap as the first
of them, the median `lap_time_delta_s` in v3 is -7.75 s on lap 2 and -4.41 s on lap 3.
In the FastF1 training races lap 2 has no value, because no clean lap comes before it,
and the median on lap 3 is -0.67 s.

## Decision

`accurate_laps` in `services/ingestion/openf1_race_state.py` flags OpenF1 laps by
FastF1's rule, and `canonical_laps` calls it for races and sprints. A lap is accurate
when all of these hold:

1. It is not the opening lap.
2. The car neither entered nor left the pit lane on it.
3. Every status in force during it is clear or yellow.
4. It has a lap time and three sector times.
5. The sector times add up to the lap time within 3 ms.
6. The same car's lap before it is not coded safety car alone.

Pit laps and status codes are those of ADR 0010.

- **Check 1 stands in for FastF1's missing first-sector time.** Without it, check 4
  would pass the opening lap in OpenF1 races only.
- **Checks 5 and 6 decide no lap in either source.** They are kept so that the rule
  stays FastF1's if a feed ever trips them.
- **FastF1's checks 2 and 7 are left out.** OpenF1 has no generated laps. Its lap
  start times are approximate: in the training rounds a lap's start is a median 51 ms
  away from the previous start plus the previous lap time, and within 3 ms on 5% of
  laps. Check 7 would fail nearly every lap, and it decided none in FastF1's own data.
- **The sector tolerance is compared as 3.5 ms.** Feed times are whole milliseconds,
  so no gap lies between 3 and 4 ms, and the half millisecond absorbs float noise.

`DECODER_VERSION` is now 3. Each race's manifest record counts its accurate laps under
`quality.accurate_laps`. The `quality_note` of race and sprint records no longer says
the flag is inferred from sector sums.

The season was rebuilt offline from v3's retained responses into
`data/lake_2026_full_v4`, in 13 s. Rebuilding it again gives the same bytes. v3 is
untouched.

### Where the rule comes from

The rule is FastF1's source code. Nothing in it was fitted. It was confirmed on the
FastF1 training races, and its effect was measured on the nine 2026 training rounds.
After that it was run, unchanged, on the 36 other races of the baked table (2024 and
the held-out sprint weekends: 39,198 laps, none differs) and on the other 14 rounds of
2026. The stored sprint hold-outs were read once, to count their opening laps. These
runs check that laps are flagged as specified. They were not used to design or select
a model.

## Alternatives considered

- **Keep both rules.** The opening lap stays a clean lap in 2026 and in no other year,
  and the first stint of every 2026 race keeps a pace reference the other years do
  not have.
- **Apply FastF1's checks without the opening-lap check.** That copies the code and
  not the result: 170 opening laps stay clean.
- **Exclude the opening lap in each consumer.** Ten modules filter on the flag, among
  them the frozen crossover model. The flag would still mean two things.
- **Recompute the flag for every year in the gold transform.** `silver_to_gold` feeds
  the frozen worlds, and the baked table and `data/lake` are inputs with recorded
  checksums. The FastF1 years already carry the flag this rule gives.
- **Call FastF1's own function.** It is a private method of a loaded session, and it
  would still pass the opening lap.
- **Raise `FEATURE_VERSION`.** As in ADR 0010: the feature code is unchanged, and
  `load_dataset` rejects any other version, so the baked table and every existing lake
  would stop loading. `decoder_version` marks the lakes.

## Verification

**Tests.** 402 tests pass, 27 of them new, and coverage is 80.49%. The unit tests take
the checks one at a time and then go through the decoder. They were first run against
the old rule, moved behind the new function name, and failed. A contract test applies
`accurate_laps` to the baked FastF1 table, which is in the repository, and requires
FastF1's own flag back for every lap. All 101,290 laps of its 92 races agree. A second
contract test states the premise of check 1: none of the table's 1,826 opening laps
has a first-sector time, and none is accurate.

**The rebuilt lake.** A separate script recomputes the checks from the columns v4
stores. The stored flag is the rule on all 26,905 laps of the season. Between v3 and
v4:

| Nine training rounds, 10,621 laps | Laps that differ |
|---|---:|
| Bronze: `IsAccurate`, and no other column | 1,467 |
| Silver: `is_accurate`, and no other column | 1,467 |
| Gold: `is_accurate` | 1,467 |
| Gold: `lap_time_delta_s` | 2,589 |
| Gold: `tyre_deg_rate_s_per_lap` | 1,035 |
| Gold: `rolling_lap_time_3_s` | 863 |
| Gold: `lap_delta_to_field_median_s` | 173 |

Every change to a derived gold column is in a car's first stint, and those to
`lap_delta_to_field_median_s` are all on the opening lap. No lap gained the flag.
Clean laps go from 9,191 to 9,021, which is the 170 opening laps.

**Against the FastF1 years.** The FastF1 races are rebuilt with the current feature
code, as training reads them.

| | FastF1 training races | 2026, v3 | 2026, v4 |
|---|---:|---:|---:|
| Accurate laps | 85.3% | 98.7% | 84.9% |
| Clean laps | 82.2% | 86.5% | 84.9% |
| Clean opening laps | 0 | 170 | 0 |
| Laps numbered 2 with a `lap_time_delta_s` | 0% | 87% | 0% |
| Median `lap_time_delta_s` on lap 3 | -0.67 s | -4.41 s | -0.43 s |
| Median `lap_time_delta_s` on lap 6 | -0.25 s | -0.28 s | -0.14 s |
| Median `lap_time_delta_s` on lap 10 | -0.04 s | -0.08 s | -0.05 s |

**Whole season.** Accurate laps go from 26,588 to 22,532 of 26,905, which is 83.7%.
The laps that lose the flag are 491 opening laps, 1,740 pit laps and 1,825 neutralized
laps. Clean laps fall by 420 opening laps and by nothing else.

**Retirements.** A car that retires in the pit lane leaves no pit-exit lap, so its
last lap is not marked as an in-lap. That costs nothing in the training rounds. Of 39
cars that stopped more than three laps early, 37 have no lap time on their last lap,
and the other two ran it at racing pace.

**Other columns.** Every gold column of the 2026 training rounds was compared with the
FastF1 training races, by share of missing values and by distribution. Apart from the
yellow status described under the known limits, two differences showed, and neither
is a decoding rule. FastF1 has no lap time on 9% of in-laps and 15% of out-laps, where
OpenF1 has one on all of them, and no clean lap is a pit lap. And 97.5% of cars start
a 2026 race on new tyres, against 82% in the FastF1 races. The feed reports it so, and
it does report used starting sets elsewhere: 42% of cars in the 2026 sprints.

The scripts behind these figures are under `runs/accurate-laps/`, which is not in the
repository.

## Consequences

- **Every 2026 result so far predates this as well.** The list in ADR 0010 stands.
  Reruns read v4, and v5 since ADR 0012. Each is a gate or held-out run, so its
  prediction is written first and it is run once. The gates were rerun on v5 on
  December 29 and pass (ADR 0010, Consequences). The rest of the list stands.
- **What moves is the first stint.** In the 2026 training rounds, pace features change
  on 2,589 laps, all before a car's first stop. The tyre, pace and energy models and
  the field median are fitted or read on those laps. Later stints and the 2022 to 2025
  races are unchanged.
- **Older lakes keep the old flag and still load.** `data/lake`, `data/lake_2026_full`,
  `data/lake_2026_full_v2` and `data/lake_2026_full_v3` are untouched.
  `decoder_version` in the manifest tells them apart. `configs/training.2026-full.json`
  and the race-v4 snapshot script now default to v4, and to v5 since ADR 0012.
- **The sprint hold-outs keep the old flag.** They are decoded by the same function
  and were not rebuilt, for the reason given in ADR 0010. OpenF1 publishes a
  first-sector time for the opening lap in 2023 to 2025 as well: 405 of the 490
  opening laps in the 24 stored sprints are clean laps. `acquire_sprints` applies the
  rule when it is next run.
- **The crossover model of ADR 0009 reads the flag.** Its racing laps are the accurate
  clear laps and the yellow laps, so in v4 an opening lap is no longer one of them.
  Since ADR 0012 an opening lap under yellow is one again, as in the FastF1 years.
  Its checks have not been rerun.
- **The rule is that of FastF1 3.8.3.** `pyproject.toml` allows any FastF1 from 3.3.
  If a later version changes its rule, newly acquired FastF1 races would carry a third
  meaning. The contract test pins `accurate_laps` to the baked table, not to the
  installed FastF1.

Known limits, left in place:

- **Yellow flags were still decoded differently in v4.** FastF1's status "2" is a
  yellow flag anywhere on the track ("sectors are unknown", in FastF1's own
  description). In the FastF1 training races 3.75% of laps carry it and no
  neutralization. Those laps can be accurate and are never clean. The OpenF1 decoder
  coded yellow only from whole-track messages (ADR 0010), and no lap of v4 is coded
  yellow. Going by the sector flags in the race-control feed, 179 of the 9,593 clear
  timed laps in the training rounds (1.9%) overlap a yellow sector. They are clean
  laps in v4 and would not be in the other years. In the FastF1 training races a lap
  under yellow alone is a median 0.5% slower than the driver's clear pace, and one in
  ten is more than 14% slower. This is a track-status rule, not an accuracy rule.
  [ADR 0012](0012-sector-yellows-as-fastf1-yellow-status.md) has since decoded the
  sector flags and rebuilt the season as v5.
- **A lap without a sector time in the feed is never accurate.** On 34 races of 2023
  and 2025, FastF1 calls 73 laps accurate that the decoder does not, where both give
  the same status. The feed lacks a sector time on all of them.
- The feed says nothing about deleted laps, as before.
