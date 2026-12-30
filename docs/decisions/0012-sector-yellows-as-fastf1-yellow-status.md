# ADR 0012: Decode yellow flags in single sectors as FastF1's yellow status

**Status:** accepted, 2026-12-28. Implemented and tested. The 2026 season is rebuilt
from its retained responses as `data/lake_2026_full_v5`. No gate, held-out check or
policy evaluation has been rerun on it. The rule was then compared with FastF1 on 34
races of 2023 and 2025 and holds there, with one case it does not cover: a
slippery-surface flag that replaces a sector's yellow
([note](../experiments/2026-12-29-track-status-against-fastf1.md)).

## Context

Every lap carries a track status, and `track_status_encoded` in gold is 0 for a clear
track, 1 for a yellow flag, 2 and 3 for a safety car and a virtual safety car (VSC),
and 4 for a red flag. The tyre, pace and energy models and the safety-car model read
only laps coded 0. The status came from two sources that did not mean the same thing
by yellow.

- 2022 to 2025 come from FastF1, whose status "2" is a yellow flag anywhere on the
  track.
- 2026 comes from OpenF1, which has no track status. The decoder of
  [ADR 0010](0010-openf1-race-state-decoding.md) rebuilds it from race-control
  messages and coded a yellow only from a message about the whole track. The 2026
  feed has no such message, so no 2026 lap was coded yellow.

[ADR 0011](0011-accurate-laps-by-fastf1-rule.md) measured the gap and left it for a
separate decision. This ADR closes it.

Terms. A *lap* is one car's lap. A *yellow lap* carries a yellow and no safety car,
VSC or red flag: it is coded 1. A *neutralization* is a safety car or a VSC. "v4" is
the lake of ADR 0011, `data/lake_2026_full_v4`, and "v5" is the one rebuilt here. The
*FastF1 training races* are the 56 races of 2022, 2023 and 2025 that are not held
out. The 2026 *training rounds* are rounds 1, 3, 6, 7, 8, 10, 11, 13 and 14, and the
*other rounds* are the remaining 14.

### What FastF1's yellow is

The timing feed that FastF1 reads has one status at a time: clear, yellow, safety
car, red flag, VSC or VSC ending. FastF1 describes "2" as "Yellow flag (sectors are
unknown)". It gives each lap every status in force between the lap's start and its
end, in order (`Session._add_track_status_to_laps` in FastF1 3.8.3). The yellow
therefore belongs to the session and not to a car. Every car on track while a yellow
is shown carries it, wherever the car is.

In the FastF1 training races 2,331 of 62,092 laps are yellow laps, which is 3.75%. By
year it is 4.5%, 4.1% and 2.6%. A yellow lap can be accurate, and 81% are, but it is
never a clean lap.

The order of codes inside the status strings shows how the feed moves between
statuses. Each row counts the laps on which one code follows another.

| Change of status | Laps |
|---|---:|
| Clear to yellow | 2,990 |
| Yellow to clear | 233 |
| Yellow to safety car, to VSC, to red flag | 677, 572, 32 |
| Clear to safety car or VSC with no yellow first | 129, 151 |
| Safety car, VSC ending or red flag to clear | 728, 521, 61 |
| Safety car, VSC, VSC ending or red flag straight to yellow | 0, 0, 1, 0 |

Three things follow.

- **A yellow usually comes before a neutralization.** A yellow is shown earlier in
  the lap on 84% of the laps on which a safety car begins and on 80% of those on
  which a VSC begins.
- **A neutralization or a red flag replaces the yellow.** 2,112 laps are coded safety
  car and nothing else, although marshals show and clear yellows while it is out.
- **The feed is clear afterwards.** Of 1,311 laps on which a safety car, a VSC or a
  red flag gives way to a clear or a yellow, 1,310 go to clear. Every one of the
  1,112 opening laps begins clear.

### What the 2026 feed says

The race-control feed reports the flag at each marshalling sector. In the nine
training rounds it has 73 messages "YELLOW IN TRACK SECTOR n", 65 "DOUBLE YELLOW IN
TRACK SECTOR n", 127 "CLEAR IN TRACK SECTOR n" and 17 "TRACK CLEAR".

- A sector went yellow 119 times: 46 times before the start, 37 on a clear track and
  36 under a neutralization or a red flag.
- 117 of them ended with that sector's own clear. The other two were still shown when
  round 14's feed ended, nine minutes after the flag.
- No sector was yellow at a whole-track clear, at a start or at a restart. Three were
  yellow when round 13 was stopped, and they were cleared 0.3 s later.
- Ten sector clears came with no yellow shown. A slippery-surface warning is
  withdrawn with the same message.
- During a race a yellow is shown on an otherwise clear track 18 times, counting
  sectors that are yellow together once. It lasts a median 17 s and never a minute.
  Twelve of the 18 end in a safety car or a VSC and six in a clear track.

In v4 all of this was ignored. 179 laps of the training rounds were run while a
sector was yellow and no neutralization was in force, and they were coded clear.

## Decision

`track_status_changes` in `services/ingestion/openf1_race_state.py` keeps the set of
sectors that show a yellow and codes "2" while the set is not empty and the whole
track is otherwise clear.

1. A sector shows a yellow from a `YELLOW` or `DOUBLE YELLOW` flag with scope `Sector`
   until a `CLEAR` flag for the same sector. A yellow raised to a double yellow is
   still one showing, and one clear ends it.
2. While any sector shows a yellow, the status is yellow for every car.
3. A safety car, a VSC or a red flag outranks the yellow. A yellow shown before one
   of them stays on the lap it was shown on, coded "124" as in FastF1's data.
4. A whole-track clear ends every yellow, and so does a start or a restart.
5. The end of a held restart (ADR 0010) ends none. It is the decoder's estimate of
   when racing resumed, not a message that the track is clear.

Rules 1 to 3 are FastF1's meaning of yellow applied to what the feed reports. Rule 4
has no example in the training rounds. It comes from FastF1's data: the feed is clear
after every neutralization and at every start. Its purpose is that a sector whose
clear the feed lacks cannot turn the rest of a race yellow.

A yellow over the whole track, which no 2026 feed has, behaves as before: it is shown
until a whole-track clear.

Nothing else in the decoder changes. A lap still carries every code in force during
it, and `accurate_laps` still passes a lap under yellow, as FastF1 does. Messages
with the same date are applied in the order the feed lists them, as before.

Two things around the rule change with it.

- `status_pace_mismatches` counts neutralized laps at racing pace over laps coded
  safety car, VSC or red flag. It used to take every lap that was not clear, which
  was the same thing while no lap was yellow. Yellow laps are in neither count.
- Each race's manifest record counts its yellow laps under `quality.yellow_laps`, and
  its `quality_note` names this ADR. `DECODER_VERSION` is now 4.

The season was rebuilt offline from v4's retained responses into
`data/lake_2026_full_v5`, in 12 s. Rebuilding it again gives the same bytes. v4 is
untouched.

### Where the rule comes from

What yellow means was taken from FastF1's source and from the FastF1 training races.
How the feed words it was taken from the nine 2026 training rounds. The rule and its
tests were written on those, and the other 14 rounds were first decoded afterwards,
with the rule unchanged. Nothing was changed in response to them, also where they
suggest a change (round 20, below). The stored sprint hold-outs were then decoded
once, in memory, to count the laps the rule would code. The contract tests read the
whole baked FastF1 table, 92 races, after the rule was fixed. None of these runs
designed or selected a model.

One check could not be made at first. FastF1's status existed on disk only for the
2022 to 2025 races, and OpenF1's messages only for 2026 and for sprints. So the rule
had not been shown to give FastF1's status lap for lap on any race.

The direct route is closed. On 2026-12-28 the timing feed's own track status for the
2026 races was requested from Formula 1's live-timing archive, the source FastF1
reads. The archive answers 401 to every request, the 2024 season index included. The
mirror that FastF1 falls back to answers 404 for the 2026 paths that were tried.
Nothing was downloaded. What that comparison was expected to show had been written
down first, in `runs/yellow-flags/f1_status_prediction.md`.

The check was then run the other way, on the night of December 28: the 34 FastF1
training races of 2023 and 2025 that OpenF1 covers were decoded from OpenF1 with
this decoder, unchanged, and compared lap by lap with the FastF1 status on disk. The
[note](../experiments/2026-12-29-track-status-against-fastf1.md) has the method, what
was predicted and the full result. In short:

- The two sources give the same status code on 99.40% of 38,508 laps.
- FastF1 has 1,248 of the decoder's 1,292 yellow laps (96.6%), and the decoder has
  1,248 of FastF1's 1,274 (98.0%).
- Rule 4 is needed. A whole-track clear or a start ends a sector's yellow 28 times.
  In 2025 round 15 six sectors shown yellow before the start are never cleared, and
  without the rule 1,049 laps would be yellow laps. FastF1 is clear on 1,047 of them.
- One case is not covered. In 2025 round 20 a sector is shown double yellow for three
  minutes, and FastF1 is clear after half a minute, when the feed reports the surface
  of that sector as slippery. The striped flag replaces the yellow. 40 laps of two
  races are coded yellow for it and are clear in FastF1. Reading the message as the
  sector's clear changes no lap of the 2026 season. The decoder does not read it yet.
- Nothing in the 34 races resembles round 20 of 2026. No yellow on a clear track
  lasts longer than 223 s there.

## Alternatives considered

- **Leave 2026 without yellows.** Laps under yellow stay clean laps in 2026 and in no
  other year, and they sit among the clear laps the safety-car model learns from.
- **Code a yellow only for the cars that drove through the yellow sector.** That is
  closer to what a yellow does to a lap. It is not what the FastF1 years record, and
  they cannot be recoded: their status does not say where the yellow was.
- **Treat yellow laps as clean in every year.** Ten modules filter on the status,
  among them the frozen crossover model, and one FastF1 yellow lap in ten is more
  than 14% off the driver's clear pace.
- **Ignore short yellows.** Every yellow in the training rounds is short: 17 s in the
  median. A cutoff would have to be fitted, and FastF1 applies none.
- **End a sector's yellow after a set time.** It would shorten round 20's long
  yellow, described below. The training rounds have no lost clear to set the time
  by, and the round that suggests it was decoded after the rule was fixed. Without a
  second source the time would be a guess. The later check against FastF1 gives a
  bound, not a time: the longest yellow on a clear track in 34 races lasts 223 s.
- **Read the 2026 track status through FastF1 in place of decoding it.** It would be
  the status itself. It adds a second source and a fetch for every race, and sprints
  and anything decoded from OpenF1 alone would still need the rule. Formula 1's
  archive has since refused the request, as described above.
- **Rebuild v4 in place.** Each decoder version keeps its own lake, so that a result
  can name the laps it ran on.
- **Raise `FEATURE_VERSION`.** As in ADR 0010 and ADR 0011: the feature code is
  unchanged, and `decoder_version` marks the lakes.

## Verification

**Tests.** 420 tests pass, 18 of them new, and coverage is 80.69%. Each rule has a
unit test cut down from a sequence in the 2026 feed. They were written first: nine
failed against the old decoder. The four tests of rule 4 can only fail once yellows
are decoded, so they were also run against the new decoder without rule 4, and
failed. One test fixes the order in which flags with the same date apply. Two
contract tests read the baked FastF1 table and state the premise of rule 4: of 1,820
laps on which a neutralization or a red flag gives way to a clear or a yellow, one
goes to yellow, and all 1,826 opening laps begin clear.

**Two implementations.** The decoder tracks sectors and whole-track codes in one pass.
A separate script finds the periods with any sector yellow and lays them over v4's
whole-track codes. The two give the same status on all 26,905 laps of the season,
and v5 stores that status.

**The rebuilt lake.** Between v4 and v5:

| Laps that differ | Training rounds, 10,621 laps | Whole season, 26,905 laps |
|---|---:|---:|
| Bronze: `TrackStatus`, and no other column | 421 | 1,882 |
| Silver: `track_status`, and no other column | 421 | 1,882 |
| Gold: `track_status_encoded`, all from 0 to 1 | 179 | 1,249 |
| Gold: `lap_time_delta_s` | 1,199 | 6,145 |
| Gold: `rolling_lap_time_3_s` | 409 | 2,743 |
| Gold: `tyre_deg_rate_s_per_lap` | 527 | 2,515 |
| Gold: `lap_delta_to_field_median_s` | 470 | 2,318 |
| Clean laps lost, and none gained | 132 | 1,019 |

The other strings that change gain a "2" on a lap that also carries a safety car, a
VSC or a red flag, which keeps its code. No other gold column changes. The accurate
flag, the safety car, VSC and red flag codes and `sc_laps_since_last` are the same on
every lap. Of the 1,249 new yellow laps, 1,019 were clean laps, 165 are opening laps,
62 are pit laps and 3 were not accurate. `lap_time_delta_s` moves by more than 0.1 s
on 234 laps of the training rounds and by more than 1 s on 3.

**Against the FastF1 years.** The FastF1 column is the 56 training races. The two
rows on the lap after and the lap before take yellow laps after the opening lap.

| | FastF1 | 2026 training rounds | 2026 other rounds | 2026 season |
|---|---:|---:|---:|---:|
| Yellow laps | 3.75% | 1.69% | 6.57% | 4.64% |
| By race: quartiles | 1.0%, 2.8%, 5.3% | 0.5%, 1.4%, 2.4% | 3.3%, 5.8%, 9.2% | 1.5%, 3.3%, 7.6% |
| By race: highest | 14.1% | 4.7% | 17.5% | 17.5% |
| Races with a yellow on the opening lap | 26 of 56 | 3 of 9 | 6 of 14 | 9 of 23 |
| A car's run of yellow laps: one, two, more | 83%, 13%, 4% | 97%, 3%, 0% | 78%, 18%, 4% | 81%, 15%, 4% |
| Cars yellow on a lap number with any (median) | 53% | 20% | 48% | 44% |
| Next lap under a safety car, VSC or red flag | 18.6% | 33.8% | 12.0% | 14.8% |
| Lap before under one | 3.3% | 0.0% | 4.5% | 4.0% |
| Pace against the driver's clear median, dry races | 1.003 | 1.007 | 1.001 | 1.002 |
| Yellow laps that are accurate | 81% | 74% | 83% | 82% |
| Clean laps | 82.2% | 83.7% | 77.5% | 80.0% |

The training rounds happen to be the quiet ones. By race, their share of yellow laps
is within chance of the FastF1 races' (Mann-Whitney p = 0.19). The other rounds are
the six sprint weekends and the eight other races from round 15 on. The rule was not
designed on them. Their runs, spreads and pace are close to FastF1's, and they have
more yellow laps by race than the FastF1 races (p = 0.02). Whether that is the races
or the rule is what a comparison on the same race would show. The later comparison
on 34 older races points to the races: there the rule codes 3.36% of laps yellow
against FastF1's 3.31%. Over the season the share is beside FastF1's for 2022 and
2023.

**Rule 4 in the other rounds.** It ends a sector's yellow three times. One is before
a race and touches no lap (round 21). In one the sectors' own clears carry the same
date as the whole-track clear, and no lap's code depends on it (round 18). The third
is in round 9. Twelve seconds before "TRACK CLEAR" at the end of a VSC, the feed
clears sector 10 and shows it double yellow again within one second, and it never
clears it afterwards. Without rule 4 the 151 clear laps from there to the safety car
that ends the race would be yellow laps: 207 in the race in place of 56.

**Round 20.** Sectors 14 and 15 are shown double yellow in the same second, with the
leader on lap 63 of 71. Sector 14 is cleared 7 s later. No clear for sector 15
follows in the feed, which runs to five minutes after the flag, and no whole-track
clear follows either, so rule 4 does not act. Each of the 20 cars still running
carries a yellow on all of its last nine or ten laps. That is 184 of the race's 251
yellow laps and the longest run in either source, where FastF1's longest is six
laps. The likelier reading is that the feed lost one message. Rain came at the same
time, so pace cannot settle it. The rule is left as it was. Long sector yellows do
occur: in round 15 a double yellow shown on the last lap is cleared 31 minutes later.

**Status against pace.** `neutral_laps_at_racing_pace` is the same in every race, 43
laps over the season. `clear_laps_at_neutral_pace` rises from 0 to 3 in round 16 and
from 18 to 72 in round 20, and is zero elsewhere. Neither rise is a missed
neutralization. In round 20 the slow laps at the end are now yellow laps, so the
typical driver's clear median falls from 77.7 s to 76.8 s, and more of the wet laps
early in the race, run at 88 to 90 s, are 15% above it. In round 16, 17 of the 22
cars carry a yellow on lap 6. Of the five that do not, three are more than 15% off
their pace, on a damp track.

The scripts behind these figures are under `runs/yellow-flags/`, which is not in the
repository.

## Consequences

- **Every 2026 result so far predates this as well.** The list in ADR 0010 stands.
  Reruns read v5. Each is a gate or held-out run, so its prediction is written first
  and it is run once. The gates were rerun on v5 on December 29 and pass (ADR 0010,
  Consequences). The rest of the list stands. A yellow lap is simulated like a clear
  one, so the yellow status reaches the gates only through the clean laps that the
  models and the drivers' earlier race form are computed from.
- **Fewer clean laps, unevenly.** The training rounds lose 132 of 9,021 clean laps
  (1.5%) and the other rounds 887 of 13,511 (6.6%). Models fitted on the training
  rounds move little. The development and test rounds are scored on fewer laps.
- **The safety-car model no longer learns from laps under yellow.** It trains on laps
  coded clear. In the FastF1 training races a car's next lap is under a safety car or
  a VSC after 1.3% of its clear laps and after 20% of its yellow laps. In v4 the 2026
  yellow laps were among the clear ones. In v5 the two figures for the 2026 training
  rounds are 2.4% and 20%.
- **Pace features move wherever a yellow lap was a clean lap.** A yellow lap drops
  out of its stint's pace reference and out of the field median of its lap number.
- **Consumers that read yellow laps as recorded now see them in 2026.** The lap
  simulator's field median and the crossover model of ADR 0009 take a yellow lap
  whether or not it is accurate. So an opening lap under yellow is one of the
  crossover model's racing laps again: 165 laps in the season, 43 in the training
  rounds. The FastF1 years have always been read that way, and 24% of their opening
  laps are yellow laps. The model's checks have not been rerun.
- **Older lakes keep their decoding and still load.** `data/lake` and the four
  earlier full-season lakes are untouched. `configs/training.2026-full.json` and the
  race-v4 snapshot script now default to v5.
- **The sprint hold-outs keep theirs.** They store no yellow lap. Decoded with this
  rule, 281 of their 9,225 laps would be yellow laps (3.0%), and 261 of their 8,360
  clean laps would not be clean. `acquire_sprints` applies the rule when it is next
  run.

Known limits, left in place:

- **The rule is checked against FastF1 on older races only.** No 2026 race has both
  sources. The 34 races of 2023 and 2025 are worded slightly differently.
- **A slippery-surface message does not end its sector's yellow.** FastF1 is clear
  from that message on. In the 34 older races that miscodes 40 laps as yellow. In
  the 2026 season it miscodes none.
- **A sector the feed never clears stays yellow until a whole-track clear or the end
  of the race.** That is 184 laps in round 20, which is a development round, and the
  yellow lasts 808 s. If the timing feed held its yellow for less long, those laps
  are wrongly kept out of the clean laps. The older races make that likely and do
  not show when the yellow ended. `quality.yellow_laps` shows such a race.
- **A VSC message can be dated before the sector's yellow.** No yellow is in force
  at 5 of the 12 VSC deployments in the training rounds, and the first sector yellow
  is dated 3 to 12 s after the VSC message. A yellow is shown earlier in the lap on
  58% of the laps on which a VSC begins, against 80% in FastF1's data. If the timing
  feed turns yellow before the VSC there too, the laps that end in those seconds are
  yellow laps in FastF1's status and clear here. That is a few laps for each such
  deployment. All five safety cars in the training rounds follow a yellow. In the
  older races the decoder is a few points short as well: a yellow comes before the
  VSC on 54.8% of such laps against FastF1's 58.4%, and before the safety car on
  72.2% against 78.1%.
- **Flags with one date depend on the feed's order.** A sector's clear and its yellow
  carry the same date 18 times in the season, twice in the training rounds, both
  under a neutralization. Where the clear is listed first, seven times, the sector
  stays yellow, and its next message is a clear in five of them. Of the other two,
  round 9 is the case rule 4 settles. Where the yellow is listed first, the yellow
  has no length, and the laps in progress still carry it.
- **The lap from the grid after a held restart hides its yellows.** The decoder holds
  the safety-car code over that lap (ADR 0010), and the code outranks a yellow.
- **Feeds before 2026 say "DRS ENABLED"**, which the decoder takes for a whole-track
  clear, so it also ends a yellow. On the 34 older races that does no visible harm:
  the decoder has 98.0% of FastF1's yellow laps. The sprints that carry such feeds
  are hold-outs and were not rebuilt.
- The feed says nothing about deleted laps, as before.
