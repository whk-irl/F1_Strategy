# Decoded track status against FastF1 on 34 races of 2023 and 2025

Date: December 29, 2026. The responses were fetched and compared late on December 28.

The OpenF1 decoder rebuilds track status, pit laps and accurate laps for 2026
([ADR 0010](../decisions/0010-openf1-race-state-decoding.md),
[ADR 0011](../decisions/0011-accurate-laps-by-fastf1-rule.md),
[ADR 0012](../decisions/0012-sector-yellows-as-fastf1-yellow-status.md)). Until now
it had been checked against lap pace and against the distribution of FastF1's status,
never against FastF1 on the same race. No race on disk had both sources, and Formula
1's live-timing archive refuses requests for the 2026 status.

This note runs the check the other way. The 34 FastF1 training races that OpenF1
covers are decoded from OpenF1 with the decoder as it is (version 4), and every lap is
compared with what FastF1 recorded for it. No gate, held-out check or evaluation was
run. The decoder was not changed and no lake was rebuilt.

## Method

- **Races.** 16 of 2023 (rounds 1, 2, 3, 5, 6, 7, 8, 10, 11, 13, 14, 15, 16, 19, 21,
  22) and 18 of 2025 (rounds 1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20,
  22, 24). 2022 predates OpenF1. 2024 is the gate year and the held-out sprint
  weekends stay untouched.
- **Download.** `race_control` and `laps` for each race, 68 responses and 31.6 MB,
  from api.openf1.org through the project's `ArchiveClient`. They are kept with their
  checksums in `data/status_check_2023_2025`.
- **Decoding.** `canonical_laps` is run on the two feeds, with stand-ins for the feeds
  it does not need for status, pit laps and the accurate flag. The same procedure
  gives the stored status, pit flags and accurate flag on all 26,905 laps of
  `data/lake_2026_full_v5`.
- **Comparison.** Laps are matched by driver and lap number with the FastF1 laps in
  `data/gold_2022_2025.parquet`. FastF1's status strings are encoded with the current
  transform, because the stored code is stale for some strings.
- **Order.** What the check should show was written down before the download. The 16
  races of 2023 were compared and their differences read. The comparison was then
  frozen by checksum, what 2025 should show was written down, and 2025 was run once.

A *yellow lap* is coded yellow and carries no safety car, VSC or red flag. A *clean
lap* is accurate, coded clear and not a pit lap.

## Result

| | 2023 | 2025 | Both |
|---|---:|---:|---:|
| Races | 16 | 18 | 34 |
| Laps in both sources | 18,153 | 20,355 | 38,508 |
| Same status code | 99.11% | 99.66% | 99.40% |
| Same on safety car, VSC or red flag against none | 99.32% | 99.90% | 99.63% |
| Yellow laps in FastF1 | 748 | 526 | 1,274 |
| Yellow laps in the decoder | 734 | 558 | 1,292 |
| Yellow laps in both | 731 | 517 | 1,248 |
| Decoder's yellow laps that FastF1 has | 99.6% | 92.7% | 96.6% |
| FastF1's yellow laps that the decoder has | 97.7% | 98.3% | 98.0% |
| Same accurate flag | 99.47% | 99.75% | 99.62% |
| Clean laps in FastF1 | 15,199 | 17,076 | 32,275 |
| Clean laps in the decoder | 15,161 | 17,005 | 32,166 |
| Same clean flag | 99.46% | 99.57% | 99.52% |

Eleven races agree on every lap, and the median race agrees on 99.89%. The lowest is
2023 round 3, with three red flags, at 93.5%.

After the opening lap the two sources give the same lap time, within 1 ms, on all
37,192 laps that both time. FastF1 has seven laps OpenF1 lacks, the last lap of seven
cars in 2023 round 14. OpenF1 has 36 untimed laps FastF1 lacks.

## Where the two differ

The status code differs on 230 laps. On 161 of them it differs for five or more cars
on the same lap number, and those fall into four groups.

| Cause | Laps | FastF1 | Decoder | Effect on clean laps |
|---|---:|---|---|---|
| Lap to the grid before a standing restart | 52 | clear at two restarts, safety car at one | safety car or red flag | none: pit laps in both |
| Lap raced from a standing restart | 36 | clear | safety car | FastF1 has 31 more |
| Laps behind the safety car after a rolling restart | 34 | safety car | clear on 27, red flag on 7 | decoder has 17 more |
| Slippery-surface flag replaces a sector's yellow | 39 | clear | yellow | FastF1 has 39 more |

The other 69 laps are scattered, two a race, and never five cars on one lap number: 38
are a car's last lap, 17 an opening lap and 14 neither. On a retiring car's last lap
FastF1 carries the statuses that follow the stop, among them the yellow and the
safety car the car itself caused. The decoder gives a lap with no time only the
status at its start. Neither source counts such a lap as clean.

The clean flag differs on 185 laps. FastF1 alone has 147: the 31 and 39 above, 71
where the feed lacks a sector time, and 6 scattered. The decoder alone has 38: the 17
above, 17 last laps into the pit lane, and 4 scattered.

## Yellow flags (ADR 0012)

The rule holds. Of the decoder's 1,292 yellow laps, FastF1 has 1,248. Of the 44 it
does not have, 40 are the slippery-surface case below, 39 in one race and one in
another, and 4 are scattered. All 26 yellow laps that only FastF1 has are scattered.

**A whole-track clear or a start ends every yellow.** The rule acts 28 times in the 34
races, 18 of them before the first lap. Without it 1,050 laps would be coded
differently. 1,049 are in 2025 round 15: six sectors are shown yellow or double yellow
33 minutes before the start, and the feed never clears them.
FastF1 is clear on 1,047 of those laps and has a safety car on two. The other lap is
in 2023 round 15, where FastF1 has the yellow the rule ends.

**A yellow before a neutralization.** On laps where FastF1 shows a clear track and
then a safety car, it also shows a yellow on 78.1% of 474 laps, and the decoder on
72.2%. For a VSC it is 58.4% and 54.8% of 250 laps. The decoder is a few points
short, as ADR 0012 expected from the dating of the messages. The lap's code is the
neutralization either way.

**Long yellows.** The feed shows a yellow on an otherwise clear track for a minute or
more nine times in the 34 races, and never for longer than 223 s. FastF1 confirms the
longest: all 38 laps that lie wholly inside it are yellow laps (2025 round 8).

**The slippery-surface flag.** In 2025 round 20 the feed shows sector 3 yellow at
20:06:48, double yellow at 20:06:54 and clear at 20:09:47. FastF1 is yellow on lap 3
and clear on lap 4 for all 20 cars. The first car began lap 4 at 20:07:26. Between
the double yellow and that moment the feed has one message, at 20:07:20: "TRACK
SURFACE SLIPPERY IN TRACK SECTOR 3". The reading taken here is that a marshal post
shows one signal at a time, so the striped flag replaces the yellow. The decoder does
not read the message and keeps the sector yellow until its clear.

Reading the message as the end of that sector's yellow turns 40 laps of 2025 from
yellow to clear, in rounds 17 and 20, and FastF1 is clear on all 40. FastF1 then has
517 of the decoder's 518 yellow laps in 2025. The message occurs 55 times in the 34
races. In 2023 the reading changes no lap, so 2023 neither supports nor contradicts
it. It rests on two races.

## Safety car, VSC and red flag (ADR 0010)

Apart from scattered laps, the neutralizations differ only at restarts from a red
flag. The three groups come from three races of 2023, and no 2025 race in the set has
such a restart.

- **Standing restart.** The decoder holds the safety-car code from the restart to the
  end of the lap raced from the grid (rule 4 of ADR 0010). FastF1 is clear on that
  lap and counts 31 of the 36 as clean. Their median is 35% slower than the driver's
  clean median, so the decoder's choice keeps slow laps out of the clean laps and
  FastF1's data has them in. On the lap to the grid FastF1 itself is not consistent:
  clear at both restarts of 2023 round 3 and safety car in round 19.
- **Rolling restart.** After the red flag of 2023 round 13 the race resumed behind the
  safety car for two laps. FastF1 has the safety car on both. The feed announces the
  rolling start and has no "SAFETY CAR DEPLOYED", so the decoder is clear from the
  restart. It counts all 17 cars' lap 66 as clean, at a median 130.6 s against
  88.7 s on the lap after. ADR 0010 lists this as a known limit. This is its first
  measured case.

## Pit laps and accurate laps (ADR 0010, ADR 0011)

- **Pit entries.** FastF1 has 1,321 and the decoder 1,285, all of them FastF1's. The
  36 it lacks are each a car's last lap: a car that drives into the pit lane to retire
  has no pit-exit lap after it, and the decoder finds an in-lap by the pit-exit lap
  that follows. 17 of them are clean laps in the decoder, at a median 8% over the
  driver's clean median and five of them more than 15% over. The feed's segment data
  ends in the pit lane on 31 of the 36 and on every pit entry the decoder does find.
- **Pit exits.** FastF1 has 26 the decoder lacks, all on the opening lap. None is a
  clean lap in either source.
- **Accurate flag.** Where the status agrees, FastF1 alone calls 73 laps accurate, and
  on all of them the feed lacks a sector time. The decoder alone calls 20 accurate,
  all last laps into the pit lane.
- **Opening lap.** OpenF1 times it a median 0.35 s longer in 2023 and 0.40 s in 2025.
  The opening lap is never accurate.

## What was predicted

Written before the download:

| | Prediction | Outcome |
|---|---|---|
| Q0 | 99% of FastF1 laps matched, lap times within 0.1 s on 99% | Matched: holds. Lap times: fails as worded, 98.3%. Every lap that differs is an opening lap, and no later lap differs by 1 ms. The criterion should have left the opening lap out. |
| Q1 | Safety car, VSC or red flag agrees on 98% of laps | Holds: 99.63% |
| Q2 | FastF1 has 85% of the decoder's yellow laps, the decoder 80% of FastF1's | Holds: 96.6% and 98.0% |
| Q3 | Yellow share within one point | Holds: 3.36% against 3.31% |
| Q4 | Some race has a sector yellow of over five minutes on a clear track, and FastF1 is clear on most of it | Fails: no race has one |
| Q5 | After a whole-track clear with a sector still yellow, FastF1 is clear | Holds: after all eight such clears during a race the two sources agree, on all but one lap |
| Q6 | Accurate and clean flags agree on 95% of laps | Holds: 99.62% and 99.52% |
| Q7 | 2025 agrees at least as well as 2023 | Holds for neutralizations. Fails for the decoder's yellow laps: 92.7% against 99.6% |

Written after 2023 and before 2025: the same code on 98.5% of laps held (99.66%).
That FastF1 would have 95% of the decoder's yellow laps failed (92.7%). That every
difference of five or more cars would lie in an uncleared sector yellow or a start
behind the safety car failed as worded, because the one such case is a yellow the feed
does clear, three minutes late. The other three held: at most four scattered laps a
race, no pit entry or exit in the decoder alone, and the two causes of a differing
accurate flag.

The slippery-surface reading was written down after 2025 and before it was tried. It
was to be tested on 2023, which had no case. It was also expected to explain 2026
round 20, and does not: that race has no such message.

## What it means for the 2026 season

- **Little of `data/lake_2026_full_v5` is touched.** The slippery-surface message
  occurs 44 times in 2026, and reading it changes no lap. The 2026 feeds announce
  four restarts from a red flag, all standing starts, and no rolling start. Last laps
  into the pit lane were not counted for 2026. At the rate seen here, one clean lap
  every two races, they are about a dozen laps.
- **Round 20 stays open.** Its 184 laps lie under a double yellow in sector 15 that
  the feed never clears, 808 s before the last car finishes. The 34 races have no such
  case to compare it with. They do show that FastF1's yellow follows the feed's
  flags, that no yellow on a clear track lasts longer than 223 s, and that the feed
  can leave a sector without its clear. That makes a lost clear the likely reading. It
  does not say when the yellow really ended.
- **The decoder is as it was.** Three changes are supported by training races and
  none is made: the slippery-surface flag, the rolling restart, and the last lap into
  the pit lane.

## Limits

- The feeds of 2023 and 2025 are worded slightly differently from 2026's. Agreement
  here shows the rules, not every 2026 wording.
- The two sources bound pit laps and unfinished laps differently, which accounts for
  most scattered differences.
- The restart findings rest on three races and the slippery-surface reading on two.
- The comparison scripts and the predictions are in `runs/status-check/`, which git
  ignores, like the responses.
