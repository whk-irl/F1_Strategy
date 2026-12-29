# ADR 0008: All-weather replay scope for the simulator gates

**Status:** accepted, 2026-12-24. The Context section was corrected on 2026-12-25; the
decision is unchanged.

## Context

The user asked that the strategy engine handle every weather condition, not only dry
races. Until now, three filters kept the simulator dry-only:

- `dry_races` removed any race in which a driver used an intermediate or wet tyre,
  together with red-flagged races.
- `historical_actions` mapped only soft, medium and hard. A recorded stop for
  intermediates was replayed as no stop at all.
- The base environment offered four pit actions (stay, soft, medium, hard).

The legacy 2024 replay gate already covered wet races. It has no dry filter, and it
replays recorded tyre states and pit laps without mapping them to pit actions. Its lap
times are simulated, as in the other gates. The policy-environment gate and the 2026
qualifying-initialized gate did not cover wet races.

Two kinds of use need different evidence:

1. **Replaying recorded choices.** This covers the gates, and the battery policy, which
   follows the recorded pit plan and chooses only an energy mode. The recorded field
   median already carries the wet-track pace, and drivers were on the tyre they chose.
2. **Counterfactual tyre choice.** A pit policy deciding when to fit intermediates
   needs the cost of running the wrong tyre for the conditions.

A training-years-only check (six wet races from 2022, 2023 and 2025) found that this
crossover cost cannot be identified from observational laps. Clean laps on the minority
tyre are rare (76 of 4,946), because crossovers happen on pit laps and under safety
cars. The laps that do exist are self-selected. Drivers on slicks while 80–100% of the
field was on wet-weather tyres showed no penalty. Over 21 laps they were 0.5 s *faster*
than their dry pace offset, because drivers fit slicks only once the track allows it.

*Correction, 2026-12-25.* This section first said that the legacy gate replays recorded
lap times, counted "seven wet races without a red flag", and gave 1.5 s. Two of the
seven were red-flagged and one, the 2025 Belgian Grand Prix, belongs to a held-out
sprint weekend. The 1.5 s came from stored columns of the legacy gold table, which
training rebuilds. The figures above use the six training races as training reads them.

## Decision

- Add `weather_scope: "dry" | "all"` to `TrainingConfig`, with the default `"dry"`.
  With `"all"`, the policy-environment and 2026 gates exclude only red-flagged races.
- Add an opt-in `wet_pit_actions` flag to the environments. It extends the pit actions
  with intermediate (4) and full wet (5), and `historical_actions` can label those
  stops. Wet compounds use the existing tyre model and synthetic wear table. The
  environment adds no crossover penalty.
- Use `wet_pit_actions` only to replay recorded actions: in the gates, in evaluations,
  and in battery episodes that follow a recorded pit plan. Policy training that
  *chooses* compounds stays on the dry action set, and it stays blocked for wet races
  until a crossover model exists. That model must state its assumptions and be
  validated on its own.

## Consequences

- The gates test what the simulator now claims: wet and mixed races are part of the
  development and 2024 gate populations whenever `weather_scope` is `"all"`.
- The default stays `"dry"`, so earlier worlds and checkpoints rebuild and behave
  unchanged.
- Wet-race samples are small: two 2024 gate races, and one mixed and one damp 2026
  development race. A pass or fail on wet races alone carries little weight. The
  all-weather development gate failed at 0.661 on the lake of December 24 and passes
  at 0.702 on the repaired lake of December 29. The margin is smaller than one
  swapped pair of drivers in an eight-driver race, and the mixed race still scores
  0.38. The rule on compound-choosing policies does not depend on either result.
- A wet-capable pit policy is future work. It needs a validated crossover model, a
  six-action policy and retraining, and the pit-policy run is not stored on the
  development machine. ADR 0009 proposes a crossover model. It failed its held-out
  check and is not wired.
