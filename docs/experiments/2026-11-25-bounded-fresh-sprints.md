# Bounded battery policy on reserved 2024 sprint replays

Status: three policies trained on the HPC and evaluated against balanced mode.
This is a synthetic counterfactual experiment, not a validated real-world
strategy or a compliance model.

## Policy and development comparison

The previous cautious adaptive policy could falsely interpret a probe as a
pace benefit and continue requesting push, causing a loss when recovery was
high but deployment had no pace benefit. The new policy:

1. Reserves an upper estimate of additional modeled tyre loss before each
   push. The selected whole-race budget is 3.6 seconds, using an assumed upper
   tyre effect of 0.03 s per extra MJ and the planned time to the next stop.
2. Rechecks subsequent pushes against the same already-completed opponents;
   missing or insufficient pace evidence stops those follow-up pushes.
3. Allows one final-lap use of stored energy under the modeled green-flag and
   charge conditions, subject to the same risk budget.

The risk accounting is an upper bound only inside this simulator when the
actual incremental deployment and tyre response stay within its chosen
assumptions. It does not guarantee a real-world tyre-loss limit. The matched
lap evidence can be noisy, the test probe itself has a cost, and real ERS
recovery telemetry is not available from the public inputs used here.

Risk budgets 0.45, 0.60 and 0.90 were tested without follow-up monitoring;
0.60, 1.20, 1.80, 2.40 and 3.60 were then tested with follow-up monitoring on
previously inspected development GPs. The 3.60 setting was chosen before any
2024 sprint results were evaluated. On the paired 2026 development subset,
the previous cautious policy versus the new policy respectively scored:

| Scenario | Previous vs balanced | New vs balanced |
|---|---:|---:|
| Nominal | +0.087 s | -0.381 s |
| High recovery | -1.941 s | -1.834 s |
| High recovery, zero pace benefit | +0.315 s | +0.169 s |
| High recovery, triple tyre effect | -1.075 s | -1.070 s |
| Zero pace, nominal recovery | 0.000 s | +0.012 s |

These development races and the earlier policy were already inspected. The
new policy retained approximately 94% of the previous high-recovery gain in
this subset while reducing the combined zero-benefit loss. The final-lap
deployment adds a small loss in the ordinary zero-benefit case.

## Holdout and simulator boundaries

The user approved previously unused 2024 sprints as the next fresh race set.
All six 2024 sprint weekends were excluded from the new supporting-model
training and the 2024 gate. Previously used 2025 and 2026 sprint weekends also
remain excluded. The held-out sprint episodes were not used for development
choices or checkpoint selection. The associated 2024 GPs had appeared in
earlier simulator gates, so the broader research process was not independent of
all previous information about those weekends.

The six 2024 race conditions are replayed under **synthetic 2026 power-unit
assumptions**. This is not a reconstruction of the actual 2024 cars or a
chronological as-of-2024 forecast: the model was also trained on later races.
The [FIA 2024 technical regulations](https://www.fia.com/sites/default/files/fia_2024_formula_1_technical_regulations_-_issue_8_-_2024-10-17.pdf)
show materially different power-unit limits. The simulator also replays
recorded opponent and track conditions, approximates starting grid order from
qualifying pace, and evaluates only drivers with a recorded final lap. The
policy uses synthetic prior recovery and already-completed opponent laps;
the replayed field does not respond to the simulated car.

The new supporting world excluded 2024, 2025 and 2026 sprint weekends. Its
2024 legacy and policy-environment gates passed at 0.8322 and 0.8264; the
previously inspected 2026 development gate passed at 0.7086. These gates
assess race-ranking behavior, not energy counterfactual accuracy.

## HPC training and official-distance correction

Job 207077 tested the first budget implementation; 207078 retrained and gated
the supporting world; 207079 and 207081 compared monitoring and risk budgets;
and 207080 was a development-only training pilot. Jobs 207082–207084 trained
seeds 42, 11 and 23 for ten epochs each on 536,922 synthetic examples, and
selected checkpoints at epochs 1, 5 and 10 using development GPs only. All
jobs completed with four CPUs each. The final training jobs used about 20
minutes 7 seconds of reported CPU time.

The submitted training script's log label accidentally said "2025", although
its holdout path, report metadata and every test episode were 2024. The exact
submitted script is preserved as `runs/energy-bounded-v2-submitted-script.py`;
the workspace script's label is corrected. All checkpoint hashes match their
training summaries.

After the first evaluation, the OpenF1 São Paulo partition was found to contain
a 25th lap for three drivers. The [official FIA sprint classification](https://www.fia.com/sites/default/files/decision-document/2024%20S%C3%A3o%20Paulo%20Grand%20Prix%20-%20Final%20Sprint%20Classification.pdf)
states the sprint finished after 24 laps. The original run mistakenly used 25
laps and selected only those three drivers. Jobs 207085–207087 re-evaluated the
**same fixed checkpoints and scenarios** after trimming post-finish records and
recomputing race progress. No policy, setting or checkpoint was changed.
This is a post-hoc data-quality correction after the first test was inspected,
not a second independent test. Both original and corrected reports are kept.
The corrected run includes 19 São Paulo drivers with a recorded 24th lap.
The three correction jobs used about 10 minutes 1 second of reported CPU time;
the final training and correction jobs used 112 allocated CPU minutes total.

Thirty-four focused tests passed, including risk accounting, causal timing,
matched-opponent behavior and official-distance correction. The whole-project
coverage threshold was disabled for that focused selection. Lint passed. The
downloaded corrected report matches the cluster SHA-256, its original report
hash matches, and its correction script hash is recorded.

## Corrected sprint results

All six reserved sprint sessions were dry and non-red-flag within the
simulator's scope. There are 116 matched full-distance driver episodes per
seed. Candidate and balanced baseline share the same pit plan and matched
noise; both made zero stops. Time differences are event-weighted averages
across the six sessions and then the three seeds; negative means faster.

| Assumption | Candidate minus balanced |
|---|---:|
| Nominal | -0.374 s |
| High recovery | -1.714 s |
| Zero pace benefit, nominal recovery | +0.010 s |
| High recovery and zero pace benefit | +0.156 s |
| High recovery, triple energy-related tyre effect | -1.013 s |
| Half pace effect | -0.182 s |
| Half recovery | -0.024 s |

The combined high-recovery and zero-benefit case remains slower than balanced;
the reduced loss against the previous policy was measured on the paired
development races, not established by comparing different test sets. At
nominal assumptions the candidate made 97 final-lap pushes in 116 episodes,
and the nominal gain is driven largely by that modeled use of stored energy.
In the combined zero-benefit case it made 98 exploratory and 97 final pushes;
monitoring stopped subsequent pushes 23 times. All three seeds gave identical
nominal, high-recovery and combined-zero event averages; these are not
independent real-world trials. Across all corrected test scenarios, the
largest reserved tyre exposure in any episode was 1.548 seconds, below the
3.6-second budget. The cap therefore did not bind on these episodes; the
observed outcome cannot be credited to the cap itself.

The corrected paired analysis is `runs/energy-bounded-v2-official-analysis.json`,
the original uncorrected analysis is `runs/energy-bounded-v2-analysis.json`,
and the detailed corrected reports are in
`runs/energy-bounded-v2-official-seed-{42,11,23}`. Checkpoints and their
required gate settings are in `runs/energy-bounded-v2-seed-{42,11,23}`; load
the `gate_options` from each training summary as well as the network weights.
The gated world is `runs/energy-bounded-world-v2` and development grids are
`runs/energy-bounded-v2-development.json` and
`runs/energy-bounded-v2-development-extra.json`.
