# Adaptive battery policy: reserved 2025 sprint replays

Status: two research variants retrained and evaluated on the HPC. Neither is
promoted for real-world use. The intended high-recovery and zero-pace cases
improved in a development comparison against the earlier policy for the
performance variant, but no single variant improved all stress scenarios.

## Holdout and interpretation

The user approved using the six 2025 sprint sessions as a previously unused
race test, with their entire weekends excluded from the new training run. The
reserved rounds are 2, 6, 13, 19, 21 and 23. The six 2026 sprint weekends also
remain excluded. The existing historical parquet file contains GP sessions
only; neither it nor the new supporting-model splits include the 2025 sprint
episodes. The final model, pit and pace calibration, teacher examples, setting
choices and checkpoint selection did not use those sprint episodes.

Some public sprint winners appeared incidentally in search results while
checking the 2025 calendar; those outcomes were not used to choose a setting or
checkpoint. The earlier generation of supporting models had used some 2025 GP
data from these weekends, before this experiment rebuilt the models with the
whole weekends excluded. Thus the sprint lap episodes are new to this
evaluation, but the broader research process is not independent of all prior
knowledge about those weekends.

This is a **counterfactual 2026 power-unit simulation on 2025 race conditions**,
not a reconstruction of the actual 2025 cars or rules. The 2026 models were
trained using races chronologically later than the held-out sprints; this is
not an as-of-2025 forecast. The 2025 technical regulations differ materially,
including the MGU-K power limits; see [FIA 2025 technical regulations](https://www.fia.com/system/files/documents/fia_2025_formula_1_technical_regulations_-_issue_02_-_2025-02-26.pdf)
and [FIA 2026 technical regulations](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_c_technical_-_iss_21_-_2026-10-19.pdf).
The 2026 battery model's recovery, pace and tyre effects remain assumptions;
the controller's synthetic recovery observation is not available as verified
public telemetry. Detailed speed, sector and regulatory limits are not modeled.

The simulator replays recorded field and track conditions. The new pace probe
uses only clean opponent lap times recorded as complete by the simulated
decision time, and compares the same opponents across reference and probe laps.
It uses one exploratory push once high prior recovery is observed; false
positive or negative pace evidence and a costly probe remain possible. The
replayed opponents do not respond to the simulated car. Qualifying rank is an
approximate starting grid, and evaluation retains only drivers with a recorded
lap at the leader's final lap.

## Development and model choice

The supporting models were retrained with both sets of sprint weekends
excluded. The final world snapshot passed the 2024 legacy gate at 0.8283, the
2024 policy-environment gate at 0.8190, and the previously inspected 2026
development gate at 0.7086. As in prior work, the 2026 gate has been used
iteratively and cannot be treated as an independent test. Its ranking score
does not validate battery counterfactuals.

The new neural controller was trained from scratch on 536,922 synthetic
examples per seed. A deterministic gate uses prior recovery and a one-lap
pace probe before allowing higher deployment. The probe compares matched,
already-completed opponent laps; no future flag or latent scenario setting is
provided. It limits testing to a fixed number of laps before the next planned
stop or finish. The probe threshold is 0.30 seconds. This is a calibrated
research heuristic, not a universally reliable estimate of battery benefit.

Development-only pilot 207060 revealed tyre costs from an early probe. A later
candidate was corrected to remove a timing look-ahead; queued job 207062 and
running job 207064 were cancelled after that issue was identified. Job 207066
then evaluated a 12-lap window. Jobs 207069–207070 compared several predefined
settings and two subsequently added windows on the same previously inspected
development GPs. No fresh sprint episode was used in those decisions.

The final two variants, frozen before sprint evaluation, use a 12-lap
"cautious" window and a 45-lap "performance" window. On the development
subset, performance improved high recovery from -5.434 seconds for the earlier
policy to -6.106 seconds versus balanced, and improved the ordinary zero-pace
case from +0.071 seconds to 0.000. But with high recovery and zero pace it
scored +2.281 versus balanced, compared with +0.548 for the earlier policy;
with high recovery and triple tyre response it was +1.599 versus balanced,
compared with -4.338 for the earlier policy. These development results explain
why the cautious variant was retained and why neither is universally robust.

## HPC runs and fresh sprint comparisons

Jobs 207071–207076 trained three seeds each for both variants, for ten epochs
per run, with checkpoints selected on development races before loading the
reserved sprint episodes. All completed on `dgxq` with four CPUs each. The
six final jobs consumed approximately 37 minutes 17 seconds of reported CPU
time and 131 minutes 12 seconds of allocated CPU time. Supporting gate, pilot
and development jobs are recorded in Slurm jobs 207059–207070; their reported
CPU time totals about 27 minutes 11 seconds, excluding underreported CPU time
for cancelled job 207064. Final checkpoint hashes match their recorded
summaries, and the downloaded gate and an independently checked report match
the HPC originals. Twenty-seven focused tests passed, including as-of timing,
matching opponents, charge conservation and short-horizon teacher checks.
Repository-wide coverage was disabled for that focused test selection; lint
checks passed.

Four of the six reserved sprint sessions fell within the dry, non-red-flag
simulator scope: Shanghai, Spa, Austin and Lusail. Miami was wet and São Paulo
had a red flag. The four eligible events provide 74 matched full-distance
driver episodes per seed. Both variants and balanced baseline used the same
planned pit decisions and matched noise; all took zero pit stops. Deltas below
are event-weighted means over the three seeds, in seconds; negative is faster.

| Scenario | Cautious vs balanced | Performance vs balanced |
|---|---:|---:|
| Nominal recovery and pace | +0.120 | +0.120 |
| Half recovery | +0.053 | +0.053 |
| High recovery, nominal pace | -1.927 | -2.446 |
| Zero pace, nominal recovery | 0.000 | 0.000 |
| High recovery and zero pace | +0.217 | +0.649 |
| High recovery and triple energy-related tyre effect | -1.092 | -1.099 |
| Intermediate 3.2 MJ recovery | -1.927 | -2.446 |
| Half the nominal pace effect | +0.060 | +0.060 |

These are synthetic scenario outcomes, not estimates of actual F1 lap-time
gain. In the high-recovery scenario the event deltas for the cautious variant
were -2.070, -2.269, -1.607 and -1.764 seconds at Shanghai, Spa, Austin and
Lusail. The performance variant gave -3.348, -2.772, -0.317 and -3.348 seconds.
The same high-recovery delta occurred for all three seeds in each variant;
reusing the same races and noise does not make the seeds independent trials.

In nominal recovery each variant used conserve 15 times and balanced 1,315
times per seed, with no pushes. Its +0.120-second event-weighted loss came from
Austin. In the high-recovery case every episode made one exploratory push; the
cautious and performance variants requested push 375 and 508 times per seed
respectively. In the combined high-recovery and zero-pace case they requested
push 164 and 486 times, showing the probe can falsely infer a benefit and add
tyre cost even when true modeled benefit is zero.

Full paired summaries are `runs/energy-adaptive-v5-w12-analysis.json` and
`runs/energy-adaptive-v5-w45-analysis.json`; checkpoints and detailed reports
are in `runs/energy-adaptive-v5-w{12,45}-seed-{42,11,23}`. The final gated
world is `runs/energy-adaptive-world-v5`. Development comparisons are retained
in `runs/energy-adaptive-v5-development-grid.json` and
`runs/energy-adaptive-v5-development-extra.json`.
