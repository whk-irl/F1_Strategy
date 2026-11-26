# Telemetry-bounded battery research on fresh sprints

Status: the revised simulator passed the development gates; three synthetic
battery policies were trained and evaluated on five held-out dry sprints.
These are research results, not a validated operational strategy.

## Data boundaries

The six 2026 sprint weekends (rounds 2, 4, 5, 9, 12 and 17) are held out
in their entirety from fitting the supporting race models, tyre-trend
calibration, pit-time model, and battery policy. The old GP test split has
already been inspected and is used only as development data in this new
experiment. The fresh test consists of sprint sessions, not their Grands Prix.
The Singapore sprint is wet and is excluded by the pre-existing dry-race scope;
five dry sprints remain. Grid positions use qualifying rank as an approximation
because grid penalties and deleted laps are not fully available. Only drivers
with a recorded lap at the leader's final lap are evaluated; this can exclude
lapped finishers as well as retirements.

Qualifying timings used to initialize driver pace precede the corresponding
race. In the training data, a robust relationship to observed race-relative
pace is fitted before the development and sprint sessions. Historical field
trajectories and lap medians are replayed, so the experiment is retrospective;
it is not an operational forecast of unknown opponents.

## Assumptions and measurements

OpenF1 public car data contains sampled speed, throttle and brake, but not
energy-store state or ERS energy flow. The simulator uses a sampled braking
and throttle-window *proxy* from six non-sprint training weekends. It is not
a measurement of electrical recovery and does not account for drag, axle
torque or missing high-frequency behavior. Recovery conversion, energy-to-time
effect and additional tyre response remain assumptions. The model divides each
lap into four recovery/deployment segments, respects the assumed 4 MJ state
range, and explicitly conserves energy. It does not implement every FIA speed,
sector and operating-mode condition and must not be described as compliant.

The technical regulations current on 19 October 2026 specify an ERS-K power
ceiling of 350 kW and a maximum state-of-charge range of 4 MJ, with additional
conditions and event-specific recharge limits; see [FIA Technical Regulations
Issue 21](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_c_technical_-_iss_21_-_2026-10-19.pdf).
Public telemetry fields are documented by [OpenF1](https://openf1.org/docs/#car-data).
The simulator's 50% proxy-to-recovery factor is a scenario, not a fitted
efficiency. The pace and tyre effects of battery decisions cannot be identified
from those signals. Tyre assumptions use within-stint relative pace trends from
304 clean training stints; fuel, track evolution, traffic and driver management
remain confounders, so these are not direct measurements of tyre wear.

The old pit-time model used some of the held-out weekends. It is not used by
this experiment. A replacement fit uses 232 observed pit stops from the six
training weekends, including 108 usable nearby-lap race-loss estimates.

## Development iterations

All jobs use four CPUs and run in isolated snapshots. The 2024 ranking gates
passed, but the first 2026 development simulator check failed. Job 206982 used
lap-end position samples and the prior pit model; its two-race mean was 0.624.
Job 206992 corrected the target to official classifications, removed the prior
pit model and added first-practice pace; its two-race mean was 0.4875.
Job 207000 used qualifying-only pace and the training-only pit model; its
two-race mean was 0.5732. All were below the prespecified 0.70 target, so none
trained a battery policy or evaluated the sprint races. First-practice pace was
not retained after its weaker development behavior.

Job 207004 broadened the development gate to all eligible, already-inspected
non-sprint 2026 Grands Prix. The 0.70 threshold was unchanged, the sprint
weekends remained excluded, and the revised split was recorded before results.
The 2024 legacy and policy-environment gates passed at 0.829 and 0.818. The
qualifying-initialized 2026 simulator scored **0.668 across seven dry events**,
below 0.70. Job 207005 added training-fitted practice pace and scored **0.655**
on the same seven events. Both jobs stopped at the gate; the training-only
pit fit excluded the sprint weekends in both.

| Development race | Qualifying-only correlation | Qualifying and practice correlation |
|---|---:|---:|
| Hungary | 0.429 | 0.286 |
| Italy | 0.718 | 0.750 |
| Spain | 0.762 | 0.762 |
| Azerbaijan | 0.611 | 0.614 |
| United States | 0.664 | 0.664 |
| Mexico City | 0.686 | 0.706 |
| Las Vegas | 0.804 | 0.804 |
| **Event-weighted mean** | **0.668** | **0.655** |

Job 207006 tested a further qualitative correction: under a safety car or
virtual safety car, the simulator compresses green-flag pace differences and
the energy-related tyre effect. The respective 20% and 50% factors are assumed,
not measured. This variant scored **0.665** on the same seven development
races, still below 0.70; Las Vegas scored **0.806**. The two 2024 gates passed
at 0.829 and 0.818. All 16 focused simulator and calibration tests passed; the
targeted test command nevertheless returned a failure because the repository's
80% whole-project coverage requirement is not met by a limited test selection.
The gate report was retrieved as `runs/energy-fresh-world-v6-gates.json` and
its SHA-256 matched the HPC copy.

At this point battery-policy training and the fresh-sprint comparison had not
been run. The earlier synthetic battery policy's published result does not
validate the new assumptions. The subsequent experiment is recorded below.

Jobs 206982, 206992, 207000, 207004 and 207005 retrained supporting models and
stopped on the development gate. Diagnostic job 206984 failed at startup due
to an import path; corrected job 206985 completed. These seven four-CPU jobs
used one allocated CPU-hour in total, with approximately 14 minutes 46 seconds
of reported CPU time. Job 207006 added 2 minutes 59 seconds elapsed with four
allocated CPUs and approximately 2 minutes 59 seconds of CPU time. The earlier
completed gate artifacts are available in
`runs/energy-fresh-world-v4` and `runs/energy-fresh-world-v5`. Their local gate
report checksums match the cluster originals.

## Prior-race form and opponent gaps

The next model combines pre-session qualifying pace with the median clean
relative pace from up to three strictly earlier non-sprint Grands Prix for the
same driver. The robust model coefficients were fitted on 102 training
driver-race observations only: qualifying 0.6024 and prior race 0.3876. If no
prior pace is available, the prior component is zero. Development-race history
may inform a later session, but only results available before that session and
only from non-sprint weekends are used. All sprint weekends remain excluded
from the history, fit and checkpoint selection.

The simulator also now fills missing intermediate opponent lap durations with
the corresponding field median when accumulating elapsed time; it does not
invent a position on a missing lap or after retirement. Opponent trajectories
and field lap medians are still recorded race replay, not forecasts. Both this
reconstruction and the battery/tyre effects are approximations.

Job 207044 passed the 2024 legacy gate at **0.829**, the 2024 policy
environment gate at **0.818**, and the seven-event 2026 development gate at
**0.711**. The latter included Hungary 0.429, Italy 0.854, Spain 0.786,
Azerbaijan 0.793, United States 0.664, Mexico City 0.679 and Las Vegas 0.771.
The 2026 result is a development score: these races were inspected repeatedly
while improving the simulator and also used for checkpoint selection, so the
score is optimistic and is not an independent test of the final model.

The validation-only pilot, job 207045, produced 61,614 synthetic examples from
15 training schedules. Three runs, jobs 207046–207048, trained successfully
but hit a variable-name error before producing sprint comparisons. Their
checkpoints were not used. After fixing the error, job 207049 reran all gates
against the corrected snapshot and passed; jobs 207050–207052 each trained
25 epochs with seeds 42, 11 and 23. They selected their own checkpoints on the
development races before reading the held-out sprint results. Each training
run used the same 61,614 synthetic examples and three modeled training profiles.
Job 207053 separately compared those checkpoints on development Las Vegas.
The corrected source snapshot's tests passed: 18 focused tests, with whole-tree
coverage disabled for this focused selection. Lint checks passed. Downloaded
checkpoints match their recorded SHA-256 hashes; gate and Las Vegas report
hashes match the HPC originals.

## Held-out sprint comparisons

Each policy was compared with a balanced-mode baseline on 90 matched
driver-race episodes across five dry sprints. Both use the same deterministic
pit planner and matched simulated noise; neither pitted in these sprint
episodes. Sprint rules do not impose the GP two-dry-compound requirement.
The baseline always requests the middle battery mode. The reported time delta
is policy minus baseline; negative values mean the policy is faster. The table
averages the three seeds and gives each event equal weight.

| Sprint | Driver episodes | Nominal time delta (seconds) |
|---|---:|---:|
| Shanghai | 18 | -0.257 |
| Miami | 20 | -0.661 |
| Montreal | 14 | -0.661 |
| Silverstone | 20 | -0.661 |
| Zandvoort | 18 | -0.661 |
| **Event-weighted mean** | **90** | **-0.580** |

The per-seed event-weighted deltas were -0.563, -0.563 and -0.614 seconds.
All 90 matched episodes were faster in every seed under the nominal model;
the mean simulated position was 10.04 versus 10.10 for the baseline. These
episodes and seeds are not independent real-world trials. Nominal selected
policies never used conserve mode: across seeds, roughly 60–65% of lap
decisions were balanced and 35–40% were push. The small, repetitive gains
reflect the shared energy equations and identical modeled budgets, rather
than measured circuit-specific battery performance.

Sensitivity analysis averaged across seeds: half recovery yielded **0.000 s**
advantage; 1.5× recovery **-2.651 s**; triple energy-related tyre effect
**-0.346 s**; and zero energy-to-pace effect **+0.117 s**, slower than the
baseline. Low and high observed tyre-trend scenarios each gave about -0.580 s.
The runs therefore do not establish an advantage when the unknown energy
response differs from the assumptions.

The Las Vegas GP was already inspected and used during checkpoint selection;
it is not a fresh test. On 19 matched full-distance episodes, the three
checkpoints averaged **-0.664 s** versus the baseline under nominal
assumptions. Both policies averaged one planned stop and the same mean
simulated position (7.42). Vegas data and all sprint comparisons replay actual
field trajectories and race conditions; they do not predict unknown opponents.

The paired sprint analysis is `runs/energy-fresh-v8-analysis.json`, the Vegas
development comparison is `runs/energy-fresh-v8-vegas.json`, and the full
checkpoints and reports are under `runs/energy-fresh-v8-seed-{42,11,23}`.
The passing gated world is `runs/energy-fresh-world-v8`. The final four policy
and Vegas jobs used about 15 minutes 35 seconds of CPU time in total; the
corrected world job used about 2 minutes 57 seconds of CPU time. They each had
four CPUs allocated.
