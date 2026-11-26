# Scenario-trained battery policy with conserve mode

Status: three synthetic policies trained and evaluated on the HPC. These are
research models, not real-world ERS controls or evidence of FIA compliance.

## Design and boundaries

The previous controller used only charge and the planned pit schedule; its
teacher assumed a constant pace value for energy. It did not use conserve mode
in the previous nominal sprint comparison. The new controller also observes
the *last completed lap's* flag state and synthetic recovery, previous mode,
and previous charge. It does not receive current or future race flags or the
latent recovery, pace or tyre-effect scenario. A public source for real
lap-by-lap ERS recovery has not been established, so the assumed recovery
observation is not deployable telemetry.

The teacher averages future flag outcomes using a smoothed transition matrix
fit only on the six non-sprint 2026 training Grands Prix. It values energy
less under the existing modeled SC/VSC pace factors, so conserving under a
likely safety car can leave energy for later green laps. The training examples
vary recovery (1.2, 2.4, 3.6 MJ/lap), battery-to-pace effect (zero, half,
nominal), and additional battery-related tyre response (zero, nominal,
triple). Labels combine mean and worst modeled regret across the pace and tyre
scenarios. Recovery uncertainty is represented through observed prior-lap
energy outcomes and an unobserved initial case. The teacher's dynamic program
knows each modeled recovery setting while constructing labels; the controller
does not receive that latent setting. This is scenario training, not proof of
robustness to real cars or unmodeled behavior.

Checkpoint selection used the existing seven development GPs and four
scenarios, three drivers per event, minimizing mean time difference plus a
penalty for the worst positive difference. Large benefits in one scenario can
still influence selection, and there is no guarantee against a loss in every
scenario. The previously tested 2026 sprint results have now been inspected,
so repeat comparisons on them are **not fresh or independent race tests**.
The intermediate recovery settings (1.6 and 3.2 MJ/lap) and combinations are
unseen parameter values, but they are applied to those same previously
inspected races. Singapore remains excluded because it was wet. The baseline
is always balanced; the previous-policy comparator is the earlier seed-42
checkpoint, not an average over earlier policy seeds. All controllers share
the same pit planner, retrospective field replay and matched noise.

The race simulator files were byte-identical to the earlier gated snapshot;
the earlier 2024 gates scored 0.829 and 0.818 and the iteratively inspected
2026 development gate scored 0.711. The gate evaluates race ranking, not
battery counterfactuals. No new race gate was claimed for this controller.

## HPC training and verification

Pilot job 207054 and final jobs 207055–207057 ran on `dgxq` with four CPUs
each. Each final seed (42, 11, 23) trained for 20 epochs on 536,922 synthetic
examples generated from 15 training-event pit schedules. Selected checkpoints
were at epochs 5, 15 and 20 respectively. Job 207058 separately evaluated the
selected policies on development Las Vegas. All five jobs completed. Their
combined CPU time was approximately 26 minutes 53 seconds; allocated CPU time
was approximately 88 minutes 28 seconds.

The selected checkpoint hashes match their recorded training summaries, and
the downloaded Las Vegas report matches the HPC report's SHA-256. Twenty-four
focused tests passed, including exact one- and two-lap cost comparisons,
pit wear reset, flag-transition gaps and a situation where conserve is the
modeled optimum. The repository-wide coverage threshold was disabled for this
focused selection. Code formatting and lint checks passed.

## Repeat sprint comparison

Ninety matched full-distance driver episodes across five dry sprints were
evaluated under each scenario. Deltas are event-weighted means across the three
new-policy seeds, in seconds; negative means faster. The previous comparator
is the prior seed-42 checkpoint. These seeds share the same episodes and do not
constitute independent real-world trials.

| Assumption | New vs balanced | New vs previous |
|---|---:|---:|
| Nominal | -0.737 | -0.173 |
| Half recovery | 0.000 | 0.000 |
| 1.5× recovery | -2.671 | +0.092 |
| 1.6 MJ recovery, unseen setting | -0.077 | -0.152 |
| 3.2 MJ recovery and 2× tyre effect, unseen combination | -2.385 | +0.088 |
| 3× additional tyre effect | -0.653 | -0.307 |
| Half energy pace effect | -0.348 | -0.120 |
| Zero energy pace effect | +0.042 | -0.067 |

The high-recovery mean hides seed variation: compared with the prior policy,
the three new seeds scored -0.058, +0.334 and 0.000 seconds. In the zero-pace
case the new policy was still slower than the balanced baseline, even though
it reduced the prior policy's modeled loss on these sprints. The unchanged
tyre-trend quartile variants each gave approximately -0.737 seconds versus
balanced. Neither controller pitted in these sprint episodes.

Under nominal assumptions each seed had 1,816 total lap decisions. Seeds 42
and 11 used conserve 18 times; seed 23 used it 36 times. All nominal conserve
decisions followed a lap recorded under a safety car: 18, 18 and 36 out of 72
such decisions per seed. No nominal conserve decisions followed a green lap.
The observation is the prior lap's flag, not a guarantee that the safety car
continues on the current lap. In the half-recovery scenario the seeds chose
different modes frequently but all matched the baseline's time; modeled energy
availability can cap deployment so distinct requests have identical outcomes.

## Las Vegas development comparison

Las Vegas has been repeatedly inspected and used for checkpoint selection; it
is not an independent race test. Across 19 matched full-distance episodes the
new policies averaged -1.079 seconds versus balanced and -0.537 seconds versus
the prior policy under nominal assumptions. Both policies averaged one stop
and the same mean simulated position (7.42). With zero energy pace effect the
new policy was +0.105 seconds versus balanced and +0.083 seconds versus the
previous policy, a deterioration in that scenario.

Reports are `runs/energy-robust-v1-analysis.json` and
`runs/energy-robust-v1-vegas.json`; checkpoints and full scenario episodes are
in `runs/energy-robust-v1-seed-{42,11,23}`. Data sources, assumed energy
effects, retrospective replay and FIA limitations are detailed in the
[previous experiment](2026-11-24-fresh-sprint-energy.md).
