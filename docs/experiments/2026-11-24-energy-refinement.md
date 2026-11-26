# Battery-policy refinement: 2026-11-24

Status: completed research experiment; not promoted for real-world use.

## What changed and why

The first policy jointly controlled pit stops and energy modes using a reward
that includes shaped terms beyond race time. On 40 paired validation episodes,
it averaged 17.31 seconds slower than the balanced-energy dynamic-programming
baseline. Replacing only its energy mode with balanced energy reduced that gap
to 6.02 seconds; replacing only its pit decisions with the baseline's planner
left a 10.51-second gap. The joint policy averaged 1.75 stops versus the
baseline's 1.58. These interventions alter subsequent observations, so their
effects are not an additive causal decomposition.

The revised controller uses the baseline's unchanged nominal pit planner and
learns energy choices from charge and its projected stop schedule. Training
labels are action costs calculated from the explicitly synthetic energy/tyre
model, not measured ERS data. Each seed used 65,928 synthetic examples from
27 schedules derived from nine 2026 training events. A validation-only pilot
preceded the final runs; each final checkpoint was selected by event-weighted
simulated race time on three separate validation events. No test results were
used to choose among these three training seeds.

## HPC runs and validation

| Job | Purpose | Training seed | Status | Elapsed |
|---|---|---:|---|---:|
| 206684 | Validation-only pilot and ablation | 42 | Completed | 2:31 |
| 206685 | Final train and evaluation | 23 | Completed | 5:36 |
| 206686 | Final train and evaluation | 11 | Completed | 5:45 |
| 206687 | Final train and evaluation | 42 | Completed | 5:38 |

Each job had four CPUs and a four-hour limit. Combined elapsed allocations were
1.30 CPU-hours; Slurm reported approximately 21 minutes 57 seconds of actual
CPU time across the four jobs. The final snapshot is
`/home/s252161/f1-energy-refine-final-20261124` on the cluster. Tests passed
for the energy simulator and planner, including exhaustive short-horizon
comparisons, and for pairing and provenance guards. The previously fitted
world models and both passing simulator gates were reused only after their
checksums and source dataset checksums were verified.

## Results

Each seed was evaluated on the same 126 race/driver episodes across six 2026
events, paired against the same baseline and noise seeds. The same episodes
were used across training seeds; they are not 378 independent races. Equal
weight is given to each event for the overall time gap. Negative time difference
means the candidate was faster.

| Training seed | Selected epoch | Overall time difference | Las Vegas time difference |
|---|---:|---:|---:|
| 42 | 20 | −0.482 s | −0.476 s |
| 11 | 5 | −0.472 s | −0.476 s |
| 23 | 20 | −0.476 s | −0.476 s |
| **Mean** | | **−0.476 s** | **−0.476 s** |

The candidate was faster in all 126 nominal paired episodes for each seed.
Mean finishing position was 7.02 versus 7.04, and mean stops were identical
at 1.11 because both arms use the same pit planner. Both met the simulated
dry-compound requirement in all episodes. Over the three runs, energy modes
were conserve 4.42%, balanced 87.63%, and push 7.94% of laps. The earlier
policy used conserve on 80.4% of laps in its smaller 40-episode test pool;
the pools differ, so these percentages are descriptive rather than a paired
causal comparison.

Las Vegas contributed 21 paired episodes per seed. Two of those drivers had
fewer than 50 recorded laps; the simulator continues to the race distance even
when an individual driver's recording ends. Restricting analysis to drivers
with recorded laps through the leader's final lap leaves 80 of 126 episodes,
including 19 at Las Vegas. The event-weighted gain across the full-distance
subset remains approximately 0.48 seconds per race; Las Vegas remains about
0.48 seconds faster. This subset excludes lapped finishers as well as retirees.

| Assumed response | Mean candidate time difference, three seeds |
|---|---:|
| Nominal | −0.476 s |
| No additional energy-related tyre effect | −0.581 s |
| Double the assumed tyre effect | −0.372 s |
| Half the assumed energy pace effect | −0.186 s |

The fixed, validation-selected checkpoints were evaluated without retraining
under each alternative. The synthetic controller outperformed balanced energy
on average in these tested settings, but the improvement is small and depends
on the modeled energy flows and tyre effects. The previous experiment exposed
some of these test events before this redesign, so they are not a fresh,
independent holdout. The simulator's prior 2024 ranking gates do not validate
battery counterfactuals or compliance with 2026 power-unit rules. Opponent
trajectories are fixed, and public telemetry provides no measured battery state.
This establishes a simulation result only, not a real-race advantage.

Local checkpoints and reports are in `runs/refine-seed-42`,
`runs/refine-seed-11`, and `runs/refine-seed-23`; the pilot is in
`runs/refine-pilot-hpc`. The aggregate analysis is
`runs/energy-refinement-analysis.json`. Regenerate it from the repository root:

```bash
python scripts/analyze_energy_refinement.py \
  runs/refine-seed-42 runs/refine-seed-11 runs/refine-seed-23 \
  --output runs/energy-refinement-analysis.json
```
