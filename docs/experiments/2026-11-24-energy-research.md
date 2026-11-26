# Battery-policy experiment: 2026-11-24

Status: completed; candidate not promoted.

- HPC job: 206662, `defq`, four CPUs, 12-hour limit (at most 48 allocated CPU-hours).
- Code and dataset snapshot: `/home/s252161/f1-energy-research-20261124` on the cluster.
- Configuration: `configs/training.energy.json`; artifacts: `runs/energy-research-20261124` in that snapshot.
- Data: 125,905 combined lap records, including 24,615 from 21 completed 2026 races.
  Source partitions and checksums are recorded by the pipeline. Energy training uses
  only eligible 2026 events; earlier races support the existing world-model stages.
- Recent policy splits: nine dry training events, three dry validation events, six dry
  test events, including 2026 Las Vegas. The 2024 simulator gate is event-disjoint.
- Preflight: 16 ingestion/energy tests passed on the cluster, and a separate policy
  interface check passed. Dataset preparation and source-checksum verification passed.

The job completed successfully at 09:52 Central on November 24, after 17 minutes
39 seconds. Four CPUs were allocated, approximately 1.18 allocated CPU-hours;
this is not a measurement of actual CPU consumption. Both existing 2024 simulator
gates passed: mean Spearman correlations were 0.824 and 0.823 against a 0.70
threshold. These gates do not validate the synthetic energy or tyre effects.

## Held-out results

The battery candidate trained for 301,056 steps. Its selected checkpoint was at
275,000 steps, chosen using validation reward. The nominal evaluation compared
40 matched race/driver/seed episodes over six test races. The benchmark uses
dynamic programming for pit decisions and balanced energy on every lap. Lower
time and finishing position are better.

| Nominal metric | Battery candidate | Balanced-energy baseline |
|---|---:|---:|
| Mean race time | 5,881.07 s | 5,859.71 s |
| Mean finishing position | 6.85 | 6.53 |
| Mean pit stops | 1.78 | 1.15 |
| Required dry-compound use | 100% | 100% |
| Mean shaped reward | 4.79 | 10.74 |

The candidate was slower by 21.35 seconds per episode, or 21.24 seconds when
the six event means are equally weighted. It was faster in one of 40 paired
episodes. It used conserve on 1,855 of 2,308 simulated laps (80.4%), balanced
on 317 (13.7%), and push on 136 (5.9%). The additional stops and frequent
conserve decisions are consistent with the slower times, but this comparison
does not isolate their individual causal contributions.

| Test race, 2026 | Paired episodes | Candidate minus baseline time |
|---|---:|---:|
| Spain | 7 | +25.50 s |
| Azerbaijan | 7 | +12.14 s |
| Singapore | 7 | +26.31 s |
| United States | 7 | +25.72 s |
| Mexico City | 6 | +28.58 s |
| **Las Vegas** | **6** | **+9.16 s** |

At Las Vegas, mean position was 7.17 for the candidate and 6.83 for the
baseline; mean stops were 1.17 and 1.00. The candidate was faster in one of
the six episodes. These six deterministic samples are not a full field or a
reconstruction of actual finishing positions.

## Sensitivity and interpretation

The same validation-selected policy was evaluated under altered assumptions;
no model was retrained for these scenarios. Event-weighted candidate time
minus baseline was +21.08 s with the assumed extra tyre effect removed,
+21.43 s with it doubled, and +16.13 s with the assumed energy pace effect
halved. Las Vegas differences were +9.09 s, +9.23 s, and +4.06 s respectively.
The baseline remained faster on average in each tested scenario. The small
change from varying tyre effect reflects these selected episodes and the
synthetic model, not a measured real-world tyre response.

The candidate is not promoted: it lost to the benchmark on time, position, and
reward. Only one training seed and 40 deterministically selected episodes were
used; opponents follow fixed recorded trajectories. Results are conditional on
unvalidated energy/tyre coefficients and do not establish real-race performance.
The gate measures historical simulator ranking, not counterfactual battery
accuracy or regulatory compliance. Further investigation should compare more
training seeds and separately ablate the candidate's pit and energy decisions.

The copied outputs are in `runs/energy-research-20261124/energy_policy/`.
Run `python scripts/analyze_energy_results.py` from the repository root to
regenerate `analysis.json` from the saved report and verify episode pairing.

The battery state, energy flow and tyre effects are synthetic assumptions. The job
first fits supporting models and runs both existing simulator gates. If either gate
fails, no policy is trained. If they pass, a separate policy is trained for 300,000
steps; checkpoint selection uses validation events. Evaluation compares the chosen
policy with balanced-energy dynamic programming on the same held-out race/driver
episodes under multiple assumed energy and tyre response scenarios. One training
seed and fixed recorded opponents limit interpretation. This is a sensitivity study,
not evidence of a real-world advantage or regulatory compliance.
