# Battery follow-up monitoring and 2023 sprint holdout

The 2023 sprint sessions at Baku, Spielberg, Spa, Lusail, Austin and São Paulo
are reserved as a counterfactual test of the 2026 battery model. Their entire
weekends are excluded from the newly trained world models, policy fit and gates.
The existing 2024–2026 sprint holdouts remain excluded. The sprint laps and
classification files are not read until after a checkpoint has been selected
on the previously inspected 2026 development Grands Prix. Classification files
are archived with checksums; their winner's completed-lap counts are used to
remove post-finish records before the first evaluation.

The experiment compares a balanced deployment reference on identical simulated
races under nominal, recovery, pace and tyre-response assumptions. These are
assumptions, not measured battery energy or verified 2026 regulatory compliance.
Earlier policies had access to 2023 Grand Prix weekends during training, so a
comparison against them would not be an equivalently isolated holdout test.
The monitor threshold was also chosen using an earlier checkpoint trained with
some of those 2023 Grand Prix weekends. Thus the sprint outcomes were uninspected,
and the new fit excluded the weekends, but threshold selection was not fully
independent of all information from those weekends.

The monitor threshold was selected on previously inspected development races,
not the reserved 2023 sprints. These development comparisons are exploratory
and cannot establish generalization.

The selected minimum follow-up gain is 0.06 seconds rather than 0.05 seconds.
The experiment passed `ENERGY_MONITOR_THRESHOLD=0.06` and
`ENERGY_RISK_BUDGET=3.6` to the batch job; its defaults differ, so both values
must be supplied when reproducing this run.
On the same development races with the previous fixed checkpoint, the modeled
high-recovery / zero-pace loss fell from 0.1694 to 0.1598 seconds relative to
balanced deployment. Nominal, high-recovery and high-tyre deltas remained
unchanged in that comparison. More aggressive thresholds reduced high-recovery
gains. This setting was frozen before opening the 2023 sprint outcomes.

The new world passed the three simulator gates: mean Spearman correlations
0.8325 and 0.8261 on the 2024 legacy and policy environments, and 0.7239 on
the qualifying-initialized 2026 development set. Individual event correlations
vary substantially; passing the mean gates is not proof of lap-time accuracy.
The immutable HPC training snapshot is
`/home/s252161/f1-energy-2023-v1-20261125`; the frontend was updated after that
snapshot and is therefore not part of its recorded source fingerprint.

Three training seeds each generated 536,922 synthetic examples and were evaluated
on 72 paired driver episodes from four eligible dry 2023 sprints. Spielberg and Spa
used wet tyres and were excluded by the dry simulator. Race time differences below
are event-weighted, in seconds versus the balanced mode (negative is faster):

| Assumption | Mean across seeds | Range across seeds |
|---|---:|---:|
| Nominal | -0.380 | -0.420 to -0.300 |
| High recovery | -1.692 | -1.692 to -1.692 |
| High recovery, no pace benefit | +0.188 | +0.188 to +0.188 |
| High recovery, triple tyre effect | -1.023 | -1.023 to -1.023 |
| No pace benefit | +0.012 | +0.012 to +0.012 |
| Low recovery | -0.024 | -0.064 to +0.056 |

These seeds share the same races and simulator and are not independent race
samples. The four nominal event deltas for seed 42 were -0.372 s (Baku),
+0.108 s (Lusail), -0.468 s (Austin), and -0.468 s (São Paulo). All compared
episodes had zero stops for both policies. In the high-recovery/no-benefit case,
the first seed made 72 exploratory pushes and the follow-up monitor stopped 29
subsequent runs; the policy still lost time to the balanced baseline. Results
are sensitive to the assumed energy and tyre response, and do not establish a
real-world advantage. None of these 2023 races is Las Vegas; prior Las Vegas
evaluations remain development results rather than part of this fresh test.

After the test, a fixed-policy ablation compared the old 0.05 threshold with
the selected 0.06 threshold on the same 72 seed-42 episodes and the same
balanced baseline. Nominal and high-tyre deltas were unchanged. In the
high-recovery/no-benefit scenario, the loss fell from +0.1916 to +0.1885 s;
in the high-recovery scenario, the gain fell from -1.7203 to -1.6924 s.
The stricter monitor therefore did not fully meet the requirement to retain the
high-recovery gain on these races. Only one and two paired episodes respectively
changed in those two scenarios. This ablation was diagnostic, performed after
selection, and was not used to choose another setting.

Job 207119 evaluated the previous seed-42 checkpoint with its original gate
settings on exactly the same 72 driver episodes in the new world. Compared
with balanced deployment, previous/new deltas were -0.300/-0.300 s nominal,
-1.720/-1.692 s high recovery, +0.192/+0.188 s high recovery without pace
benefit, and -1.023/-1.023 s under high recovery and triple tyre effect.
The old model had been trained with some 2023 Grand Prix weekends, so this
comparison is useful for measuring the modeled differences but is not an
equally isolated holdout test of both models. The results do not establish a
real-world battery advantage.
