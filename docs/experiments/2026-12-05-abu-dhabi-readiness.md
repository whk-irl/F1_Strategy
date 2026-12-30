# Abu Dhabi policy and race preparation

Target: the next scheduled Grand Prix, Abu Dhabi, December 6, 2026. The
[official Formula 1 timetable](https://www.formula1.com/en/latest/article/formula-1-etihad-airways-abu-dhabi-grand-prix-2026.5mmDojxBdiltjPgeIxAKOq)
specifies 58 laps of Yas Marina. The preparation cutoff is December 5 at
22:18:38 UTC. The local package archives completed practice and qualifying
timing for 22 drivers, with 430/540/305/183 usable laps in FP1/FP2/FP3/qualifying.
The target race's laps and results are not requested.

The final `race-v3` candidate retains the network architecture and training split from
the preceding experiment, with a new evidence gate. It invalidates old timing and
recovery evidence at discontinuities and rejects nonfinite comparisons. It is
trained against the same varied synthetic recovery, pace and tyre assumptions;
the new practice/qualifying summaries are preparation context, not training data.
All energy effects remain assumptions. No real battery response has been validated.

The first gate (`race-v1`) cut high-recovery/no-benefit development loss to
0.012 s but reduced high-recovery gain to 0.468 s, compared with the preceding
candidate's roughly 1.83 s gain. It was retained as an exploratory result.
The initial saturation refinement (`race-v2`) missed the transition from a
partially charged store to a full store. Its jobs 211032–211035 were cancelled
and are not reported as completed training. The correction considers both the
previous and current charge, retaining an existing witness across that transition.

Final HPC snapshot: `/home/s252161/f1-race-policy-v3-20261205`. Job 211036 reruns the
world gates, and jobs 211037–211039 train seeds 11/23/42 after it succeeds. The
same 2023 sprint sessions are used as retrospective regression data, having
already been inspected in November; they are not a fresh independent test.
Abu Dhabi remains outside this training and retrospective evaluation. Job 211041
compares the previous seed-42 checkpoint on the same gated world and episodes.
Queued job 211040 was replaced before execution to correct provenance labels
inherited from the earlier comparison script.

The frontend preparation loader and contextual preview were completed after the
training snapshot was frozen. They do not change the checkpoint's recorded training
source fingerprint. The policy remains an experimental candidate; new race outcomes
are needed for later evaluation and cannot be claimed in advance.

## Completed validation

The three simulator gates passed at mean Spearman correlations 0.8325, 0.8261
and 0.7239. All final training jobs and the paired comparison completed with exit
code zero. Each seed used 536,922 synthetic examples; selected epochs were
1/5/10 for seeds 42/11/23. Checkpoint and training-script hashes were verified
after download. The local UI requires the matching `race-v3` gate version.

There are 72 paired driver episodes from four eligible dry 2023 sprints. The
other two reserved 2023 sprints used wet tyres and remain outside this simulator's
scope. Three seeds share the same races and are not independent race samples.
Across seeds, the event-weighted nominal delta is -0.380 s, high recovery -1.386 s,
and high recovery without pace benefit +0.107 s versus balanced deployment.

The direct seed-42 comparison uses the previous trained checkpoint and its own
gate in the same new world. The balanced episode records match exactly:

| Assumption | Previous vs balanced | New vs balanced | New minus previous |
|---|---:|---:|---:|
| Nominal | -0.300 s | -0.300 s | 0.000 s |
| High recovery | -1.692 s | -1.386 s | +0.306 s |
| High recovery, no pace benefit | +0.188 s | +0.107 s | -0.082 s |
| High recovery, triple tyre effect | -1.023 s | -0.893 s | +0.130 s |

Negative means faster. The no-benefit loss falls by approximately 43%, but the
high-recovery gain is smaller. This is a conservative correctness/readiness
update, not a demonstrated overall performance improvement or a promoted policy.
Both policies and the balanced reference make zero pit stops in these sprint
episodes. The new gate makes 38 exploratory pushes (previously 72) in the
high-recovery scenarios, consistent with its stricter evidence requirements.

Sixty-seven focused tests passed, covering policy transitions, invalid evidence,
race context, preparation provenance and checkpoint loading. Browser checks used
the actual downloaded checkpoint: the 58-lap Abu Dhabi scenario works, an assumed
lap-28 stop is respected, the selected replay switches to 36 remaining laps,
and changing context/assumptions expires the prior result. The prepared preview
also remains accessible while the live feed is waiting. The website runs locally;
the generated snapshot and checkpoint are required separately in other deployments.

Detailed generated reports are `runs/race-policy-v3-analysis.json` and
`runs/race-policy-v3-comparison.json`. These are retrospective synthetic results,
not measured battery effects or a prediction of the Abu Dhabi result.
