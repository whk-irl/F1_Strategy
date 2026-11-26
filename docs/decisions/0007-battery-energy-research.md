# 0007: Battery data and policy research

Status: experimental, assumption-driven research; not a production policy.

## Evidence and scope

Hybrid energy recovery has been part of Formula 1 since before 2026. The 2026
power-unit rules substantially changed electrical power and energy management;
the new and previous eras must not be assumed interchangeable. The
[FIA regulations index](https://www.fia.com/regulation/category/2182) should be
consulted for the actual version in force for each event. The
[OpenF1 car-data contract](https://openf1.org/docs/#car-data) lists speed,
throttle, brake and other signals, but not energy-store charge or energy flow.
Those public signals cannot establish battery state, deployment or tyre wear.

The existing gold data and pit-only policies remain unchanged. A separate
measured energy sidecar can be joined through `ml.pipelines.energy_data` for
2023 onward. Keys are year, round, session, driver number and lap number.
Charge is a fraction measured no later than the start of that lap; deployment
and recovery are nonnegative MJ totals for the completed lap. Null means
unknown. Before using any supplied data, independently verify source, units,
timing, permissions, completeness and whether the reported flows are measured
at the store or motor. The join checks numeric and key contracts but does not
authenticate a source or verify measurement time. Current-lap flow totals are
shifted to the next consecutive lap; gaps stay missing. Never treat public
speed, throttle or brake as measured energy or state of charge.

## Plan and iterate

1. Acquire recent races with checksums and retain the chronological event split.
   Keep Las Vegas identifiable by event rather than a fixed round number.
2. Inventory measured energy availability by event, driver and lap; reject
   duplicate keys, impossible values, missing provenance and future information.
   Record coverage and compare missingness across teams and events.
3. Design an energy-and-tyre simulator with explicit parameters, conservation,
   uncertainties and separate 2026 regulations. Calibrate on measured training
   events and assess unseen events and response to controlled interventions.
   Lap timing alone cannot identify the effect of energy decisions on tyre wear.
4. Before reinforcement learning, require the existing race-outcome gates.
   Sweep assumed model
   parameters and report performance against battery-neutral and simple energy
   baselines on paired held-out events, including Las Vegas. Keep test events
   out of model fitting and checkpoint selection. An observational race replay
   alone cannot validate counterfactual battery actions.
5. Only after the gates pass, train a separate versioned experimental policy
   and compare across multiple seeds. Save config, source checksums, software
   versions, job identifiers, cost, splits, metrics and artifacts. Do not replace
   the existing deployed policy without a separate evaluation and promotion.

An assumption-driven simulator may support sensitivity experiments, but its
outputs and any policy learned from it must be labelled synthetic, and its
results cannot establish real-world performance. The present repository has
neither measured energy flows nor a validated energy/tyre response model. The
existing simulator gate checks race rankings, not battery counterfactuals, so
passing it would not remove this limitation. The research environment uses
explicit lap-level energy and tyre assumptions; they are not a regulation model.
The balanced mode reproduces the existing simulator, while conserve and push
alter pace and simulated tyre loss. Only 2026 events train the energy policy;
earlier seasons support the existing world models and independent gate.

## Recent race pace and opponent reconstruction

For the 2026 sprint experiment, initialize driver pace from a training-fitted
combination of qualifying pace and up to three strictly earlier clean race-pace
summaries. Exclude all sprint weekends from the history and use no current or
future race pace for initialization. Earlier non-sprint development races may
be used as history for a later session; this is a retrospective as-of replay,
not an independent evaluation of those development races. Opponent gaps use
recorded trajectories with missing intermediate lap times estimated from the
field median. This makes gap calculations less sensitive to missing records,
but remains conditional on recorded race events and is not a generative
opponent model. Report the held-out sprint results, the iteratively inspected
development gate, and the assumed energy sensitivities separately.

## Causal conserve-mode experiment

The follow-up controller can condition on the previous completed lap's flag
state and synthetic recovery observation. It must not consume future flag
states, latent scenario settings, or unverified real-world energy values. A
training-only stochastic flag model and varied assumed recovery, pace, and tyre
effects produce scenario-regret teaching labels. Retain the balanced and prior
controller as paired comparisons and report failure scenarios. The earlier
sprint outcomes have already been examined and must no longer be described as
fresh independent tests; see the 25 November experiment report.

## Adaptive recovery probe and later holdout

The next research policy may use a single exploratory deployment after high
synthetic recovery, and can test the result against the same opponents' laps
completed by the simulated decision time. This is a heuristic, not proof that
the pace effect can be identified in a live race. Freeze probe settings using
development races and report both false-positive costs and tyre sensitivity.
The fresh 2025 sprint experiment removes those weekends from the new supporting
model fit and applies the 2026 power-unit assumptions counterfactually; it is
not a chronological as-of-2025 forecast or a validation of 2025 regulations.
Record previous indirect exposure and any known public outcomes separately from
the withheld lap-level episodes.

## Bounded follow-up and official race distance

The next experimental controller may reserve an assumed upper bound on
energy-related tyre cost, verify successive pushes using completed opponent
laps, and use stored energy near the finish. The bound applies only to the
specified synthetic assumptions and is not a real tyre-wear guarantee. Fresh
2024 sprint sessions are evaluated counterfactually with 2026 power-unit
assumptions; their weekends are excluded from the new fit and gate, although
the associated Grands Prix were used in earlier simulator gates. Race length
must be checked against official classification: an archive cooldown lap must
not be interpreted as a race lap. Preserve original reports and document any
post-hoc distance correction without reselecting checkpoints.
