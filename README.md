---
title: Pitwall AI
emoji: 🏎️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
license: mit
---

# Pitwall AI

Watch a race unfold, explore pit strategy, and reproduce the model training behind it.
Pitwall combines an animated Formula 1 race center with a historical race simulator
and an end-to-end machine-learning pipeline.

[![CI](https://github.com/whk-irl/F1_Strategy/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/whk-irl/F1_Strategy/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](pyproject.toml)

**[Open the live demo](https://f1strategy-forza.streamlit.app/)** ·
[Training results](docs/model-cards/2026-10-16-pit-time-retraining.md) ·
[Race Center guide](docs/guides/race-center.md)

![Race Center: circuit positions, classification, telemetry and strategy panels](docs/assets/race-center.png)

## Explore the race

**Race Center** opens with a recorded race. Cars follow actual OpenF1 position
samples around a recorded circuit trace, with smooth interpolation between samples.

- **Track position:** follow any driver, toggle labels, and switch between full-circuit
  and selected-car views.
- **Race panels:** classification and gaps, tyre compounds and stint history, speed,
  gear, throttle, brake, completed-lap sectors, weather, and race-control messages.
- **Pit window:** measured-history pit-lane time, estimated race-time loss, projected
  rejoin position from current gaps, and an undercut watch for nearby rivals.
- **Playback:** pause, seek, restart, and replay at 1×–60×. Timing follows the replay cursor.
- **Strategy Lab:** compare the baked model experiments and read the latest published
  pretraining and fine-tuning results.
- **Battery strategy:** run a hypothetical battery-policy comparison inside Driver
  Focus for the selected race's remaining laps or the prepared next Grand Prix.
  Set recovery, starting charge, pace, tyre and next-stop assumptions. These
  values are simulated; the race feed does not provide measured battery energy.

Historical replay is free, with OpenF1 coverage from 2023 onwards. The first load of
a race downloads and caches its GPS and telemetry, which can take a minute or more.
Positions are approximate; missing or stale data stays unavailable.

The **Live** tab checks the current session, refreshes every 15 seconds and uses a
20-second playback buffer. It shows a waiting screen between sessions. Current live
data requires an [OpenF1 subscription](https://openf1.org/docs/) and server credentials;
the public replay needs neither. See [connection setup](docs/guides/race-center.md#live-sessions).

## Latest training result

The October 16 run used **120,935 lap records across 109 events**, including 17
completed 2026 races acquired through OpenF1. A separate pit-time model fitted
1,815 routine measured stops from earlier races. The policy lifecycle covers
supporting-model pretraining and adaptation, simulator validation, behavioral cloning,
four-frame PPO pretraining, and recent-event fine-tuning.

| Held-out policy | Mean position | Mean race time (s) | Mean pit stops |
|---|---:|---:|---:|
| Source PPO | 8.575 | 5983.33 | 1.60 |
| Fine-tuned PPO | 8.550 | 5986.12 | 1.82 |
| Dynamic-programming benchmark | **8.400** | **5972.31** | 1.00 |

**The new PPO candidate is not promoted.** It trailed dynamic programming by
13.73 seconds on the held-out event-weighted comparison. Evaluation used 40 paired
episodes across three eligible events and one training seed. Both simulator gates
passed the required Spearman rho ≥ 0.7 (0.828 and 0.821). The independent measured
pit-time model is available to Race Center regardless of policy promotion.

Read the [model card](docs/model-cards/2026-10-16-pit-time-retraining.md) for splits, uncertainty,
supporting-model metrics and limitations, and the [algorithm decision](docs/decisions/0005-staged-policy-training.md)
for the research behind the method. The race-center strategy desk is a labelled
nominal dry-race DP reference, separate from the calibrated evaluation benchmark.

## Run locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/whk-irl/F1_Strategy.git
cd F1_Strategy
uv sync --python 3.11 --extra dev
uv run streamlit run services/frontend/app.py
```

Open `http://localhost:8501`. Race Center fetches historical data on first use.
Strategy Lab includes baked models and 2022–2025 lap data, so training is optional
for exploring those experiments. The published model card and chart also ship with
the app; full checkpoints and MLflow runs remain local generated artifacts.

The battery simulation looks for the research checkpoint and its training summary under
`runs/race-policy-v3-seed-42`. Set `PITWALL_BATTERY_RUN` to another
compatible `race-v3` run directory if needed. The checkpoint and summary must stay together;
the app verifies their checksum and uses the summary's battery-gate settings. Generated
model artifacts are not included in the repository, so the panel shows an unavailable
message until they are supplied. The battery policy is experimental and not promoted.
See the [Abu Dhabi readiness report](docs/experiments/2026-12-05-abu-dhabi-readiness.md)
and [preceding battery experiment](docs/experiments/2026-11-25-monitor-2023-sprints.md)
for validation and limitations.

The [next-race guide](docs/guides/next-race.md) describes how to create an as-of
practice/qualifying snapshot before a Grand Prix and validate the experimental
policy. Race Center loads the checked snapshot from `runs/next-race` (override
with `PITWALL_NEXT_RACE`). It does not fetch the target race's outcomes during preparation.

For live access, set `OPENF1_TOKEN` on the server, or `OPENF1_USERNAME` and
`OPENF1_PASSWORD` for automatic token renewal. `.env.example` lists optional settings.
Keep credentials in environment variables or the hosting provider's secret store.

## Retrain end to end

```bash
uv run python -m services.ingestion.acquire --years 2026 --provider auto
uv run python scripts/acquire_pit_history.py --years 2023,2024,2025,2026
uv run python -m ml.pipelines.pit_time
uv run python -m ml.pipelines.train --config configs/training.pit-time.json
```

```mermaid
flowchart LR
    A[FastF1 / OpenF1] --> B[Bronze → Silver → Gold]
    A --> P[Measured pit timing → venue forecast]
    B --> C[World-model pretraining and adaptation]
    C --> D[Simulator fidelity gates]
    P --> D
    D --> E[Behavioral pretraining]
    E --> F[History-aware PPO]
    F --> G[Recent-event fine-tuning]
    G --> H[Held-out evaluation against DP]
    H --> I[Versioned artifacts and MLflow report]
```

Acquisition is resumable and records source checksums. Features are rebuilt causally;
event splits are chronological, with validation for checkpoint selection and separate
final test events. Policy learning starts only after both simulator gates pass.

For recent battery-energy research, see the [energy data and policy plan](docs/decisions/0007-battery-energy-research.md).
Public OpenF1 car data does not provide battery charge or deployment. The optional
measured-energy join preserves missing values and does not fabricate these fields;
an experimental simulator supports assumed battery decisions, but deployed
policies do not yet model them.
The [battery-policy refinement experiment](docs/experiments/2026-11-24-energy-refinement.md)
compares a learned energy controller with the balanced-energy baseline across
three training seeds; its simulated gains rely on unvalidated energy assumptions.
To add the 2026 Las Vegas race, acquire 2026 round 21 with the command below (the
regular `--years 2026` acquisition also includes it):

```bash
uv run python -m services.ingestion.acquire --years 2026 --rounds 21 --provider openf1
```

The local profile budgets 200,000 PPO source steps and 100,000 fine-tuning steps.
It writes checkpoints, normalization statistics, split membership, metrics and
provenance under `runs/`. Use `--resume` to verify completed stages of an unchanged
run. Choose a new `output_dir` after changing source, data or configuration; the
saved October 16 run is tied to the source fingerprint in its report.

See the [training guide](docs/guides/staged-training.md) for configuration, artifacts
and inference. The 96-input staged candidate has a dedicated loader and does not
overwrite the legacy 21-input models.

## Validation and scope

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy services/ ml/
uv run pytest
```

The October 16 update passed **167 tests with 89.14% configured coverage**, plus Ruff
and mypy checks. Replay controls and desktop/mobile layouts were checked in the
browser. Authenticated active-session timing still requires verification during a race.

This is an independent research project. Opponents follow recorded trajectories;
they do not react to the policy. The trained candidate covers dry races without red
flags and does not model tyre inventory. Results do not establish real-race superiority.

The repository also contains cloud-agnostic storage, serving and infrastructure
scaffolding. [Deployment instructions](docs/guides/deployment.md) describe the existing
Streamlit Community Cloud app. See [architecture](docs/architecture.md) and
[scope](docs/scope.md) for the wider project.

## License

The project declares the [MIT license](pyproject.toml). Race data is supplied by [FastF1](https://docs.fastf1.dev/) and
[OpenF1](https://openf1.org/). This project is unofficial and is not affiliated with
Formula 1, the FIA, or any team.
