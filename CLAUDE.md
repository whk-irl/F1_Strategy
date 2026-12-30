# CLAUDE.md

This file gives Claude Code the context it needs to work effectively on this repo. Read it first; refer back to it when scope or conventions are unclear.

## What this project is

Pitwall AI is an open-source F1 race strategy engine. Given live race state, it recommends:
- When to pit
- Which tire compound (soft / medium / hard)
- How to react to safety cars / VSCs

The architecture combines a learned race simulator (Gym environment) with a reinforcement-learning policy (PPO), trained on historical F1 data from FastF1 (2018+).

This is a portfolio / research project. The model experiments simulate decisions
over recorded race state. The user-authorized Race Center (ADR 0006) additionally
shows recorded-position replay and delayed OpenF1 live timing; it is not an official
race operations system. The original model explorer remains in Strategy Lab.

## Target audience for the codebase

- Hiring managers and engineers reviewing this as a portfolio piece for ML / MLOps / Data Engineering / Applied ML roles.
- Open-source contributors who want to extend it.

This means: code quality, documentation, ADRs, and tests matter as much as the ML results. Don't take shortcuts that look amateurish (commented-out code, missing type hints, undocumented magic numbers, untested critical paths).

## Tech stack (locked decisions — see `docs/decisions/` for rationale)

| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| Package manager | uv (preferred) or poetry |
| Data source | FastF1 (primary), Ergast historical CSVs (backup) |
| Storage | Parquet on MinIO (dev) / S3-compatible (prod) |
| Orchestration | Prefect (dev), Argo Workflows (prod K8s) |
| Feature store | Feast |
| Experiment tracking | MLflow (also model registry) |
| Tabular ML | LightGBM |
| Deep learning / RL | PyTorch + Stable-Baselines3 |
| Serving | BentoML (v1) → KServe (v2) |
| API framework | FastAPI |
| Frontend | Streamlit (v1), Next.js (v2) |
| Container orchestration | Kubernetes (kind locally, EKS/AKS in prod) |
| IaC | Terraform |
| Deployment | Helm + Argo CD (GitOps) |
| CI/CD | GitHub Actions |
| Observability | Prometheus, Grafana, Loki, Evidently |
| Data quality | pandera (preferred) or Great Expectations |

**Cloud-agnostic is non-negotiable.** Don't introduce AWS-only or Azure-only dependencies in the application layer. Cloud-specific code lives in `infra/terraform/aws/` and `infra/terraform/azure/` only.

## Repository layout

```
pitwall-ai/
├── docs/                       # architecture, scope, ADRs, model cards
├── infra/
│   ├── terraform/              # cloud-agnostic cluster module + AWS/Azure backends
│   └── helm/                   # one chart per service + a 'platform' chart for shared infra
├── services/
│   ├── ingestion/              # FastF1 → bronze/silver/gold Parquet
│   ├── api/                    # BentoML / FastAPI inference service
│   ├── simulator/              # Gym env + parallel rollout workers
│   └── frontend/               # Streamlit demo app
├── ml/
│   ├── features/               # Feast feature definitions + transforms
│   ├── models/                 # one folder per model: tire_degradation, safety_car, strategy_policy
│   ├── pipelines/              # Argo / Kubeflow training pipelines
│   └── notebooks/              # exploration only — NOT the source of truth
└── tests/
    ├── unit/
    ├── integration/
    └── data_quality/           # pandera schemas, contract tests
```

## Conventions

### Code style
- Format: `ruff format` (Black-compatible). Lint: `ruff check`. Types: `mypy --strict` on `services/` and `ml/`.
- CI runs the tool versions pinned in `uv.lock` (`uv sync --all-extras`), which include `pandas-stubs`. Check with those versions: another environment can pass where CI fails.
- All public functions get type hints and a docstring (Google style).
- Pydantic v2 for all config and API schemas. No raw dicts crossing module boundaries.
- No comments explaining *what* the code does — only *why*, when non-obvious.

### Testing
- `pytest` for everything. `pytest-cov` enforces ≥80% coverage on `services/` and `ml/`.
- Fixtures for race data live in `tests/fixtures/` as small Parquet files (a few laps from one race).
- Data quality tests live in `tests/data_quality/` and run as part of CI.
- Integration tests assume MinIO + MLflow are up via `docker-compose`.

### Notebooks
- Notebooks are for exploration only. **The source of truth is always code in `ml/` or `services/`.**
- Strip outputs before commit (`nbstripout` is in pre-commit hooks).
- If a notebook produces something useful, port the logic into a module before relying on it.

### Git
- Conventional Commits: `feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `ci:`, `perf:`.
- One logical change per commit. Squash-merge PRs.
- Branch naming: `<type>/<short-description>` e.g. `feat/tire-degradation-model`.

### Architecture decisions
- Any non-trivial technical decision (new dependency, deployment change, schema migration) gets an ADR in `docs/decisions/`.
- ADR template is in `docs/decisions/0001-cloud-agnostic-mlops.md`. Number sequentially.

## How data flows

```
FastF1 API
    │
    ▼  (services/ingestion)
Bronze (raw FastF1 dump, Parquet)
    │
    ▼  (cleaning, schema enforcement via pandera)
Silver (per-lap canonical records)
    │
    ▼  (feature engineering)
Gold (ML-ready feature tables, registered in Feast)
    │
    ├──► Tire degradation model (LightGBM)
    ├──► Safety-car probability model (LightGBM)
    └──► Baseline pace model (LightGBM)
              │
              ▼
        Race Simulator (Gym env)
              │
              ▼
        PPO Strategy Policy
              │
              ▼
        BentoML serving → FastAPI → Streamlit frontend
```

**Critical guardrail:** the simulator must achieve Spearman ρ ≥ 0.7 on held-out 2024 race outcomes (with real driver actions replayed) **before** any RL training begins. If validation fails, fix the simulator — never train RL against a broken environment.

## What NOT to do

- ❌ Don't add an LLM agent layer for "natural-language strategy queries." It dilutes the project's story.
- ❌ Don't introduce SageMaker, Vertex AI, or Azure ML SDK calls. Cloud-agnostic means cloud-agnostic.
- ❌ Don't commit raw race data, FastF1 cache, or model artifacts. See `.gitignore`.
- ❌ Don't commit `.tfstate`, `.tfvars`, or kubeconfigs. Ever.
- ❌ Don't write code in notebooks that doesn't have a module equivalent.
- ❌ Don't bypass pandera schemas at silver/gold layer boundaries.
- ❌ Don't add multi-car (team) strategy in v1 — it's an explicit non-goal in `scope.md`.

## Current phase

The full local lifecycle is `services.ingestion.acquire` followed by
`ml.pipelines.train --config configs/training.local.json`. See ADR 0005 and the staged
training guide. The candidate uses behavioral cloning, four-frame PPO pretraining,
and newer-event fine-tuning. Three compound-use flags augment each 21-value frame.
Keep the 96-value candidate separate from legacy baked models. Both simulator gates
must pass before RL. `weather_scope: "all"` adds wet and mixed races to the gates
(ADR 0008). Wet pit actions only replay recorded stops: no crossover cost is modelled,
so never train a compound-choosing policy with them. The crossover model proposed in
ADR 0009 (`services/simulator/class_pace.py`) failed its held-out check and is not
wired into any environment. It and `ml/pipelines/class_pace_validation.py` stay frozen
at the checksums recorded with that check and are exempt from the type check in
`pyproject.toml`: do not edit them. The OpenF1 decoder was repaired in December 2026 (ADR
0010: track status, in-laps and tyre stints; ADR 0011: accurate laps by FastF1's rule,
never the opening lap; ADR 0012: yellow flags in single sectors, coded as FastF1's
yellow status) and the repaired season is `data/lake_2026_full_v5`. Decoded from
OpenF1, 34 races of 2023 and 2025 match FastF1's status on 99.4% of laps
(`docs/experiments/2026-12-29-track-status-against-fastf1.md`). Three cases are still
decoded differently from FastF1: a slippery-surface flag that replaces a sector's
yellow, a restart behind the safety car after a red flag, and a car's last lap into
the pit lane.
`data/lake`, the four older full-season lakes and the sprint hold-outs
(`data/sprint_lake`, `data/holdout_*_sprints`) keep older decodings. Never rebuild
them in place: frozen worlds and results are verified against their checksums.
A copy of a race lake is rebuilt offline with
`python -m services.ingestion.openf1_archive --root <copy>`; sprint lakes go through
`services.ingestion.acquire_sprints`. On the repaired lake all three simulator gates
pass (December 29, 2026): the 2026 development gate scores 0.746 in the dry scope and
0.702 in all weather, and the all-weather margin is not robust. The gated worlds are
`runs/race-policy-v4d-snapshot` and `runs/race-policy-v4dw-snapshot`. Three race-v4d
seeds of the battery controller were trained there in validation-only mode and show
no improvement on race-v3: the race gate authorizes every push, the network only
chooses when to save, and at nominal recovery every network is slower than the gate
alone. The teacher that labels the training examples planned pushes the gate never
executes. `--teacher gate-aware` (ADR 0013) plans what the gate executes and labels
a save only where it is strictly better. Its world is
`runs/race-policy-v4e-snapshot`, with the same gate scores, and its three seeds
equal the gate alone in every development episode: the network no longer costs time
and adds nothing there. The gain shown is the gate's final-lap push. No held-out
test was run and Race Center keeps race-v3.
Build, verify and train on a world under one operating system: its code fingerprint
hashes OS-specific paths. A change under `ml/` or `services/` needs a new snapshot
and world before a policy is trained. The race-v3 evaluation, race-v4c and the
crossover checks still predate the repair, so write the prediction and rerun each
once on the repaired lake before relying on it. Never select checkpoints on test
events or fit normalization on validation/test data. Generated data and weights stay
under ignored data/runs paths.

Race Center is the default frontend workspace. Keep its model imports lazy. Actual
OpenF1 coordinates drive the map; never substitute invented car motion or telemetry.
Keep API credentials server-side, distinguish replay/live/stale states, and preserve
as-of timing semantics. See ADR 0006 and `docs/guides/race-center.md`.

## When making changes, prefer

1. Small, reviewable PRs over large omnibus changes.
2. Adding a test before the fix when reproducing a bug.
3. Updating `CLAUDE.md` when a convention or decision changes — this file should stay current.
4. Writing an ADR for any decision that future-you (or a reviewer) might question.
