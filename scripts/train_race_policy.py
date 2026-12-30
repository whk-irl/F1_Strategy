"""Train the race-context battery candidate on previously gated data."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path, PureWindowsPath
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from ml.models.strategy_policy.robust_battery import fit_status_transitions
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace, load_sprints, sprint_manifest
from ml.pipelines.energy_fresh_policy import profile_from_record, verify_world
from ml.pipelines.energy_fresh_world import development_races
from ml.pipelines.energy_refinement import event_weighted_delta
from ml.pipelines.energy_robust_policy import RobustEnergyController, evaluate, examples
from ml.pipelines.train import code_fingerprint
from ml.pipelines.world_models import BoosterPredictor
from scripts.holdout_2023_distances import apply_distances, verified_lengths
from services.ingestion.acquire import file_sha256, write_json
from torch.utils.data import DataLoader, TensorDataset

LOGGER = logging.getLogger(__name__)
HOLDOUT = Path("data/holdout_2023_sprints")
HOLDOUT_PACE = Path("data/holdout_2023_pace")


def session_events(manifest: dict[str, Any]) -> set[tuple[int, int]]:
    """Return event identities without opening race-result partitions."""
    return {(int(key.split("/")[0]), int(key.split("/")[1])) for key in manifest["sessions"]}


def recorded_holdout_manifests(world: dict[str, Any]) -> dict[str, str]:
    """Return the hold-out manifest checksums a gated world recorded, by POSIX path.

    A world built on Windows records these paths with backslashes, so its record
    is compared after both spellings are reduced to one.

    Args:
        world: The gated world's manifest.

    Returns:
        Manifest checksums keyed by hold-out directory, with forward slashes.

    Raises:
        ValueError: If one hold-out directory is listed twice.
    """
    items = world["additional_sprint_manifests"]
    recorded = {PureWindowsPath(item["path"]).as_posix(): item["sha256"] for item in items}
    if len(recorded) != len(items):
        raise ValueError("A hold-out manifest is listed twice in the gated world")
    return recorded


def main() -> None:
    """Fit the model, select on development events, then score reserved sprints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--probe-window", type=int, default=12)
    parser.add_argument("--pace-threshold", type=float, default=0.30)
    parser.add_argument("--risk-budget", type=float, default=0.60)
    parser.add_argument("--monitor-threshold", type=float, default=0.05)
    parser.add_argument(
        "--teacher",
        choices=("unrestricted", "gate-aware"),
        default="unrestricted",
        help="gate-aware plans only the pushes the race gate grants (ADR 0013)",
    )
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.probe_window < 4 or not 0.0 <= args.pace_threshold <= 2.0 or args.risk_budget < 0:
        raise ValueError("Invalid probe window or pace threshold")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = TrainingConfig.load(args.config)
    data, provenance = load_dataset(config)
    world = verify_world(args.world, provenance, config)
    old_holdout = sprint_manifest(Path("data/sprint_lake"))
    prior_holdout = sprint_manifest(Path("data/holdout_2025_sprints"))
    prior_2024 = sprint_manifest(Path("data/holdout_2024_sprints"))
    new_holdout = sprint_manifest(HOLDOUT)
    expected_2023 = {(2023, rnd) for rnd in (4, 9, 12, 17, 18, 20)}
    if session_events(new_holdout) != expected_2023:
        raise ValueError("Fresh 2023 sprint weekends differ from the reserved set")
    excluded = (
        session_events(old_holdout)
        | session_events(prior_holdout)
        | session_events(prior_2024)
        | expected_2023
    )
    if excluded != set(map(tuple, world["excluded_weekends"])):
        raise ValueError("Gated world did not exclude exactly the required weekends")
    expected_manifests = {
        "data/holdout_2025_sprints": file_sha256(Path("data/holdout_2025_sprints/manifest.json")),
        "data/holdout_2024_sprints": file_sha256(Path("data/holdout_2024_sprints/manifest.json")),
        "data/holdout_2023_sprints": file_sha256(HOLDOUT / "manifest.json"),
    }
    if recorded_holdout_manifests(world) != expected_manifests:
        raise ValueError("Fresh holdout manifests differ from the gated world")
    if code_fingerprint() != world["code_sha256"]:
        raise ValueError("World-model source differs from the gated snapshot")
    splits = split_events(data, config)
    for name, frame in splits.items():
        keep = [
            (int(y), int(r)) not in excluded
            for y, r in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
    if split_manifest(splits) != json.loads((args.world / "splits.json").read_text()):
        raise ValueError("Current splits differ from the gated training data")
    calibration = json.loads((args.world / "calibration.json").read_text())
    if calibration["practice_pace_model"] is not None:
        raise ValueError("Expected the gated qualifying and prior-race pace model")
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    development = development_races(splits)
    history_data = pd.concat(
        [
            splits["pretrain"],
            splits["pretrain_val"],
            splits["finetune"],
            splits["gate"],
            development,
        ],
        ignore_index=True,
    )
    pace_options = {"history": history_data, "form_model": calibration["prior_race_pace_model"]}
    slope = calibration["qualifying_to_race_pace_slope"]
    source = splits["finetune"][splits["finetune"].year.eq(2026)]
    training = attach_pace(source, pace, slope, **pace_options)
    validation = attach_pace(development, pace, slope, **pace_options)
    transitions = fit_status_transitions(source)
    profile = profile_from_record(calibration)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit_model = json.loads((args.world / "pit_model.json").read_text())
    gate_options = {
        "max_stint_laps_to_probe": args.probe_window,
        "required_pace_gain_s": args.pace_threshold,
        "tyre_risk_budget_s": args.risk_budget,
        "monitor_min_gain_s": args.monitor_threshold,
        "max_extra_deployment_mj": profile.requests_mj[2] - profile.requests_mj[1],
    }
    inputs, costs, metadata = examples(
        training,
        tire,
        sc,
        rates,
        profile,
        pit_model,
        transitions,
        # The gate releases the store on the final lap from this charge.
        gate_release_mj=(
            gate_options["max_extra_deployment_mj"] if args.teacher == "gate-aware" else None
        ),
    )
    LOGGER.info("Generated %d synthetic examples from %s", len(inputs), metadata)
    loader = DataLoader(
        TensorDataset(inputs, costs),
        batch_size=2048,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = RobustEnergyController()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    validation_profiles = {
        "nominal": profile,
        "high_recovery": replace(profile, recovery_mj=profile.recovery_mj * 1.5),
        "zero_pace": replace(profile, pace_s_per_mj=0.0),
        "high_recovery_zero_pace": replace(
            profile, recovery_mj=profile.recovery_mj * 1.5, pace_s_per_mj=0.0
        ),
        "high_recovery_high_tyre": replace(
            profile,
            recovery_mj=profile.recovery_mj * 1.5,
            excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3,
        ),
        "low_recovery": replace(profile, recovery_mj=profile.recovery_mj / 2),
    }
    baseline = {
        name: evaluate(
            None,
            "balanced",
            validation,
            tire,
            sc,
            config,
            setting,
            rates,
            pit_model,
            sprint=False,
            max_per_event=3,
        )
        for name, setting in validation_profiles.items()
    }
    best = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch, values in loader:
            labels = torch.softmax(-(values - values.min(dim=1, keepdim=True).values) / 0.03, dim=1)
            loss = -(labels * torch.log_softmax(model(batch), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            deltas = {}
            for name, setting in validation_profiles.items():
                result = evaluate(
                    model,
                    "race_bounded",
                    validation,
                    tire,
                    sc,
                    config,
                    setting,
                    rates,
                    pit_model,
                    sprint=False,
                    max_per_event=3,
                    gate_options=gate_options,
                )
                deltas[name] = event_weighted_delta(result, baseline[name])
            # Bound the influence of large wins and explicitly favor a smaller worst loss.
            score = float(
                max(0.0, max(deltas.values()))
                + 0.25 * np.mean(np.clip(list(deltas.values()), -2.0, 1.0))
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": loss_sum / len(inputs),
                    "deltas": deltas,
                    "score": score,
                }
            )
            LOGGER.info("Epoch %d score %.4f deltas %s", epoch, score, deltas)
            if score < best:
                best = score
                torch.save(model.state_dict(), args.output / "best.pt")
            write_json(args.output / "validation_history.json", history)
    model.load_state_dict(
        torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    summary = {
        "synthetic": True,
        "policy_gate_version": "race-v3",
        "target_race_used_for_training": False,
        "seed": args.seed,
        "examples": len(inputs),
        "training": metadata,
        "status_transitions": transitions.tolist(),
        "gate_options": gate_options,
        "validation_history": history,
        "world_gate_sha256": world["gate_sha256"],
        "world_code_sha256": world["code_sha256"],
        "policy_script_sha256": file_sha256(Path(__file__)),
        "checkpoint_sha256": file_sha256(args.output / "best.pt"),
        "holdout_manifest_sha256": file_sha256(HOLDOUT / "manifest.json"),
    }
    write_json(args.output / "training_summary.json", summary)
    if args.validation_only:
        return
    # Load held-out race and qualifying data only after checkpoint selection.
    pace_manifest = json.loads((HOLDOUT_PACE / "manifest.json").read_text())
    if file_sha256(HOLDOUT_PACE / "pace.parquet") != pace_manifest["sha256"]:
        raise ValueError("Fresh pre-event qualifying checksum mismatch")
    holdout_pace = pd.read_parquet(HOLDOUT_PACE / "pace.parquet")
    results_root = Path("data/holdout_2023_results")
    lengths = verified_lengths(results_root, set(new_holdout["sessions"]))
    holdout_laps = apply_distances(load_sprints(HOLDOUT, new_holdout), lengths)
    holdout = attach_pace(holdout_laps, holdout_pace, slope, **pace_options)
    scenarios = {
        "nominal": profile,
        "low_recovery": replace(profile, recovery_mj=profile.recovery_mj / 2),
        "high_recovery": replace(profile, recovery_mj=profile.recovery_mj * 1.5),
        "zero_pace": replace(profile, pace_s_per_mj=0.0),
        "high_recovery_zero_pace": replace(
            profile, recovery_mj=profile.recovery_mj * 1.5, pace_s_per_mj=0.0
        ),
        "high_recovery_high_tyre": replace(
            profile,
            recovery_mj=profile.recovery_mj * 1.5,
            excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3,
        ),
        "intermediate_recovery": replace(profile, recovery_mj=3.2),
        "half_pace": replace(profile, pace_s_per_mj=profile.pace_s_per_mj / 2),
    }
    outcomes = {}
    for name, setting in scenarios.items():
        candidate = evaluate(
            model,
            "race_bounded",
            holdout,
            tire,
            sc,
            config,
            setting,
            rates,
            pit_model,
            sprint=True,
            gate_options=gate_options,
        )
        reference = evaluate(
            None, "balanced", holdout, tire, sc, config, setting, rates, pit_model, sprint=True
        )
        outcomes[name] = {
            "profile": asdict(setting),
            "candidate": candidate,
            "baseline": reference,
            "event_weighted_delta_s": event_weighted_delta(candidate, reference),
        }
        LOGGER.info(
            "Held-out 2023 %s time delta %.4f", name, outcomes[name]["event_weighted_delta_s"]
        )
    write_json(
        args.output / "report.json",
        {
            **summary,
            "promoted": False,
            "test_episodes_used_for_checkpoint_selection": False,
            "calendar_search_included_race_outcomes": False,
            "test_year": 2023,
            "classified_lengths_applied_before_first_evaluation": True,
            "classification_manifest_sha256": file_sha256(results_root / "manifest.json"),
            "classified_lengths": lengths,
            "counterfactual_2026_power_unit_assumptions": True,
            "scenarios": outcomes,
        },
    )


if __name__ == "__main__":
    main()
