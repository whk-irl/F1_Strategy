"""Compare battery policies on the previously inspected Las Vegas GP."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import torch
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace
from ml.pipelines.energy_fresh_policy import profile_from_record, verify_world
from ml.pipelines.energy_fresh_world import development_races
from ml.pipelines.energy_refinement import EnergyController, event_weighted_delta
from ml.pipelines.energy_robust_policy import RobustEnergyController, evaluate
from ml.pipelines.world_models import BoosterPredictor
from services.ingestion.acquire import file_sha256, write_json


def main() -> None:
    """Evaluate selected policies on development Las Vegas under several assumptions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = TrainingConfig.load(Path("configs/training.energy.json"))
    data, provenance = load_dataset(config)
    manifest = verify_world(args.world, provenance, config)
    excluded = set(map(tuple, manifest["excluded_weekends"]))
    splits = split_events(data, config)
    for name, frame in splits.items():
        keep = [
            (int(y), int(r)) not in excluded
            for y, r in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
    if split_manifest(splits) != json.loads((args.world / "splits.json").read_text()):
        raise ValueError("Event splits differ from gated run")
    development = development_races(splits)
    history = pd.concat([splits["finetune"], development], ignore_index=True)
    calibration = json.loads((args.world / "calibration.json").read_text())
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    vegas = attach_pace(
        development[development.round_number.eq(21)],
        pace,
        calibration["qualifying_to_race_pace_slope"],
        history=history,
        form_model=calibration["prior_race_pace_model"],
    )
    if vegas.empty:
        raise ValueError("Las Vegas development data missing")
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit = json.loads((args.world / "pit_model.json").read_text())
    profile = profile_from_record(calibration)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    previous_summary = json.loads((args.previous / "training_summary.json").read_text())
    if file_sha256(args.previous / "best.pt") != previous_summary["checkpoint_sha256"]:
        raise ValueError("Previous checkpoint checksum mismatch")
    previous = EnergyController()
    previous.load_state_dict(
        torch.load(args.previous / "best.pt", map_location="cpu", weights_only=True)
    )
    previous.eval()
    scenarios = {
        "nominal": profile,
        "low_recovery": replace(profile, recovery_mj=profile.recovery_mj / 2),
        "high_tyre": replace(profile, excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3),
        "zero_pace_effect": replace(profile, pace_s_per_mj=0.0),
    }
    references = {}
    for name, setting in scenarios.items():
        references[name] = {
            "baseline": evaluate(
                None, "balanced", vegas, tire, sc, config, setting, rates, pit, sprint=False
            ),
            "previous": evaluate(
                previous, "previous", vegas, tire, sc, config, setting, rates, pit, sprint=False
            ),
        }
    outcomes = {}
    for run in args.runs:
        summary = json.loads((run / "training_summary.json").read_text())
        if file_sha256(run / "best.pt") != summary["checkpoint_sha256"]:
            raise ValueError("New checkpoint checksum mismatch")
        if summary["world_gate_sha256"] != manifest["gate_sha256"]:
            raise ValueError("Checkpoint was trained with a different gate")
        model = RobustEnergyController()
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        results = {}
        for name, setting in scenarios.items():
            candidate = evaluate(
                model, "robust", vegas, tire, sc, config, setting, rates, pit, sprint=False
            )
            results[name] = {
                "candidate": candidate,
                **references[name],
                "delta_vs_balanced_s": event_weighted_delta(
                    candidate, references[name]["baseline"]
                ),
                "delta_vs_previous_s": event_weighted_delta(
                    candidate, references[name]["previous"]
                ),
            }
        outcomes[str(summary["seed"])] = results
    write_json(
        args.output,
        {"synthetic": True, "development_race_previously_inspected": True, "seeds": outcomes},
    )


if __name__ == "__main__":
    main()
