"""Evaluate saved battery checkpoints on the already-inspected Las Vegas GP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import torch
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace
from ml.pipelines.energy_fresh_policy import evaluate, profile_from_record, verify_world
from ml.pipelines.energy_fresh_world import development_races
from ml.pipelines.energy_refinement import EnergyController, event_weighted_delta
from ml.pipelines.world_models import BoosterPredictor
from services.ingestion.acquire import file_sha256, write_json


def main() -> None:
    """Compare checkpoints with the same baseline on development Las Vegas."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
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
    if calibration["practice_pace_model"] is not None:
        raise ValueError("This script expects the qualifying and prior-form model")
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    vegas = development[development.round_number.eq(21)]
    vegas = attach_pace(
        vegas,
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
    baseline = evaluate(None, vegas, tire, sc, config, profile, rates, pit, sprint=False)
    outcomes = {}
    for run in args.runs:
        summary = json.loads((run / "training_summary.json").read_text())
        if file_sha256(run / "best.pt") != summary["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        if summary["world_gate_sha256"] != manifest["gate_sha256"]:
            raise ValueError("Checkpoint was trained against a different gate")
        model = EnergyController()
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
        model.eval()
        candidate = evaluate(model, vegas, tire, sc, config, profile, rates, pit, sprint=False)
        outcomes[str(summary["seed"])] = {
            "candidate": candidate,
            "baseline": baseline,
            "event_weighted_delta_s": event_weighted_delta(candidate, baseline),
        }
    write_json(
        args.output,
        {"development_race_used_for_checkpoint_selection": True, "seeds": outcomes},
    )


if __name__ == "__main__":
    main()
