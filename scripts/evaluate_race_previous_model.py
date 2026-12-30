"""Evaluate the preceding trained checkpoint on the fixed 2023 sprint episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
import torch
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace, load_sprints, sprint_manifest
from ml.pipelines.energy_fresh_policy import verify_world
from ml.pipelines.energy_fresh_world import development_races
from ml.pipelines.energy_refinement import event_weighted_delta
from ml.pipelines.energy_robust_policy import RobustEnergyController, evaluate
from ml.pipelines.train import code_fingerprint
from ml.pipelines.world_models import BoosterPredictor
from scripts.holdout_2023_distances import apply_distances, verified_lengths
from services.ingestion.acquire import file_sha256, write_json
from services.simulator.energy_profile_env import EnergyProfile


def main() -> None:
    """Use unchanged selected models and scenarios on distance-corrected test data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    config = TrainingConfig.load(Path("configs/training.energy.json"))
    data, provenance = load_dataset(config)
    world = verify_world(args.world, provenance, config)
    if code_fingerprint() != world["code_sha256"]:
        raise ValueError("World source differs from gated run")
    old_report = json.loads((args.run / "report.json").read_text())
    if old_report["test_year"] != 2023 or old_report["world_gate_sha256"] != world["gate_sha256"]:
        raise ValueError("Original run does not match the gated regression experiment")
    if file_sha256(args.run / "best.pt") != old_report["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    root = Path("data/holdout_2023_sprints")
    holdout = sprint_manifest(root)
    if file_sha256(root / "manifest.json") != old_report["holdout_manifest_sha256"]:
        raise ValueError("Holdout input differs from original evaluation")
    pace_root = Path("data/holdout_2023_pace")
    pace_manifest = json.loads((pace_root / "manifest.json").read_text())
    if file_sha256(pace_root / "pace.parquet") != pace_manifest["sha256"]:
        raise ValueError("Holdout qualifying checksum mismatch")
    excluded = set(map(tuple, world["excluded_weekends"]))
    splits = split_events(data, config)
    for name, frame in splits.items():
        keep = [
            (int(y), int(r)) not in excluded
            for y, r in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
    if split_manifest(splits) != json.loads((args.world / "splits.json").read_text()):
        raise ValueError("Current splits differ from gated world")
    development = development_races(splits)
    history = pd.concat(
        [
            splits["pretrain"],
            splits["pretrain_val"],
            splits["finetune"],
            splits["gate"],
            development,
        ],
        ignore_index=True,
    )
    calibration = json.loads((args.world / "calibration.json").read_text())
    pace = pd.read_parquet(pace_root / "pace.parquet")
    lengths = verified_lengths(Path("data/holdout_2023_results"), set(holdout["sessions"]))
    corrected = apply_distances(load_sprints(root, holdout), lengths)
    corrected = attach_pace(
        corrected,
        pace,
        calibration["qualifying_to_race_pace_slope"],
        history=history,
        form_model=calibration["prior_race_pace_model"],
    )
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit = json.loads((args.world / "pit_model.json").read_text())
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    previous_summary = json.loads((args.previous / "training_summary.json").read_text())
    if file_sha256(args.previous / "best.pt") != previous_summary["checkpoint_sha256"]:
        raise ValueError("Previous checkpoint checksum mismatch")
    model = RobustEnergyController()
    model.load_state_dict(
        torch.load(args.previous / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    results: dict[str, Any] = {}
    for name, old_scenario in old_report["scenarios"].items():
        if name not in {
            "nominal",
            "high_recovery",
            "high_recovery_zero_pace",
            "high_recovery_high_tyre",
        }:
            continue
        values = dict(old_scenario["profile"])
        values["requests_mj"] = tuple(values["requests_mj"])
        profile = EnergyProfile(**values)
        candidate = evaluate(
            model,
            "bounded",
            corrected,
            tire,
            sc,
            config,
            profile,
            rates,
            pit,
            sprint=True,
            gate_options=previous_summary["gate_options"],
        )
        baseline = evaluate(
            None, "balanced", corrected, tire, sc, config, profile, rates, pit, sprint=True
        )
        results[name] = {
            "profile": values,
            "candidate": candidate,
            "baseline": baseline,
            "event_weighted_delta_s": event_weighted_delta(candidate, baseline),
        }
        print(name, results[name]["event_weighted_delta_s"], flush=True)
    summary = {key: value for key, value in old_report.items() if key != "scenarios"}
    write_json(
        args.output / "report.json",
        {
            **summary,
            "comparison": "previous checkpoint and its own gate, evaluated on the new world",
            "regression_sessions_previously_inspected": True,
            "previous_training_summary_sha256": file_sha256(
                args.previous / "training_summary.json"
            ),
            "previous_checkpoint_sha256": previous_summary["checkpoint_sha256"],
            "race_results_consulted_after_checkpoint_selection": True,
            "gate_options": previous_summary["gate_options"],
            "original_report_sha256": file_sha256(args.run / "report.json"),
            "ablation_script_sha256": file_sha256(Path(__file__)),
            "scenarios": results,
        },
    )


if __name__ == "__main__":
    main()
