"""Compare old and new policies only on already-inspected development races."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import torch
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events
from ml.pipelines.energy_fresh_data import attach_pace
from ml.pipelines.energy_fresh_policy import profile_from_record, verify_world
from ml.pipelines.energy_fresh_world import development_races
from ml.pipelines.energy_refinement import event_weighted_delta
from ml.pipelines.energy_robust_policy import RobustEnergyController, evaluate
from ml.pipelines.world_models import BoosterPredictor
from services.ingestion.acquire import file_sha256, write_json


def load_model(path: Path) -> RobustEnergyController:
    """Read a checksum-verified controller."""
    summary = json.loads((path / "training_summary.json").read_text())
    if file_sha256(path / "best.pt") != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    model = RobustEnergyController()
    model.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model


def main() -> None:
    """Evaluate both fixed policies on paired development episodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--extra-grid", action="store_true")
    parser.add_argument("--bounded-grid", action="store_true")
    parser.add_argument("--bounded-extra-grid", action="store_true")
    parser.add_argument("--monitor-grid", action="store_true")
    parser.add_argument("--monitor-fine-grid", action="store_true")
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
    development = development_races(splits)
    pace_history = pd.concat([splits["finetune"], development], ignore_index=True)
    calibration = json.loads((args.world / "calibration.json").read_text())
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    development = attach_pace(
        development,
        pace,
        calibration["qualifying_to_race_pace_slope"],
        history=pace_history,
        form_model=calibration["prior_race_pace_model"],
    )
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit = json.loads((args.world / "pit_model.json").read_text())
    profile = profile_from_record(calibration)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    scenarios = {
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
    }
    if args.extra_grid or args.bounded_extra_grid:
        scenarios = {
            name: value
            for name, value in scenarios.items()
            if name in {"high_recovery", "high_recovery_zero_pace", "high_recovery_high_tyre"}
        }
    old, new = load_model(args.old), load_model(args.new)
    if args.monitor_fine_grid:
        args.monitor_grid = True
        configurations = {
            f"monitor{int(value * 100):03d}": {
                "tyre_risk_budget_s": 3.60,
                "monitor_min_gain_s": value,
            }
            for value in (0.06, 0.07, 0.08, 0.09)
        }
    elif args.monitor_grid:
        configurations = {
            "monitor010": {"tyre_risk_budget_s": 3.60, "monitor_min_gain_s": 0.10},
            "monitor020": {"tyre_risk_budget_s": 3.60, "monitor_min_gain_s": 0.20},
            "monitor030": {"tyre_risk_budget_s": 3.60, "monitor_min_gain_s": 0.30},
            "monitor040": {"tyre_risk_budget_s": 3.60, "monitor_min_gain_s": 0.40},
        }
    elif args.bounded_extra_grid:
        configurations = {
            "budget240": {"tyre_risk_budget_s": 2.40},
            "budget360": {"tyre_risk_budget_s": 3.60},
        }
    elif args.bounded_grid:
        configurations = {
            "budget060": {"tyre_risk_budget_s": 0.60},
            "budget120": {"tyre_risk_budget_s": 1.20},
            "budget180": {"tyre_risk_budget_s": 1.80},
        }
    elif args.extra_grid:
        configurations = {
            "window30_threshold015": {"max_stint_laps_to_probe": 30, "required_pace_gain_s": 0.15},
            "window45_threshold030": {"max_stint_laps_to_probe": 45, "required_pace_gain_s": 0.30},
        }
    elif args.grid:
        configurations = {
            "window12_threshold030": {"max_stint_laps_to_probe": 12, "required_pace_gain_s": 0.30},
            "window20_threshold030": {"max_stint_laps_to_probe": 20, "required_pace_gain_s": 0.30},
            "window30_threshold030": {"max_stint_laps_to_probe": 30, "required_pace_gain_s": 0.30},
            "window20_threshold015": {"max_stint_laps_to_probe": 20, "required_pace_gain_s": 0.15},
        }
    else:
        configurations = {"default": {}}
    results = {}
    for name, assumed in scenarios.items():
        baseline = evaluate(
            None,
            "balanced",
            development,
            tire,
            sc,
            config,
            assumed,
            rates,
            pit,
            sprint=False,
            max_per_event=3,
        )
        old_eval = evaluate(
            old,
            "bounded"
            if args.monitor_grid
            else "adaptive"
            if args.bounded_grid or args.bounded_extra_grid
            else "robust",
            development,
            tire,
            sc,
            config,
            assumed,
            rates,
            pit,
            sprint=False,
            max_per_event=3,
            gate_options={"tyre_risk_budget_s": 3.60} if args.monitor_grid else None,
        )
        results[name] = {}
        for label, options in configurations.items():
            new_eval = evaluate(
                new,
                "bounded"
                if args.monitor_grid or args.bounded_grid or args.bounded_extra_grid
                else "adaptive",
                development,
                tire,
                sc,
                config,
                assumed,
                rates,
                pit,
                sprint=False,
                max_per_event=3,
                gate_options=options,
            )
            results[name][label] = {
                "new_vs_balanced_s": event_weighted_delta(new_eval, baseline),
                "old_vs_balanced_s": event_weighted_delta(old_eval, baseline),
                "new_vs_old_s": event_weighted_delta(new_eval, old_eval),
            }
            print(name, label, results[name][label], flush=True)
    write_json(args.output, {"development_previously_inspected": True, "scenarios": results})


if __name__ == "__main__":
    main()
