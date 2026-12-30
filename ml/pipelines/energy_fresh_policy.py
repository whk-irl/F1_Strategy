"""Train energy policy on training weekends and evaluate unused 2026 sprints."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from services.ingestion.acquire import file_sha256, write_json
from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv
from torch.utils.data import DataLoader, TensorDataset

from ml.models.strategy_policy.energy_planner import energy_features
from ml.models.strategy_policy.profile_planner import profile_action_values
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace, load_sprints, sprint_manifest
from ml.pipelines.energy_fresh_world import development_races, eligible_pool
from ml.pipelines.energy_refinement import EnergyController, event_weighted_delta, scheduled_pits
from ml.pipelines.policy import DynamicProgramming, HistoryEnv
from ml.pipelines.train import code_fingerprint
from ml.pipelines.world_models import BoosterPredictor

LOGGER = logging.getLogger(__name__)


def profile_from_record(calibration: dict[str, Any]) -> EnergyProfile:
    """Reconstruct the fixed training-derived energy profile."""
    value = dict(calibration["profile"])
    value["requests_mj"] = tuple(value["requests_mj"])
    return EnergyProfile(**value)


def examples(
    df: pd.DataFrame,
    tire: Any,
    sc: Any,
    rates: tuple[float, float, float],
    profiles: list[EnergyProfile],
    pit_model: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Create synthetic teacher costs for training-event schedules and uncertainty cases."""
    unique: dict[tuple[int, int], tuple[pd.DataFrame, Any]] = {}
    for race, driver in eligible_pool(df):
        unique.setdefault((int(race.year.iloc[0]), int(race.round_number.iloc[0])), (race, driver))
    schedules: set[tuple[bool, ...]] = set()
    for race, driver in unique.values():
        env = ProfileEnergyEnv(
            race,
            driver,
            tire,
            sc,
            profile=profiles[0],
            tyre_rates=rates,
            pit_model=pit_model,
            noise_std=0.0,
        )
        env.reset(seed=0)
        planner = DynamicProgramming(env)
        for compound in range(3):
            env._compound, env._tyre_life, env._used_compounds = compound, 1, {compound}
            schedules.add(scheduled_pits(env, planner))
        planner.value.cache_clear()
        env.close()
    features, costs = [], []
    for schedule in sorted(schedules):
        for lap in range(len(schedule)):
            future = schedule[lap:]
            for profile in profiles:
                values = profile_action_values(future, profile)
                for charge in range(0, round(profile.capacity_mj * 10) + 1, 2):
                    features.append(energy_features(charge / 10, profile.capacity_mj, future))
                    costs.append(values[charge])
    if not features:
        raise ValueError("No synthetic training examples")
    return (
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        torch.from_numpy(np.asarray(costs, dtype=np.float32)),
        len(schedules),
    )


def evaluate(
    model: EnergyController | None,
    df: pd.DataFrame,
    tire: Any,
    sc: Any,
    config: TrainingConfig,
    profile: EnergyProfile,
    rates: tuple[float, float, float],
    pit_model: dict[str, Any],
    *,
    sprint: bool,
) -> dict[str, Any]:
    """Compare policy and baseline on matching complete-distance episodes."""
    records = []
    for index, (race, driver) in enumerate(eligible_pool(df)):
        inner = ProfileEnergyEnv(
            race,
            driver,
            tire,
            sc,
            profile=profile,
            tyre_rates=rates,
            pit_model=pit_model,
            noise_std=0.2,
        )
        env = HistoryEnv(inner, config.history_frames, require_two_compounds=not sprint)
        planner = DynamicProgramming(inner, require_two_compounds=not sprint)
        env.reset(seed=config.seed + index)
        pits = scheduled_pits(inner, planner)
        modes, total, reward_sum, recovery, deployment = [0, 0, 0], 0.0, 0.0, 0.0, 0.0
        for lap in range(len(pits)):
            pit = planner.action()
            if (pit > 0) != pits[lap]:
                raise RuntimeError("Nominal pit plan changed unexpectedly")
            if model is None:
                mode = 1
            else:
                data = energy_features(inner.energy_mj, profile.capacity_mj, pits[lap:])
                with torch.no_grad():
                    mode = int(torch.argmax(model(torch.from_numpy(data))).item())
            modes[mode] += 1
            _, reward, done, truncated, info = env.step(pit * 3 + mode)
            total += info["sim_lap_time_s"]
            reward_sum += reward
            recovery += info["synthetic_recovery_mj"]
            deployment += info["synthetic_deployment_mj"]
            if done or truncated:
                break
        records.append(
            {
                "year": int(race.year.iloc[0]),
                "round": int(race.round_number.iloc[0]),
                "session": str(race.session.iloc[0]),
                "driver": str(driver),
                "seed": config.seed + index,
                "time_s": total,
                "position": info["position"],
                "stops": info["stops"],
                "reward": reward_sum,
                "compound_compliant": info["compound_compliant"],
                "energy_modes": modes,
                "synthetic_recovery_mj": recovery,
                "synthetic_deployment_mj": deployment,
            }
        )
        planner.value.cache_clear()
        env.close()
    return {
        "episodes": records,
        "mean_time_s": float(np.mean([x["time_s"] for x in records])),
        "mean_position": float(np.mean([x["position"] for x in records])),
        "compound_compliance": float(np.mean([x["compound_compliant"] for x in records])),
    }


def verify_world(world: Path, provenance: dict[str, Any], config: TrainingConfig) -> dict[str, Any]:
    """Fail closed if the gated world model, input data or held-out weekends differ."""
    manifest: dict[str, Any] = json.loads((world / "manifest.json").read_text())
    checks = {
        "calibration_sha256": world / "calibration.json",
        "gate_sha256": world / "gates.json",
        "tire_sha256": world / "tire/finetune/model.txt",
        "sc_sha256": world / "sc/finetune/model.txt",
        "pit_model_sha256": world / "pit_model.json",
        "pace_sha256": Path("data/pre_event_pace/pace.parquet"),
        "opportunities_sha256": Path("data/energy_public/training_lap_opportunities.parquet"),
        "development_results_sha256": Path("data/development_results/results.parquet"),
    }
    if manifest.get("practice_sha256") is not None:
        checks["practice_sha256"] = Path("data/pre_event_practice/practice.parquet")
    for key, path in checks.items():
        if file_sha256(path) != manifest[key]:
            raise ValueError(f"Fresh-world checksum mismatch: {path}")
    if [x["sha256"] for x in provenance["sources"]] != [
        x["sha256"] for x in manifest["source_data"]["sources"]
    ]:
        raise ValueError("Grand Prix training data differs from gated run")
    gates = json.loads((world / "gates.json").read_text())
    if not all(value["passed"] for value in gates.values()):
        raise ValueError("Simulator gates did not pass")
    return manifest


def main() -> None:
    """Train with training-only calibration, then evaluate the independent sprint races."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = TrainingConfig.load(args.config)
    data, provenance = load_dataset(config)
    world_manifest = verify_world(args.world, provenance, config)
    expected = set(map(tuple, world_manifest["excluded_weekends"]))
    sprint = sprint_manifest(Path("data/sprint_lake"))
    actual = {(int(key.split("/")[0]), int(key.split("/")[1])) for key in sprint["sessions"]}
    if expected != actual:
        raise ValueError("Fresh sprint weekends differ from the gated exclusion list")
    splits = split_events(data, config)
    for name, frame in splits.items():
        keep = [
            (int(y), int(r)) not in expected
            for y, r in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
    expected_splits = json.loads((args.world / "splits.json").read_text())
    if split_manifest(splits) != expected_splits:
        raise ValueError("Current event splits differ from the gated training splits")
    calibration = json.loads((args.world / "calibration.json").read_text())
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    slope = float(calibration["qualifying_to_race_pace_slope"])
    practice = (
        pd.read_parquet("data/pre_event_practice/practice.parquet")
        if calibration["practice_pace_model"] is not None
        else None
    )
    pace_history = pd.concat([splits["finetune"], development_races(splits)], ignore_index=True)
    form_model = calibration.get("prior_race_pace_model") if practice is None else None
    training = attach_pace(
        splits["finetune"][splits["finetune"].year.eq(2026)],
        pace,
        slope,
        practice=practice,
        practice_model=calibration["practice_pace_model"],
        history=pace_history,
        form_model=form_model,
    )
    validation = attach_pace(
        development_races(splits),
        pace,
        slope,
        practice=practice,
        practice_model=calibration["practice_pace_model"],
        history=pace_history,
        form_model=form_model,
    )
    profile = profile_from_record(calibration)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit_model = json.loads((args.world / "pit_model.json").read_text())
    training_profiles = [
        profile,
        replace(
            profile,
            recovery_mj=profile.recovery_mj / 2,
            pace_s_per_mj=profile.pace_s_per_mj / 2,
            excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3,
        ),
        replace(profile, recovery_mj=profile.recovery_mj * 1.5, excess_tyre_s_per_mj=0.0),
    ]
    inputs, costs, schedules = examples(training, tire, sc, rates, training_profiles, pit_model)
    LOGGER.info(
        "Generated %d synthetic state examples from %d training schedules", len(inputs), schedules
    )
    loader = DataLoader(
        TensorDataset(inputs, costs),
        batch_size=512,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = EnergyController()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    baseline_val = evaluate(
        None, validation, tire, sc, config, profile, rates, pit_model, sprint=False
    )
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch, values in loader:
            targets = torch.softmax(
                -(values - values.min(dim=1, keepdim=True).values) / 0.03, dim=1
            )
            loss = -(targets * torch.log_softmax(model(batch), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            result = evaluate(
                model, validation, tire, sc, config, profile, rates, pit_model, sprint=False
            )
            delta = event_weighted_delta(result, baseline_val)
            history.append(
                {"epoch": epoch, "train_loss": loss_sum / len(inputs), "validation_delta_s": delta}
            )
            LOGGER.info("Epoch %d: validation time delta %.4f seconds", epoch, delta)
            if delta < best:
                best = delta
                torch.save(model.state_dict(), args.output / "best.pt")
            write_json(args.output / "validation_history.json", history)
    model.load_state_dict(
        torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    summary = {
        "synthetic": True,
        "seed": args.seed,
        "examples": len(inputs),
        "schedules": schedules,
        "training_profiles": [asdict(x) for x in training_profiles],
        "validation_history": history,
        "world_gate_sha256": world_manifest["gate_sha256"],
        "world_code_sha256": world_manifest["code_sha256"],
        "policy_code_sha256": code_fingerprint(),
        "checkpoint_sha256": file_sha256(args.output / "best.pt"),
    }
    write_json(args.output / "training_summary.json", summary)
    if args.validation_only:
        return
    # The sprint race outcomes are first read only after checkpoint selection.
    fresh = attach_pace(
        load_sprints(Path("data/sprint_lake"), sprint),
        pace,
        slope,
        practice=practice,
        practice_model=calibration["practice_pace_model"],
        history=pace_history,
        form_model=form_model,
    )
    scenarios = {
        "nominal": (profile, rates),
        "low_recovery": (replace(profile, recovery_mj=profile.recovery_mj / 2), rates),
        "high_recovery": (replace(profile, recovery_mj=profile.recovery_mj * 1.5), rates),
        "high_energy_tyre_effect": (
            replace(profile, excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3),
            rates,
        ),
        "zero_energy_pace_effect": (replace(profile, pace_s_per_mj=0.0), rates),
        "low_tyre_trends": (
            profile,
            tuple(
                max(0.0, calibration["tyre_trends"]["compounds"][str(i)]["event_q25_s_per_lap"])
                for i in range(3)
            ),
        ),
        "high_tyre_trends": (
            profile,
            tuple(
                max(0.0, calibration["tyre_trends"]["compounds"][str(i)]["event_q75_s_per_lap"])
                for i in range(3)
            ),
        ),
    }
    outcomes = {}
    for name, (assumed, tyre_rates) in scenarios.items():
        candidate = evaluate(
            model, fresh, tire, sc, config, assumed, tyre_rates, pit_model, sprint=True
        )
        baseline = evaluate(
            None, fresh, tire, sc, config, assumed, tyre_rates, pit_model, sprint=True
        )
        outcomes[name] = {
            "profile": asdict(assumed),
            "tyre_rates": tyre_rates,
            "candidate": candidate,
            "baseline": baseline,
            "event_weighted_delta_s": event_weighted_delta(candidate, baseline),
        }
        LOGGER.info(
            "Fresh sprint %s time delta %.4f seconds",
            name,
            outcomes[name]["event_weighted_delta_s"],
        )
    write_json(
        args.output / "report.json",
        {
            **summary,
            "promoted": False,
            "fresh_sprint_weekends": sorted(actual),
            "sprint_manifest_sha256": file_sha256(Path("data/sprint_lake/manifest.json")),
            "wet_or_red_sessions_excluded": "Singapore sprint is wet; dry-only simulator",
            "scenarios": outcomes,
        },
    )


if __name__ == "__main__":
    main()
