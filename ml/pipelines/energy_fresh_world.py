"""Train supporting models while holding out entire 2026 sprint weekends."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from services.ingestion.acquire import file_sha256, write_json
from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv
from services.simulator.validator import validate_simulator

from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace, calibrate, sprint_manifest
from ml.pipelines.pit_time import build_pit_frame, fit_pit_model
from ml.pipelines.policy import gate_races, historical_actions
from ml.pipelines.train import code_fingerprint, validate_policy_simulator
from ml.pipelines.world_models import train_boosters


def eligible_pool(
    df: pd.DataFrame, weather_scope: Literal["dry", "all"] = "dry"
) -> list[tuple[pd.DataFrame, Any]]:
    """Use gate races and qualifying-covered drivers who reached race distance."""
    pool: list[tuple[pd.DataFrame, Any]] = []
    for _, race in gate_races(df, weather_scope).groupby(["year", "round_number", "session"]):
        last = int(race.lap_number.max())
        drivers = []
        for driver, group in race.groupby("driver_number"):
            if (
                group.lap_number.max() == last
                and group.lap_time_s.notna().sum() >= 10
                and group.pre_event_pace_s.notna().any()
                and group.pre_event_grid_proxy.notna().any()
            ):
                drivers.append(driver)
        if len(drivers) >= 3:
            pool.extend((race, driver) for driver in drivers)
    if not pool:
        raise ValueError("No eligible full-distance driver/race pairs")
    return pool


def development_races(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Treat previously inspected non-sprint GP holdouts as development races."""
    frames = [splits[name][splits[name].year.eq(2026)] for name in ("finetune_val", "test")]
    return pd.concat(frames, ignore_index=True)


def validate_qualifying_simulator(
    df: pd.DataFrame,
    tire: Any,
    sc: Any,
    profile: EnergyProfile,
    rates: tuple[float, float, float],
    official: pd.DataFrame,
    pit_model: dict[str, Any],
    weather_scope: Literal["dry", "all"] = "dry",
) -> dict[str, Any]:
    """Test pre-event-initialized simulator rankings on development races."""
    groups: dict[tuple[int, int], list[tuple[float, float]]] = {}
    truth = official.set_index(["year", "round_number", "driver_number"])
    if not truth.index.is_unique:
        raise ValueError("Duplicate official driver classifications")
    wet = weather_scope == "all"
    for race, driver in eligible_pool(df, weather_scope):
        identity = (int(race.year.iloc[0]), int(race.round_number.iloc[0]), str(driver))
        if identity not in truth.index:
            continue
        # pandas-stubs types no lookup by a full MultiIndex key, which selects one row.
        result = truth.loc[cast(Any, identity)]
        if bool(result.dnf) or bool(result.dns) or bool(result.dsq) or pd.isna(result.position):
            continue
        inner = ProfileEnergyEnv(
            race,
            driver,
            tire,
            sc,
            profile=profile,
            tyre_rates=rates,
            pit_model=pit_model,
            noise_std=0.0,
            wet_pit_actions=wet,
        )
        inner.reset(seed=42)
        rows = race[race.driver_number.eq(driver)].sort_values("lap_number")
        actions = historical_actions(rows, wet_pit_actions=wet)
        for lap in range(1, inner._total_laps + 1):
            inner.step(actions.get(lap, 0) * 3 + 1)
        actual = float(result.position)
        if np.isfinite(actual):
            groups.setdefault((int(race.year.iloc[0]), int(race.round_number.iloc[0])), []).append(
                (actual, inner._cumulative_time_s)
            )
        inner.close()
    results = []
    for (year, rnd), pairs in sorted(groups.items()):
        if len(pairs) < 3:
            raise ValueError(f"Insufficient drivers for development gate {year}/{rnd}")
        score = float(spearmanr([p[0] for p in pairs], [p[1] for p in pairs]).statistic)
        if not np.isfinite(score):
            raise ValueError("Undefined development correlation")
        results.append({"year": year, "round": rnd, "drivers": len(pairs), "rho": score})
    mean = float(np.mean([x["rho"] for x in results])) if results else 0.0
    return {
        "races": results,
        "mean_rho": mean,
        "passed": bool(results and mean >= 0.7),
        "weather_scope": weather_scope,
    }


def main() -> None:
    """Calibrate and gate supporting models before any battery-policy training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--practice-calibration", action="store_true")
    parser.add_argument("--extra-sprint-holdout", type=Path, action="append", default=[])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    config = TrainingConfig.load(args.config)
    config.output_dir = args.output
    df, provenance = load_dataset(config)
    manifest = sprint_manifest(Path("data/sprint_lake"))
    excluded = {(int(key.split("/")[0]), int(key.split("/")[1])) for key in manifest["sessions"]}
    extra_manifests = []
    for holdout_root in args.extra_sprint_holdout:
        extra = sprint_manifest(holdout_root)
        extra_events = {
            (int(key.split("/")[0]), int(key.split("/")[1])) for key in extra["sessions"]
        }
        if excluded & extra_events:
            raise ValueError("Additional holdout duplicates an existing held-out weekend")
        excluded |= extra_events
        extra_manifests.append(
            {"path": str(holdout_root), "sha256": file_sha256(holdout_root / "manifest.json")}
        )
    splits = split_events(df, config)
    for name, frame in splits.items():
        keep = [
            (int(year), int(rnd)) not in excluded
            for year, rnd in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
        if splits[name].empty:
            raise ValueError(f"Empty split after holding out sprint weekends: {name}")
    train_events = set(
        map(tuple, splits["finetune"][["year", "round_number"]].drop_duplicates().to_numpy())
    )
    if train_events & excluded:
        raise ValueError("Fresh sprint weekends leaked into model training")
    pit_root = Path("data/pit_training")
    pit_manifest = json.loads((pit_root / "manifest.json").read_text())
    pit_sessions = json.loads((pit_root / "pit_sessions.json").read_text())["sessions"]
    manifest_files = {row["file"] for row in pit_manifest["sources"]}
    for session in pit_sessions:
        identity = (int(session["year"]), int(session["round_number"]))
        if identity not in train_events:
            raise ValueError("Pit-time session contains a non-training weekend")
        key = int(session["session_key"])
        if not {f"pit_session_key-{key}.json", f"laps_session_key-{key}.json"}.issubset(
            manifest_files
        ):
            raise ValueError("Pit-time session lacks checksummed source files")
    for row in pit_manifest["sources"]:
        if (2026, int(row["round"])) not in train_events:
            raise ValueError("Pit-time input contains a non-training weekend")
        if file_sha256(pit_root / "openf1_raw" / row["file"]) != row["sha256"]:
            raise ValueError("Pit-time source checksum mismatch")
    pit_frame = build_pit_frame(pit_root)
    if len(pit_frame) < 20 or pit_frame.net_loss_s.notna().sum() < 10:
        raise ValueError("Insufficient training-only pit observations")
    pit_model = fit_pit_model(pit_frame)
    pit_model["train_scope"] = "2026 non-sprint training weekends only"
    write_json(args.output / "pit_model.json", pit_model)
    pace_path = Path("data/pre_event_pace/pace.parquet")
    pace_manifest = json.loads(Path("data/pre_event_pace/manifest.json").read_text())
    opportunity_path = Path("data/energy_public/training_lap_opportunities.parquet")
    opportunity_manifest = json.loads(Path("data/energy_public/manifest.json").read_text())
    if (
        file_sha256(pace_path) != pace_manifest["sha256"]
        or file_sha256(opportunity_path) != opportunity_manifest["sha256"]
    ):
        raise ValueError("Calibration data checksum mismatch")
    pace, opportunities = pd.read_parquet(pace_path), pd.read_parquet(opportunity_path)
    practice_path = Path("data/pre_event_practice/practice.parquet")
    practice = None
    if args.practice_calibration:
        practice_manifest = json.loads(Path("data/pre_event_practice/manifest.json").read_text())
        if file_sha256(practice_path) != practice_manifest["sha256"]:
            raise ValueError("Practice data checksum mismatch")
        practice = pd.read_parquet(practice_path)
    results_path = Path("data/development_results/results.parquet")
    results_manifest = json.loads(Path("data/development_results/manifest.json").read_text())
    if file_sha256(results_path) != results_manifest["sha256"]:
        raise ValueError("Development classification checksum mismatch")
    official = pd.read_parquet(results_path)
    development = development_races(splits)
    if (
        set(official.round_number) != set(development.round_number)
        or not official.year.eq(2026).all()
    ):
        raise ValueError("Official classifications must cover exactly the development races")
    calibration = calibrate(
        splits["finetune"][splits["finetune"].year.eq(2026)],
        pace,
        opportunities,
        practice=practice,
        age_reference=config.tyre_trend_age_reference,
    )
    profile = EnergyProfile(
        **{**calibration["profile"], "requests_mj": tuple(calibration["profile"]["requests_mj"])}
    )
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    write_json(args.output / "calibration.json", calibration)
    write_json(args.output / "splits.json", split_manifest(splits))
    tire, sc, metrics = train_boosters(splits, config)
    write_json(args.output / "world_models.json", metrics)
    legacy = validate_simulator(splits["gate"], tire, min_spearman=config.min_spearman)
    policy = validate_policy_simulator(
        splits["gate"],
        tire,
        sc,
        config.min_spearman,
        use_measured_pit_model=False,
        weather_scope=config.weather_scope,
    )
    causal_val = attach_pace(
        development,
        pace,
        calibration["qualifying_to_race_pace_slope"],
        practice=practice,
        practice_model=calibration["practice_pace_model"],
        history=pd.concat([splits["finetune"], development], ignore_index=True),
        form_model=calibration["prior_race_pace_model"] if practice is None else None,
    )
    recent = validate_qualifying_simulator(
        causal_val, tire, sc, profile, rates, official, pit_model, config.weather_scope
    )
    gates = {"legacy": legacy, "policy_environment": policy, "qualifying_initialized_2026": recent}
    write_json(args.output / "gates.json", gates)
    if not all(gate["passed"] for gate in gates.values()):
        raise RuntimeError("A simulator gate failed; battery-policy training is blocked")
    write_json(
        args.output / "manifest.json",
        {
            "source_data": provenance,
            "excluded_weekends": sorted(excluded),
            "additional_sprint_manifest_sha256": (
                extra_manifests[0]["sha256"] if len(extra_manifests) == 1 else None
            ),
            "additional_sprint_manifests": extra_manifests,
            "legacy_gp_test_split_role": "development; fresh test uses held-out sprints only",
            "pace_sha256": file_sha256(pace_path),
            "practice_sha256": file_sha256(practice_path) if practice is not None else None,
            "development_results_sha256": file_sha256(results_path),
            "opportunities_sha256": file_sha256(opportunity_path),
            "tire_sha256": file_sha256(args.output / "tire/finetune/model.txt"),
            "sc_sha256": file_sha256(args.output / "sc/finetune/model.txt"),
            "pit_model_sha256": file_sha256(args.output / "pit_model.json"),
            "calibration_sha256": file_sha256(args.output / "calibration.json"),
            "gate_sha256": file_sha256(args.output / "gates.json"),
            "code_sha256": code_fingerprint(),
        },
    )


if __name__ == "__main__":
    main()
