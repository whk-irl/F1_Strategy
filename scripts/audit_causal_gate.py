"""Inspect development-race driver pace and rank errors; never read sprint outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events
from ml.pipelines.energy_fresh_data import attach_pace
from ml.pipelines.energy_fresh_world import eligible_pool
from ml.pipelines.policy import historical_actions
from ml.pipelines.world_models import BoosterPredictor
from scipy.stats import spearmanr
from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv


def main() -> None:
    """Print per-driver development data and rank diagnostics."""
    world = Path("runs/energy-fresh-world")
    config = TrainingConfig.load(Path("configs/training.energy.json"))
    data, _ = load_dataset(config)
    val = split_events(data, config)["finetune_val"]
    val = val[val.year.eq(2026) & val.round_number.isin([11, 13])]
    calibration = json.loads((world / "calibration.json").read_text())
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    val = attach_pace(val, pace, calibration["qualifying_to_race_pace_slope"])
    profile_data = calibration["profile"]
    profile_data["requests_mj"] = tuple(profile_data["requests_mj"])
    profile = EnergyProfile(**profile_data)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    tire = BoosterPredictor(lgb.Booster(model_file=str(world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(world / "sc/finetune/model.txt")))
    output: dict[int, list[dict[str, float | str]]] = {}
    for race, driver in eligible_pool(val):
        env = ProfileEnergyEnv(
            race, driver, tire, sc, profile=profile, tyre_rates=rates, noise_std=0
        )
        env.reset(seed=42)
        rows = race[race.driver_number.eq(driver)].sort_values("lap_number")
        actual_pace = float(rows.lap_delta_to_field_median_s.median())
        actions = historical_actions(rows)
        for lap in range(1, env._total_laps + 1):
            env.step(actions.get(lap, 0) * 3 + 1)
        record = {
            "driver": str(driver),
            "finish": float(rows.iloc[-1].position),
            "qualifying_offset": float(rows.pre_event_pace_s.iloc[0]),
            "race_pace_offset": actual_pace,
            "simulated_total_s": env._cumulative_time_s,
        }
        output.setdefault(int(race.round_number.iloc[0]), []).append(record)
        env.close()
    for rnd, rows in sorted(output.items()):
        print(f"2026/{rnd:02d} n={len(rows)}")
        for col in ("qualifying_offset", "race_pace_offset", "simulated_total_s"):
            x = [r[col] for r in rows]
            print(col, float(spearmanr([r["finish"] for r in rows], x).statistic))
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
