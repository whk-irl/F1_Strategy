"""Validation-only ablations of a jointly learned energy and pit policy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from services.simulator.energy_env import EnergyRaceEnv
from stable_baselines3 import PPO

from ml.models.strategy_policy.train import build_race_pool
from ml.pipelines.config import TrainingConfig
from ml.pipelines.policy import DynamicProgramming, HistoryEnv, dry_races


def paired_pool(df: pd.DataFrame, limit: int) -> list[tuple[pd.DataFrame, Any]]:
    """Interleave events in the same order as the original evaluation."""
    groups: dict[tuple[int, int], list[tuple[pd.DataFrame, Any]]] = {}
    for race, driver in build_race_pool(dry_races(df)):
        key = (int(race.year.iloc[0]), int(race.round_number.iloc[0]))
        groups.setdefault(key, []).append((race, driver))
    if not groups:
        raise ValueError("No eligible evaluation events")
    return [
        entries[index]
        for index in range(max(map(len, groups.values())))
        for entries in groups.values()
        if index < len(entries)
    ][:limit]


def ablate(
    model: PPO,
    df: pd.DataFrame,
    tire: Any,
    sc: Any,
    config: TrainingConfig,
) -> dict[str, Any]:
    """Compare joint choices, replaced pit choices, and replaced energy choices."""
    arms: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("joint", "balanced_energy", "planned_pits", "baseline")
    }
    for index, (race, driver) in enumerate(paired_pool(df, config.eval_episodes)):
        for name, records in arms.items():
            inner = EnergyRaceEnv(race, driver, tire, sc, noise_std=0.2)
            env = HistoryEnv(inner, config.history_frames)
            planner = DynamicProgramming(inner)
            obs, _ = env.reset(seed=config.seed + index)
            total = 0.0
            modes = [0, 0, 0]
            while True:
                chosen = int(model.predict(obs, deterministic=True)[0])
                pit, energy = divmod(chosen, 3)
                if name in ("planned_pits", "baseline"):
                    pit = planner.action()
                if name in ("balanced_energy", "baseline"):
                    energy = 1
                modes[energy] += 1
                obs, _, done, truncated, info = env.step(pit * 3 + energy)
                total += info["sim_lap_time_s"]
                if done or truncated:
                    break
            records.append(
                {
                    "year": int(race.year.iloc[0]),
                    "round": int(race.round_number.iloc[0]),
                    "driver": str(driver),
                    "seed": config.seed + index,
                    "time_s": total,
                    "position": info["position"],
                    "stops": info["stops"],
                    "energy_modes": modes,
                }
            )
            planner.value.cache_clear()
            env.close()
    baseline = arms["baseline"]
    return {
        name: {
            "episodes": rows,
            "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
            "mean_delta_s": float(
                np.mean([r["time_s"] - b["time_s"] for r, b in zip(rows, baseline, strict=True)])
            ),
            "mean_stops": float(np.mean([r["stops"] for r in rows])),
            "energy_modes": [sum(r["energy_modes"][i] for r in rows) for i in range(3)],
        }
        for name, rows in arms.items()
    }
