"""Run a gated, synthetic battery-policy experiment on recent race data."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from services.ingestion.acquire import write_json
from services.simulator.energy_env import EnergyAssumptions, EnergyRaceEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ml.models.strategy_policy.train import build_race_pool
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events
from ml.pipelines.policy import DynamicProgramming, HistoryEnv, dry_races
from ml.pipelines.train import run
from ml.pipelines.world_models import BoosterPredictor


class SampledEnergyEnv(gym.Env[np.ndarray, int]):
    """Sample recent events and preserve the full policy observation history."""

    def __init__(
        self, pool: list[tuple[pd.DataFrame, Any]], tire: Any, sc: Any, frames: int
    ) -> None:
        super().__init__()
        if not pool:
            raise ValueError("No eligible recent races")
        self.pool = pool
        self.inner = HistoryEnv(EnergyRaceEnv(*pool[0], tire, sc), frames)
        self.action_space = self.inner.action_space
        self.observation_space = self.inner.observation_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        race, driver = self.pool[int(self.np_random.integers(len(self.pool)))]
        return self.inner.reset(seed=seed, options={"race_df": race, "driver_number": driver})

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.inner.step(action)

    def close(self) -> None:
        self.inner.close()


def evaluate(
    model: PPO | None,
    df: pd.DataFrame,
    tire: Any,
    sc: Any,
    config: TrainingConfig,
    assumptions: EnergyAssumptions,
) -> dict[str, Any]:
    """Compare paired episodes using either PPO or balanced-energy DP."""
    pool = build_race_pool(dry_races(df))
    groups: dict[tuple[int, int], list[tuple[pd.DataFrame, Any]]] = {}
    for race, driver in pool:
        groups.setdefault((int(race.year.iloc[0]), int(race.round_number.iloc[0])), []).append(
            (race, driver)
        )
    if not groups:
        raise ValueError("No eligible evaluation events")
    paired = [
        items[i]
        for i in range(max(map(len, groups.values())))
        for items in groups.values()
        if i < len(items)
    ][: config.eval_episodes]
    records = []
    for index, (race, driver) in enumerate(paired):
        inner = EnergyRaceEnv(race, driver, tire, sc, assumptions=assumptions)
        env = HistoryEnv(inner, config.history_frames)
        planner = DynamicProgramming(inner) if model is None else None
        obs, _ = env.reset(seed=config.seed + index)
        reward_sum = 0.0
        total_time = 0.0
        modes = [0, 0, 0]
        while True:
            action = (
                planner.action() * 3 + 1
                if planner
                else int(model.predict(obs, deterministic=True)[0])
            )  # type: ignore[union-attr]
            modes[action % 3] += 1
            obs, reward, done, truncated, info = env.step(action)
            reward_sum += reward
            total_time += info["sim_lap_time_s"]
            if done or truncated:
                break
        records.append(
            {
                "year": int(race.year.iloc[0]),
                "round": int(race.round_number.iloc[0]),
                "driver": str(driver),
                "seed": config.seed + index,
                "reward": reward_sum,
                "time_s": total_time,
                "position": info["position"],
                "stops": info["stops"],
                "compound_compliant": info["compound_compliant"],
                "energy_modes": modes,
            }
        )
        if planner:
            planner.value.cache_clear()
        env.close()
    return {
        "episodes": records,
        "mean_reward": float(np.mean([x["reward"] for x in records])),
        "mean_time_s": float(np.mean([x["time_s"] for x in records])),
        "mean_position": float(np.mean([x["position"] for x in records])),
        "compound_compliance": float(np.mean([x["compound_compliant"] for x in records])),
    }


class Checkpoint(BaseCallback):
    """Select the checkpoint on validation events only."""

    def __init__(
        self, validation: pd.DataFrame, tire: Any, sc: Any, config: TrainingConfig, path: Path
    ) -> None:
        super().__init__()
        self.validation, self.tire, self.sc, self.config, self.path = (
            validation,
            tire,
            sc,
            config,
            path,
        )
        self.best = -float("inf")
        self.last = 0
        self.history: list[dict[str, float]] = []

    def check(self) -> None:
        assert isinstance(self.model, PPO)
        score = evaluate(
            self.model, self.validation, self.tire, self.sc, self.config, EnergyAssumptions()
        )["mean_reward"]
        self.history.append({"steps": self.num_timesteps, "mean_reward": score})
        if score > self.best:
            self.best = score
            self.model.save(str(self.path))
        write_json(self.path.parent / "validation.json", self.history)

    def _on_training_start(self) -> None:
        self.check()

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last >= self.config.eval_frequency:
            self.last = self.num_timesteps
            self.check()
        return True

    def _on_training_end(self) -> None:
        self.check()


def main() -> None:
    """Run world-model gates, then train and evaluate the synthetic policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = TrainingConfig.load(args.config)
    run(config, through="gate")
    df, _ = load_dataset(config)
    splits = split_events(df, config)
    tire = BoosterPredictor(
        lgb.Booster(model_file=str(config.output_dir / "tire/finetune/model.txt"))
    )
    sc = BoosterPredictor(lgb.Booster(model_file=str(config.output_dir / "sc/finetune/model.txt")))
    # Battery actions are trained only in the 2026 era, not the older source data.
    training = splits["finetune"].loc[lambda frame: frame.year >= 2026]
    validation = splits["finetune_val"].loc[lambda frame: frame.year >= 2026]
    test = splits["test"].loc[lambda frame: frame.year >= 2026]
    pool = build_race_pool(dry_races(training))
    env = DummyVecEnv(
        [
            lambda: Monitor(SampledEnergyEnv(pool, tire, sc, config.history_frames))
            for _ in range(config.n_envs)
        ]
    )
    env.seed(config.seed)
    torch.set_num_threads(4)
    policy_path = config.output_dir / "energy_policy"
    policy_path.mkdir(exist_ok=True)
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=config.seed,
        n_steps=config.rollout_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        gamma=0.995,
        ent_coef=0.005,
        target_kl=0.025,
        n_epochs=5,
        policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
    )
    callback = Checkpoint(validation, tire, sc, config, policy_path / "best")
    model.learn(config.pretrain_steps + config.finetune_steps, callback=callback)
    env.close()
    candidate = PPO.load(str(policy_path / "best"), device="cpu")
    nominal = EnergyAssumptions()
    scenarios = {
        "nominal": nominal,
        "low_tyre_effect": replace(nominal, tyre_seconds_per_excess_mj=0.0),
        "high_tyre_effect": replace(
            nominal, tyre_seconds_per_excess_mj=nominal.tyre_seconds_per_excess_mj * 2
        ),
        "low_pace_effect": replace(nominal, pace_seconds_per_mj=nominal.pace_seconds_per_mj * 0.5),
    }
    results = {
        name: {
            "assumptions": asdict(assumptions),
            "policy": evaluate(candidate, test, tire, sc, config, assumptions),
            "balanced_dp": evaluate(None, test, tire, sc, config, assumptions),
        }
        for name, assumptions in scenarios.items()
    }
    write_json(
        policy_path / "report.json",
        {
            "synthetic": True,
            "promoted": False,
            "limitations": [
                "Energy and tyre response assumptions are uncalibrated",
                "Opponent trajectories do not respond",
                "One training seed",
            ],
            "scenarios": results,
        },
    )


if __name__ == "__main__":
    main()
