"""Research simulator using observed opportunity bounds and uncertain ERS effects.

The power and tyre response parameters are assumptions, not measured car energy.
Lap-scale segments approximate the sequence of recovery and deployment and do
not establish compliance with detailed 2026 sector-specific regulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from gymnasium import spaces

from services.simulator.env import OBS_DIM, F1RaceEnv, _synthetic_deg
from services.simulator.pit_time import predict_pit_time


@dataclass(frozen=True)
class EnergyProfile:
    """Assumed lap budgets and effects; electrical energy is expressed in MJ."""

    capacity_mj: float = 4.0
    initial_mj: float = 2.0
    recovery_mj: float = 2.4
    requests_mj: tuple[float, float, float] = (1.2, 2.4, 3.6)
    segments: int = 4
    pace_s_per_mj: float = 0.4
    excess_tyre_s_per_mj: float = 0.01
    safety_car_pace_fraction: float = 0.2
    virtual_safety_car_pace_fraction: float = 0.5

    def __post_init__(self) -> None:
        """Reject impossible and non-finite model inputs."""
        values = (
            self.capacity_mj,
            self.initial_mj,
            self.recovery_mj,
            *self.requests_mj,
            self.pace_s_per_mj,
            self.excess_tyre_s_per_mj,
            self.safety_car_pace_fraction,
            self.virtual_safety_car_pace_fraction,
        )
        if (
            len(self.requests_mj) != 3
            or self.segments < 1
            or self.capacity_mj <= 0
            or self.initial_mj > self.capacity_mj
            or self.safety_car_pace_fraction > 1
            or self.virtual_safety_car_pace_fraction > 1
            or not all(np.isfinite(x) and x >= 0 for x in values)
        ):
            raise ValueError("Invalid energy-profile assumptions")


def energy_transition(
    charge: float, mode: int, profile: EnergyProfile
) -> tuple[float, float, float]:
    """Interleave modeled recovery and deployment while preserving charge bounds."""
    if mode not in (0, 1, 2) or not 0 <= charge <= profile.capacity_mj:
        raise ValueError("Invalid mode or charge")
    stored, recovered, deployed = charge, 0.0, 0.0
    for _ in range(profile.segments):
        harvest = min(profile.capacity_mj - stored, profile.recovery_mj / profile.segments)
        stored += harvest
        delivery = min(stored, profile.requests_mj[mode] / profile.segments)
        stored -= delivery
        recovered += harvest
        deployed += delivery
    return stored, recovered, deployed


class ProfileEnergyEnv(F1RaceEnv):
    """Pit decisions plus modeled battery modes with training-derived tyre trends."""

    def __init__(
        self,
        *args: Any,
        profile: EnergyProfile,
        tyre_rates: tuple[float, float, float],
        pit_model: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("replay_mode", False):
            raise ValueError("Recorded replay cannot validate energy interventions")
        if kwargs.get("use_measured_pit_model", False):
            raise ValueError("Fresh validation cannot use the earlier pit-time model")
        kwargs["use_measured_pit_model"] = False
        if len(tyre_rates) != 3 or not all(np.isfinite(x) and x >= 0 for x in tyre_rates):
            raise ValueError("Invalid tyre trend rates")
        self.profile, self.tyre_rates, self.pit_model = profile, tyre_rates, pit_model
        super().__init__(*args, **kwargs)
        # Three battery modes for every pit action of the base environment.
        pit_actions = 6 if self.wet_pit_actions else 4
        self.action_space = spaces.Discrete(3 * pit_actions)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM + 2,), dtype=np.float32)
        self.energy_mj = profile.initial_mj
        self.energy_tyre_loss_s = 0.0
        self._energy_mode = 1
        self._last_deployment = 0.0
        self._last_recovery = 0.0

    @staticmethod
    def _driver_baseline(driver_df: pd.DataFrame) -> float:
        """Use a qualifying-derived offset available before the session begins."""
        if "pre_event_pace_s" not in driver_df or driver_df["pre_event_pace_s"].dropna().empty:
            raise ValueError("Pre-event driver pace missing")
        values = driver_df["pre_event_pace_s"].dropna().unique()
        if len(values) != 1 or not np.isfinite(values[0]):
            raise ValueError("Pre-event driver pace must be finite and constant")
        return float(values[0])

    def _get_start_position(self) -> int:
        """Use pre-session qualifying rank as an approximate grid position."""
        values = self._agent_df["pre_event_grid_proxy"].dropna().unique()
        if len(values) != 1 or not np.isfinite(values[0]) or values[0] < 1:
            raise ValueError("Pre-event qualifying position missing or inconsistent")
        return int(values[0])

    @staticmethod
    def _estimate_track_temp(race_df: pd.DataFrame) -> float | None:
        """Avoid using the future race's mean temperature to initialize a policy."""
        return None

    def _init_race(
        self,
        race_df: pd.DataFrame,
        driver_number: int | str,
        calibrated_rate: dict[int, float] | None = None,
        calibrated_cliff: dict[int, int] | None = None,
    ) -> None:
        super()._init_race(race_df, driver_number, calibrated_rate, calibrated_cliff)
        self._degrade_rate.update(dict(enumerate(self.tyre_rates)))
        if self.pit_model is not None:
            reference = int(race_df["circuit_reference_round"].iloc[0])
            self._pit_loss_s = float(predict_pit_time(self.pit_model, reference)["net_loss_s"])
            self._pit_loss_source = "training-only pit-time model"

    def _energy_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                obs,
                np.asarray(
                    [self.energy_mj / self.profile.capacity_mj, self.energy_tyre_loss_s],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset battery and additional stint wear."""
        self.energy_mj, self.energy_tyre_loss_s, self._energy_mode = self.profile.initial_mj, 0.0, 1
        obs, info = super().reset(seed=seed, options=options)
        return self._energy_obs(obs), info

    def _adjust_simulated_lap(self, sim_lap: float) -> float:
        factor = {
            2: self.profile.safety_car_pace_fraction,
            3: self.profile.virtual_safety_car_pace_fraction,
        }.get(self._last_track_status, 1.0)
        if factor < 1.0:
            tyre = _synthetic_deg(
                self._compound, self._tyre_life, self._degrade_rate, self._cliff_lap
            )
            sim_lap -= (1.0 - factor) * (
                self._baseline_delta + 0.3 * self._last_tire_delta + 0.7 * tyre
            )
        self.energy_mj, self._last_recovery, self._last_deployment = energy_transition(
            self.energy_mj, self._energy_mode, self.profile
        )
        self.energy_tyre_loss_s += (
            max(0.0, self._last_deployment - self.profile.requests_mj[1])
            * self.profile.excess_tyre_s_per_mj
            * factor
        )
        return sim_lap + factor * (
            (self.profile.requests_mj[1] - self._last_deployment) * self.profile.pace_s_per_mj
            + self.energy_tyre_loss_s
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance a lap and expose assumed energy quantities for analysis."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid energy action {action}")
        pit, self._energy_mode = divmod(int(action), 3)
        obs, reward, done, truncated, info = super().step(pit)
        loss = self.energy_tyre_loss_s
        if pit:
            self.energy_tyre_loss_s = 0.0
        info.update(
            energy_store_mj=self.energy_mj,
            synthetic_deployment_mj=self._last_deployment,
            synthetic_recovery_mj=self._last_recovery,
            synthetic_tyre_loss_s=loss,
            energy_mode=self._energy_mode,
        )
        return self._energy_obs(obs), reward, done, truncated, info
