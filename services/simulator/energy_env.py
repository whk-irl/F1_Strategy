"""Assumption-driven battery and tyre interactions for research only.

The values below are illustrative, not measured telemetry or FIA compliance.
The recorded opponent field never reacts to the agent's actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from gymnasium import spaces

from services.simulator.env import OBS_DIM, F1RaceEnv


@dataclass(frozen=True)
class EnergyAssumptions:
    """Synthetic lap-scale energy and tyre response; units are MJ and seconds."""

    capacity_mj: float = 4.0
    initial_mj: float = 2.0
    recovery_mj: tuple[float, float, float] = (1.2, 0.8, 0.5)
    request_mj: tuple[float, float, float] = (0.3, 0.8, 1.4)
    pace_seconds_per_mj: float = 0.4
    tyre_seconds_per_excess_mj: float = 0.02

    def __post_init__(self) -> None:
        """Reject invalid assumptions before generating simulations."""
        values = (
            self.capacity_mj,
            self.initial_mj,
            *self.recovery_mj,
            *self.request_mj,
            self.pace_seconds_per_mj,
            self.tyre_seconds_per_excess_mj,
        )
        if (
            len(self.recovery_mj) != 3
            or len(self.request_mj) != 3
            or not all(np.isfinite(x) and x >= 0 for x in values)
            or self.capacity_mj <= 0
            or self.initial_mj > self.capacity_mj
        ):
            raise ValueError("Invalid synthetic energy assumptions")


class EnergyRaceEnv(F1RaceEnv):
    """Combine four pit actions with conserve, balanced and push energy modes.

    Energy is recovered then deployed subject to storage capacity. Additional
    tyre loss accumulates within a stint and is reset after a pit stop. Both
    response coefficients are synthetic and must be varied in evaluation.
    """

    def __init__(
        self, *args: Any, assumptions: EnergyAssumptions | None = None, **kwargs: Any
    ) -> None:
        if kwargs.get("replay_mode", False):
            raise ValueError("Recorded-time replay cannot validate energy interventions")
        self.assumptions = assumptions or EnergyAssumptions()
        super().__init__(*args, **kwargs)
        self.action_space = spaces.Discrete(12)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM + 2,), dtype=np.float32)
        self.energy_mj = self.assumptions.initial_mj
        self.energy_tyre_loss_s = 0.0
        self._energy_mode = 1
        self._last_deployment_mj = 0.0

    def _energy_obs(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                obs,
                np.asarray(
                    [self.energy_mj / self.assumptions.capacity_mj, self.energy_tyre_loss_s],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset simulated energy and stint wear for each episode."""
        self.energy_mj = self.assumptions.initial_mj
        self.energy_tyre_loss_s = 0.0
        self._energy_mode = 1
        obs, info = super().reset(seed=seed, options=options)
        return self._energy_obs(obs), info

    def _adjust_simulated_lap(self, sim_lap: float) -> float:
        a = self.assumptions
        available = min(a.capacity_mj, self.energy_mj + a.recovery_mj[self._energy_mode])
        deployed = min(available, a.request_mj[self._energy_mode])
        self.energy_mj = available - deployed
        self._last_deployment_mj = deployed
        pace_delta = (a.request_mj[1] - deployed) * a.pace_seconds_per_mj
        self.energy_tyre_loss_s += (
            max(0.0, deployed - a.request_mj[1]) * a.tyre_seconds_per_excess_mj
        )
        return sim_lap + pace_delta + self.energy_tyre_loss_s

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply an energy mode and a pit decision at the beginning of the lap."""
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid energy action {action}")
        pit, self._energy_mode = divmod(int(action), 3)
        obs, reward, terminated, truncated, info = super().step(pit)
        if pit:
            self.energy_tyre_loss_s = 0.0
        info.update(
            energy_store_mj=self.energy_mj,
            synthetic_deployment_mj=self._last_deployment_mj,
            synthetic_tyre_loss_s=self.energy_tyre_loss_s,
            energy_mode=self._energy_mode,
        )
        return self._energy_obs(obs), reward, terminated, truncated, info
