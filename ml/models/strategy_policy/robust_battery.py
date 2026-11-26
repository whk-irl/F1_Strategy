"""Causal, scenario-based battery control for the synthetic lap simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from services.simulator.energy_profile_env import EnergyProfile, energy_transition

from ml.models.strategy_policy.energy_planner import energy_features


def status_index(status: int) -> int:
    """Map recorded flags to green, safety-car or virtual-safety-car state."""
    return {2: 1, 3: 2}.get(status, 0)


def fit_status_transitions(training: pd.DataFrame) -> np.ndarray:
    """Fit smoothed one-lap flag transitions from training races only."""
    counts = np.full((3, 3), 0.5, dtype=float)
    events = training.groupby(["year", "round_number", "session", "driver_number"])
    for _, rows in events:
        rows = rows.sort_values("lap_number")
        laps = rows.lap_number.to_numpy()
        statuses = [status_index(int(x)) if pd.notna(x) else 0 for x in rows.track_status_encoded]
        for i in range(1, len(laps)):
            if laps[i] == laps[i - 1] + 1:
                counts[statuses[i - 1], statuses[i]] += 1
    return counts / counts.sum(axis=1, keepdims=True)


def expected_action_values(
    pits: tuple[bool, ...], profile: EnergyProfile, transitions: np.ndarray
) -> np.ndarray:
    """Find modeled costs at every lap using only the previous flag state.

    Future flags are averaged over a training-fitted Markov model; actual future
    race flags are never passed to the planner. Values have shape (lap, status,
    charge, action), with charge in 0.1 MJ units.
    """
    matrix = np.asarray(transitions, dtype=float)
    if not pits or matrix.shape != (3, 3) or (matrix < 0).any():
        raise ValueError("Invalid schedule or flag transition matrix")
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Flag transition probabilities must sum to one")
    capacity = round(profile.capacity_mj * 10)
    if not np.isclose(capacity / 10, profile.capacity_mj):
        raise ValueError("Capacity must align with the charge grid")
    next_charge = np.empty((capacity + 1, 3), dtype=int)
    delivered = np.empty((capacity + 1, 3), dtype=float)
    for charge in range(capacity + 1):
        for mode in range(3):
            after, _, energy = energy_transition(charge / 10, mode, profile)
            index = round(after * 10)
            if not np.isclose(index / 10, after, atol=1e-7):
                raise ValueError("Energy transitions must align with the charge grid")
            next_charge[charge, mode] = index
            delivered[charge, mode] = energy
    factors = np.array(
        [1.0, profile.safety_car_pace_fraction, profile.virtual_safety_car_pace_fraction]
    )
    pace = (profile.requests_mj[1] - delivered) * profile.pace_s_per_mj
    wear = np.maximum(0.0, delivered - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
    future = np.zeros((3, capacity + 1), dtype=float)
    future_wear_factor = np.zeros(3, dtype=float)
    result = np.empty((len(pits), 3, capacity + 1, 3), dtype=float)
    for lap in range(len(pits) - 1, -1, -1):
        duration = factors + (0.0 if pits[lap] else matrix @ future_wear_factor)
        per_status = np.empty((3, capacity + 1, 3), dtype=float)
        for status in range(3):
            per_status[status] = (
                factors[status] * pace
                + factors[status] * duration[status] * wear
                + future[status, next_charge]
            )
        result[lap] = np.einsum("ij,jka->ika", matrix, per_status)
        future = result[lap].min(axis=2)
        future_wear_factor = matrix @ duration
    return result


@dataclass(frozen=True)
class PriorEnergyObservation:
    """Battery observations from a completed lap, not latent scenario inputs."""

    charge_before_mj: float
    mode: int
    recovered_mj: float


def robust_features(
    charge: float,
    capacity: float,
    pits: tuple[bool, ...],
    last_status: int,
    previous: PriorEnergyObservation | None,
) -> np.ndarray:
    """Encode current charge, previous completed-lap information and pit plan."""
    status = status_index(last_status)
    flags = [float(status == i) for i in range(3)]
    modes = [float(previous is not None and previous.mode == i) for i in range(3)]
    telemetry = [
        float(previous is not None),
        previous.charge_before_mj / capacity if previous is not None else 0.0,
        previous.recovered_mj / capacity if previous is not None else 0.0,
    ]
    return np.concatenate(
        [energy_features(charge, capacity, pits), flags, modes, telemetry]
    ).astype(np.float32)
