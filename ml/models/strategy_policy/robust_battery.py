"""Causal, scenario-based battery control for the synthetic lap simulator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from services.simulator.energy_profile_env import EnergyProfile, energy_transition

from ml.models.strategy_policy.energy_planner import energy_features

# Share of a mode's worst regret added to its mean regret over the assumed effects.
WORST_CASE_WEIGHT = 0.25
# Costs closer than this are equal: the difference is rounding, not a preference.
TIE_TOLERANCE_S = 1e-9
# A release charge this close to a point of the 0.1 MJ grid counts as that point.
GRID_ROUNDING = 1e-6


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
    return counts / counts.sum(axis=1, keepdims=True)  # type: ignore[no-any-return]


def expected_action_values(
    pits: tuple[bool, ...],
    profile: EnergyProfile,
    transitions: np.ndarray,
    *,
    gate_release_mj: float | None = None,
) -> np.ndarray:
    """Find modeled costs at every lap using only the previous flag state.

    Future flags are averaged over a training-fitted Markov model; actual future
    race flags are never passed to the planner.

    Without ``gate_release_mj`` every mode is planned freely on every later lap.
    With it, the plan follows a deployment gate that authorizes every push itself.
    A suggested push runs as balanced deployment. On the final lap of the race the
    gate pushes whatever is suggested, if the lap before was clear, the car does
    not pit and the store holds at least ``gate_release_mj``. Pushes that the gate
    grants on evidence from completed laps are not planned, and neither is its
    tyre-risk budget.

    Args:
        pits: Whether the car pits on each remaining lap.
        profile: Assumed energy budgets and effects.
        transitions: One-lap flag transition probabilities between clear,
            safety-car and virtual-safety-car laps.
        gate_release_mj: Store level from which the gate pushes on the final lap,
            or None to plan every mode freely.

    Returns:
        Costs in seconds of shape (lap, status, charge, mode), with charge in
        0.1 MJ units. The mode is the one executed when planning freely and the
        one suggested to the gate otherwise.

    Raises:
        ValueError: If the schedule, the transition matrix, the release charge or
            the profile's alignment with the charge grid is invalid.
    """
    matrix = np.asarray(transitions, dtype=float)
    if not pits or matrix.shape != (3, 3) or (matrix < 0).any():
        raise ValueError("Invalid schedule or flag transition matrix")
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Flag transition probabilities must sum to one")
    if gate_release_mj is not None and not (math.isfinite(gate_release_mj) and gate_release_mj > 0):
        raise ValueError("The gate's release charge must be a positive finite energy")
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
    release_index = (
        None if gate_release_mj is None else math.ceil(gate_release_mj * 10 - GRID_ROUNDING)
    )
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
        executed = np.einsum("ij,jka->ika", matrix, per_status)
        if release_index is None:
            result[lap] = executed
        else:
            result[lap] = executed[:, :, [0, 1, 1]]
            if lap == len(pits) - 1 and not pits[lap]:
                released = executed[0, release_index:, 2]
                result[lap, 0, release_index:, :] = released[:, None]
        future = result[lap].min(axis=2)
        future_wear_factor = matrix @ duration
    return result


def withhold_ungated_modes(regret: np.ndarray) -> np.ndarray:
    """Keep only the labels a network can act on behind a deployment gate.

    A push is the gate's decision, so it is never a label. A save is a label only
    where it is strictly better than balanced deployment. Where the two cost the
    same, the plan is indifferent between spending the store now and later, and a
    network that keeps choosing to save never spends it.

    Args:
        regret: Regret of each suggested mode in seconds, modes on the last axis.

    Returns:
        A copy in which a withheld mode has infinite regret, so that no label
        falls on it.
    """
    targets = np.array(regret, dtype=float)
    no_gain = targets[..., 0] >= targets[..., 1] - TIE_TOLERANCE_S
    targets[..., 0] = np.where(no_gain, np.inf, targets[..., 0])
    targets[..., 2] = np.inf
    return targets


def robust_mode_targets(
    pits: tuple[bool, ...],
    profile: EnergyProfile,
    transitions: np.ndarray,
    *,
    wear_factors: Sequence[float],
    pace_factors: Sequence[float],
    gate_release_mj: float | None = None,
) -> np.ndarray:
    """Score each mode by its regret over assumed tyre and pace effects.

    The plan is solved once for every pair of factors. A mode's target is its mean
    regret plus a share of its worst regret, so that one bad assumption counts.

    Args:
        pits: Whether the car pits on each remaining lap.
        profile: Assumed energy budgets and effects at their nominal strength.
        transitions: One-lap flag transition probabilities between clear,
            safety-car and virtual-safety-car laps.
        wear_factors: Multipliers of the profile's tyre effect.
        pace_factors: Multipliers of the profile's pace effect.
        gate_release_mj: As for ``expected_action_values``. When given, the modes
            a network cannot act on are withheld (``withhold_ungated_modes``).

    Returns:
        Targets in seconds of shape (lap, status, charge, mode). Lower is better,
        and an infinite target marks a mode that is never labelled.
    """
    costs = np.stack(
        [
            expected_action_values(
                pits,
                replace(
                    profile,
                    excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * wear_factor,
                    pace_s_per_mj=profile.pace_s_per_mj * pace_factor,
                ),
                transitions,
                gate_release_mj=gate_release_mj,
            )
            for wear_factor in wear_factors
            for pace_factor in pace_factors
        ]
    )
    regrets = costs - costs.min(axis=-1, keepdims=True)
    robust: np.ndarray = regrets.mean(axis=0) + WORST_CASE_WEIGHT * regrets.max(axis=0)
    return robust if gate_release_mj is None else withhold_ungated_modes(robust)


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
