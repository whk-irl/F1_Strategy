"""Nominal, lap-scale energy planning for a fixed prospective pit schedule.

This is an optimizer for the explicitly synthetic EnergyRaceEnv, not a model of
real ERS control or proof of regulatory compliance.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from services.simulator.energy_env import EnergyAssumptions


def energy_features(charge_mj: float, capacity_mj: float, pits: tuple[bool, ...]) -> np.ndarray:
    """Encode the known nominal stop schedule without using future race observations."""
    stops = [i + 1 for i, pit in enumerate(pits) if pit]
    next_stop = stops[0] if stops else len(pits)
    second_stop = stops[1] if len(stops) > 1 else len(pits)
    return np.asarray(
        [charge_mj / capacity_mj, len(pits) / 90.0, next_stop / 90.0, second_stop / 90.0],
        dtype=np.float32,
    )


@lru_cache(maxsize=512)
def energy_action_values(
    pits: tuple[bool, ...], assumptions: EnergyAssumptions, units_per_mj: int = 10
) -> tuple[tuple[float, float, float], ...]:
    """Return first-lap action costs for each charge grid point.

    Future pit decisions are produced only by the baseline's nominal planner.
    Tyre wear added on a lap persists through that in-lap, then resets at a pit.
    Energy transitions must land exactly on the specified grid.
    """
    if not pits or units_per_mj < 1:
        raise ValueError("A nonempty pit schedule and positive charge resolution are required")

    def to_units(value: float) -> int:
        units = round(value * units_per_mj)
        if not np.isclose(units / units_per_mj, value, atol=1e-8):
            raise ValueError("Energy assumptions do not align with the charge grid")
        return int(units)

    cap = to_units(assumptions.capacity_mj)
    recovery = [to_units(x) for x in assumptions.recovery_mj]
    requests = [to_units(x) for x in assumptions.request_mj]
    next_values = np.zeros(cap + 1, dtype=float)
    first_costs = np.empty((cap + 1, 3), dtype=float)
    distance_to_pit = 0
    for pit in reversed(pits):
        distance_to_pit = 1 if pit else distance_to_pit + 1
        costs = np.empty((cap + 1, 3), dtype=float)
        for stored in range(cap + 1):
            for mode in range(3):
                available = min(cap, stored + recovery[mode])
                deployed = min(available, requests[mode])
                charge_after = available - deployed
                deploy_mj = deployed / units_per_mj
                pace = (assumptions.request_mj[1] - deploy_mj) * assumptions.pace_seconds_per_mj
                wear = (
                    max(0.0, deploy_mj - assumptions.request_mj[1])
                    * assumptions.tyre_seconds_per_excess_mj
                    * distance_to_pit
                )
                costs[stored, mode] = pace + wear + next_values[charge_after]
        next_values = costs.min(axis=1)
        first_costs = costs
    return tuple(tuple(float(x) for x in row) for row in first_costs)  # type: ignore[misc]


def best_energy_action(
    charge_mj: float, pits: tuple[bool, ...], assumptions: EnergyAssumptions
) -> int:
    """Choose a minimum-time energy mode on the exact model grid."""
    index = round(charge_mj * 10)
    if not np.isclose(index / 10.0, charge_mj, atol=1e-6):
        raise ValueError("Charge does not align with the planner grid")
    if not 0 <= index <= round(assumptions.capacity_mj * 10):
        raise ValueError("Charge is outside the energy-store capacity")
    values = energy_action_values(pits, assumptions)[index]
    return int(np.argmin(values))
