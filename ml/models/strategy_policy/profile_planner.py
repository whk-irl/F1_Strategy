"""Energy planning under the telemetry-bounded lap model."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from services.simulator.energy_profile_env import EnergyProfile, energy_transition


@lru_cache(maxsize=256)
def profile_action_values(
    pits: tuple[bool, ...], profile: EnergyProfile, units_per_mj: int = 10
) -> tuple[tuple[float, float, float], ...]:
    """Return modeled first-step costs for grid states, honoring storage bounds."""
    if not pits or units_per_mj < 1:
        raise ValueError("A nonempty pit schedule and positive grid are required")
    capacity = round(profile.capacity_mj * units_per_mj)
    if not np.isclose(capacity / units_per_mj, profile.capacity_mj):
        raise ValueError("Capacity does not align with the grid")
    transitions = []
    for charge in range(capacity + 1):
        actions = []
        for mode in range(3):
            after, _, deployed = energy_transition(charge / units_per_mj, mode, profile)
            index = round(after * units_per_mj)
            if not np.isclose(index / units_per_mj, after, atol=1e-7):
                raise ValueError("Energy transition does not align with the grid")
            actions.append((index, deployed))
        transitions.append(actions)
    future = np.zeros(capacity + 1, dtype=float)
    first = np.empty((capacity + 1, 3), dtype=float)
    distance = 0
    for pit in reversed(pits):
        distance = 1 if pit else distance + 1
        costs = np.empty((capacity + 1, 3), dtype=float)
        for charge, actions in enumerate(transitions):
            for mode, (after, deployed) in enumerate(actions):
                pace = (profile.requests_mj[1] - deployed) * profile.pace_s_per_mj
                wear = max(0.0, deployed - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
                costs[charge, mode] = pace + wear * distance + future[after]
        future = costs.min(axis=1)
        first = costs
    return tuple(tuple(float(x) for x in row) for row in first)  # type: ignore[misc]
