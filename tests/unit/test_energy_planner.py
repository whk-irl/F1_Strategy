"""Check nominal planning against exhaustive short-horizon trajectories."""

from itertools import product

import numpy as np
import pytest
from ml.models.strategy_policy.energy_planner import best_energy_action, energy_action_values
from services.simulator.energy_env import EnergyAssumptions


def rollout(modes, pits, assumptions):
    charge, wear, total = 2.0, 0.0, 0.0
    for mode, pit in zip(modes, pits, strict=True):
        available = min(assumptions.capacity_mj, charge + assumptions.recovery_mj[mode])
        deployment = min(available, assumptions.request_mj[mode])
        charge = available - deployment
        wear += max(0.0, deployment - assumptions.request_mj[1]) * (
            assumptions.tyre_seconds_per_excess_mj
        )
        total += (assumptions.request_mj[1] - deployment) * assumptions.pace_seconds_per_mj + wear
        if pit:
            wear = 0.0
    return total


@pytest.mark.parametrize("pits", [(False, False, False), (False, True, False, False)])
def test_planner_matches_exhaustive_search(pits):
    assumptions = EnergyAssumptions()
    costs = energy_action_values(pits, assumptions)[20]
    brute = [
        min(
            rollout((first, *rest), pits, assumptions)
            for rest in product(range(3), repeat=len(pits) - 1)
        )
        for first in range(3)
    ]
    assert np.allclose(costs, brute)
    assert costs[best_energy_action(2.0, pits, assumptions)] == pytest.approx(min(brute))


def test_rejects_unrepresentable_charge():
    with pytest.raises(ValueError, match="grid"):
        best_energy_action(1.23, (False,), EnergyAssumptions())
