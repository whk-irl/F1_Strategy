"""Tests for chronological energy accounting and nominal planning."""

from itertools import product

import numpy as np
import pytest
from ml.models.strategy_policy.profile_planner import profile_action_values
from ml.pipelines.policy import DynamicProgramming
from services.simulator.energy_profile_env import EnergyProfile, energy_transition


def test_storage_conservation_and_interleaving():
    profile = EnergyProfile()
    for charge in (0.0, 2.0, 4.0):
        for mode in range(3):
            end, recovered, deployed = energy_transition(charge, mode, profile)
            assert 0 <= end <= profile.capacity_mj
            assert charge + recovered - deployed == pytest.approx(end)
            assert recovered <= profile.recovery_mj
            assert deployed <= profile.requests_mj[mode]
    assert energy_transition(4.0, 2, profile)[2] > 4.0 - energy_transition(4.0, 2, profile)[0]


def test_planner_matches_exhaustive_energy_trajectories():
    profile = EnergyProfile()
    pits = (False, True, False)
    values = profile_action_values(pits, profile)[20]

    def cost(modes):
        charge, wear, total = 2.0, 0.0, 0.0
        for mode, pit in zip(modes, pits, strict=True):
            charge, _, deployed = energy_transition(charge, mode, profile)
            wear += max(0.0, deployed - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
            total += (profile.requests_mj[1] - deployed) * profile.pace_s_per_mj + wear
            if pit:
                wear = 0.0
        return total

    brute = [min(cost((mode, *rest)) for rest in product(range(3), repeat=2)) for mode in range(3)]
    assert np.allclose(values, brute)


def test_sprint_planner_does_not_require_two_compounds():
    sprint = DynamicProgramming(None, require_two_compounds=False)
    race = DynamicProgramming(None, require_two_compounds=True)
    assert sprint.value(0, 1, 1, 2)[0] == 0.0
    assert race.value(0, 1, 1, 2)[0] == 1e6
    sprint.value.cache_clear()
