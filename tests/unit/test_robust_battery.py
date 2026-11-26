"""Check causal flag modeling and the synthetic battery teacher."""

import numpy as np
import pandas as pd
import pytest
from ml.models.strategy_policy.robust_battery import (
    PriorEnergyObservation,
    expected_action_values,
    fit_status_transitions,
    robust_features,
)
from services.simulator.energy_profile_env import EnergyProfile, energy_transition


def test_teacher_matches_exhaustive_one_lap_expected_cost():
    profile = EnergyProfile(recovery_mj=1.2, excess_tyre_s_per_mj=0.03)
    transitions = np.array([[0.6, 0.3, 0.1], [0.4, 0.6, 0.0], [0.5, 0.0, 0.5]])
    values = expected_action_values((False,), profile, transitions)
    factors = [1.0, 0.2, 0.5]
    for status in range(3):
        for mode in range(3):
            _, _, deployed = energy_transition(2.0, mode, profile)
            pace = (profile.requests_mj[1] - deployed) * profile.pace_s_per_mj
            wear = max(0.0, deployed - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
            cost = sum(
                transitions[status, i] * (factor * pace + factor**2 * wear)
                for i, factor in enumerate(factors)
            )
            assert values[0, status, 20, mode] == pytest.approx(cost)


def test_previous_observations_not_future_flags_define_features():
    previous = PriorEnergyObservation(2.0, 0, 1.2)
    vector = robust_features(2.4, 4.0, (False, True), 2, previous)
    assert len(vector) == 13
    assert vector[4:7].tolist() == [0.0, 1.0, 0.0]
    assert vector[7:10].tolist() == [1.0, 0.0, 0.0]
    assert vector[-3:].tolist() == pytest.approx([1.0, 0.5, 0.3])


def test_conserve_can_save_energy_when_safety_car_is_likely():
    profile = EnergyProfile(recovery_mj=1.2)
    matrix = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    costs = expected_action_values((False,) * 8, profile, matrix)
    assert costs[0, 1, 10, 0] < min(costs[0, 1, 10, 1:])
    assert costs[0, 0, 10, 0] == pytest.approx(costs[0, 0, 10, 1])


@pytest.mark.parametrize("pit_first", [False, True])
def test_two_lap_cost_matches_exhaustive_energy_and_wear(pit_first):
    profile = EnergyProfile(recovery_mj=2.4, excess_tyre_s_per_mj=0.03)
    matrix = np.eye(3)
    costs = expected_action_values((pit_first, False), profile, matrix)
    for first in range(3):
        charge, _, deployed = energy_transition(2.0, first, profile)
        wear = max(0.0, deployed - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
        first_cost = (profile.requests_mj[1] - deployed) * profile.pace_s_per_mj + wear
        later = []
        for second in range(3):
            _, _, delivered = energy_transition(charge, second, profile)
            second_wear = (
                max(0.0, delivered - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
            )
            later.append(
                (profile.requests_mj[1] - delivered) * profile.pace_s_per_mj
                + second_wear
                + (0.0 if pit_first else wear)
            )
        assert costs[0, 0, 20, first] == pytest.approx(first_cost + min(later))


def test_flag_transition_fit_skips_missing_intermediate_laps():
    rows = pd.DataFrame(
        {
            "year": [2026] * 3,
            "round_number": [1] * 3,
            "session": ["R"] * 3,
            "driver_number": ["1"] * 3,
            "lap_number": [1, 2, 4],
            "track_status_encoded": [0, 2, 0],
        }
    )
    matrix = fit_status_transitions(rows)
    assert np.allclose(matrix.sum(axis=1), 1.0)
    assert matrix[0, 1] == pytest.approx(1.5 / 2.5)
    assert matrix[1].tolist() == pytest.approx([1 / 3] * 3)
