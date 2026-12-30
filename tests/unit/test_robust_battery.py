"""Check causal flag modeling and the synthetic battery teacher."""

import numpy as np
import pandas as pd
import pytest
from ml.models.strategy_policy.robust_battery import (
    PriorEnergyObservation,
    expected_action_values,
    fit_status_transitions,
    robust_features,
    robust_mode_targets,
    withhold_ungated_modes,
)
from services.simulator.energy_profile_env import EnergyProfile, energy_transition

# Green, safety-car and VSC rows as fitted on the 2026 training rounds.
FITTED = np.array([[0.969, 0.008, 0.023], [0.207, 0.792, 0.001], [0.469, 0.001, 0.530]])
RELEASE_MJ = 1.2
ONE_STOP = tuple(lap == 25 for lap in range(1, 58))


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


def test_gate_aware_teacher_costs_a_push_suggestion_as_balanced():
    profile = EnergyProfile(excess_tyre_s_per_mj=0.03)
    values = expected_action_values(
        (False, True, False, False), profile, FITTED, gate_release_mj=RELEASE_MJ
    )
    assert np.array_equal(values[:-1, :, :, 2], values[:-1, :, :, 1])
    assert np.array_equal(values[-1, 1:, :, 2], values[-1, 1:, :, 1])
    assert np.array_equal(values[-1, 0, :12, 2], values[-1, 0, :12, 1])


def test_gate_aware_teacher_releases_the_store_on_the_final_lap():
    profile = EnergyProfile(excess_tyre_s_per_mj=0.03)
    free = expected_action_values((False,), profile, FITTED)
    gated = expected_action_values((False,), profile, FITTED, gate_release_mj=RELEASE_MJ)
    for suggested in range(3):
        assert gated[0, 0, 12:, suggested] == pytest.approx(free[0, 0, 12:, 2])
    assert gated[0, 0, :12, :2] == pytest.approx(free[0, 0, :12, :2])
    assert gated[0, 1:, :, :2] == pytest.approx(free[0, 1:, :, :2])


def test_gate_aware_teacher_does_not_release_on_a_pit_lap():
    profile = EnergyProfile(excess_tyre_s_per_mj=0.03)
    free = expected_action_values((True,), profile, FITTED)
    gated = expected_action_values((True,), profile, FITTED, gate_release_mj=RELEASE_MJ)
    assert gated[0, :, :, :2] == pytest.approx(free[0, :, :, :2])
    assert np.array_equal(gated[0, :, :, 2], gated[0, :, :, 1])


@pytest.mark.parametrize(
    ("start_mj", "expected"),
    [
        # 2.0 MJ: either mode keeps enough for the release, so a save only costs time.
        (2.0, [0.48 - 0.444, -0.444, -0.444]),
        # 0.6 MJ: only a save lifts the store to the release charge.
        (0.6, [0.48 - 0.444, 0.0, 0.0]),
    ],
)
def test_gate_aware_two_lap_cost_matches_the_gate_rule(start_mj, expected):
    profile = EnergyProfile(recovery_mj=2.4, excess_tyre_s_per_mj=0.03)
    costs = expected_action_values((False, False), profile, np.eye(3), gate_release_mj=RELEASE_MJ)
    for suggested in range(3):
        charge, _, delivered = energy_transition(start_mj, min(suggested, 1), profile)
        first = (profile.requests_mj[1] - delivered) * profile.pace_s_per_mj
        final_mode = 2 if charge >= RELEASE_MJ - 1e-9 else 1
        _, _, final = energy_transition(charge, final_mode, profile)
        wear = max(0.0, final - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj
        second = (profile.requests_mj[1] - final) * profile.pace_s_per_mj + wear
        value = costs[0, 0, round(start_mj * 10), suggested]
        assert value == pytest.approx(first + second)
        assert value == pytest.approx(expected[suggested])


def test_gate_aware_teacher_sees_no_gain_in_banking_energy_it_cannot_spend():
    profile = EnergyProfile()
    free = expected_action_values(ONE_STOP, profile, FITTED)
    gated = expected_action_values(ONE_STOP, profile, FITTED, gate_release_mj=RELEASE_MJ)
    after_safety_car, store = 1, 20
    # The unrestricted plan banks energy behind the safety car for a later push.
    assert free[11, after_safety_car, store, 0] < free[11, after_safety_car, store, 1]
    assert (gated[:-1, :, store, 0] > gated[:-1, :, store, 1]).all()
    assert (gated[-1, 1:, store, 0] > gated[-1, 1:, store, 1]).all()


def test_default_teacher_is_the_unrestricted_plan():
    profile = EnergyProfile()
    default = expected_action_values(ONE_STOP, profile, FITTED)
    explicit = expected_action_values(ONE_STOP, profile, FITTED, gate_release_mj=None)
    assert np.array_equal(default, explicit)
    # A push is planned freely: on the final lap it beats balanced deployment.
    assert (default[-1, :, 20, 2] < default[-1, :, 20, 1]).all()


def test_gate_release_charge_must_be_a_positive_finite_energy():
    for value in (0.0, -1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="release"):
            expected_action_values((False,), EnergyProfile(), FITTED, gate_release_mj=value)


def test_ungated_modes_are_withheld_from_the_labels():
    regret = np.array(
        [
            [0.0, 0.0, 0.0],  # a tie: saving gains nothing
            [0.0, 0.1, 0.1],  # saving is strictly better
            [0.2, 0.0, 0.0],  # saving is worse
            [0.05, 0.05 + 1e-12, 0.3],  # equal within rounding
        ]
    )
    targets = withhold_ungated_modes(regret)
    assert np.isinf(targets[:, 2]).all()
    assert targets[:, 1].tolist() == regret[:, 1].tolist()
    assert np.isinf(targets[[0, 2, 3], 0]).all()
    assert targets[1, 0] == 0.0
    assert regret[0].tolist() == [0.0, 0.0, 0.0]


def test_gate_aware_targets_never_label_a_push_or_a_save_without_gain():
    factors = {"wear_factors": (0.0, 1.0, 3.0), "pace_factors": (0.0, 0.5, 1.0)}
    nominal = robust_mode_targets(
        ONE_STOP, EnergyProfile(), FITTED, gate_release_mj=RELEASE_MJ, **factors
    )
    assert np.isinf(nominal[..., 2]).all()
    assert np.isfinite(nominal[..., 1]).all()
    # At nominal recovery the store never falls below its starting 2.0 MJ.
    assert np.isinf(nominal[:, :, 20:, 0]).all()
    low = robust_mode_targets(
        ONE_STOP,
        EnergyProfile(recovery_mj=1.2),
        FITTED,
        gate_release_mj=RELEASE_MJ,
        **factors,
    )
    # With scarce recovery a save behind the safety car moves energy to a clear lap,
    # an empty store has nothing to move, and after a clear lap waiting gains nothing.
    assert low[11, 1, 8, 0] == 0.0 < low[11, 1, 8, 1]
    assert np.isinf(low[11, 1, 0, 0])
    assert np.isinf(low[11, 0, 8, 0])


def test_unrestricted_targets_keep_every_mode():
    targets = robust_mode_targets(
        ONE_STOP,
        EnergyProfile(),
        FITTED,
        wear_factors=(0.0, 1.0, 3.0),
        pace_factors=(0.0, 0.5, 1.0),
    )
    assert np.isfinite(targets).all()
    assert targets.shape == (57, 3, 41, 3)
    assert (targets >= 0.0).all()
    # After a safety-car lap the unrestricted teacher prefers to bank energy.
    assert targets[11, 1, 20].argmin() == 0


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
