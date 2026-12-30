"""Check that race-mode deployment does not reuse stale or malformed evidence."""

import math

import pytest
from ml.models.strategy_policy.adaptive_battery import RaceBatteryGate
from ml.models.strategy_policy.robust_battery import PriorEnergyObservation
from services.simulator.energy_profile_env import EnergyProfile, energy_transition

HIGH = PriorEnergyObservation(2.0, 1, 3.6)


def completed(gate, lap, mode=1, relative=0.1, *, status=0, pit=False, observations=None):
    gate.observe(
        mode=mode,
        relative_laps_s=observations
        if observations is not None
        else {"2": relative, "3": relative},
        status=status,
        pit=pit,
        deployed_mj=3.6 if mode == 2 else 2.4,
        balanced_request_mj=2.4,
        lap_number=lap,
    )


def confirm(gate):
    completed(gate, 1)
    completed(gate, 2)
    assert gate.choose(1, 3.5, 0, HIGH, 10, False) == 2
    completed(gate, 3, 2, -0.3)
    assert gate._pace_confirmed


def test_nonfinite_followup_evidence_stops_deployment():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    assert gate.choose(1, 3.5, 0, HIGH, 8, False) == 2
    completed(gate, 4, 2, observations={"2": math.nan, "3": -0.4, "4": math.inf})
    assert gate.monitoring_stops == 1
    assert gate.choose(2, 3.5, 0, HIGH, 7, False) == 1


@pytest.mark.parametrize(
    ("status", "pit"), [(0, True), (1, False), (2, False), (3, False), (4, False)]
)
def test_pit_or_neutralization_requires_new_reference_laps(status, pit):
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    spent = gate.risk_spent_s
    completed(gate, 4, status=status, pit=pit)
    assert gate.choose(1, 3.5, 0, HIGH, 9, False) == 1
    assert gate.risk_spent_s == spent
    assert not gate._samples
    assert not gate._pace_confirmed


def test_nonconsecutive_lap_cannot_confirm_pending_probe():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    completed(gate, 1)
    completed(gate, 2)
    assert gate.choose(1, 3.5, 0, HIGH, 10, False) == 2
    completed(gate, 4, 2, -10.0)
    assert not gate._pace_confirmed
    assert gate.choose(1, 3.5, 0, HIGH, 9, False) == 1


def test_missing_opponent_observation_breaks_reference_sequence():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    completed(gate, 1)
    completed(gate, 2, observations={"2": math.nan, "3": 0.1})
    completed(gate, 3)
    assert gate.choose(1, 3.5, 0, HIGH, 10, False) == 1


@pytest.mark.parametrize("recovered", [2.4, math.nan, math.inf])
def test_previous_high_recovery_does_not_latch_forever(recovered):
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    prior = PriorEnergyObservation(2.0, 2, recovered)
    assert gate.choose(2, 2.8, 0, prior, 8, False) == 1
    assert not gate._pace_confirmed


def test_saturated_store_preserves_existing_recovery_evidence_on_clean_laps():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    saturated = PriorEnergyObservation(3.8, 1, 2.4)
    assert gate.choose(1, 3.5, 0, saturated, 8, False) == 2
    assert gate._high_recovery_seen
    assert gate._pace_confirmed


def test_saturation_alone_does_not_establish_high_recovery():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    completed(gate, 1)
    completed(gate, 2)
    saturated = PriorEnergyObservation(3.8, 1, 2.4)
    assert gate.choose(1, 3.5, 0, saturated, 8, False) == 1
    assert not gate._high_recovery_seen


@pytest.mark.parametrize("initial", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("recovery", [3.0, 3.2, 3.6, 4.8])
def test_high_recovery_witness_survives_lap_that_first_fills_store(initial, recovery):
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    profile = EnergyProfile(initial_mj=initial, recovery_mj=recovery)
    charge = profile.initial_mj
    previous = None
    for lap in range(1, 5):
        # Stay outside the probe window to test clean balanced transitions.
        assert gate.choose(1, charge, 0, previous, 20, False) == 1
        if lap >= 2:
            assert gate._high_recovery_seen
        before = charge
        charge, recovered, deployed = energy_transition(charge, 1, profile)
        gate.observe(
            mode=1,
            relative_laps_s={"2": 0.1, "3": 0.1},
            status=0,
            pit=False,
            deployed_mj=deployed,
            balanced_request_mj=profile.requests_mj[1],
            lap_number=lap,
        )
        previous = PriorEnergyObservation(before, 1, recovered)
    assert gate.choose(1, charge, 0, previous, 10, False) == 2


def test_saturation_comparison_tolerates_transition_roundoff():
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    prior = PriorEnergyObservation(3.2, 1, 2.6)
    gate.choose(1, 3.4 - 5e-10, 0, prior, 8, False)
    assert gate._high_recovery_seen
    assert gate._pace_confirmed


@pytest.mark.parametrize(
    ("before", "mode", "recovered"),
    [(math.nan, 1, 3.6), (math.inf, 1, 3.6), (-1.0, 1, 3.6), (3.8, 1, -0.1), (3.8, 9, 3.6)],
)
def test_invalid_prior_clears_previously_confirmed_recovery(before, mode, recovered):
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    assert gate.choose(2, 3.5, 0, PriorEnergyObservation(before, mode, recovered), 8, False) == 1
    assert not gate._high_recovery_seen
    assert not gate._pace_confirmed


@pytest.mark.parametrize(("status", "pit"), [(0, True), (2, False), (3, False)])
def test_saturation_cannot_preserve_recovery_across_a_context_reset(status, pit):
    gate = RaceBatteryGate(tyre_risk_budget_s=3.6)
    confirm(gate)
    spent = gate.risk_spent_s
    completed(gate, 4, status=status, pit=pit)
    saturated = PriorEnergyObservation(3.8, 1, 2.4)
    assert gate.choose(1, 3.5, 0, saturated, 8, False) == 1
    assert not gate._high_recovery_seen
    assert gate.risk_spent_s == spent


def test_resetting_evidence_does_not_refund_tyre_risk_budget():
    gate = RaceBatteryGate(tyre_risk_budget_s=0.5)
    completed(gate, 1)
    completed(gate, 2)
    assert gate.choose(1, 3.5, 0, HIGH, 12, False) == 2
    completed(gate, 3, 2, -0.3)
    spent = gate.risk_spent_s
    completed(gate, 4, pit=True)
    completed(gate, 5)
    completed(gate, 6)
    assert gate.choose(1, 3.5, 0, HIGH, 12, False) == 1
    assert gate.risk_spent_s == spent


@pytest.mark.parametrize(("status", "pit"), [(0, True), (1, False), (2, False), (3, False)])
def test_terminal_push_does_not_bypass_pit_or_previous_flag(status, pit):
    assert RaceBatteryGate().choose(1, 2.0, status, None, 1, pit) == 1


def test_duplicate_completed_lap_is_rejected_without_reusing_it():
    gate = RaceBatteryGate()
    completed(gate, 1)
    with pytest.raises(ValueError, match="once"):
        completed(gate, 1)
    assert len(gate._samples) == 1
