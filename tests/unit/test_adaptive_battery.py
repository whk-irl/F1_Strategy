"""Check that recovery and pace evidence arrive only after completed laps."""

import pandas as pd
from ml.models.strategy_policy.adaptive_battery import (
    AdaptiveBatteryGate,
    BoundedBatteryGate,
    completed_field_laps,
)
from ml.models.strategy_policy.robust_battery import PriorEnergyObservation
from services.simulator.energy_profile_env import EnergyProfile, energy_transition


def observe(gate, mode, relative, deployed=2.4, status=0):
    gate.observe(
        mode=mode,
        relative_laps_s={"2": relative, "3": relative},
        status=status,
        pit=False,
        deployed_mj=deployed,
        balanced_request_mj=2.4,
    )


def test_no_push_without_evidence_of_high_recovery():
    gate = AdaptiveBatteryGate()
    assert gate.choose(2, 4.0, 0, None, 15, False) == 1
    assert gate.choose(2, 4.0, 0, PriorEnergyObservation(2.0, 1, 2.4), 14, False) == 1


def test_one_probe_and_positive_lap_evidence_enable_high_recovery_push():
    gate = AdaptiveBatteryGate()
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    for _ in range(2):
        assert gate.choose(1, 3.5, 0, prior, 12, False) == 1
        observe(gate, 1, 0.1)
    assert gate.choose(1, 3.5, 0, prior, 10, False) == 2
    observe(gate, 2, -0.3, deployed=3.6)
    assert gate.choose(1, 3.5, 0, prior, 9, False) == 2
    assert gate.choose(0, 3.5, 2, prior, 8, False) == 0
    assert gate.probes == 1


def test_unhelpful_probe_reverts_to_safe_modes():
    gate = AdaptiveBatteryGate()
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    observe(gate, 1, 0.1)
    observe(gate, 1, 0.1)
    assert gate.choose(1, 3.5, 0, prior, 8, False) == 2
    observe(gate, 2, 0.1, deployed=3.6)
    assert gate.choose(2, 3.5, 0, prior, 7, False) == 1
    assert gate.choose(0, 3.5, 2, prior, 6, False) == 0


def test_probe_waits_until_later_in_the_stint():
    gate = AdaptiveBatteryGate()
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    observe(gate, 1, 0.1)
    observe(gate, 1, 0.1)
    assert gate.choose(2, 3.5, 0, prior, 13, False) == 1
    assert gate.choose(1, 3.5, 0, prior, 12, False) == 2


def test_reference_excludes_future_opponent_and_recorded_agent_laps():
    rows = pd.DataFrame(
        {
            "driver_number": ["1", "2", "3", "4"],
            "lap_number": [2, 2, 2, 2],
            "lap_end_time_s": [180.0, 179.0, 180.0, 181.0],
            "lap_time_s": [50.0, 89.0, 91.0, 200.0],
            "is_accurate": [True] * 4,
            "track_status_encoded": [0] * 4,
            "pit_in_this_lap": [False] * 4,
            "pit_out_this_lap": [False] * 4,
        }
    )
    assert completed_field_laps(rows, 2, 180.0, "1") == {"2": 89.0, "3": 91.0}
    assert completed_field_laps(rows, 2, 179.5, "1") == {"2": 89.0}


def test_unmatched_opponents_do_not_confirm_pace_benefit():
    gate = AdaptiveBatteryGate()
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    observe(gate, 1, 0.1)
    observe(gate, 1, 0.1)
    assert gate.choose(1, 3.5, 0, prior, 8, False) == 2
    gate.observe(
        mode=2,
        relative_laps_s={"9": -10.0, "10": -10.0},
        status=0,
        pit=False,
        deployed_mj=3.6,
        balanced_request_mj=2.4,
    )
    assert gate.choose(2, 3.5, 0, prior, 7, False) == 1
    assert gate.probes == 1


def test_bounded_gate_releases_energy_on_last_lap_and_caps_tyre_exposure():
    gate = BoundedBatteryGate()
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    observe(gate, 1, 0.1)
    observe(gate, 1, 0.1)
    assert gate.choose(1, 3.5, 0, prior, 12, False) == 2
    observe(gate, 2, -0.3, deployed=3.6)
    assert gate.choose(2, 3.5, 0, prior, 10, False) == 1
    assert gate.choose(1, 3.5, 0, prior, 3, False) == 2
    assert gate.choose(1, 3.5, 0, prior, 1, False) == 2
    assert gate.risk_spent_s <= gate.tyre_risk_budget_s
    assert gate.terminal_pushes == 1


def test_terminal_push_respects_yellow_and_insufficient_charge():
    gate = BoundedBatteryGate()
    assert gate.choose(1, 2.0, 2, None, 1, False) == 1
    assert gate.choose(1, 0.1, 0, None, 1, False) == 1
    assert gate.choose(1, 2.0, 0, None, 1, True) == 1


def test_followup_monitor_stops_when_pace_evidence_disappears():
    gate = BoundedBatteryGate(tyre_risk_budget_s=2.0)
    prior = PriorEnergyObservation(2.0, 1, 3.6)
    observe(gate, 1, 0.1)
    observe(gate, 1, 0.1)
    assert gate.choose(1, 3.5, 0, prior, 12, False) == 2
    observe(gate, 2, -0.3, deployed=3.6)
    assert gate.choose(1, 3.5, 0, prior, 10, False) == 2
    observe(gate, 2, 0.1, deployed=3.6)
    assert gate.choose(2, 3.5, 0, prior, 9, False) == 1
    assert gate.monitoring_stops == 1


def test_push_increment_never_exceeds_budgeted_request_gap():
    for recovery in (0.0, 0.6, 1.2, 2.4, 3.6, 4.8, 6.0):
        profile = EnergyProfile(recovery_mj=recovery)
        for charge_units in range(41):
            _, _, balanced = energy_transition(charge_units / 10, 1, profile)
            _, _, push = energy_transition(charge_units / 10, 2, profile)
            assert push - balanced <= 1.2 + 1e-8
