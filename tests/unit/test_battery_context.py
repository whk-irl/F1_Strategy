"""Protect the race horizon and stop assumptions used by battery previews."""

import pytest
from services.frontend.battery_context import BatteryAssumptions, BatteryRaceContext


def test_finish_and_pit_are_relative_to_completed_laps():
    context = BatteryRaceContext(
        session_key=11436,
        label="Abu Dhabi",
        total_laps=58,
        completed_laps=40,
        distance_source="official timetable",
    )
    assert context.remaining_laps == 18
    assert context.relative_pit_lap(45) == 5
    assert context.relative_pit_lap(0) == 0
    with pytest.raises(ValueError, match="ahead"):
        context.relative_pit_lap(40)
    with pytest.raises(ValueError, match="ahead"):
        context.relative_pit_lap(58)


def test_no_extra_terminal_lap_after_finish():
    with pytest.raises(ValueError, match="race is complete"):
        BatteryRaceContext(
            session_key=11436,
            label="Abu Dhabi",
            total_laps=58,
            completed_laps=58,
            distance_source="official timetable",
        )


def test_nonfinite_and_fractional_context_inputs_are_rejected():
    values = {"recovery": 2.4, "pace": 0.4, "tyre": 0.01, "charge": 2.0}
    with pytest.raises(ValueError, match="finite number"):
        BatteryAssumptions(**{**values, "charge": float("nan")})
    with pytest.raises(ValueError, match="valid integer"):
        BatteryAssumptions(**values, completed_laps=1.5)
