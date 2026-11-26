"""Causal alignment and validation of optional measured energy records."""

import pandas as pd
import pytest
from ml.pipelines.energy_data import join_measured_energy


def frames():
    keys = {
        "year": [2026, 2026, 2026, 2022],
        "round_number": [21, 21, 21, 1],
        "session": ["R"] * 4,
        "driver_number": ["1"] * 4,
        "lap_number": [1, 2, 4, 1],
    }
    laps = pd.DataFrame(keys)
    energy = laps.iloc[:3].copy()
    energy["energy_store_start_fraction"] = [0.8, 0.6, 0.4]
    energy["deployment_mj"] = [1.0, 2.0, 3.0]
    energy["recovery_mj"] = [0.5, 1.5, 2.5]
    return laps, energy


def test_current_lap_totals_are_not_exposed_and_gaps_do_not_carry_forward():
    laps, energy = frames()
    result = join_measured_energy(laps, energy)
    assert "deployment_mj" not in result
    assert pd.isna(result.loc[0, "previous_deployment_mj"])
    assert result.loc[1, "previous_deployment_mj"] == 1.0
    assert result.loc[1, "previous_recovery_mj"] == 0.5
    assert pd.isna(result.loc[2, "previous_deployment_mj"])
    assert pd.isna(result.loc[3, "energy_store_start_fraction"])


def test_future_measurements_do_not_change_earlier_features():
    laps, energy = frames()
    original = join_measured_energy(laps, energy)
    energy.loc[1:, ["deployment_mj", "recovery_mj"]] = 99
    changed = join_measured_energy(laps, energy)
    pd.testing.assert_series_equal(original.iloc[0], changed.iloc[0])
    pd.testing.assert_series_equal(original.iloc[1], changed.iloc[1])


@pytest.mark.parametrize("failure", ["duplicate", "orphan", "old", "fraction", "infinite"])
def test_invalid_energy_is_rejected(failure):
    laps, energy = frames()
    if failure == "duplicate":
        energy = pd.concat([energy, energy.iloc[[0]]])
    elif failure == "orphan":
        energy.loc[0, "lap_number"] = 99
    elif failure == "old":
        energy.loc[0, "year"] = 2022
    elif failure == "fraction":
        energy.loc[0, "energy_store_start_fraction"] = 1.1
    else:
        energy.loc[0, "deployment_mj"] = float("inf")
    with pytest.raises(ValueError, match=r"Duplicate|absent|2023|fraction|Invalid"):
        join_measured_energy(laps, energy)
