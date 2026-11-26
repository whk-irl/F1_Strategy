"""Check public telemetry proxies without implying measured energy flows."""

import pandas as pd
import pytest
from services.ingestion.energy_opportunities import energy_opportunities


def test_proxy_is_lap_bounded_and_ignores_large_sample_gaps():
    origin = pd.Timestamp("2026-03-08T00:00:00Z")
    laps = pd.DataFrame(
        {"driver_number": [1], "lap_number": [1], "date_start": [origin], "lap_duration": [3.0]}
    )
    car = pd.DataFrame(
        {
            "driver_number": [1] * 4,
            "date": [origin + pd.Timedelta(seconds=x) for x in (0, 1, 2, 10)],
            "speed": [100, 80, 80, 80],
            "brake": [100, 0, 0, 0],
            "throttle": [0, 100, 100, 100],
        }
    )
    row = energy_opportunities(laps, car).iloc[0]
    expected = 0.5 * 800 * ((100 / 3.6) ** 2 - (80 / 3.6) ** 2) / 1e6
    assert row.braking_kinetic_proxy_mj == pytest.approx(expected)
    assert row.power_limited_braking_proxy_mj == pytest.approx(expected)
    assert row.throttle_power_window_mj == pytest.approx(0.35)
    assert row.coverage_fraction == pytest.approx(2 / 3)
    assert "deployment_mj" not in row


def test_invalid_keys_and_parameters_rejected():
    with pytest.raises(ValueError, match="Missing lap fields"):
        energy_opportunities(pd.DataFrame(), pd.DataFrame())
