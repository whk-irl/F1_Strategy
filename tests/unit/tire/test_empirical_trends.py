"""Within-stint trend calibration uses clean observations and event summaries."""

import pandas as pd
import pytest
from ml.models.tire_degradation.empirical_trends import fit_stint_trends


def test_trend_recovers_known_relative_pace_slope():
    n = 8
    data = pd.DataFrame(
        {
            "year": [2026] * n,
            "round_number": [1] * n,
            "driver_number": ["1"] * n,
            "stint_number": [1] * n,
            "tyre_life_laps": list(range(2, n + 2)),
            "lap_delta_to_field_median_s": [x * 0.05 for x in range(n)],
            "compound_encoded": [1] * n,
            "is_accurate": [True] * n,
            "track_status_encoded": [0] * n,
            "pit_in_this_lap": [False] * n,
            "pit_out_this_lap": [False] * n,
        }
    )
    result = fit_stint_trends(data)
    assert result["compounds"]["1"]["median_s_per_lap"] == pytest.approx(0.05)


def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="Missing pace fields"):
        fit_stint_trends(pd.DataFrame())


def _overlapping_field(rate: float) -> pd.DataFrame:
    # Driver 1 runs one stint; driver 2 pits after lap 6, so the field's mean tyre
    # age moves partly with driver 1's. Driver 1's delta follows field-relative age.
    rows = []
    for lap in range(1, 13):
        ages = {"1": lap + 1, "2": lap + 1 if lap <= 6 else lap - 6}
        mean_age = sum(ages.values()) / 2
        for driver, age in ages.items():
            rows.append(
                {
                    "year": 2026,
                    "round_number": 1,
                    "lap_number": lap,
                    "driver_number": driver,
                    "stint_number": 1 if driver == "1" or lap <= 6 else 2,
                    "tyre_life_laps": age,
                    "lap_delta_to_field_median_s": rate * (age - mean_age),
                    "compound_encoded": 1,
                    "is_accurate": True,
                    "track_status_encoded": 0,
                    "pit_in_this_lap": False,
                    "pit_out_this_lap": False,
                }
            )
    return pd.DataFrame(rows)


def test_field_relative_age_recovers_rate_hidden_by_overlapping_stints():
    data = _overlapping_field(0.06)
    relative = fit_stint_trends(data, "field_relative")["compounds"]["1"]["median_s_per_lap"]
    own = fit_stint_trends(data)["compounds"]["1"]["median_s_per_lap"]
    assert relative == pytest.approx(0.06)
    assert own < 0.04


def test_unknown_age_reference_rejected():
    with pytest.raises(ValueError, match="Unknown tyre age reference"):
        fit_stint_trends(_overlapping_field(0.06), "absolute")  # type: ignore[arg-type]


def test_field_relative_age_requires_lap_number():
    with pytest.raises(ValueError, match="requires lap_number"):
        fit_stint_trends(_overlapping_field(0.06).drop(columns="lap_number"), "field_relative")
