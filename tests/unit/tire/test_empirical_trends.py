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
