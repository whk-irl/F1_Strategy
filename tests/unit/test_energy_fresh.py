"""Check fresh sprint selection and training-only calibration boundaries."""

import pandas as pd
import pytest
from ml.pipelines.energy_fresh_data import attach_pace, calibrate, prior_race_form
from ml.pipelines.energy_fresh_world import development_races, eligible_pool


def test_sprint_pool_excludes_retirements_and_missing_qualifying():
    rows = []
    for driver in ("1", "2", "3", "4", "5"):
        for lap in range(1, 21 if driver != "4" else 16):
            rows.append(
                {
                    "year": 2026,
                    "round_number": 2,
                    "session": "S",
                    "driver_number": driver,
                    "lap_number": lap,
                    "lap_time_s": 90.0,
                    "compound_encoded": 1,
                    "track_status_encoded": 0,
                    "pre_event_pace_s": 0.0 if driver != "5" else None,
                    "pre_event_grid_proxy": float(driver),
                }
            )
    pool = eligible_pool(pd.DataFrame(rows))
    assert {driver for _, driver in pool} == {"1", "2", "3"}


def test_calibration_rejects_telemetry_from_unseen_weekends():
    train = pd.DataFrame({"year": [2026], "round_number": [1]})
    telemetry = pd.DataFrame({"year": [2026], "round_number": [2]})
    with pytest.raises(ValueError, match="non-training"):
        calibrate(train, pd.DataFrame(), telemetry)


def test_pace_mapping_uses_only_pre_event_inputs_and_handles_missing_practice():
    rows = pd.DataFrame(
        {
            "year": [2026, 2026],
            "round_number": [2, 2],
            "session": ["S", "S"],
            "driver_number": ["1", "2"],
            "lap_number": [1, 1],
        }
    )
    qualifying = rows.drop(columns="lap_number").copy()
    qualifying["pre_event_pace_s"] = [1.0, 2.0]
    qualifying["pre_event_grid_proxy"] = [1, 2]
    practice = qualifying.iloc[:1][["year", "round_number", "session", "driver_number"]].copy()
    practice["practice_relative_s"] = [0.5]
    model = {"qualifying": 1.0, "practice": 0.2, "practice_missing": -0.1}
    result = attach_pace(rows, qualifying, 1.0, practice=practice, practice_model=model)
    assert result.pre_event_pace_s.tolist() == pytest.approx([1.1, 1.9])


def test_development_races_include_previously_inspected_gp_holdouts_only():
    splits = {
        "finetune_val": pd.DataFrame({"year": [2025, 2026], "round_number": [24, 11]}),
        "test": pd.DataFrame({"year": [2026], "round_number": [21]}),
    }
    assert development_races(splits).round_number.tolist() == [11, 21]


def test_prior_form_uses_only_earlier_grands_prix():
    history = pd.DataFrame(
        [
            {
                "year": 2026,
                "round_number": rnd,
                "session": session,
                "driver_number": "1",
                "lap_number": lap,
                "is_accurate": True,
                "track_status_encoded": 0,
                "pit_in_this_lap": False,
                "pit_out_this_lap": False,
                "lap_delta_to_field_median_s": pace,
            }
            for rnd, session, pace in [(1, "R", 0.4), (2, "S", 100), (3, "R", 99)]
            for lap in range(1, 11)
        ]
    )
    targets = pd.DataFrame(
        {"year": [2026, 2026], "round_number": [3, 1], "driver_number": ["1", "1"]}
    )
    result = prior_race_form(targets, history)
    assert result.iloc[0] == pytest.approx(0.4)
    assert pd.isna(result.iloc[1])
