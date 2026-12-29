"""The accurate-lap flag must mean one thing whichever feed a race came from.

The 2022-2025 races carry the flag FastF1 computed. OpenF1 races get theirs from
``accurate_laps``. Applied to the FastF1 races, that function must give back the
flag they already carry (ADR 0011).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from services.ingestion.openf1_race_state import accurate_laps

BAKED_GOLD = Path(__file__).resolve().parents[2] / "data" / "gold_2022_2025.parquet"


@pytest.fixture(scope="module")
def fastf1_races() -> pd.DataFrame:
    gold = pd.read_parquet(BAKED_GOLD)
    return gold[gold["session"].eq("R")]


def _canonical(race: pd.DataFrame) -> pd.DataFrame:
    """Give one race of the gold table the timing columns the decoder works on."""

    def in_pit_lane(flag: str) -> pd.Series:
        return pd.to_timedelta(race[flag].map({True: 0.0, False: np.nan}), unit="s")

    return pd.DataFrame(
        {
            "DriverNumber": race["driver_number"].astype(str),
            "LapNumber": race["lap_number"],
            "LapTime": pd.to_timedelta(race["lap_time_s"], unit="s"),
            "Sector1Time": pd.to_timedelta(race["sector1_s"], unit="s"),
            "Sector2Time": pd.to_timedelta(race["sector2_s"], unit="s"),
            "Sector3Time": pd.to_timedelta(race["sector3_s"], unit="s"),
            "PitInTime": in_pit_lane("pit_in_this_lap"),
            "PitOutTime": in_pit_lane("pit_out_this_lap"),
            "TrackStatus": race["track_status"],
        }
    )


def test_rule_gives_every_fastf1_lap_the_flag_fastf1_gave_it(fastf1_races: pd.DataFrame) -> None:
    flags = pd.concat(
        accurate_laps(_canonical(race))
        for _, race in fastf1_races.groupby(["year", "round_number"])
    )
    stored = fastf1_races["is_accurate"].astype(bool)
    assert len(stored) > 100_000
    assert stored.any()
    assert not stored.all()
    pd.testing.assert_series_equal(flags.sort_index(), stored.sort_index(), check_names=False)


def test_fastf1_never_calls_an_opening_lap_accurate(fastf1_races: pd.DataFrame) -> None:
    opening = fastf1_races[fastf1_races["lap_number"].eq(1)]
    assert len(opening) > 1_500
    assert opening["sector1_s"].isna().all()
    assert not opening["is_accurate"].any()
