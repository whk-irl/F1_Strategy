"""What FastF1's own data says where the 2026 feed gives the yellow rule no example.

OpenF1 has no track-status stream, so the decoder lays sector yellows over the
whole-track codes by rule (ADR 0012). Two of its rules are exercised by no 2026
training round: a whole-track clear ends every yellow, and so does a start. Both rest
on how the feed FastF1 reads behaves, which the 2022-2025 races record lap by lap.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from pathlib import Path

import pandas as pd
import pytest

BAKED_GOLD = Path(__file__).resolve().parents[2] / "data" / "gold_2022_2025.parquet"


@pytest.fixture(scope="module")
def fastf1_races() -> pd.DataFrame:
    gold = pd.read_parquet(BAKED_GOLD)
    return gold[gold["session"].eq("R")]


def _code_changes(statuses: pd.Series) -> Counter[str]:
    """Count each code that follows another within one lap's status string."""
    return Counter(
        before + after for codes in statuses.astype(str) for before, after in pairwise(codes)
    )


def test_fastf1_status_is_clear_after_a_neutralization_or_a_red_flag(
    fastf1_races: pd.DataFrame,
) -> None:
    changes = _code_changes(fastf1_races["track_status"])
    to_clear = changes["41"] + changes["71"] + changes["51"]
    to_yellow = changes["42"] + changes["62"] + changes["72"] + changes["52"]
    assert to_clear > 1_500
    # One lap of the table goes from a virtual safety car ending straight to yellow.
    assert to_yellow <= 1


def test_fastf1_opening_laps_begin_on_a_clear_track(fastf1_races: pd.DataFrame) -> None:
    opening = fastf1_races.loc[fastf1_races["lap_number"].eq(1), "track_status"].astype(str)
    assert len(opening) > 1_500
    assert opening.str.startswith("1").all()
