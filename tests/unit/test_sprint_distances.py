"""Verify official race distances prevent cooldown laps changing evaluation."""

import pandas as pd
import pytest
from scripts.evaluate_bounded_official import apply_official_distances


def test_trims_after_official_finish_and_recomputes_progress():
    source = pd.DataFrame(
        {
            "year": [2024] * 5,
            "session": ["S"] * 5,
            "round_number": [21] * 5,
            "lap_number": [1, 2, 3, 4, 5],
            "race_progress": [0.2, 0.4, 0.6, 0.8, 1.0],
        }
    )
    corrected = apply_official_distances(source, {21: 4})
    assert corrected.lap_number.tolist() == [1, 2, 3, 4]
    assert corrected.race_progress.tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert source.lap_number.max() == 5


def test_rejects_missing_official_distance():
    source = pd.DataFrame(
        {"year": [2024], "session": ["S"], "round_number": [21], "lap_number": [1]}
    )
    with pytest.raises(ValueError, match="Missing official-distance"):
        apply_official_distances(source, {21: 24})
