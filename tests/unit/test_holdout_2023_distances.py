"""Check held-out sprint distance validation without using race results."""

import json

import pandas as pd
import pytest
from scripts.holdout_2023_distances import apply_distances, verified_lengths
from services.ingestion.acquire import file_sha256


def test_classified_distance_is_checked_and_clips_post_finish(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    source = raw / "result.json"
    source.write_text(json.dumps([{"position": 1, "number_of_laps": 2}]))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "sources": [
                    {"sprint": "2023/04/S", "file": source.name, "sha256": file_sha256(source)}
                ]
            }
        )
    )
    distances = verified_lengths(tmp_path, {"2023/04/S"})
    frame = pd.DataFrame(
        {"year": [2023] * 3, "session": ["S"] * 3, "round_number": [4] * 3, "lap_number": [1, 2, 3]}
    )
    result = apply_distances(frame, distances)
    assert result.lap_number.tolist() == [1, 2]
    assert result.race_progress.tolist() == [0.5, 1.0]
    source.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        verified_lengths(tmp_path, {"2023/04/S"})
