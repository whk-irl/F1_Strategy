"""Apply archived session-classification distances after checkpoint selection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from services.ingestion.acquire import file_sha256


def verified_lengths(root: Path, expected_sessions: set[str]) -> dict[int, int]:
    """Read verified OpenF1 classifications only after model selection is complete."""
    sources = json.loads((root / "manifest.json").read_text())["sources"]
    if (
        len(sources) != len(expected_sessions)
        or {s["sprint"] for s in sources} != expected_sessions
    ):
        raise ValueError("Classification sources do not cover the reserved sessions")
    lengths = {}
    for source in sources:
        path = root / "raw" / source["file"]
        if path.parent != root / "raw" or file_sha256(path) != source["sha256"]:
            raise ValueError("Classification source checksum mismatch")
        rows = json.loads(path.read_text())
        winners = [row for row in rows if row.get("position") == 1]
        if len(winners) != 1:
            raise ValueError("Expected one classified session winner")
        laps = winners[0].get("number_of_laps")
        if type(laps) is not int or laps < 1:
            raise ValueError("Invalid classified distance")
        lengths[int(source["sprint"].split("/")[1])] = laps
    return lengths


def apply_distances(frame: pd.DataFrame, lengths: dict[int, int]) -> pd.DataFrame:
    """Remove post-finish timing records and calculate progress from the finish."""
    if not frame.year.eq(2023).all() or not frame.session.eq("S").all():
        raise ValueError("Expected 2023 sprint sessions")
    if set(frame.round_number.unique()) != set(lengths):
        raise ValueError("Distances do not cover the held-out sessions")
    pieces = []
    for rnd, race in frame.groupby("round_number"):
        total = lengths[int(rnd)]
        if total < 1 or int(race.lap_number.max()) < total:
            raise ValueError(f"Missing laps for round {rnd}")
        trimmed = race[race.lap_number.le(total)].copy()
        trimmed["race_progress"] = (trimmed.lap_number / total).clip(0.0, 1.0)
        pieces.append(trimmed)
    return pd.concat(pieces, ignore_index=True)
