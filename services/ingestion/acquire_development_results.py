"""Fetch official classification for the separate development-race gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from services.ingestion.acquire import file_sha256, write_json, write_parquet
from services.ingestion.openf1_archive import ArchiveClient


def main() -> None:
    """Acquire official results only for explicitly named development rounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/development_results"))
    args = parser.parse_args()
    lake = json.loads(Path("data/lake/manifest.json").read_text())["sessions"]
    root = args.output
    client = ArchiveClient(root / "raw")
    frames, sources = [], []
    for rnd in [int(x) for x in args.rounds.split(",")]:
        session = int(lake[f"2026/{rnd:02d}/R"]["session_key"])
        data = pd.DataFrame(client.get("session_result", session_key=session))
        if data.empty or data.driver_number.duplicated().any():
            raise ValueError(f"Invalid official classification for round {rnd}")
        result = data[
            ["driver_number", "position", "number_of_laps", "dnf", "dns", "dsq", "duration"]
        ].copy()
        result["duration"] = pd.to_numeric(result.duration, errors="coerce")
        result["driver_number"] = result.driver_number.astype(str)
        result["year"], result["round_number"] = 2026, rnd
        frames.append(result)
        raw = root / "raw" / f"session_result_session_key-{session}.json"
        sources.append(
            {
                "year": 2026,
                "round": rnd,
                "session_key": session,
                "sha256": file_sha256(raw),
                "raw": str(raw),
            }
        )
    target = root / "results.parquet"
    write_parquet(target, pd.concat(frames, ignore_index=True))
    write_json(root / "manifest.json", {"sources": sources, "sha256": file_sha256(target)})


if __name__ == "__main__":
    main()
