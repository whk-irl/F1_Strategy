"""Acquire pre-race practice pace proxies for causal simulator initialization."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from services.ingestion.acquire import file_sha256, write_json, write_parquet
from services.ingestion.openf1_archive import ArchiveClient


def main() -> None:
    """Use each weekend's first practice, which precedes qualifying and the race."""
    root = Path("data/pre_event_practice")
    prior = json.loads(Path("data/pre_event_pace/manifest.json").read_text())["sessions"]
    client = ArchiveClient(root / "raw")
    sessions = client.get("sessions", year=2026)
    by_key = {int(row["session_key"]): row for row in sessions}
    outputs, provenance = [], []
    for record in prior:
        qualifying = by_key[record["qualifying_session_key"]]
        candidates = [
            row
            for row in sessions
            if row["meeting_key"] == qualifying["meeting_key"]
            and row["session_name"] == "Practice 1"
            and pd.Timestamp(row["date_start"]) < pd.Timestamp(qualifying["date_start"])
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one pre-qualifying practice for {record}")
        practice = candidates[0]
        session_key = int(practice["session_key"])
        laps = pd.DataFrame(client.get("laps", session_key=session_key))
        laps["lap_duration"] = pd.to_numeric(laps.lap_duration, errors="coerce")
        clean = laps[laps.lap_duration.gt(0) & ~laps.is_pit_out_lap.fillna(False)]
        fastest = clean.sort_values("lap_duration").groupby("driver_number").head(3)
        driver_pace = fastest.groupby("driver_number").lap_duration.median()
        path = root / "raw" / f"laps_session_key-{session_key}.json"
        if len(driver_pace) < 10:
            provenance.append(
                {
                    "year": record["year"],
                    "round": record["round"],
                    "race_session": record["race_session"],
                    "practice_session_key": session_key,
                    "status": "insufficient_coverage",
                    "drivers": len(driver_pace),
                    "raw": str(path),
                    "sha256": file_sha256(path),
                }
            )
            print(
                f"Insufficient practice coverage for {session_key}; retaining missing values",
                flush=True,
            )
            continue
        output = pd.DataFrame(
            {
                "driver_number": driver_pace.index.astype(str),
                "practice_relative_s": driver_pace.to_numpy() - float(driver_pace.median()),
            }
        )
        output["year"], output["round_number"], output["session"] = (
            record["year"],
            record["round"],
            record["race_session"],
        )
        outputs.append(output)
        provenance.append(
            {
                "year": record["year"],
                "round": record["round"],
                "race_session": record["race_session"],
                "practice_session_key": session_key,
                "practice_start": practice["date_start"],
                "qualifying_start": qualifying["date_start"],
                "raw": str(path),
                "sha256": file_sha256(path),
            }
        )
        print(
            f"Prepared practice pace for {record['year']}/{record['round']:02d}/"
            f"{record['race_session']}",
            flush=True,
        )
    output = pd.concat(outputs, ignore_index=True)
    path = root / "practice.parquet"
    write_parquet(path, output)
    write_json(
        root / "manifest.json",
        {
            "sessions": provenance,
            "output": str(path),
            "sha256": file_sha256(path),
            "limitation": "Practice fastest laps are confounded by fuel, compounds, "
            "setup and traffic",
        },
    )


if __name__ == "__main__":
    main()
