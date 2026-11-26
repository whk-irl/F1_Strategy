"""Acquire six 2023 sprint sessions and pre-sprint qualifying for a holdout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from services.ingestion.acquire import file_sha256, write_json, write_parquet
from services.ingestion.openf1_archive import ArchiveClient

EXPECTED_ROUNDS = {4, 9, 12, 17, 18, 20}


def main() -> None:
    """Build isolated holdout partitions without reading their race outcomes."""
    bridge = Path("data/holdout_2023_calendar")
    root = Path("data/holdout_2023_sprints")
    pace_root = Path("data/holdout_2023_pace")
    client = ArchiveClient(bridge / "raw")
    sessions = client.get("sessions", year=2023)
    races = sorted(
        [s for s in sessions if s.get("session_name") == "Race" and not s.get("is_cancelled")],
        key=lambda s: s["date_start"],
    )
    if len(races) != 22 or len({x["meeting_key"] for x in races}) != 22:
        raise ValueError("Expected exactly 22 completed 2023 Grand Prix meetings")
    by_meeting = {int(race["meeting_key"]): i + 1 for i, race in enumerate(races)}
    by_key = {int(session["session_key"]): session for session in sessions}
    write_json(
        bridge / "manifest.json",
        {
            "sessions": {
                f"2023/{i + 1:02d}/R": {
                    "status": "complete",
                    "session_key": int(race["session_key"]),
                }
                for i, race in enumerate(races)
            }
        },
    )
    sprints = [
        x for x in sessions if x.get("session_name") == "Sprint" and not x.get("is_cancelled")
    ]
    actual = {by_meeting[int(x["meeting_key"])] for x in sprints}
    if actual != EXPECTED_ROUNDS:
        raise ValueError(f"Unexpected 2023 sprint calendar: {sorted(actual)}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "services.ingestion.acquire_sprints",
            "--race-lake",
            str(bridge),
            "--output",
            str(root),
            "--year",
            "2023",
        ],
        check=True,
    )
    sprint_manifest = json.loads((root / "manifest.json").read_text())
    if {int(key.split("/")[1]) for key in sprint_manifest["sessions"]} != EXPECTED_ROUNDS:
        raise ValueError("Sprint holdout acquisition is incomplete")
    pace_client = ArchiveClient(pace_root / "raw")
    frames = []
    sources = []
    for key, entry in sorted(sprint_manifest["sessions"].items()):
        target = by_key[int(entry["session_key"])]
        matches = [
            x
            for x in sessions
            if x["meeting_key"] == target["meeting_key"]
            and x.get("session_name") == "Sprint Qualifying"
            and pd.Timestamp(x["date_start"]) < pd.Timestamp(target["date_start"])
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing uniquely matched pre-sprint qualifying for {key}")
        qualifying = matches[0]
        session_key = int(qualifying["session_key"])
        laps = pd.DataFrame(pace_client.get("laps", session_key=session_key))
        laps["lap_duration"] = pd.to_numeric(laps.lap_duration, errors="coerce")
        valid = laps[laps.lap_duration.gt(0) & ~laps.is_pit_out_lap.fillna(False)]
        best = valid.groupby("driver_number")["lap_duration"].min().sort_values()
        if len(best) < 10 or not np.isfinite(best).all():
            raise ValueError(f"Incomplete pre-sprint qualifying: {key}")
        frame = pd.DataFrame(
            {
                "driver_number": best.index.astype(str),
                "pre_event_pace_s": best.to_numpy() - float(best.median()),
                "pre_event_grid_proxy": best.rank(method="min").to_numpy(),
            }
        )
        frame["year"], frame["round_number"], frame["session"] = 2023, int(key.split("/")[1]), "S"
        frames.append(frame)
        raw = pace_root / "raw" / f"laps_session_key-{session_key}.json"
        sources.append(
            {
                "sprint": key,
                "qualifying_session_key": session_key,
                "qualifying_start": qualifying["date_start"],
                "sprint_start": target["date_start"],
                "raw": str(raw),
                "sha256": file_sha256(raw),
            }
        )
        print(f"Prepared pre-sprint qualifying for {key}", flush=True)
    pace = pd.concat(frames, ignore_index=True)
    path = pace_root / "pace.parquet"
    write_parquet(path, pace)
    write_json(pace_root / "manifest.json", {"sha256": file_sha256(path), "sessions": sources})
    print("Reserved all six 2023 sprint weekends", flush=True)


if __name__ == "__main__":
    main()
