"""Acquire pre-race qualifying pace proxies for research simulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from services.ingestion.acquire import file_sha256, write_json, write_parquet
from services.ingestion.openf1_archive import ArchiveClient


def main() -> None:
    """Match qualifying to race weekends, retaining timing and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race-lake", type=Path, default=Path("data/lake"))
    parser.add_argument("--sprint-lake", type=Path, default=Path("data/sprint_lake"))
    parser.add_argument("--output", type=Path, default=Path("data/pre_event_pace"))
    parser.add_argument("--race-rounds", required=True)
    args = parser.parse_args()
    races = json.loads((args.race_lake / "manifest.json").read_text())["sessions"]
    sprints = json.loads((args.sprint_lake / "manifest.json").read_text())["sessions"]
    client = ArchiveClient(args.output / "raw")
    sessions = client.get("sessions", year=2026)
    by_key = {int(item["session_key"]): item for item in sessions}
    targets = []
    for rnd in [int(x) for x in args.race_rounds.split(",")]:
        entry = races[f"2026/{rnd:02d}/R"]
        item = by_key[int(entry["session_key"])]
        targets.append((rnd, "R", item, "Qualifying"))
    for key, entry in sprints.items():
        item = by_key[int(entry["session_key"])]
        targets.append((int(key.split("/")[1]), "S", item, "Sprint Qualifying"))
    frames = []
    provenance: list[dict[str, Any]] = []
    for rnd, kind, target, qualifying_name in targets:
        matching = [
            item
            for item in sessions
            if item["meeting_key"] == target["meeting_key"]
            and item["session_name"] == qualifying_name
            and pd.Timestamp(item["date_start"]) < pd.Timestamp(target["date_start"])
        ]
        if len(matching) != 1:
            raise ValueError(f"Expected exactly one pre-event qualifying session for {rnd}/{kind}")
        qualifying = matching[0]
        session_key = int(qualifying["session_key"])
        lap = pd.DataFrame(client.get("laps", session_key=session_key))
        lap["lap_duration"] = pd.to_numeric(lap.lap_duration, errors="coerce")
        lap = lap[lap.lap_duration.gt(0) & ~lap.is_pit_out_lap.fillna(False)]
        best = lap.groupby("driver_number")["lap_duration"].min().sort_values()
        if len(best) < 10 or not np.isfinite(best).all():
            raise ValueError(f"Insufficient pre-event qualifying times for {rnd}/{kind}")
        result = pd.DataFrame(
            {
                "driver_number": best.index.astype(str),
                "pre_event_pace_s": best.to_numpy() - float(best.median()),
                "pre_event_grid_proxy": best.rank(method="min").to_numpy(),
            }
        )
        result["year"], result["round_number"], result["session"] = 2026, rnd, kind
        frames.append(result)
        path = args.output / "raw" / f"laps_session_key-{session_key}.json"
        provenance.append(
            {
                "year": 2026,
                "round": rnd,
                "race_session": kind,
                "qualifying_session_key": session_key,
                "qualifying_start": qualifying["date_start"],
                "race_start": target["date_start"],
                "raw": str(path),
                "sha256": file_sha256(path),
            }
        )
        print(f"Prepared pre-event pace for 2026/{rnd:02d}/{kind}", flush=True)
    result = pd.concat(frames, ignore_index=True)
    path = args.output / "pace.parquet"
    write_parquet(path, result)
    write_json(
        args.output / "manifest.json",
        {
            "sessions": provenance,
            "output": str(path),
            "sha256": file_sha256(path),
            "limitation": "Qualifying rank is an approximate grid; penalties and "
            "missing deleted laps are not modeled",
        },
    )


if __name__ == "__main__":
    main()
