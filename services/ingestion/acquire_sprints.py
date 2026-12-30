"""Acquire previously unused sprint races into a separate validated lake."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from services.ingestion.acquire import FEATURE_VERSION, file_sha256, write_json, write_parquet
from services.ingestion.openf1_archive import ArchiveClient, canonical_laps
from services.ingestion.schemas.bronze import BronzeLapSchema
from services.ingestion.storage import build_parquet_key
from services.ingestion.transforms import bronze_to_silver, silver_to_gold
from services.simulator.circuits import LOCATION_REFERENCE


def fetch_endpoint(client: ArchiveClient, endpoint: str, session_key: int) -> list[dict[str, Any]]:
    """Allow an empty pit or race-control feed while rejecting other missing data."""
    try:
        return client.get(endpoint, session_key=session_key)
    except requests.HTTPError as error:
        if (
            error.response is not None
            and error.response.status_code == 404
            and endpoint in {"pit", "race_control", "weather"}
        ):
            return []
        raise


def main() -> None:
    """Match sprint weekends to known Grand Prix rounds and publish session S."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--race-lake", type=Path, default=Path("data/lake"))
    parser.add_argument("--output", type=Path, default=Path("data/sprint_lake"))
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    existing = json.loads((args.race_lake / "manifest.json").read_text())["sessions"]
    by_key = {
        int(record["session_key"]): int(key.split("/")[1])
        for key, record in existing.items()
        if key.startswith(f"{args.year}/") and record.get("status") == "complete"
    }
    client = ArchiveClient(args.output / "raw")
    races = client.get("sessions", year=args.year, session_name="Race")
    meetings = {
        int(x["meeting_key"]): by_key[int(x["session_key"])]
        for x in races
        if int(x["session_key"]) in by_key
    }
    sprints = client.get("sessions", year=args.year, session_name="Sprint")
    manifest: dict[str, Any] = {"sessions": {}}
    for session in sprints:
        if session.get("is_cancelled", False) or int(session["meeting_key"]) not in meetings:
            continue
        rnd, session_key = meetings[int(session["meeting_key"])], int(session["session_key"])
        origin = pd.Timestamp(session["date_start"])
        records = {
            name: fetch_endpoint(client, name, session_key)
            for name in ("laps", "drivers", "stints", "pit", "position", "race_control", "weather")
        }
        raw = canonical_laps(records, origin)
        BronzeLapSchema.validate(raw)
        if raw.duplicated(["DriverNumber", "LapNumber"]).any():
            raise ValueError("Duplicate sprint driver/lap keys")
        total = int(raw["LapNumber"].max())
        silver = bronze_to_silver(raw, args.year, rnd, "S")
        gold = silver_to_gold(silver, total, session_start=origin)
        files = {}
        for layer, frame in (("bronze", raw), ("silver", silver), ("gold", gold)):
            path = args.output / build_parquet_key(layer, args.year, rnd, "S")
            write_parquet(path, frame)
            files[layer] = {"path": str(path), "sha256": file_sha256(path)}
        location = str(session["location"])
        manifest["sessions"][f"{args.year}/{rnd:02d}/S"] = {
            "status": "complete",
            "source": "OpenF1",
            "feature_version": FEATURE_VERSION,
            "session_key": session_key,
            "meeting_key": int(session["meeting_key"]),
            "origin_utc": str(origin),
            "location": location,
            "rows": len(gold),
            "total_laps": total,
            "distance_source": "observed_max_lap",
            "circuit_reference_round": LOCATION_REFERENCE.get(location, 0),
            "files": files,
            "quality_note": "Lap accuracy by FastF1's rule (ADR 0011); deleted laps unavailable",
        }
        write_json(args.output / "manifest.json", manifest)
        print(f"Acquired {args.year}/{rnd:02d}/S: {location}, {len(gold)} laps", flush=True)
    if not manifest["sessions"]:
        raise ValueError("No sprint sessions matched completed Grand Prix weekends")


if __name__ == "__main__":
    main()
