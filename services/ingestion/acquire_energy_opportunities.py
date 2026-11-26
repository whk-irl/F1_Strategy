"""Acquire training-event public telemetry and derive observational proxies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from services.ingestion.acquire import file_sha256, write_json, write_parquet
from services.ingestion.energy_opportunities import energy_opportunities
from services.ingestion.openf1_archive import ArchiveClient


def main() -> None:
    """Fetch named training sessions; retain raw data and reproducible checksums."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data/lake"))
    parser.add_argument("--output", type=Path, default=Path("data/energy_public"))
    parser.add_argument("--rounds", required=True, help="Comma-separated 2026 training rounds")
    parser.add_argument("--drivers", default="1,4")
    args = parser.parse_args()
    records = json.loads((args.lake / "manifest.json").read_text(encoding="utf-8"))["sessions"]
    client = ArchiveClient(args.output / "raw")
    frames = []
    sources = []
    for rnd in [int(x) for x in args.rounds.split(",")]:
        key = f"2026/{rnd:02d}/R"
        entry = records[key]
        if entry["status"] != "complete":
            raise ValueError(f"Incomplete training event: {key}")
        session = int(entry["session_key"])
        laps = pd.DataFrame(client.get("laps", session_key=session))
        for driver in [int(x) for x in args.drivers.split(",")]:
            car = pd.DataFrame(client.get("car_data", session_key=session, driver_number=driver))
            if car.empty:
                raise ValueError(f"No car data for {key}, driver {driver}")
            profile = energy_opportunities(laps[laps.driver_number.eq(driver)], car)
            profile["year"], profile["round_number"], profile["session_key"] = 2026, rnd, session
            frames.append(profile)
            for name in (
                f"laps_session_key-{session}.json",
                f"car_data_driver_number-{driver}_session_key-{session}.json",
            ):
                path = args.output / "raw" / name
                sources.append({"path": str(path), "sha256": file_sha256(path), "session": key})
    result = pd.concat(frames, ignore_index=True)
    target = args.output / "training_lap_opportunities.parquet"
    write_parquet(target, result)
    write_json(
        args.output / "manifest.json",
        {
            "sources": sources,
            "output": str(target),
            "sha256": file_sha256(target),
            "mass_kg_assumption": 800,
            "meaning": "sampled speed and throttle proxies; not measured ERS flow",
        },
    )
    print(f"{len(result)} laps; output {target}")


if __name__ == "__main__":
    main()
