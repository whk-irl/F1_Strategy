"""Prepare a pit-history cache restricted to designated training weekends."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from services.ingestion.acquire import file_sha256, write_json


def main() -> None:
    """Copy only explicit training events and record their source checksums."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", required=True)
    parser.add_argument("--source", type=Path, default=Path("data/lake"))
    parser.add_argument("--target", type=Path, default=Path("data/pit_training"))
    args = parser.parse_args()
    source, target = args.source, args.target
    records = json.loads((source / "manifest.json").read_text())["sessions"]
    sessions = json.loads(
        (source / "openf1_raw/sessions_session_name-Race_year-2026.json").read_text()
    )
    lookup = {int(row["session_key"]): row for row in sessions}
    selected, provenance = [], []
    (target / "openf1_raw").mkdir(parents=True, exist_ok=True)
    for rnd in [int(x) for x in args.rounds.split(",")]:
        key = int(records[f"2026/{rnd:02d}/R"]["session_key"])
        session = lookup[key]
        selected.append(
            {
                "year": 2026,
                "round_number": rnd,
                "session_key": key,
                "circuit_short_name": session["circuit_short_name"],
            }
        )
        for endpoint in ("laps", "pit"):
            name = f"{endpoint}_session_key-{key}.json"
            src, dst = source / "openf1_raw" / name, target / "openf1_raw" / name
            shutil.copyfile(src, dst)
            provenance.append({"file": name, "round": rnd, "sha256": file_sha256(dst)})
    write_json(target / "pit_sessions.json", {"sessions": selected})
    write_json(target / "manifest.json", {"sources": provenance})


if __name__ == "__main__":
    main()
