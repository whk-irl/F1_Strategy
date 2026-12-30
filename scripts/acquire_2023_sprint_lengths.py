"""Archive session-result feeds without inspecting reserved sprint outcomes."""

from __future__ import annotations

import json
from pathlib import Path

from services.ingestion.acquire import file_sha256, write_json
from services.ingestion.openf1_archive import ArchiveClient


def main() -> None:
    """Retain source files so official-distance data can be checked after selection."""
    root = Path("data/holdout_2023_results")
    manifest = json.loads(Path("data/holdout_2023_sprints/manifest.json").read_text())
    client = ArchiveClient(root / "raw")
    sources = []
    for key, row in sorted(manifest["sessions"].items()):
        session_key = int(row["session_key"])
        records = client.get("session_result", session_key=session_key)
        if not records or "number_of_laps" not in records[0]:
            raise ValueError(f"Missing session-length fields for {key}")
        path = root / "raw" / f"session_result_session_key-{session_key}.json"
        sources.append(
            {
                "sprint": key,
                "session_key": session_key,
                "file": path.name,
                "sha256": file_sha256(path),
                "records": len(records),
            }
        )
        print(f"Archived {key} session-length source ({len(records)} entries)", flush=True)
    write_json(root / "manifest.json", {"sources": sources})


if __name__ == "__main__":
    main()
