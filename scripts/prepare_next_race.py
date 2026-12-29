"""Prepare the next scheduled Grand Prix using only data available at a UTC cutoff."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from services.live.race_data import RaceFeed
from services.live.race_preparation import prepare_next_race


def main() -> None:
    """Save a reproducible preparation manifest and optional pre-race pace summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-of", required=True, help="Timezone-aware cutoff, e.g. 2026-12-05T12:00:00Z"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/next-race"))
    parser.add_argument("--include-pace", action="store_true")
    parser.add_argument("--race-laps", type=int)
    parser.add_argument("--distance-source")
    args = parser.parse_args()
    prepared = prepare_next_race(
        RaceFeed(),
        args.output,
        datetime.fromisoformat(args.as_of.replace("Z", "+00:00")),
        include_pace=args.include_pace,
        race_laps=args.race_laps,
        distance_source=args.distance_source,
    )
    print(
        f"Prepared {prepared.target.location} ({prepared.target.date_start.isoformat()}): "
        f"{len(prepared.completed_sessions)} completed pre-race sessions; "
        "target race laps and results were not requested."
    )


if __name__ == "__main__":
    main()
