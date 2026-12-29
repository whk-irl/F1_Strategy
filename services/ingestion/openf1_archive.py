"""Historical OpenF1 fallback, retaining raw responses and conservative quality flags.

Run ``python -m services.ingestion.openf1_archive --root <lake>`` to re-derive a
lake's OpenF1 sessions from its retained responses after a decoder change.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import requests

from services.ingestion.acquire import (
    FEATURE_VERSION,
    file_sha256,
    join_weather,
    write_json,
    write_parquet,
)
from services.ingestion.openf1_race_state import (
    accurate_laps,
    place_stints,
    status_pace_mismatches,
    track_status_changes,
)
from services.ingestion.schemas.bronze import BronzeLapSchema
from services.ingestion.storage import build_parquet_key
from services.ingestion.transforms import TRACK_STATUS_ENCODING, bronze_to_silver, silver_to_gold

ENDPOINTS = ("laps", "drivers", "stints", "pit", "position", "race_control", "weather")
# Raised when the same responses decode to different laps. Version 2 decodes race
# state (ADR 0010), version 3 flags accurate laps by FastF1's rule (ADR 0011) and
# version 4 decodes yellow flags in single sectors (ADR 0012). A manifest record
# without a version predates them all; ``rebuild_openf1`` renews it.
DECODER_VERSION = 4


class ArchiveClient:
    """Rate-limited HTTP client with immutable session-scoped JSON caching."""

    def __init__(self, cache: Path, offline: bool = False) -> None:
        self.cache = cache
        self.offline = offline
        self.session = requests.Session()
        self._last_request = 0.0

    def get(self, endpoint: str, **params: Any) -> list[dict[str, Any]]:
        """Fetch a documented public endpoint with bounded retries for transient errors.

        Raises:
            FileNotFoundError: If the client is offline and retains no such response.
        """
        key = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
        path = self.cache / f"{endpoint}_{key}.json"
        if path.exists() and (self.offline or endpoint != "sessions"):
            return cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
        if self.offline:
            raise FileNotFoundError(f"No retained OpenF1 response at {path}")
        for attempt in range(4):
            time.sleep(max(0.0, 2.1 - (time.monotonic() - self._last_request)))
            self._last_request = time.monotonic()
            response = self.session.get(
                f"https://api.openf1.org/v1/{endpoint}", params=params, timeout=45
            )
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(min(float(response.headers.get("Retry-After", 5 * 2**attempt)), 60))
                continue
            response.raise_for_status()
            records = response.json()
            if not isinstance(records, list):
                raise ValueError(f"Unexpected {endpoint} response")
            write_json(path, records)
            return cast(list[dict[str, Any]], records)
        raise RuntimeError(f"Retries exhausted for {endpoint}")


def canonical_laps(records: dict[str, list[dict[str, Any]]], origin: pd.Timestamp) -> pd.DataFrame:
    """Translate archive responses to bronze, with weather/positions joined backward."""
    laps = pd.DataFrame(records["laps"])
    if laps.empty:
        raise ValueError("OpenF1 returned no laps")
    timing = ["lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3"]
    timed = laps[timing].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
    if not timed.any():
        raise ValueError("OpenF1 returned no timed laps")
    # The winner's cool-down lap starts at the chequered flag and carries no
    # timing; laps beyond the last timed lap number are therefore not race distance.
    laps = laps[laps["lap_number"].astype(int).le(int(laps.loc[timed, "lap_number"].max()))]
    laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    out = pd.DataFrame(index=laps.index)
    out["DriverNumber"] = laps["driver_number"].astype(str)
    drivers = {str(row["driver_number"]): row for row in records["drivers"]}
    out["Driver"] = out["DriverNumber"].map(lambda value: drivers[value]["name_acronym"])
    out["Team"] = out["DriverNumber"].map(lambda value: drivers[value]["team_name"])
    out["LapNumber"] = laps["lap_number"].astype(int)
    start = pd.to_datetime(laps["date_start"], utc=True, format="mixed")
    out["LapStartTime"] = start - origin
    for src, dst in (
        ("lap_duration", "LapTime"),
        ("duration_sector_1", "Sector1Time"),
        ("duration_sector_2", "Sector2Time"),
        ("duration_sector_3", "Sector3Time"),
    ):
        out[dst] = pd.to_timedelta(pd.to_numeric(laps[src], errors="coerce"), unit="s")
    out["Time"] = out["LapStartTime"] + out["LapTime"]
    pit_exit = laps["is_pit_out_lap"].eq(True)
    out["Stint"], out["TyreLife"] = np.nan, np.nan
    out["Compound"], out["FreshTyre"], out["StintSource"] = "UNKNOWN", False, "missing"
    for driver, rows in out.groupby("DriverNumber", sort=False):
        placement = place_stints(
            rows["LapNumber"].tolist(),
            rows.loc[pit_exit[rows.index], "LapNumber"].tolist(),
            [stint for stint in records["stints"] if str(stint["driver_number"]) == driver],
        )
        out.loc[rows.index, "StintSource"] = placement.source
        ends = [*(stint.first_lap - 1 for stint in placement.stints[1:]), rows["LapNumber"].max()]
        for number, (stint, last) in enumerate(zip(placement.stints, ends, strict=True), start=1):
            index = rows.index[rows["LapNumber"].between(stint.first_lap, last)]
            out.loc[index, "Stint"] = float(number)
            out.loc[index, "Compound"] = stint.compound
            if stint.age_at_start is not None:
                out.loc[index, "TyreLife"] = (
                    out.loc[index, "LapNumber"] - stint.first_lap + stint.age_at_start + 1
                )
                out.loc[index, "FreshTyre"] = stint.age_at_start == 0
    # A stop is the line crossed in the pit lane between an in-lap and the lap that
    # begins there. Pit records are not used: the feed files some under other laps
    # and omits others, while every record it does publish falls in such a lap.
    following = laps.groupby("driver_number")[["lap_number", "is_pit_out_lap"]].shift(-1)
    consecutive = following["lap_number"].eq(laps["lap_number"] + 1)
    in_lap = consecutive & following["is_pit_out_lap"].eq(True)
    out["PitInTime"] = out.groupby("DriverNumber")["LapStartTime"].shift(-1).where(in_lap)
    out["PitOutTime"] = out["LapStartTime"].where(pit_exit)
    out["Position"] = np.nan
    positions = pd.DataFrame(records["position"])
    if positions.empty:
        raise ValueError("OpenF1 positions are required for race training")
    positions["date"] = pd.to_datetime(positions["date"], utc=True, format="mixed")
    for driver, group in laps.groupby("driver_number"):
        known = positions[positions["driver_number"].eq(driver)].sort_values("date")
        times = (
            pd.DataFrame(
                {
                    "date": start.loc[group.index] + out.loc[group.index, "LapTime"],
                    "_row": group.index,
                }
            )
            .dropna(subset=["date"])
            .sort_values("date")
        )
        if known.empty or times.empty:
            continue
        joined = pd.merge_asof(times, known[["date", "position"]], on="date", direction="backward")
        out.loc[joined["_row"], "Position"] = joined["position"].to_numpy()
    # A lap carries every status in force during it.
    changes = track_status_changes(
        records["race_control"], start.groupby(out["LapNumber"]).min().dropna()
    )
    out["TrackStatus"] = "1"
    for idx in out.index:
        begin = start.loc[idx]
        end = begin + out.loc[idx, "LapTime"]
        prior = [code for date, code in changes if date <= begin]
        during = [code for date, code in changes if begin < date <= end]
        out.loc[idx, "TrackStatus"] = "".join(sorted({prior[-1] if prior else "1", *during}))
    out["IsAccurate"] = accurate_laps(out)
    weather = pd.DataFrame(records["weather"])
    if not weather.empty:
        weather["Time"] = pd.to_datetime(weather["date"], utc=True, format="mixed") - origin
        weather = weather.rename(
            columns={
                "track_temperature": "TrackTemp",
                "air_temperature": "AirTemp",
                "rainfall": "Rainfall",
            }
        )
    return join_weather(out, weather)


def acquire_openf1(
    client: ArchiveClient, year: int, round_number: int, date: pd.Timestamp, root: Path
) -> dict[str, Any]:
    """Acquire a matched historical race and publish validated canonical layers."""
    sessions = client.get("sessions", year=year, session_name="Race")
    matches = [
        session
        for session in sessions
        if abs(pd.Timestamp(session["date_start"]) - date) < pd.Timedelta(days=2)
        and not session.get("is_cancelled", False)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one OpenF1 race for {year} round {round_number}; got {len(matches)}"
        )
    session = matches[0]
    race = decode_session(
        client, year, round_number, session["session_key"], pd.Timestamp(session["date_start"])
    )
    return publish_session(race, root)


@dataclass(frozen=True)
class DecodedRace:
    """One race decoded from its responses into validated layers, not yet written."""

    year: int
    round_number: int
    session_key: int
    origin: pd.Timestamp
    bronze: pd.DataFrame
    silver: pd.DataFrame
    gold: pd.DataFrame
    pit_records: int


def decode_session(
    client: ArchiveClient,
    year: int,
    round_number: int,
    session_key: int,
    origin: pd.Timestamp,
) -> DecodedRace:
    """Decode one race from its responses without writing anything.

    Args:
        client: Source of the session's responses, retained or fetched.
        year: Championship year.
        round_number: Round within the year.
        session_key: OpenF1 key of the race session.
        origin: Scheduled session start, the zero of all session-relative times.

    Returns:
        The race's validated bronze, silver and gold layers.

    Raises:
        ValueError: If the responses cannot make a race or list a lap twice.
    """
    records = {endpoint: client.get(endpoint, session_key=session_key) for endpoint in ENDPOINTS}
    raw = canonical_laps(records, origin)
    BronzeLapSchema.validate(raw)
    if raw.duplicated(["DriverNumber", "LapNumber"]).any():
        raise ValueError("Duplicate driver/lap keys in OpenF1")
    silver = bronze_to_silver(raw, year, round_number, "R")
    gold = silver_to_gold(silver, int(raw["LapNumber"].max()), session_start=origin)
    return DecodedRace(
        year, round_number, session_key, origin, raw, silver, gold, len(records["pit"])
    )


def publish_session(race: DecodedRace, root: Path) -> dict[str, Any]:
    """Write a decoded race under a lake root.

    Args:
        race: The decoded race.
        root: Lake root to publish under.

    Returns:
        The manifest record for the session, with checksums and quality counts.
    """
    files = {}
    for layer, frame in (("bronze", race.bronze), ("silver", race.silver), ("gold", race.gold)):
        path = root / build_parquet_key(layer, race.year, race.round_number, "R")
        write_parquet(path, frame)
        files[layer] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
    return {
        "status": "complete",
        "source": "OpenF1",
        "feature_version": FEATURE_VERSION,
        "year": race.year,
        "round_number": race.round_number,
        "session_key": race.session_key,
        "total_laps": int(race.bronze["LapNumber"].max()),
        "distance_source": "observed_max_lap",
        "rows": len(race.bronze),
        "quality_note": (
            "Accuracy by FastF1's rule (ADR 0011); yellows from sector flags (ADR 0012); "
            "deleted-lap status unavailable"
        ),
        "decoder_version": DECODER_VERSION,
        "quality": {
            "cars_by_stint_source": {
                str(source): int(count)
                for source, count in race.bronze.groupby("DriverNumber")["StintSource"]
                .first()
                .value_counts()
                .sort_index()
                .items()
            },
            "pit_exit_laps": int(race.bronze["PitOutTime"].notna().sum()),
            "pit_records": race.pit_records,
            **status_pace_mismatches(race.gold),
            "accurate_laps": int(race.bronze["IsAccurate"].sum()),
            "yellow_laps": int(
                race.gold["track_status_encoded"].eq(TRACK_STATUS_ENCODING["2"]).sum()
            ),
        },
        "session_origin_utc": str(race.origin),
        "files": files,
    }


def rebuild_openf1(root: Path) -> dict[str, Any]:
    """Re-derive a lake's OpenF1 races from the responses it retains.

    Nothing is fetched, so a decoder change reaches an existing lake without the
    network and without changing which responses the lake rests on. Every race is
    decoded before any is written, so a failure leaves the lake as it was.

    Args:
        root: Lake root holding ``manifest.json`` and ``openf1_raw``.

    Returns:
        The updated manifest.

    Raises:
        FileNotFoundError: If a session's responses are not all retained.
        ValueError: If the lake holds an OpenF1 session that is not a race, or a
            race cannot be decoded.
    """
    manifest_path = root / "manifest.json"
    manifest = cast(dict[str, Any], json.loads(manifest_path.read_text(encoding="utf-8")))
    client = ArchiveClient(root / "openf1_raw", offline=True)
    previous = {
        key: record
        for key, record in manifest["sessions"].items()
        if record.get("source") == "OpenF1" and record.get("status") == "complete"
    }
    not_races = sorted(key for key in previous if not key.endswith("/R"))
    if not_races:
        # Layers are published as race partitions; a sprint would be filed as a race.
        raise ValueError(f"Only race sessions can be re-derived, not {', '.join(not_races)}")
    decoded = {
        key: decode_session(
            client,
            int(record["year"]),
            int(record["round_number"]),
            int(record["session_key"]),
            pd.Timestamp(record["session_origin_utc"]),
        )
        for key, record in previous.items()
    }
    for key, race in decoded.items():
        record = publish_session(race, root)
        if "circuit_reference_round" in previous[key]:
            record["circuit_reference_round"] = previous[key]["circuit_reference_round"]
        manifest["sessions"][key] = record
    if "config" in manifest:
        # A lake copied from another keeps that lake's acquisition settings.
        manifest["config"]["root"] = str(root)
    write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    """Re-derive one lake's races in place from its retained OpenF1 responses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    rebuild_openf1(parser.parse_args().root)


if __name__ == "__main__":
    main()
