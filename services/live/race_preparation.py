"""Prepare an upcoming race using only completed pre-race sessions."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.live.race_data import RaceFeed
from services.simulator.circuits import LOCATION_REFERENCE


class SessionMetadata(BaseModel):
    """Calendar identity and scheduled UTC bounds, without session outcomes."""

    model_config = ConfigDict(extra="ignore")

    session_key: int = Field(gt=0)
    meeting_key: int = Field(gt=0)
    year: int = Field(ge=2023)
    session_name: str
    circuit_short_name: str = ""
    location: str = ""
    date_start: datetime
    date_end: datetime
    is_cancelled: bool = False

    @field_validator("date_start", "date_end")
    @classmethod
    def aware_utc(cls, value: datetime) -> datetime:
        """Reject ambiguous local calendar times."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Session timestamps must include a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def ordered_times(self) -> SessionMetadata:
        """Require a positive scheduled session duration."""
        if self.date_end <= self.date_start:
            raise ValueError("Session end must follow its start")
        return self


class DriverPaceSummary(BaseModel):
    """Descriptive completed-session pace, not a fitted race prediction."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    driver_number: str
    completed_timed_laps: int = Field(gt=0)
    best_lap_s: float = Field(gt=0)
    median_lap_s: float = Field(gt=0)


class PreparedSession(BaseModel):
    """A completed pre-race session and the retained timing provenance."""

    model_config = ConfigDict(extra="forbid")

    metadata: SessionMetadata
    timed_laps: int = Field(default=0, ge=0)
    excluded_laps: int = Field(default=0, ge=0)
    laps_file: str | None = None
    laps_sha256: str | None = None
    driver_pace: list[DriverPaceSummary] = Field(default_factory=list)


class RacePreparation(BaseModel):
    """An as-of preparation record that never consumes the target race outcome."""

    model_config = ConfigDict(extra="forbid")

    format_version: Literal[1] = 1
    as_of_utc: datetime
    target: SessionMetadata
    circuit_reference_round: int = Field(ge=0, le=24)
    race_laps: int | None = Field(default=None, ge=1, le=1000)
    distance_source: str | None = None
    calendar_file: str
    calendar_sha256: str
    completed_sessions: list[PreparedSession]
    target_race_laps_or_results_requested: bool = Field(default=False, strict=True)
    battery_values_measured: bool = Field(default=False, strict=True)
    limitation: str = (
        "Pre-race pace summaries are descriptive and are not a fitted race forecast. "
        "Battery charge, recovery and tyre effects require explicit simulation assumptions."
    )


def utc_cutoff(value: datetime) -> datetime:
    """Require an explicit timezone for reproducible preparation cutoffs."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("The preparation cutoff must include a timezone")
    return value.astimezone(UTC)


def next_race(sessions: list[SessionMetadata], as_of: datetime) -> SessionMetadata:
    """Select the earliest not-started, non-cancelled Grand Prix race."""
    cutoff = utc_cutoff(as_of)
    candidates = [
        item
        for item in sessions
        if item.session_name == "Race" and not item.is_cancelled and item.date_start > cutoff
    ]
    if not candidates:
        raise ValueError("No upcoming Grand Prix race is available in the calendar")
    earliest = min(item.date_start for item in candidates)
    matching = [item for item in candidates if item.date_start == earliest]
    if len(matching) != 1:
        raise ValueError("The next race calendar identity is ambiguous")
    return matching[0]


def completed_pre_race_sessions(
    sessions: list[SessionMetadata], target: SessionMetadata, as_of: datetime
) -> list[SessionMetadata]:
    """Return only finished practice/qualifying sessions from the target weekend."""
    cutoff = utc_cutoff(as_of)
    return sorted(
        (
            item
            for item in sessions
            if item.meeting_key == target.meeting_key
            and not item.is_cancelled
            and (item.session_name.startswith("Practice ") or item.session_name == "Qualifying")
            and item.date_end <= cutoff
            and item.date_end < target.date_start
        ),
        key=lambda item: (item.date_start, item.session_key),
    )


def completed_timed_laps(
    records: list[dict[str, Any]], session: SessionMetadata, as_of: datetime
) -> list[dict[str, Any]]:
    """Discard incomplete, future, pit-out and invalid laps before summarization."""
    cutoff = utc_cutoff(as_of)
    if session.date_end > cutoff or not (
        session.session_name.startswith("Practice ") or session.session_name == "Qualifying"
    ):
        raise ValueError("Only completed pre-race sessions may supply pace laps")
    result = []
    for row in records:
        try:
            duration = float(row["lap_duration"])
            start = datetime.fromisoformat(str(row["date_start"]).replace("Z", "+00:00"))
            start = utc_cutoff(start)
            number = int(row["driver_number"])
            session_key = int(row.get("session_key", session.session_key))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            not math.isfinite(duration)
            or duration <= 0
            or number < 1
            or bool(row.get("is_pit_out_lap", False))
            or start < session.date_start
            or duration > (cutoff - start).total_seconds()
            or session_key != session.session_key
        ):
            continue
        result.append(row)
    return result


def summarize_pace(records: list[dict[str, Any]]) -> list[DriverPaceSummary]:
    """Summarize retained timed laps without inferring fuel or tyre corrections."""
    times: dict[str, list[float]] = {}
    for row in records:
        times.setdefault(str(int(row["driver_number"])), []).append(float(row["lap_duration"]))
    return [
        DriverPaceSummary(
            driver_number=driver,
            completed_timed_laps=len(values),
            best_lap_s=min(values),
            median_lap_s=median(values),
        )
        for driver, values in sorted(times.items(), key=lambda pair: int(pair[0]))
    ]


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _contained_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Preparation archive path escapes the snapshot")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Preparation archive path escapes the snapshot")
    return path


def _verified_json(root: Path, name: str, expected: str) -> Any:
    path = _contained_file(root, name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Preparation archive checksum mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def load_preparation(root: Path) -> RacePreparation:
    """Load and verify an as-of snapshot locally, without any provider requests."""
    directory = root.resolve(strict=True)
    manifest_path = _contained_file(directory, "manifest.json")
    result = RacePreparation.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    cutoff = utc_cutoff(result.as_of_utc)
    if cutoff > datetime.now(UTC):
        raise ValueError("Preparation cutoff is in the future")
    if result.target_race_laps_or_results_requested or result.battery_values_measured:
        raise ValueError("Preparation contains unsupported race access or battery claims")
    if (result.race_laps is None) != (result.distance_source is None):
        raise ValueError("Race distance requires both a lap count and a source URL")
    if result.distance_source is not None:
        source = urlsplit(result.distance_source)
        if source.scheme != "https" or not source.netloc:
            raise ValueError("Race distance source must be an HTTPS URL")
    calendar = _verified_json(directory, result.calendar_file, result.calendar_sha256)
    if not isinstance(calendar, list):
        raise ValueError("Preparation calendar must contain session metadata")
    sessions = [SessionMetadata.model_validate(item) for item in calendar]
    keys = [item.session_key for item in sessions]
    if len(keys) != len(set(keys)):
        raise ValueError("Preparation calendar contains duplicate session keys")
    if next_race(sessions, cutoff) != result.target:
        raise ValueError("Preparation target differs from the as-of calendar")
    reference = LOCATION_REFERENCE.get(result.target.circuit_short_name) or LOCATION_REFERENCE.get(
        result.target.location, 0
    )
    if result.circuit_reference_round != reference:
        raise ValueError("Preparation circuit reference differs from the target")
    expected = completed_pre_race_sessions(sessions, result.target, cutoff)
    if [item.metadata for item in result.completed_sessions] != expected:
        raise ValueError("Preparation sessions differ from the completed pre-race calendar")
    for item in result.completed_sessions:
        if item.laps_file is None or item.laps_sha256 is None:
            if item.laps_file is not None or item.laps_sha256 is not None:
                raise ValueError("Preparation lap provenance is incomplete")
            if item.timed_laps or item.driver_pace:
                raise ValueError("Preparation pace summaries lack verified timing records")
            continue
        records = _verified_json(directory, item.laps_file, item.laps_sha256)
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            raise ValueError("Preparation timing archive must contain lap records")
        retained = completed_timed_laps(records, item.metadata, cutoff)
        if len(retained) != len(records) or item.timed_laps != len(records):
            raise ValueError("Preparation timing includes invalid or future laps")
        if summarize_pace(retained) != item.driver_pace:
            raise ValueError("Preparation pace summaries differ from verified timing records")
    return result


def prepare_next_race(
    feed: RaceFeed,
    output: Path,
    as_of: datetime,
    *,
    include_pace: bool = False,
    race_laps: int | None = None,
    distance_source: str | None = None,
) -> RacePreparation:
    """Archive the next race's available preparation without requesting its timing."""
    cutoff = utc_cutoff(as_of)
    if output.exists():
        raise FileExistsError("Use a new output directory to preserve the as-of snapshot")
    if (race_laps is None) != (distance_source is None):
        raise ValueError("Race distance requires both a lap count and a source URL")
    if race_laps is not None and (
        type(race_laps) is not int
        or not 1 <= race_laps <= 1000
        or not str(distance_source).startswith("https://")
    ):
        raise ValueError("Invalid sourced race distance")
    rows = []
    for year in (cutoff.year, cutoff.year + 1):
        rows.extend(feed.get("sessions", {"year": year}, refresh=True))
    sessions = [SessionMetadata.model_validate(item) for item in rows]
    keys = [item.session_key for item in sessions]
    if len(keys) != len(set(keys)):
        raise ValueError("The provider calendar contains duplicate session keys")
    target = next_race(sessions, cutoff)
    reference = LOCATION_REFERENCE.get(target.circuit_short_name) or LOCATION_REFERENCE.get(
        target.location, 0
    )
    calendar = "calendar.json"
    calendar_hash = _write_json(output / calendar, rows)
    prepared = []
    for session in completed_pre_race_sessions(sessions, target, cutoff):
        item = PreparedSession(metadata=session)
        if include_pace:
            records = feed.get("laps", {"session_key": session.session_key}, archive=True)
            safe = completed_timed_laps(records, session, cutoff)
            item.timed_laps, item.excluded_laps = len(safe), len(records) - len(safe)
            item.laps_file = f"completed/laps-{session.session_key}.json"
            item.laps_sha256 = _write_json(output / item.laps_file, safe)
            item.driver_pace = summarize_pace(safe)
        prepared.append(item)
    result = RacePreparation(
        as_of_utc=cutoff,
        target=target,
        circuit_reference_round=reference,
        race_laps=race_laps,
        distance_source=distance_source,
        calendar_file=calendar,
        calendar_sha256=calendar_hash,
        completed_sessions=prepared,
    )
    _write_json(output / "manifest.json", result.model_dump(mode="json"))
    return result
