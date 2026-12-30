"""Race state OpenF1 does not publish as such: track status, tyre stints, accurate laps.

OpenF1 carries no track-status stream and dates tyre stints loosely, so both are
rebuilt here from what the feed records reliably: race-control messages, the moment
each car began each lap, and which laps began in the pit lane. ADR 0010 gives the
2026 evidence behind those rules and ADR 0012 the evidence for yellow flags. Laps are
flagged accurate by FastF1's rule, so the flag means the same in every year (ADR 0011).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Literal

import pandas as pd

from services.ingestion.transforms import TRACK_STATUS_ENCODING

StintSource = Literal["feed", "pit_exit", "unresolved", "missing"]

# In the nine 2026 training rounds 99% of clear laps are within 4% of the driver's
# median clear lap and 99.9% within 10%, while a lap run wholly under a safety car
# or VSC is a median 39% slower (ADR 0010).
RACING_PACE_RATIO = 1.05
NEUTRAL_PACE_RATIO = 1.15

_CLEAR = TRACK_STATUS_ENCODING["1"]
_YELLOW = TRACK_STATUS_ENCODING["2"]

# FastF1 calls a lap accurate only if no status but clear and yellow was in force,
# and not if the lap before it was coded safety car and nothing else (ADR 0011).
_RACING_CODES = frozenset("12")
_WHOLLY_BEHIND_SAFETY_CAR = "4"
# Feed times are whole milliseconds and FastF1 allows a gap of three. The half
# absorbs float noise without admitting four.
_SECTOR_SUM_TOLERANCE = pd.Timedelta(microseconds=3500)


class _Signal(Enum):
    SUSPENDED = auto()
    STARTED = auto()
    GREEN = auto()
    CLEAR = auto()
    SAFETY_CAR = auto()
    VIRTUAL = auto()
    VIRTUAL_ENDING = auto()
    GRID_START = auto()
    YELLOW = auto()
    SECTOR_CLEAR = auto()


def _signal(message: dict[str, Any]) -> _Signal | None:
    """Classify a race-control message, or ``None`` if it changes no status.

    Wordings are matched from the start of the message: stewards' notes quote the
    same words ("... NOTED - SAFETY CAR INFRINGEMENT") further in.
    """
    text = str(message.get("message") or "").upper().strip()
    flag, scope = message.get("flag"), message.get("scope")
    whole_track = scope == "Track"
    if flag == "RED" or text.startswith("RED FLAG") or text == "SESSION ABORTED":
        return _Signal.SUSPENDED
    if text == "SESSION STARTED":
        return _Signal.STARTED
    if text.startswith(("VSC DEPLOYED", "VIRTUAL SAFETY CAR DEPLOYED")):
        return _Signal.VIRTUAL
    if text.startswith(("VSC ENDING", "VIRTUAL SAFETY CAR ENDING")):
        return _Signal.VIRTUAL_ENDING
    if text.startswith("SAFETY CAR DEPLOYED"):
        return _Signal.SAFETY_CAR
    if text.startswith(("STANDING START", "EXTRA FORMATION LAP")):
        return _Signal.GRID_START
    if flag == "GREEN" and whole_track:
        return _Signal.GREEN
    if (flag == "CLEAR" and whole_track) or "TRACK CLEAR" in text or "DRS ENABLED" in text:
        return _Signal.CLEAR
    if flag in ("YELLOW", "DOUBLE YELLOW") and scope in ("Sector", "Track"):
        return _Signal.YELLOW
    if flag == "CLEAR" and scope == "Sector":
        return _Signal.SECTOR_CLEAR
    return None


def _lap_in_progress(lap_starts: pd.Series, at: pd.Timestamp) -> int:
    begun = lap_starts[lap_starts <= at]
    return int(begun.index.max()) if not begun.empty else 0


def _grid_start(
    following: Sequence[tuple[pd.Timestamp, _Signal, Any]], lap_starts: pd.Series
) -> tuple[bool, pd.Timestamp | None]:
    """Find the standing start announced during the run that ``following`` continues.

    Returns:
        Whether one was announced once racing laps had begun, and when the first car
        began the second lap after the one the last announcement was made on.
    """
    announced_on = None
    for at, signal, _ in following:
        if signal in (_Signal.SUSPENDED, _Signal.STARTED):
            break
        if signal is _Signal.GRID_START and (lap := _lap_in_progress(lap_starts, at)) >= 1:
            announced_on = lap
    if announced_on is None:
        return False, None
    release = lap_starts.get(announced_on + 2)
    return True, None if release is None else pd.Timestamp(release)


def _record(
    changes: list[tuple[pd.Timestamp, str]], at: pd.Timestamp, whole_track: str, yellow: set[Any]
) -> None:
    """Append the code in force from ``at`` unless it is the one already in force."""
    code = "2" if whole_track == "1" and yellow else whole_track
    if not changes or changes[-1][1] != code:
        changes.append((at, code))


def track_status_changes(
    messages: Sequence[dict[str, Any]], lap_starts: pd.Series
) -> list[tuple[pd.Timestamp, str]]:
    """Turn race-control messages into dated track status codes.

    Codes are those of the timing feed FastF1 reads: "1" clear, "2" yellow, "4"
    safety car, "5" red flag, "6" virtual safety car, "7" virtual safety car ending.

    A yellow is in force while any sector shows one and nothing outranks it: that
    feed does not say where a yellow is, and a neutralization or a red flag replaces
    it (ADR 0012). A sector shows a yellow from its yellow or double yellow until its
    own clear. A whole-track clear and a (re)start end every yellow, because that
    feed is clear after each of them: a sector whose clear the feed lacks must not
    stay yellow.

    A neutralization ends only at a whole-track clear, because marshals clear single
    sectors while the safety car is still out. A red flag holds until the session
    restarts, whatever is cleared meanwhile. When a standing start is announced after
    a (re)start, the laps since that (re)start were run behind the safety car. The
    feed does not say when the lights went out, so the safety-car code is held until
    the first car begins the second lap after the announcement: where the timing line
    lies before the grid, the lap after the announcement still contains the wait.
    Where it lies after the grid, that lap was raced and is coded safety car all the
    same.

    Args:
        messages: OpenF1 ``race_control`` records.
        lap_starts: When the first car began each lap, indexed by lap number.

    Returns:
        Status changes in time order; each code holds until the next change.
    """
    # The sort is stable on purpose: flags dated alike keep the order the feed lists
    # them in, which decides between a clear and a yellow for one sector (ADR 0012).
    events = sorted(
        (
            (pd.to_datetime(message["date"], utc=True), signal, message.get("sector"))
            for message in messages
            if (signal := _signal(message)) is not None
        ),
        key=lambda event: event[0],
    )
    changes: list[tuple[pd.Timestamp, str]] = []
    whole_track = "1"
    # Sectors showing a yellow; ``None`` stands for a yellow over the whole track.
    yellow: set[Any] = set()
    suspended = holding = False
    release: pd.Timestamp | None = None
    for index, (at, signal, sector) in enumerate(events):
        if holding and release is not None and release <= at:
            whole_track, holding = "1", False
            _record(changes, release, whole_track, yellow)
        if signal is _Signal.YELLOW:
            yellow.add(sector)
        elif signal is _Signal.SECTOR_CLEAR:
            yellow.discard(sector)
        elif signal is _Signal.SUSPENDED:
            suspended, holding, whole_track = True, False, "5"
        elif signal is _Signal.STARTED or (signal is _Signal.GREEN and suspended):
            announced, grid_release = _grid_start(events[index + 1 :], lap_starts)
            yellow.clear()
            if announced:
                holding, release, whole_track = True, grid_release, "4"
            elif suspended:
                whole_track = "1"
            suspended = False
        elif suspended:
            continue
        elif signal in (_Signal.SAFETY_CAR, _Signal.VIRTUAL):
            # A deployment on the lap from the grid outlasts the held restart.
            holding = False
            whole_track = "4" if signal is _Signal.SAFETY_CAR else "6"
        elif holding:
            continue
        elif signal is _Signal.VIRTUAL_ENDING:
            if whole_track == "6":
                whole_track = "7"
        elif signal in (_Signal.CLEAR, _Signal.GREEN):
            whole_track = "1"
            yellow.clear()
        _record(changes, at, whole_track, yellow)
    if holding and release is not None:
        _record(changes, release, "1", yellow)
    return changes


@dataclass(frozen=True)
class PlacedStint:
    """A run on one tyre set, starting on the lap the car began with it fitted."""

    first_lap: int
    compound: str
    age_at_start: float | None


@dataclass(frozen=True)
class StintPlacement:
    """A car's tyre sets in race order and how far the feed's lap numbers were kept."""

    source: StintSource
    stints: tuple[PlacedStint, ...]


def place_stints(
    lap_numbers: Collection[int],
    pit_exit_laps: Collection[int],
    stints: Sequence[dict[str, Any]],
) -> StintPlacement:
    """Place a car's tyre sets on the only laps a set can start on.

    A car can change tyres only in the pit lane, so a set starts on the car's first
    lap or on a lap begun in the pit lane. The feed lists the sets in the right
    order, but in some races from the in-lap or under scrambled laps (ADR 0010).
    When it lists exactly one set per possible start, the sets are placed on those
    starts in order. Otherwise the compound is left unknown rather than guessed.

    Args:
        lap_numbers: The race laps the car has a record for.
        pit_exit_laps: Laps the car began in the pit lane.
        stints: OpenF1 ``stints`` records for this car.

    Returns:
        One stint per possible start, with ``source`` saying whether the feed's laps
        were kept ("feed"), moved ("pit_exit") or unusable ("unresolved", "missing").
    """
    first, last = min(lap_numbers), max(lap_numbers)
    starts = [first, *sorted(lap for lap in set(pit_exit_laps) if first < lap <= last)]
    unknown = tuple(PlacedStint(lap, "UNKNOWN", None) for lap in starts)
    sets = sorted(
        (
            stint
            for stint in stints
            # Sets listed for the cool-down lap start after the car's last race lap.
            if stint.get("lap_start") is not None and int(stint["lap_start"]) <= last
        ),
        key=lambda stint: (int(stint.get("stint_number") or 0), int(stint["lap_start"])),
    )
    if not sets:
        return StintPlacement("missing", unknown)
    if len(sets) > len(starts):
        sets = [
            stint
            for stint in sets
            if stint.get("lap_end") is None or int(stint["lap_end"]) >= int(stint["lap_start"])
        ]
    if len(sets) != len(starts):
        return StintPlacement("unresolved", unknown)
    kept = int(sets[0]["lap_start"]) <= first and all(
        int(stint["lap_start"]) == lap for stint, lap in zip(sets[1:], starts[1:], strict=True)
    )
    return StintPlacement(
        "feed" if kept else "pit_exit",
        tuple(
            PlacedStint(
                lap,
                str(stint.get("compound") or "UNKNOWN"),
                float(stint.get("tyre_age_at_start") or 0),
            )
            for stint, lap in zip(sets, starts, strict=True)
        ),
    )


def _only_racing_codes(codes: str) -> bool:
    return bool(codes) and set(codes) <= _RACING_CODES


def accurate_laps(laps: pd.DataFrame) -> pd.Series:
    """Flag the laps FastF1 would call accurate.

    The 2022-2025 races carry FastF1's flag. OpenF1 races are flagged by the same
    rule, so that the flag picks the same kind of lap in every year (ADR 0011). A lap
    is accurate when the car neither entered nor left the pit lane on it, only clear
    or yellow statuses were in force during it, it has a lap time and three sector
    times that add up to it, and the lap before was not run wholly behind the safety
    car. The first lap is never accurate: FastF1 has no first-sector time for a lap
    begun on the grid, whereas OpenF1 publishes one.

    Args:
        laps: Canonical laps of one session, with pit times and track status set.

    Returns:
        One flag per lap, on the index of ``laps``.
    """
    status = laps["TrackStatus"].astype(str)
    in_order = laps.sort_values(["DriverNumber", "LapNumber"])
    lap_before = status.loc[in_order.index].groupby(in_order["DriverNumber"]).shift(1)
    sectors = laps["Sector1Time"] + laps["Sector2Time"] + laps["Sector3Time"]
    accurate = (
        laps["LapNumber"].gt(1)
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & status.map(_only_racing_codes)
        & (sectors - laps["LapTime"]).abs().le(_SECTOR_SUM_TOLERANCE)
        & lap_before.ne(_WHOLLY_BEHIND_SAFETY_CAR).reindex(laps.index)
    )
    return accurate.astype(bool)


def _shared_by_most(odd: pd.Series, lap_numbers: pd.Series) -> int:
    """Count the odd laps on lap numbers where most of the cars compared are odd."""
    return int((odd & odd.groupby(lap_numbers).transform("mean").gt(0.5)).sum())


def status_pace_mismatches(laps: pd.DataFrame) -> dict[str, int]:
    """Count laps whose coded status disagrees with the pace the field ran.

    ``clear_laps_at_neutral_pace`` are clear-coded laps that most of the field ran
    far off its usual pace: a missed neutralization, or rain. A correct decoding
    leaves almost none in a dry race. ``neutral_laps_at_racing_pace`` are neutralized
    laps that most of the cars so coded ran at their usual pace. A few per period are
    normal: a lap that a period touches for seconds carries its code, and lapped cars
    released to rejoin the queue behind a safety car run at racing pace. Hundreds mean
    a period that never ended. Both counts are reasons to look at a race, not proof
    of a fault. Laps under a yellow are in neither count: a yellow slows a car in one
    place and leaves the lap near its usual time.

    Args:
        laps: Gold laps of one race.

    Returns:
        The two counts, leaving out lap 1 and pit laps.
    """
    racing = laps[
        laps["lap_time_s"].notna()
        & laps["lap_number"].gt(1)
        & ~laps["pit_in_this_lap"].astype(bool)
        & ~laps["pit_out_this_lap"].astype(bool)
    ]
    clear = racing["track_status_encoded"].eq(_CLEAR)
    neutral = racing["track_status_encoded"].gt(_YELLOW)
    usual = racing["lap_time_s"].where(clear).groupby(racing["driver_number"]).transform("median")
    ratio = racing["lap_time_s"] / usual
    lap_numbers = racing["lap_number"]
    return {
        "clear_laps_at_neutral_pace": _shared_by_most(
            ratio[clear] > NEUTRAL_PACE_RATIO, lap_numbers[clear]
        ),
        "neutral_laps_at_racing_pace": _shared_by_most(
            ratio[neutral] < RACING_PACE_RATIO, lap_numbers[neutral]
        ),
    }
