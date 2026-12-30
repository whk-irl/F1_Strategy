"""Offline tests for how OpenF1 responses become track status, pit laps and tyre stints.

Each scenario is a cut-down copy of a sequence in the 2026 feed (ADR 0010). Sector
yellows become the yellow status FastF1 reads (ADR 0012) and the accurate-lap tests
follow FastF1's rule (ADR 0011). The last tests re-derive a lake from the responses it
retains.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError
from services.ingestion.acquire import FEATURE_VERSION, file_sha256, write_json
from services.ingestion.openf1_archive import (
    DECODER_VERSION,
    ArchiveClient,
    acquire_openf1,
    canonical_laps,
    main,
    rebuild_openf1,
)
from services.ingestion.openf1_race_state import (
    accurate_laps,
    place_stints,
    status_pace_mismatches,
)
from services.ingestion.schemas.bronze import BronzeLapSchema
from services.ingestion.transforms import _encode_track_status, bronze_to_silver

ORIGIN = pd.Timestamp("2026-06-07T13:00:00Z")
CLEAR, YELLOW, SAFETY_CAR, VIRTUAL, RED = 0, 1, 2, 3, 4

SESSION_STARTED = {"category": "SessionStatus", "message": "SESSION STARTED"}
RED_FLAG = {"category": "Other", "message": "RED FLAG - RACE SUSPENDED"}
TRACK_CLEAR = {"category": "Flag", "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"}
STANDING_START = {"category": "Other", "message": "STANDING START"}
EXTRA_FORMATION_LAP = {"category": "Other", "message": "EXTRA FORMATION LAP"}
SAFETY_CAR_DEPLOYED = {"category": "SafetyCar", "message": "SAFETY CAR DEPLOYED"}
VSC_DEPLOYED = {"category": "SafetyCar", "message": "VSC DEPLOYED"}
VSC_ENDING = {"category": "SafetyCar", "message": "VSC ENDING"}


def _sector(flag: str, sector: int) -> dict[str, Any]:
    """A flag at one marshalling sector, as the 2026 feed words it."""
    return {
        "category": "Flag",
        "flag": flag,
        "scope": "Sector",
        "sector": sector,
        "message": f"{flag} IN TRACK SECTOR {sector}",
    }


def _records(
    lap_starts: list[float],
    *,
    messages: list[tuple[float, dict[str, Any]]] | None = None,
    pit_out_laps: tuple[int, ...] = (),
    stints: list[dict[str, Any]] | None = None,
    pit: list[dict[str, Any]] | None = None,
    untimed_extra_lap: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Two cars, two seconds apart, each starting its laps at the given offsets."""
    laps = []
    for driver, gap in ((1, 0.0), (44, 2.0)):
        for index, begin in enumerate(lap_starts):
            following = lap_starts[index + 1] if index + 1 < len(lap_starts) else begin + 90.0
            duration = following - begin
            laps.append(
                {
                    "driver_number": driver,
                    "lap_number": index + 1,
                    "date_start": str(ORIGIN + pd.Timedelta(seconds=begin + gap)),
                    "lap_duration": duration,
                    "duration_sector_1": duration / 3,
                    "duration_sector_2": duration / 3,
                    "duration_sector_3": duration / 3,
                    "is_pit_out_lap": index + 1 in pit_out_laps,
                }
            )
    if untimed_extra_lap:
        laps.append(
            {
                "driver_number": 1,
                "lap_number": len(lap_starts) + 1,
                "date_start": str(ORIGIN + pd.Timedelta(seconds=lap_starts[-1] + 90.0)),
                "lap_duration": None,
                "duration_sector_1": None,
                "duration_sector_2": None,
                "duration_sector_3": None,
                "is_pit_out_lap": False,
            }
        )
    return {
        "laps": laps,
        "drivers": [
            {"driver_number": number, "name_acronym": code, "team_name": "T"}
            for number, code in ((1, "AAA"), (44, "HAM"))
        ],
        "stints": [{"driver_number": 1, **stint} for stint in stints or []],
        "pit": pit or [],
        "position": [
            {"driver_number": number, "position": place, "date": str(ORIGIN)}
            for number, place in ((1, 1), (44, 2))
        ],
        "race_control": [
            {"flag": None, "scope": None, **message, "date": str(ORIGIN + pd.Timedelta(seconds=at))}
            for at, message in messages or []
        ],
        "weather": [
            {"date": str(ORIGIN), "track_temperature": 35, "air_temperature": 25, "rainfall": 0}
        ],
    }


def _status(lap_starts: list[float], messages: list[tuple[float, dict[str, Any]]]) -> list[int]:
    raw = canonical_laps(_records(lap_starts, messages=messages), ORIGIN)
    car = raw[raw["DriverNumber"].eq("1")].sort_values("LapNumber")
    return _encode_track_status(car["TrackStatus"]).tolist()


def _car(records: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    raw = canonical_laps(records, ORIGIN)
    return raw[raw["DriverNumber"].eq("1")].sort_values("LapNumber").reset_index(drop=True)


EVEN_LAPS = [0.0, 90.0, 180.0, 270.0, 360.0]
# A red flag on lap 3, a lap behind the safety car, a lap ending on the grid,
# then the lap from the grid: 2026 Monaco, laps 68 to 71.
RESTART_LAPS = [0.0, 90.0, 180.0, 1210.0, 1310.0, 1470.0, 1565.0, 1655.0, 1745.0]
SUSPENSION = [
    (200.0, RED_FLAG),
    (600.0, TRACK_CLEAR),
    (1200.0, SESSION_STARTED),
]


def test_virtual_safety_car_is_recognized_by_its_2026_wording():
    # 2026 feeds say "VSC DEPLOYED"; only the long form was matched before.
    status = _status(
        EVEN_LAPS,
        [
            (100.0, {"category": "SafetyCar", "message": "VSC DEPLOYED"}),
            (200.0, {"category": "SafetyCar", "message": "VSC ENDING"}),
            (212.0, TRACK_CLEAR),
        ],
    )
    assert status == [CLEAR, VIRTUAL, VIRTUAL, CLEAR, CLEAR]


def test_virtual_safety_car_upgraded_to_a_safety_car_ends_at_the_track_clear():
    # 2026 round 16 went from VSC to safety car with no "VSC ENDING"; a late one
    # must not hand the safety-car laps back to the VSC.
    status = _status(
        EVEN_LAPS,
        [
            (100.0, {"category": "SafetyCar", "message": "VSC DEPLOYED"}),
            (200.0, SAFETY_CAR_DEPLOYED),
            (280.0, {"category": "SafetyCar", "message": "VSC ENDING"}),
            (300.0, TRACK_CLEAR),
        ],
    )
    assert status == [CLEAR, VIRTUAL, VIRTUAL, SAFETY_CAR, CLEAR]


def test_whole_track_yellow_is_kept_but_never_replaces_a_safety_car():
    yellow = {"category": "Flag", "flag": "YELLOW", "scope": "Track", "message": "YELLOW"}
    assert _status(EVEN_LAPS, [(100.0, yellow), (200.0, TRACK_CLEAR)]) == [
        CLEAR,
        YELLOW,
        YELLOW,
        CLEAR,
        CLEAR,
    ]
    status = _status(
        EVEN_LAPS, [(100.0, SAFETY_CAR_DEPLOYED), (150.0, yellow), (300.0, TRACK_CLEAR)]
    )
    assert status == [CLEAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR]


def test_sector_clear_does_not_end_a_safety_car():
    # 2026 Japan: marshals cleared two sectors on lap 26, the safety car came in on lap 27.
    sector_clear = {
        "category": "Flag",
        "flag": "CLEAR",
        "scope": "Sector",
        "message": "CLEAR IN TRACK SECTOR 7",
    }
    status = _status(
        EVEN_LAPS, [(100.0, SAFETY_CAR_DEPLOYED), (150.0, sector_clear), (300.0, TRACK_CLEAR)]
    )
    assert status == [CLEAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR]


@pytest.mark.parametrize("flag", ["YELLOW", "DOUBLE YELLOW"])
def test_yellow_in_one_sector_is_a_yellow_for_every_car(flag):
    # 2026 round 14, lap 5: six seconds of yellow in one sector. The status FastF1
    # reads does not say where a yellow is, so every lap run meanwhile carries it.
    records = _records(
        EVEN_LAPS, messages=[(100.0, _sector(flag, 23)), (106.0, _sector("CLEAR", 23))]
    )
    raw = canonical_laps(records, ORIGIN)
    for driver in ("1", "44"):
        car = raw[raw["DriverNumber"].eq(driver)].sort_values("LapNumber")
        assert car["TrackStatus"].tolist() == ["1", "12", "1", "1", "1"]
        # FastF1 counts a lap under yellow as accurate; it is not a clear lap.
        assert car["IsAccurate"].tolist() == [False, True, True, True, True]


def test_yellow_lasts_until_the_last_sector_is_clear():
    # 2026 round 14, lap 1: two sectors went yellow together and were cleared apart.
    status = _status(
        EVEN_LAPS,
        [
            (80.0, _sector("YELLOW", 2)),
            (80.0, _sector("YELLOW", 1)),
            (83.0, _sector("CLEAR", 2)),
            (100.0, _sector("CLEAR", 1)),
        ],
    )
    assert status == [YELLOW, YELLOW, CLEAR, CLEAR, CLEAR]


def test_sector_raised_to_double_yellow_is_cleared_once():
    # 2026 round 6, lap 71.
    status = _status(
        EVEN_LAPS,
        [
            (100.0, _sector("YELLOW", 10)),
            (102.0, _sector("DOUBLE YELLOW", 10)),
            (113.0, _sector("CLEAR", 10)),
        ],
    )
    assert status == [CLEAR, YELLOW, CLEAR, CLEAR, CLEAR]


def test_clear_in_a_sector_that_shows_no_yellow_changes_nothing():
    # 2026 round 13, lap 13: a slippery-surface warning is withdrawn with the same message.
    assert _status(EVEN_LAPS, [(100.0, _sector("CLEAR", 14))]) == [CLEAR] * 5


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("CLEAR", "DOUBLE YELLOW", [CLEAR, YELLOW, YELLOW, CLEAR, CLEAR]),
        ("DOUBLE YELLOW", "CLEAR", [CLEAR, YELLOW, CLEAR, CLEAR, CLEAR]),
    ],
)
def test_sector_flags_dated_alike_apply_in_the_order_the_feed_lists_them(first, second, expected):
    # 2026 round 8, lap 26: sector 1 is cleared and shown double yellow again within
    # one second, in that order, and cleared 8 s later.
    status = _status(
        EVEN_LAPS,
        [
            (100.0, _sector("DOUBLE YELLOW", 1)),
            (170.0, _sector(first, 1)),
            (170.0, _sector(second, 1)),
            (200.0, _sector("CLEAR", 1)),
        ],
    )
    assert status == expected


def test_yellow_before_a_safety_car_stays_on_the_lap_it_was_shown_on():
    # 2026 round 3: yellow in sector 21, the safety car 17 s later, the sector
    # cleared under it. FastF1 writes such a lap "124".
    car = _car(
        _records(
            EVEN_LAPS,
            messages=[
                (100.0, _sector("YELLOW", 21)),
                (117.0, SAFETY_CAR_DEPLOYED),
                (250.0, _sector("CLEAR", 21)),
                (300.0, TRACK_CLEAR),
            ],
        )
    )
    assert car["TrackStatus"].tolist() == ["1", "124", "4", "14", "1"]


def test_yellow_shown_under_a_neutralization_does_not_show_in_the_status():
    # 2026 round 1, lap 12: the VSC came first and the sector flags eight seconds later.
    car = _car(
        _records(
            EVEN_LAPS,
            messages=[
                (100.0, VSC_DEPLOYED),
                (108.0, _sector("YELLOW", 13)),
                (111.0, _sector("DOUBLE YELLOW", 13)),
                (195.0, _sector("CLEAR", 13)),
                (200.0, VSC_ENDING),
                (212.0, TRACK_CLEAR),
            ],
        )
    )
    assert car["TrackStatus"].tolist() == ["1", "16", "167", "1", "1"]


def test_track_clear_ends_a_yellow_the_feed_never_cleared():
    # The status FastF1 reads is clear after every neutralization (ADR 0012), so a
    # sector the feed forgot must not turn the rest of the race yellow.
    status = _status(
        EVEN_LAPS,
        [
            (100.0, _sector("DOUBLE YELLOW", 5)),
            (110.0, VSC_DEPLOYED),
            (200.0, VSC_ENDING),
            (212.0, TRACK_CLEAR),
        ],
    )
    assert status == [CLEAR, VIRTUAL, VIRTUAL, CLEAR, CLEAR]


def test_restart_ends_the_yellows_shown_before_and_during_a_red_flag():
    # 2026 round 13: three sectors were yellow when the race was stopped and more
    # went yellow while the cars were recovered.
    status = _status(
        RESTART_LAPS,
        [
            (190.0, _sector("YELLOW", 15)),
            (200.0, RED_FLAG),
            (371.0, _sector("DOUBLE YELLOW", 16)),
            (1200.0, SESSION_STARTED),
        ],
    )
    assert status == [CLEAR, CLEAR, RED, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR]


def test_standing_restart_ends_the_yellows_of_the_suspension():
    status = _status(
        RESTART_LAPS,
        [
            (200.0, RED_FLAG),
            (371.0, _sector("DOUBLE YELLOW", 16)),
            (1200.0, SESSION_STARTED),
            (1340.0, STANDING_START),
        ],
    )
    assert status == [CLEAR, CLEAR, RED, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR, CLEAR]


def test_yellow_on_the_lap_from_the_grid_shows_once_the_held_code_is_released():
    # 2026 round 6, lap 71: an incident on the lap from the grid. The decoder holds
    # the safety-car code over that lap; nothing has declared the track clear since.
    status = _status(
        RESTART_LAPS,
        [
            *SUSPENSION,
            (1340.0, STANDING_START),
            (1480.0, _sector("YELLOW", 10)),
            (1600.0, _sector("CLEAR", 10)),
        ],
    )
    assert status[3:] == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, YELLOW, CLEAR, CLEAR]


def test_yellow_left_from_before_the_start_does_not_reach_the_race():
    # Sectors go yellow on the laps to the grid; a race starts on a clear track.
    status = _status(
        [5.0, 95.0, 185.0], [(-1380.0, _sector("DOUBLE YELLOW", 15)), (5.0, SESSION_STARTED)]
    )
    assert status == [CLEAR, CLEAR, CLEAR]


def test_track_clear_during_a_suspension_does_not_resume_the_race():
    status = _status(RESTART_LAPS, [(200.0, RED_FLAG), (600.0, TRACK_CLEAR)])
    assert status[2:] == [RED] * 7


def test_restart_with_no_standing_start_announced_is_clear_from_the_session_start():
    # No 2026 race restarted on the move, so nothing shows how the feed would end
    # the laps behind the safety car; they stay clear rather than never ending.
    status = _status(RESTART_LAPS, SUSPENSION)
    assert status == [CLEAR, CLEAR, RED, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR]


def test_pit_exit_opening_resumes_a_race_without_session_messages():
    # Feeds before 2026 mark a resumption with the green pit-exit light only.
    red_flag = {"category": "Flag", "flag": "RED", "scope": "Track", "message": "RED FLAG"}
    green_light = {
        "category": "Flag",
        "flag": "GREEN",
        "scope": "Track",
        "message": "GREEN LIGHT - PIT EXIT OPEN",
    }
    status = _status(RESTART_LAPS, [(200.0, red_flag), (600.0, TRACK_CLEAR), (1200.0, green_light)])
    assert status == [CLEAR, CLEAR, RED, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR, CLEAR]


def test_laps_behind_the_safety_car_before_a_standing_restart():
    # The feed never marks the restart itself, so the lap from the grid is held too:
    # where the timing line lies before the grid it includes the wait for the lights.
    status = _status(RESTART_LAPS, [*SUSPENSION, (1340.0, STANDING_START)])
    assert status == [CLEAR, CLEAR, RED, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR, CLEAR]


def test_extra_formation_lap_extends_the_laps_behind_the_safety_car():
    # 2026 Netherlands: the feed did not repeat "STANDING START" after the extra lap.
    status = _status(
        RESTART_LAPS, [*SUSPENSION, (1340.0, STANDING_START), (1480.0, EXTRA_FORMATION_LAP)]
    )
    assert status[3:] == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR]


def test_repeated_standing_start_uses_the_last_announcement():
    # 2026 Italy: announced on lap 4, aborted, announced again on lap 5.
    status = _status(
        RESTART_LAPS,
        [
            *SUSPENSION,
            (1250.0, STANDING_START),
            (1400.0, EXTRA_FORMATION_LAP),
            (1500.0, STANDING_START),
        ],
    )
    assert status[3:] == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR]


def test_safety_car_on_the_lap_from_the_grid_outlasts_the_restart():
    status = _status(
        RESTART_LAPS,
        [
            *SUSPENSION,
            (1340.0, STANDING_START),
            (1500.0, SAFETY_CAR_DEPLOYED),
            (1700.0, TRACK_CLEAR),
        ],
    )
    assert status[3:] == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR]


def test_standing_restart_does_not_reach_back_past_the_red_flag():
    # Every 2026 race also reports "SESSION STARTED" at its original start.
    status = _status(RESTART_LAPS, [(0.0, SESSION_STARTED), *SUSPENSION, (1340.0, STANDING_START)])
    assert status == [CLEAR, CLEAR, RED, SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR, CLEAR]


def test_neutralization_after_the_restart_is_decoded_as_usual():
    status = _status(
        RESTART_LAPS,
        [
            *SUSPENSION,
            (1340.0, STANDING_START),
            (1700.0, {"category": "SafetyCar", "message": "VSC DEPLOYED"}),
            (1720.0, {"category": "SafetyCar", "message": "VSC ENDING"}),
            (1732.0, TRACK_CLEAR),
        ],
    )
    assert status[3:] == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, VIRTUAL, CLEAR]


def test_race_started_behind_the_safety_car():
    # 2026 round 16: two laps behind the safety car, then a standing start.
    status = _status(
        [5.0, 165.0, 400.0, 515.0, 625.0],
        [
            (5.0, SESSION_STARTED),
            (5.0, {"category": "Other", "message": "RACE START"}),
            (230.0, STANDING_START),
        ],
    )
    assert status == [SAFETY_CAR, SAFETY_CAR, SAFETY_CAR, CLEAR, CLEAR]


def test_start_procedure_messages_before_the_first_lap_change_nothing():
    # Formation laps behind the safety car and aborted starts are not race laps.
    status = _status(
        [5.0, 95.0, 185.0],
        [(-120.0, STANDING_START), (-60.0, EXTRA_FORMATION_LAP), (5.0, SESSION_STARTED)],
    )
    assert status == [CLEAR, CLEAR, CLEAR]


def test_in_lap_is_the_lap_before_each_lap_started_in_the_pit_lane():
    # 2026 Australia filed stops under the wrong lap and left others out; every
    # record is published as the car leaves, so its time falls in the out-lap.
    lap_starts = [float(90 * index) for index in range(8)]
    misfiled = {
        "driver_number": 1,
        "lap_number": 8,
        "date": str(ORIGIN + pd.Timedelta(seconds=275)),
        "pit_duration": 18.3,
    }
    silver = bronze_to_silver(
        canonical_laps(_records(lap_starts, pit_out_laps=(4, 7), pit=[misfiled]), ORIGIN),
        2026,
        1,
        "R",
    )
    car = silver[silver["driver_number"].eq("1")].sort_values("lap_number")
    assert car["pit_in_this_lap"].tolist() == [False, False, True, False, False, True, False, False]
    assert car["pit_out_this_lap"].tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]


def test_stint_fed_from_the_in_lap_starts_on_the_out_lap():
    # 2026 Australia and Monaco: every later stint began one lap early.
    car = _car(
        _records(
            [float(90 * index) for index in range(8)],
            pit_out_laps=(4,),
            stints=[
                {
                    "stint_number": 1,
                    "compound": "MEDIUM",
                    "lap_start": 1,
                    "lap_end": 2,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "HARD",
                    "lap_start": 3,
                    "lap_end": 8,
                    "tyre_age_at_start": 0,
                },
            ],
        )
    )
    assert car["Compound"].tolist() == ["MEDIUM"] * 3 + ["HARD"] * 5
    assert car["TyreLife"].tolist() == [1, 2, 3, 1, 2, 3, 4, 5]
    assert car["Stint"].tolist() == [1, 1, 1, 2, 2, 2, 2, 2]
    assert car["StintSource"].eq("pit_exit").all()


def test_scrambled_stint_laps_follow_the_pit_exits_in_order():
    # 2026 round 16, car 5: the sets are in order but the laps are not. The soft
    # refitted on lap 10 is two laps old, which only the pit-exit placement explains.
    car = _car(
        _records(
            [float(90 * index) for index in range(18)],
            pit_out_laps=(3, 10, 16),
            stints=[
                {
                    "stint_number": 1,
                    "compound": "SOFT",
                    "lap_start": 1,
                    "lap_end": 1,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "INTERMEDIATE",
                    "lap_start": 2,
                    "lap_end": 2,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 3,
                    "compound": "SOFT",
                    "lap_start": 3,
                    "lap_end": 9,
                    "tyre_age_at_start": 2,
                },
                {
                    "stint_number": 4,
                    "compound": "HARD",
                    "lap_start": 10,
                    "lap_end": 15,
                    "tyre_age_at_start": 0,
                },
            ],
        )
    )
    assert car["Compound"].tolist() == (
        ["SOFT"] * 2 + ["INTERMEDIATE"] * 7 + ["SOFT"] * 6 + ["HARD"] * 3
    )
    assert car.loc[car["LapNumber"].eq(10), "TyreLife"].item() == 3
    assert not car.loc[car["LapNumber"].eq(10), "FreshTyre"].item()


def test_stints_already_on_pit_exits_are_kept_as_fed():
    car = _car(
        _records(
            [float(90 * index) for index in range(6)],
            pit_out_laps=(4,),
            stints=[
                {
                    "stint_number": 1,
                    "compound": "MEDIUM",
                    "lap_start": 1,
                    "lap_end": 3,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "HARD",
                    "lap_start": 4,
                    "lap_end": 6,
                    "tyre_age_at_start": 0,
                },
            ],
        )
    )
    assert car["Compound"].tolist() == ["MEDIUM"] * 3 + ["HARD"] * 3
    assert car["StintSource"].eq("feed").all()


def test_set_without_a_pit_exit_leaves_the_compound_unknown():
    # 2026 round 16, car 77: two sets listed for a car that never left the pit lane.
    car = _car(
        _records(
            [float(90 * index) for index in range(8)],
            stints=[
                {
                    "stint_number": 1,
                    "compound": "SOFT",
                    "lap_start": 1,
                    "lap_end": 1,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "MEDIUM",
                    "lap_start": 2,
                    "lap_end": 7,
                    "tyre_age_at_start": 0,
                },
            ],
        )
    )
    assert car["Compound"].eq("UNKNOWN").all()
    assert car["TyreLife"].isna().all()
    assert car["Stint"].eq(1).all()
    assert car["StintSource"].eq("unresolved").all()


def test_empty_stint_is_dropped_when_the_feed_lists_one_set_too_many():
    # 2026 round 16, car 81: "HARD 3-2" duplicates the set fitted on lap 3.
    car = _car(
        _records(
            [float(90 * index) for index in range(12)],
            pit_out_laps=(3, 10),
            stints=[
                {
                    "stint_number": 1,
                    "compound": "MEDIUM",
                    "lap_start": 1,
                    "lap_end": 1,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "INTERMEDIATE",
                    "lap_start": 2,
                    "lap_end": 2,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 3,
                    "compound": "HARD",
                    "lap_start": 3,
                    "lap_end": 2,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 4,
                    "compound": "HARD",
                    "lap_start": 3,
                    "lap_end": 9,
                    "tyre_age_at_start": 0,
                },
            ],
        )
    )
    assert car["Compound"].tolist() == ["MEDIUM"] * 2 + ["INTERMEDIATE"] * 7 + ["HARD"] * 3


def test_stint_after_the_chequered_flag_is_ignored():
    # 2026 Belgium, car 12: a set listed for the cool-down lap.
    car = _car(
        _records(
            [float(90 * index) for index in range(6)],
            pit_out_laps=(4,),
            untimed_extra_lap=True,
            stints=[
                {
                    "stint_number": 1,
                    "compound": "MEDIUM",
                    "lap_start": 1,
                    "lap_end": 3,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 2,
                    "compound": "HARD",
                    "lap_start": 4,
                    "lap_end": 6,
                    "tyre_age_at_start": 0,
                },
                {
                    "stint_number": 3,
                    "compound": "SOFT",
                    "lap_start": 7,
                    "lap_end": 7,
                    "tyre_age_at_start": 3,
                },
            ],
        )
    )
    assert car["Compound"].tolist() == ["MEDIUM"] * 3 + ["HARD"] * 3


def test_car_without_stints_keeps_its_pit_exit_stint_numbers():
    car = _car(_records([float(90 * index) for index in range(6)], pit_out_laps=(4,)))
    assert car["Compound"].eq("UNKNOWN").all()
    assert car["Stint"].tolist() == [1, 1, 1, 2, 2, 2]
    assert np.isnan(car["TyreLife"]).all()


def test_bronze_schema_accepts_only_the_known_stint_sources():
    raw = canonical_laps(_records([0.0, 90.0, 180.0]), ORIGIN)
    BronzeLapSchema.validate(raw)
    with pytest.raises(SchemaError):
        BronzeLapSchema.validate(raw.assign(StintSource="guessed"))


def test_fewer_sets_than_pit_exits_leaves_every_stint_unknown():
    placement = place_stints(
        range(1, 7),
        [3, 5],
        [{"stint_number": 1, "compound": "SOFT", "lap_start": 1, "lap_end": 6}],
    )
    assert placement.source == "unresolved"
    assert [stint.first_lap for stint in placement.stints] == [1, 3, 5]
    assert {stint.compound for stint in placement.stints} == {"UNKNOWN"}


def _timed_laps(*laps: dict[str, Any], driver: str = "1") -> pd.DataFrame:
    """One car's canonical laps: 90 s in three equal sectors, clear, unless given."""
    usual = {
        "DriverNumber": driver,
        "LapTime": pd.Timedelta(seconds=90),
        "Sector1Time": pd.Timedelta(seconds=30),
        "Sector2Time": pd.Timedelta(seconds=30),
        "Sector3Time": pd.Timedelta(seconds=30),
        "PitInTime": pd.NaT,
        "PitOutTime": pd.NaT,
        "TrackStatus": "1",
    }
    return pd.DataFrame(
        [{**usual, "LapNumber": number, **lap} for number, lap in enumerate(laps, start=1)]
    )


def test_racing_lap_with_whole_timing_is_accurate_but_never_the_opening_lap():
    # FastF1 has no first-sector time for a lap begun on the grid; OpenF1 publishes one.
    assert accurate_laps(_timed_laps({}, {}, {})).tolist() == [False, True, True]


def test_laps_into_and_out_of_the_pit_lane_are_not_accurate():
    stop = pd.Timedelta(minutes=5)
    laps = _timed_laps({}, {}, {"PitInTime": stop}, {"PitOutTime": stop}, {})
    assert accurate_laps(laps).tolist() == [False, True, False, False, True]


@pytest.mark.parametrize(
    ("status", "accurate"),
    [
        ("1", True),
        ("2", True),
        ("12", True),
        ("14", False),
        ("4", False),
        ("16", False),
        ("67", False),
        ("15", False),
        ("", False),
    ],
)
def test_only_laps_under_clear_or_yellow_flags_are_accurate(status, accurate):
    assert accurate_laps(_timed_laps({}, {"TrackStatus": status})).tolist() == [False, accurate]


@pytest.mark.parametrize("missing", ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"])
def test_lap_without_a_lap_time_or_a_sector_time_is_not_accurate(missing):
    assert accurate_laps(_timed_laps({}, {missing: pd.NaT}, {})).tolist() == [False, False, True]


@pytest.mark.parametrize(
    ("apart_ms", "accurate"), [(0, True), (3, True), (-3, True), (4, False), (-4, False)]
)
def test_sectors_add_up_to_the_lap_time_within_three_milliseconds(apart_ms, accurate):
    lap = {"LapTime": pd.Timedelta(seconds=90, milliseconds=apart_ms)}
    assert accurate_laps(_timed_laps({}, lap)).tolist() == [False, accurate]


def test_lap_after_one_wholly_behind_the_safety_car_is_not_accurate():
    # Only a lap coded "4" alone taints the next one: FastF1 lets the lap after the
    # restart lap ("14") count.
    laps = _timed_laps({}, {"TrackStatus": "4"}, {}, {"TrackStatus": "14"}, {})
    assert accurate_laps(laps).tolist() == [False, False, False, False, True]


def test_lap_before_is_the_same_cars_lap_before():
    behind_safety_car = _timed_laps({}, {}, {"TrackStatus": "4"}, driver="1")
    next_car = _timed_laps({}, {}, {}, driver="44")
    laps = pd.concat([behind_safety_car, next_car], ignore_index=True)
    assert accurate_laps(laps).tolist() == [False, True, False, False, True, True]


def test_flags_stay_on_the_rows_they_were_computed_for():
    laps = _timed_laps({}, {}, {"TrackStatus": "4"}, {}).iloc[[3, 0, 2, 1]]
    flags = accurate_laps(laps)
    assert flags.index.tolist() == [3, 0, 2, 1]
    assert flags.tolist() == [False, False, False, True]


def test_decoder_flags_the_laps_fastf1_would_call_accurate():
    car = _car(
        _records(
            [float(90 * index) for index in range(9)],
            pit_out_laps=(4,),
            messages=[(460.0, SAFETY_CAR_DEPLOYED), (600.0, TRACK_CLEAR)],
        )
    )
    # Not the opening lap, the in-lap, the out-lap or the two laps the safety car touched.
    accurate = [False, True, False, False, True, False, False, True, True]
    assert car["IsAccurate"].tolist() == accurate


def _gold_like(lap_times: dict[int, float], status: dict[int, int]) -> pd.DataFrame:
    """Three cars on identical laps: 90 s unless given, clear unless given."""
    return pd.DataFrame(
        [
            {
                "driver_number": str(driver),
                "lap_number": lap,
                "lap_time_s": lap_times.get(lap, 90.0),
                "track_status_encoded": status.get(lap, CLEAR),
                "pit_in_this_lap": False,
                "pit_out_this_lap": False,
            }
            for driver in (1, 44, 63)
            for lap in range(1, 9)
        ]
    )


def _mismatches(lap_times: dict[int, float], status: dict[int, int]) -> tuple[int, int]:
    counts = status_pace_mismatches(_gold_like(lap_times, status))
    return counts["clear_laps_at_neutral_pace"], counts["neutral_laps_at_racing_pace"]


def test_status_that_agrees_with_the_pace_counts_nothing():
    assert _mismatches({5: 125.0}, {5: SAFETY_CAR}) == (0, 0)
    # Lap 1 is slow in every race.
    assert _mismatches({1: 125.0}, {}) == (0, 0)


def test_missed_neutralization_shows_as_clear_laps_at_neutral_pace():
    assert _mismatches({5: 125.0}, {}) == (3, 0)
    # One slow car is traffic or a mistake.
    one_slow_car = _gold_like({}, {})
    one_slow_car.loc[one_slow_car["lap_number"].eq(5).idxmax(), "lap_time_s"] = 125.0
    assert status_pace_mismatches(one_slow_car)["clear_laps_at_neutral_pace"] == 0


def test_period_that_never_ends_shows_as_neutral_laps_at_racing_pace():
    assert _mismatches({5: 125.0}, {5: SAFETY_CAR, 6: SAFETY_CAR, 7: SAFETY_CAR}) == (0, 6)


def test_laps_under_yellow_belong_to_neither_count():
    # A yellow slows a car in one place and leaves the lap near its usual time.
    assert _mismatches({}, {5: YELLOW}) == (0, 0)
    # Nor is a slow lap under yellow a clear lap at neutral pace.
    assert _mismatches({5: 125.0, 6: 125.0}, {5: YELLOW, 6: YELLOW}) == (0, 0)


SESSION_KEY = 9001
STINTS_FED_FROM_THE_IN_LAP = [
    {"stint_number": 1, "compound": "MEDIUM", "lap_start": 1, "lap_end": 2},
    {"stint_number": 2, "compound": "HARD", "lap_start": 3, "lap_end": 8},
]


VSC_FROM_LAP_TWO = [(100.0, {"category": "SafetyCar", "message": "VSC DEPLOYED"})]


def _retain(root: Path, messages: list[tuple[float, dict[str, Any]]] | None = None) -> None:
    """Store one race's responses the way the archive client retains them."""
    records = _records(
        [float(90 * index) for index in range(8)],
        pit_out_laps=(4,),
        stints=STINTS_FED_FROM_THE_IN_LAP,
        messages=VSC_FROM_LAP_TWO if messages is None else messages,
    )
    for endpoint, rows in records.items():
        write_json(root / "openf1_raw" / f"{endpoint}_session_key-{SESSION_KEY}.json", rows)
    session = {"session_key": SESSION_KEY, "date_start": str(ORIGIN)}
    write_json(root / "openf1_raw" / "sessions_session_name-Race_year-2026.json", [session])


def _never_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = Mock(side_effect=AssertionError("the network was used"))
    monkeypatch.setattr("services.ingestion.openf1_archive.requests.Session.get", fetch)


def test_rebuild_renews_a_lake_from_its_retained_responses(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    stale = {
        "status": "complete",
        "source": "OpenF1",
        "feature_version": FEATURE_VERSION,
        "year": 2026,
        "round_number": 1,
        "session_key": SESSION_KEY,
        "session_origin_utc": str(ORIGIN),
        "circuit_reference_round": 3,
        "files": {},
    }
    other_source = {"status": "complete", "source": "FastF1", "year": 2025, "round_number": 1}
    failed = {"status": "failed", "error": "timeout"}
    sessions = {"2026/01/R": stale, "2025/01/R": other_source, "2026/02/R": failed}
    write_json(root / "manifest.json", {"config": {"root": "copied/from"}, "sessions": sessions})

    manifest = rebuild_openf1(root)

    record = manifest["sessions"]["2026/01/R"]
    assert record["decoder_version"] == DECODER_VERSION
    assert record["circuit_reference_round"] == 3
    assert record["quality"] == {
        "cars_by_stint_source": {"missing": 1, "pit_exit": 1},
        "pit_exit_laps": 2,
        "pit_records": 0,
        "clear_laps_at_neutral_pace": 0,
        "neutral_laps_at_racing_pace": 0,
        "accurate_laps": 0,
        "yellow_laps": 0,
    }
    assert set(record["files"]) == {"bronze", "silver", "gold"}
    assert all(
        file_sha256(Path(file["path"])) == file["sha256"] for file in record["files"].values()
    )
    gold = pd.read_parquet(record["files"]["gold"]["path"])
    car = gold[gold["driver_number"].eq("1")].sort_values("lap_number")
    assert car["compound"].tolist() == ["MEDIUM"] * 3 + ["HARD"] * 5
    assert car["track_status_encoded"].tolist() == [CLEAR] + [VIRTUAL] * 7
    assert manifest["sessions"]["2025/01/R"] == other_source
    assert manifest["sessions"]["2026/02/R"] == failed
    assert manifest["config"]["root"] == str(root)
    assert json.loads((root / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_rebuild_fails_rather_than_fetch_a_response_it_does_not_retain(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    (root / "openf1_raw" / f"stints_session_key-{SESSION_KEY}.json").unlink()
    record = {
        "status": "complete",
        "source": "OpenF1",
        "year": 2026,
        "round_number": 1,
        "session_key": SESSION_KEY,
        "session_origin_utc": str(ORIGIN),
    }
    write_json(root / "manifest.json", {"sessions": {"2026/01/R": record}})
    with pytest.raises(FileNotFoundError, match="stints"):
        rebuild_openf1(root)


def test_rebuild_rejects_a_lap_the_feed_lists_twice(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    laps_path = root / "openf1_raw" / f"laps_session_key-{SESSION_KEY}.json"
    laps = json.loads(laps_path.read_text(encoding="utf-8"))
    write_json(laps_path, [*laps, laps[0]])
    record = {
        "status": "complete",
        "source": "OpenF1",
        "year": 2026,
        "round_number": 1,
        "session_key": SESSION_KEY,
        "session_origin_utc": str(ORIGIN),
    }
    write_json(root / "manifest.json", {"sessions": {"2026/01/R": record}})
    with pytest.raises(ValueError, match="Duplicate driver/lap keys"):
        rebuild_openf1(root)


def test_rebuild_writes_nothing_when_one_race_cannot_be_decoded(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    record = {
        "status": "complete",
        "source": "OpenF1",
        "year": 2026,
        "session_origin_utc": str(ORIGIN),
    }
    sessions = {
        "2026/01/R": {**record, "round_number": 1, "session_key": SESSION_KEY},
        "2026/02/R": {**record, "round_number": 2, "session_key": SESSION_KEY + 1},
    }
    write_json(root / "manifest.json", {"sessions": sessions})
    before = (root / "manifest.json").read_bytes()
    with pytest.raises(FileNotFoundError, match=str(SESSION_KEY + 1)):
        rebuild_openf1(root)
    assert not list(root.rglob("*.parquet"))
    assert (root / "manifest.json").read_bytes() == before


def test_rebuild_refuses_a_session_that_is_not_a_race(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    sprint = {
        "status": "complete",
        "source": "OpenF1",
        "year": 2026,
        "round_number": 1,
        "session_key": SESSION_KEY,
        "origin_utc": str(ORIGIN),
    }
    write_json(root / "manifest.json", {"sessions": {"2026/01/S": sprint}})
    with pytest.raises(ValueError, match="2026/01/S"):
        rebuild_openf1(root)
    assert not list(root.rglob("*.parquet"))


def test_command_line_rebuilds_a_lake_in_place(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    record = {
        "status": "complete",
        "source": "OpenF1",
        "year": 2026,
        "round_number": 1,
        "session_key": SESSION_KEY,
        "session_origin_utc": str(ORIGIN),
    }
    write_json(root / "manifest.json", {"sessions": {"2026/01/R": record}})
    monkeypatch.setattr("sys.argv", ["openf1_archive", "--root", str(root)])
    main()
    rebuilt = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert rebuilt["sessions"]["2026/01/R"]["decoder_version"] == DECODER_VERSION
    assert "circuit_reference_round" not in rebuilt["sessions"]["2026/01/R"]
    assert "config" not in rebuilt


def test_acquisition_matches_the_race_by_date_and_records_the_decoder(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root)
    client = ArchiveClient(root / "openf1_raw", offline=True)
    record = acquire_openf1(client, 2026, 1, ORIGIN + pd.Timedelta(hours=3), root)
    assert record["session_key"] == SESSION_KEY
    assert record["decoder_version"] == DECODER_VERSION
    assert record["total_laps"] == 8
    with pytest.raises(ValueError, match="Expected one OpenF1 race"):
        acquire_openf1(client, 2026, 2, ORIGIN + pd.Timedelta(days=14), root)


def test_manifest_counts_the_accurate_laps(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root, messages=[])
    client = ArchiveClient(root / "openf1_raw", offline=True)
    record = acquire_openf1(client, 2026, 1, ORIGIN, root)
    # Two cars, eight laps each, less the opening lap, the in-lap and the out-lap.
    assert record["quality"]["accurate_laps"] == 10
    assert "sector sum" not in record["quality_note"]


def test_manifest_counts_the_laps_under_yellow(tmp_path, monkeypatch):
    _never_fetch(monkeypatch)
    root = tmp_path / "lake"
    _retain(root, messages=[(100.0, _sector("YELLOW", 23)), (106.0, _sector("CLEAR", 23))])
    client = ArchiveClient(root / "openf1_raw", offline=True)
    record = acquire_openf1(client, 2026, 1, ORIGIN, root)
    # The second lap of each of the two cars.
    assert record["quality"]["yellow_laps"] == 2
