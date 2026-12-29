"""Recorded tyre-class pace (ADR 0009): measured where recorded, guarded where not."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from ml.pipelines import class_pace_validation
from ml.pipelines.class_pace_validation import (
    lap_residuals,
    load_races,
    masked_bridging,
    recorded_laps,
    validate,
)
from services.ingestion.storage import build_parquet_key
from services.simulator.class_pace import (
    INTERMEDIATE,
    SLICK,
    WET,
    ClassPaceAssumptions,
    Support,
    class_consistent_baseline,
    class_pace_profile,
)
from services.simulator.lap_simulator import driver_baseline_delta, field_median_by_lap

MEDIUM, HARD, INTER, FULL_WET, UNKNOWN = 1, 2, 3, 4, 5
COMPOUND_NAMES = {MEDIUM: "MEDIUM", HARD: "HARD", INTER: "INTERMEDIATE", FULL_WET: "WET"}
# FastF1 track-status strings for the simulator's codes 0 to 4.
STATUS_STRINGS = {0: "1", 1: "2", 2: "4", 3: "6", 4: "5"}
LAPS = 20
GAP_S = 6.0
GUARD = 0.3
# Effects are symmetric within each group, so each group's median pace is the base lap.
STAYERS = {"1": -0.3, "2": -0.1, "3": 0.0, "4": 0.0, "5": 0.1, "6": 0.3}
MOVERS = {"7": -0.4, "8": -0.2, "9": 0.2, "10": 0.4}
WINDOW = range(5, 11)


def _base(lap: int) -> float:
    return 90.0 - 0.05 * lap


def _race(
    movers: tuple[str, ...] = tuple(MOVERS), start: int = MEDIUM, gap: float = GAP_S
) -> pd.DataFrame:
    """Ten cars on one compound; `movers` run intermediates, `gap` slower, on laps 5-10."""
    rows = []
    for driver, effect in {**STAYERS, **MOVERS}.items():
        for lap in range(1, LAPS + 1):
            moved = driver in movers and lap in WINDOW
            rows.append(
                {
                    "driver_number": driver,
                    "lap_number": lap,
                    "lap_time_s": _base(lap) + effect + (gap if moved else 0.0),
                    "compound_encoded": INTER if moved else start,
                    "pit_in_this_lap": False,
                    "pit_out_this_lap": False,
                    "is_accurate": True,
                    "track_status_encoded": 0,
                }
            )
    race = pd.DataFrame(rows)
    field = race.groupby("lap_number")["lap_time_s"].transform("median")
    return race.assign(lap_delta_to_field_median_s=race["lap_time_s"] - field)


def _of(race: pd.DataFrame, driver: str) -> pd.DataFrame:
    return race[race["driver_number"].eq(driver)]


def _on(race: pd.DataFrame, drivers: tuple[str, ...], laps: range | tuple[int, ...]) -> pd.Series:
    return race["driver_number"].isin(drivers) & race["lap_number"].isin(list(laps))


def test_dry_race_is_left_untouched():
    race = _race(movers=())
    for driver in (None, "3"):
        profile = class_pace_profile(race, simulated_driver=driver)
        assert not profile.offsets_s[SLICK].any()
        assert (profile.support[SLICK, 1:] == Support.FIELD).all()
        assert (profile.field_class[1:] == SLICK).all()
        assert all(profile.is_plain(MEDIUM, lap) for lap in range(1, LAPS + 1))
        assert not profile.mixed_classes
        np.testing.assert_allclose(profile.field_median_s[1:], field_median_by_lap(race))


def test_class_nobody_ran_is_charged_the_assumed_deficit():
    race = _race(movers=())
    median = field_median_by_lap(race)
    profile = class_pace_profile(race)
    half = ClassPaceAssumptions(unsupported_deficit_fraction=0.5)
    custom = class_pace_profile(race, assumptions=half)
    for tyre, compound in ((INTERMEDIATE, INTER), (WET, FULL_WET)):
        assert (profile.support[tyre, 1:] == Support.UNSUPPORTED).all()
        assert profile.offset_s(compound, 8) == pytest.approx(GUARD * median[8])
        assert custom.offset_s(compound, 8) == pytest.approx(0.5 * median[8])
        assert not profile.is_plain(compound, 8)


def test_mixed_lap_recovers_the_recorded_gap_for_both_classes():
    race = _race()
    median = field_median_by_lap(race)
    for driver in (None, "3", "7"):
        profile = class_pace_profile(race, simulated_driver=driver)
        for lap in WINDOW:
            assert median[lap] + profile.offset_s(MEDIUM, lap) == pytest.approx(_base(lap))
            assert median[lap] + profile.offset_s(INTER, lap) == pytest.approx(_base(lap) + GAP_S)
            assert profile.support_of(INTER, lap) is Support.MEASURED
            assert profile.support_of(MEDIUM, lap) is Support.FIELD
            assert not profile.is_plain(MEDIUM, lap)
        assert not profile.offsets_s[SLICK, 11:].any()
        assert profile.is_plain(MEDIUM, 15)
        assert profile.mixed_classes


def test_simulated_driver_cannot_read_own_laps_when_others_measure_the_class():
    race = _race(movers=("7", "8", "9"))
    race.loc[_on(race, ("9",), WINDOW), "lap_time_s"] += 1.0
    faster = race.copy()
    faster.loc[_on(faster, ("7",), WINDOW), "lap_time_s"] -= 3.0
    own = class_pace_profile(race, simulated_driver="7")
    own_faster = class_pace_profile(faster, simulated_driver="7")
    assert own.support_of(INTER, 7) is Support.MEASURED
    np.testing.assert_allclose(own_faster.offsets_s[INTERMEDIATE], own.offsets_s[INTERMEDIATE])
    seen_by_other = class_pace_profile(faster, simulated_driver="3")
    assert seen_by_other.offset_s(INTER, 7) != pytest.approx(own.offset_s(INTER, 7))


def test_lone_runner_replays_own_lap_but_is_not_evidence_for_others():
    race = _race(movers=("7",))
    median = field_median_by_lap(race)
    own = class_pace_profile(race, simulated_driver="7")
    other = class_pace_profile(race, simulated_driver="3")
    for lap in WINDOW:
        assert own.support_of(INTER, lap) is Support.OWN_LAP
        assert median[lap] + own.offset_s(INTER, lap) == pytest.approx(_base(lap) + GAP_S)
        assert other.support_of(INTER, lap) is Support.UNSUPPORTED
        assert other.offset_s(INTER, lap) == pytest.approx(GUARD * median[lap])


def test_replaying_a_recorded_driver_never_meets_the_assumed_deficit():
    race = _race(movers=("7",))
    race.loc[_on(race, ("7",), WINDOW), "pit_out_this_lap"] = True
    own = class_pace_profile(race, simulated_driver="7")
    other = class_pace_profile(race, simulated_driver="3")
    for lap in WINDOW:
        assert own.support_of(INTER, lap) is Support.UNTIMED
        assert own.offset_s(INTER, lap) == own.offset_s(MEDIUM, lap) == 0.0
        assert other.support_of(INTER, lap) is Support.UNSUPPORTED


def test_one_cars_own_lap_is_never_carried_to_another_lap():
    race = _race(movers=("7",))
    race.loc[_on(race, ("7",), (5, 10)), "pit_out_this_lap"] = True
    own = class_pace_profile(race, simulated_driver="7")
    assert own.support_of(INTER, 6) is Support.OWN_LAP
    assert own.offset_s(INTER, 6) > 5.0
    for lap in (5, 10):
        assert own.support_of(INTER, lap) is Support.UNTIMED
        assert own.offset_s(INTER, lap) == 0.0


def test_pace_held_from_the_lap_before_cannot_beat_the_field():
    movers = ("7", "8", "9")
    for gap, expected in ((-GAP_S, 0.0), (GAP_S, GAP_S)):
        race = _race(movers=movers, gap=gap)
        race.loc[_on(race, movers, (10,)), "pit_in_this_lap"] = True
        median = field_median_by_lap(race)
        profile = class_pace_profile(race)
        assert profile.support_of(INTER, 10) is Support.BRIDGED
        assert median[10] + profile.offset_s(INTER, 10) == pytest.approx(
            (_base(9) if expected else _base(10)) + expected
        )
        assert profile.support_of(INTER, 11) is Support.UNSUPPORTED


def test_pace_held_from_the_lap_after_may_beat_the_field():
    movers = ("7", "8", "9")
    race = _race(movers=movers, gap=-GAP_S)
    race.loc[_on(race, movers, (5,)), "pit_out_this_lap"] = True
    median = field_median_by_lap(race)
    profile = class_pace_profile(race)
    assert profile.support_of(INTER, 5) is Support.BRIDGED
    assert median[5] + profile.offset_s(INTER, 5) == pytest.approx(_base(6) - GAP_S)


def test_single_mislabelled_car_cannot_make_slicks_look_fast_in_the_wet():
    race = _race(movers=(), start=FULL_WET)
    mislabelled = _on(race, ("10",), range(7, LAPS + 1))
    race.loc[mislabelled, "compound_encoded"] = HARD
    race.loc[mislabelled, "lap_time_s"] -= 2.0
    other = class_pace_profile(race, simulated_driver="3")
    assert (other.support[SLICK, 1:] == Support.UNSUPPORTED).all()
    assert other.offsets_s[SLICK, 1:].min() > 15.0
    own = class_pace_profile(race, simulated_driver="10")
    assert own.support_of(HARD, 12) is Support.OWN_LAP
    assert own.offset_s(HARD, 12) == pytest.approx(-2.0, abs=0.3)


def test_out_lap_is_bridged_from_the_next_measured_lap():
    race = _race(movers=("7", "8", "9"))
    race.loc[_on(race, ("7", "8", "9"), (5,)), "pit_out_this_lap"] = True
    median = field_median_by_lap(race)
    profile = class_pace_profile(race)
    assert profile.support_of(INTER, 5) is Support.BRIDGED
    assert median[5] + profile.offset_s(INTER, 5) == pytest.approx(_base(6) + GAP_S)
    unbridged = class_pace_profile(race, assumptions=ClassPaceAssumptions(max_bridge_laps=0))
    assert unbridged.support_of(INTER, 5) is Support.UNTIMED
    assert unbridged.offset_s(INTER, 5) == unbridged.offset_s(MEDIUM, 5) == 0.0


def test_lap_without_a_field_median_is_not_bridged_against_the_substitute():
    race = _race(movers=("7", "8", "9"))
    race.loc[race["lap_number"].eq(5), "lap_time_s"] = np.nan
    profile = class_pace_profile(race)
    assert profile.field_median_s[5] == 90.0
    assert profile.support_of(INTER, 5) is Support.UNTIMED
    assert profile.offset_s(INTER, 5) == profile.offset_s(MEDIUM, 5) == 0.0
    assert profile.support_of(FULL_WET, 5) is Support.UNSUPPORTED
    assert profile.offset_s(FULL_WET, 5) == pytest.approx(GUARD * 90.0)
    assert profile.support_of(INTER, 6) is Support.MEASURED


def test_untimed_lap_between_measured_laps_is_interpolated():
    race = _race(movers=("7", "8", "9"))
    race.loc[_on(race, ("7", "8", "9"), (7,)), "is_accurate"] = False
    median = field_median_by_lap(race)
    profile = class_pace_profile(race)
    assert profile.support_of(INTER, 7) is Support.BRIDGED
    assert median[7] + profile.offset_s(INTER, 7) == pytest.approx(_base(7) + GAP_S)


def test_wider_reach_interpolates_by_distance_to_each_measured_lap():
    race = _race(movers=("7", "8", "9"))
    race.loc[_on(race, ("7", "8", "9"), (7, 8)), "is_accurate"] = False
    median = field_median_by_lap(race)
    assert class_pace_profile(race).support_of(INTER, 7) is Support.BRIDGED
    profile = class_pace_profile(race, assumptions=ClassPaceAssumptions(max_bridge_laps=2))
    for lap in (7, 8):
        assert profile.support_of(INTER, lap) is Support.BRIDGED
        assert median[lap] + profile.offset_s(INTER, lap) == pytest.approx(_base(lap) + GAP_S)


def test_neutralized_laps_carry_no_tyre_offset():
    race = _race()
    race.loc[race["lap_number"].isin([7, 8]), "track_status_encoded"] = 2
    profile = class_pace_profile(race, simulated_driver="3")
    assert not profile.offsets_s[:, 7:9].any()
    assert profile.support_of(INTER, 7) is Support.NEUTRALIZED
    assert profile.support_of(FULL_WET, 8) is Support.NEUTRALIZED
    assert profile.offset_s(INTER, 6) > 5.0


def test_neutralization_follows_the_simulated_drivers_own_lap():
    race = _race()
    race.loc[_on(race, ("3",), (6,)), "track_status_encoded"] = 3
    assert not class_pace_profile(race, simulated_driver="3").offsets_s[:, 6].any()
    assert class_pace_profile(race, simulated_driver="4").offset_s(INTER, 6) > 5.0


def test_field_class_follows_the_tyres_setting_the_racing_laps():
    race = _race(movers=())
    race.loc[race["lap_number"].le(10), "compound_encoded"] = INTER
    profile = class_pace_profile(race)
    assert (profile.field_class[1:11] == INTERMEDIATE).all()
    assert (profile.field_class[11:] == SLICK).all()
    assert not profile.offsets_s[INTERMEDIATE, 1:11].any()
    assert profile.support_of(MEDIUM, 9) is Support.UNSUPPORTED
    assert profile.support_of(INTER, 12) is Support.UNSUPPORTED


def test_class_is_not_carried_to_laps_on_which_nobody_ran_it():
    race = _race(movers=())
    race.loc[race["lap_number"].le(10), "compound_encoded"] = INTER
    profile = class_pace_profile(race)
    median = field_median_by_lap(race)
    for compound, lap in ((MEDIUM, 10), (INTER, 11)):
        assert profile.support_of(compound, lap) is Support.UNSUPPORTED
        assert profile.offset_s(compound, lap) == pytest.approx(GUARD * median[lap])


def test_unknown_compound_and_out_of_range_laps_get_no_offset():
    profile = class_pace_profile(_race())
    assert profile.offset_s(UNKNOWN, 7) == 0.0
    assert profile.support_of(UNKNOWN, 7) is Support.FIELD
    assert not profile.is_plain(UNKNOWN, 15)
    for lap in (0, LAPS + 1):
        assert profile.offset_s(INTER, lap) == 0.0
        assert profile.support_of(INTER, lap) is Support.FIELD
        assert not profile.is_plain(MEDIUM, lap)


def test_baseline_leaves_out_laps_that_hold_a_tyre_class_gap():
    race = _race()
    mover = _of(race, "7")
    assert driver_baseline_delta(mover) > 3.0
    profile = class_pace_profile(race, simulated_driver="7")
    assert class_consistent_baseline(mover, profile) == pytest.approx(MOVERS["7"])
    assert class_consistent_baseline(mover, profile, laps=3) == pytest.approx(MOVERS["7"])
    stayer = class_pace_profile(race, simulated_driver="3")
    assert driver_baseline_delta(_of(race, "3")) < -0.1
    assert class_consistent_baseline(_of(race, "3"), stayer) == pytest.approx(STAYERS["3"])


def test_baseline_ignores_laps_on_an_unknown_compound():
    race = _race()
    race.loc[_on(race, ("7",), (1, 2)), "compound_encoded"] = UNKNOWN
    race.loc[_on(race, ("7",), (1, 2)), "lap_delta_to_field_median_s"] = 9.0
    profile = class_pace_profile(race, simulated_driver="7")
    assert class_consistent_baseline(_of(race, "7"), profile) == pytest.approx(MOVERS["7"])


def test_baseline_is_unchanged_in_a_race_with_one_tyre_class():
    race = _race(movers=())
    race.loc[race["lap_number"].isin([3, 4]), "track_status_encoded"] = 2
    race.loc[_on(race, ("9",), (6,)), "pit_in_this_lap"] = True
    # A late slowdown separates the usual first-ten-laps window from any wider one.
    race.loc[_on(race, ("9",), range(11, LAPS + 1)), "lap_delta_to_field_median_s"] += 1.0
    profile = class_pace_profile(race, simulated_driver="9")
    usual = driver_baseline_delta(_of(race, "9"))
    assert usual == pytest.approx(MOVERS["9"])
    assert class_consistent_baseline(_of(race, "9"), profile) == usual


def test_baseline_without_any_plain_lap_is_neutral():
    race = _race()
    race.loc[race["driver_number"].eq("7"), "track_status_encoded"] = 1
    profile = class_pace_profile(race, simulated_driver="7")
    assert class_consistent_baseline(_of(race, "7"), profile) == 0.0


def test_repeated_row_labels_do_not_change_the_profile():
    race = _race()
    relabelled = race.copy()
    relabelled.index = np.zeros(len(race), dtype=int)
    expected = class_pace_profile(race, simulated_driver="7")
    actual = class_pace_profile(relabelled, simulated_driver="7")
    np.testing.assert_allclose(actual.offsets_s, expected.offsets_s)
    np.testing.assert_array_equal(actual.support, expected.support)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_drivers": 0},
        {"max_bridge_laps": -1},
        {"unsupported_deficit_fraction": 0.0},
        {"unsupported_deficit_fraction": -0.1},
        {"unsupported_deficit_fraction": 1.5},
        {"unsupported_deficit_fraction": float("nan")},
    ],
)
def test_assumptions_that_credit_an_unsupported_class_are_rejected(kwargs):
    with pytest.raises(ValueError, match=r"class-pace support|unsupported-class deficit"):
        ClassPaceAssumptions(**kwargs)


def test_recorded_laps_describe_each_lap_under_its_own_drivers_profile():
    race = _race()
    race.loc[_on(race, ("1",), (2,)), "compound_encoded"] = UNKNOWN
    race.loc[_on(race, ("2",), (3,)), "track_status_encoded"] = 3
    laps = recorded_laps(race).set_index(["driver", "lap"])
    assert len(laps) == len(race) - 1
    assert ("1", 2) not in laps.index
    assert laps.loc[("2", 3), "neutralized"]
    assert not laps.loc[("2", 3), "racing"]
    assert laps.loc[("7", 7), "support"] == "MEASURED"
    assert laps.loc[("7", 7), "tyre_class"] == INTERMEDIATE
    assert laps.loc[("7", 7), "field_median_s"] + laps.loc[("7", 7), "offset_s"] == pytest.approx(
        _base(7) + GAP_S
    )
    assert laps.loc[("3", 7), "support"] == "FIELD"
    assert not laps.loc[("3", 7), "plain"]
    assert laps.loc[("3", 12), "plain"]


def test_residuals_vanish_once_the_class_offset_is_applied():
    residuals = lap_residuals(recorded_laps(_race()))
    assert set(residuals["kind"]) == {"plain", "field, mixed lap", "measured"}
    assert residuals["with_s"].abs().max() < 1e-9
    measured = residuals[residuals["kind"].eq("measured")]
    assert len(measured) == len(MOVERS) * len(WINDOW)
    assert measured["without_s"].min() > 5.0
    assert residuals.loc[residuals["kind"].eq("plain"), "without_s"].abs().max() < 1e-9


def test_usual_pace_comes_from_plain_laps_only():
    race = _race()
    race.loc[_on(race, ("7",), range(12, LAPS + 1)), "is_accurate"] = False
    residuals = lap_residuals(recorded_laps(race))
    own = residuals[residuals["driver"].eq("7")]
    assert (own["kind"] == "measured").sum() > (own["kind"] == "plain").sum() >= 5
    assert own["with_s"].abs().max() < 1e-9


def test_driver_without_enough_plain_laps_has_no_residuals():
    race = _race()
    race.loc[_on(race, ("5",), range(4, LAPS + 1)), "is_accurate"] = False
    residuals = lap_residuals(recorded_laps(race))
    assert "5" not in set(residuals["driver"])
    assert "4" in set(residuals["driver"])


def test_masked_cells_are_bridged_from_their_neighbours():
    race = _race(movers=("7", "8", "9"))
    cells = masked_bridging(race).set_index("lap")
    assert list(cells.index) == list(WINDOW)
    assert cells["bridged"].all()
    assert (cells["tyre_class"] == INTERMEDIATE).all()
    assert cells.loc[7, "error_s"] == pytest.approx(0.0, abs=1e-9)
    assert cells.loc[5, "error_s"] == pytest.approx(_base(6) - _base(5))
    assert cells.loc[10, "error_s"] == pytest.approx(_base(9) - _base(10))
    np.testing.assert_allclose(cells["field_error_s"], -GAP_S)


def test_hidden_run_longer_than_the_reach_is_not_bridged():
    cells = masked_bridging(_race(movers=("7", "8", "9")), run=3)
    middle = cells.groupby("lap")["bridged"].all()
    assert not middle.loc[7]
    assert cells.loc[~cells["bridged"], "error_s"].isna().all()
    assert masked_bridging(_race(movers=())).empty


def test_validation_report_pools_races_and_is_valid_json(tmp_path):
    first = _race()
    first.loc[first["lap_number"].eq(15), "track_status_encoded"] = 2
    report = validate({"2022 R04": first, "2022 R17": _race(movers=("7", "8", "9"))})
    assert report["races"] == ["2022 R04", "2022 R17"]
    assert report["assumptions"]["min_drivers"] == 2
    assert report["recorded_laps_by_support"] == {"FIELD": 348, "MEASURED": 42}
    measured = report["leave_one_driver_out"]["measured"]
    assert measured["laps"] == 42
    assert measured["driver_races"] == 7
    assert measured["mae_with_s"] == pytest.approx(0.0, abs=1e-4)
    assert measured["mae_without_s"] > 5.0
    assert set(report["measured_laps_by_race"]) == {"2022 R04", "2022 R17"}
    assert report["measured_offset_share_of_field_lap"]["max"] == pytest.approx(0.065, abs=0.003)
    assert report["masked_bridging"]["hidden_laps"] == report["masked_bridging"]["bridged"] == 12
    assert report["masked_bridging"]["mae_at_field_pace_s"] == pytest.approx(GAP_S, abs=0.3)
    json.dumps(report, allow_nan=False)


def test_validation_report_of_dry_races_has_no_undefined_numbers():
    report = validate({"2022 R01": _race(movers=())})
    assert report["recorded_laps_by_support"] == {"FIELD": 200}
    assert report["measured_laps_by_race"] == {}
    assert report["masked_bridging"]["hidden_laps"] == 0
    assert report["masked_bridging"]["mae_s"] is None
    assert report["measured_offset_share_of_field_lap"]["p95"] is None
    json.dumps(report, allow_nan=False)


def _tagged(race: pd.DataFrame, year: int, round_number: int, session: str = "R") -> pd.DataFrame:
    return race.assign(year=year, round_number=round_number, session=session)


def _legacy(race: pd.DataFrame, year: int, round_number: int, session: str = "R") -> pd.DataFrame:
    """The race as the legacy gold table stores it, with the silver columns it retains."""
    return _tagged(race, year, round_number, session).assign(
        driver_code="DRV",
        team="Team",
        stint_number=1.0,
        sector1_s=np.nan,
        sector2_s=np.nan,
        sector3_s=np.nan,
        compound=race["compound_encoded"].map(COMPOUND_NAMES),
        tyre_life_laps=race["lap_number"].astype(float),
        is_fresh_tyre=True,
        position=1.0,
        track_status=race["track_status_encoded"].map(STATUS_STRINGS),
    )


def test_races_load_from_the_legacy_table_or_a_lake(tmp_path):
    legacy = tmp_path / "gold.parquet"
    pd.concat(
        [
            _legacy(_race(), 2022, 4),
            _legacy(_race(movers=()), 2022, 4, "S"),
            _legacy(_race(), 2023, 6),
        ]
    ).to_parquet(legacy)
    races = load_races(legacy, [(2022, 4), (2023, 6)])
    assert list(races) == ["2022 R04", "2023 R06"]
    assert len(races["2022 R04"]) == len(_race())
    assert races["2022 R04"]["compound_encoded"].eq(INTER).sum() == len(MOVERS) * len(WINDOW)
    with pytest.raises(ValueError, match="No race laps for 2024 round 9"):
        load_races(legacy, [(2024, 9)])

    lake = tmp_path / "lake"
    path = lake / build_parquet_key("gold", 2026, 16, "R")
    path.parent.mkdir(parents=True)
    _tagged(_race(), 2026, 16).to_parquet(path)
    assert list(load_races(lake, [(2026, 16)])) == ["2026 R16"]


def test_legacy_table_is_read_with_the_status_codes_training_recomputes(tmp_path):
    stored = _legacy(_race(), 2022, 17)
    # The table stores the lap a virtual safety car ends on as clear; training does not.
    stored.loc[stored["lap_number"].eq(7), "track_status"] = "71"
    stored.to_parquet(tmp_path / "gold.parquet")
    race = load_races(tmp_path / "gold.parquet", [(2022, 17)])["2022 R17"]
    assert race.loc[race["lap_number"].eq(7), "track_status_encoded"].eq(3).all()
    laps = recorded_laps(race)
    assert laps.loc[laps["lap"].eq(7), "neutralized"].all()
    assert laps.loc[laps["lap"].eq(7), "offset_s"].eq(0.0).all()
    assert laps.loc[laps["lap"].eq(8) & laps["driver"].eq("7"), "offset_s"].item() > 5.0


def _run(monkeypatch, *arguments: object) -> None:
    monkeypatch.setattr(sys, "argv", ["validate", *map(str, arguments)])
    class_pace_validation.main()


def test_command_line_pools_races_from_several_sources(tmp_path, monkeypatch, capsys):
    legacy, output = tmp_path / "gold.parquet", tmp_path / "reports" / "training.json"
    _legacy(_race(), 2022, 4).to_parquet(legacy)
    lake = tmp_path / "lake"
    path = lake / build_parquet_key("gold", 2026, 16, "R")
    path.parent.mkdir(parents=True)
    _tagged(_race(movers=()), 2026, 16).to_parquet(path)
    _run(
        monkeypatch,
        *("--source", legacy, "--races", "2022/4"),
        *("--source", lake, "--races", "2026/16"),
        *("--output", output),
    )
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["races"] == ["2022 R04", "2026 R16"]
    assert written["recorded_laps_by_support"] == {"FIELD": 376, "MEASURED": 24}
    assert written == json.loads(capsys.readouterr().out)


def test_command_line_needs_a_race_list_for_each_source(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run(
            monkeypatch,
            *("--source", tmp_path, "--source", tmp_path),
            *("--races", "2022/4", "--output", tmp_path / "report.json"),
        )
