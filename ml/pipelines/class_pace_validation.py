"""Lap-level validation of recorded tyre-class pace (ADR 0009), without an environment.

Three checks, each read from recorded races only:

- Leave one driver out. Each racing lap of a driver is compared with the field median
  plus that driver's usual pace, with and without the class offset. The offset comes
  from the profile built for that driver, which leaves their own laps out of the class
  measurement wherever enough other drivers measured it.
- Masked bridging. A measured cell (one tyre class on one lap) is hidden as if its laps
  were out-laps, and its bridged pace is compared with the hidden measurement.
- Support. How the tyre class of every recorded lap is known.

usage: python -m ml.pipelines.class_pace_validation --source data/gold.parquet
    --races 2022/4,2022/17 --output runs/class-pace/training.json

A source is a lake root or the legacy gold table. Repeat ``--source`` and ``--races`` as
pairs to pool races from several sources.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from services.ingestion.acquire import write_json
from services.ingestion.storage import build_parquet_key
from services.simulator.class_pace import (
    INTERMEDIATE,
    NEUTRALIZED_STATUS,
    SLICK,
    WET,
    ClassPaceAssumptions,
    Support,
    class_pace_profile,
    racing_laps,
    tyre_class,
)

from ml.pipelines.data import rebuild_legacy_session

# A driver's usual pace is a median; fewer plain racing laps than this do not settle it.
_MIN_PLAIN_LAPS: Final = 5
_LAP_COLUMNS: Final = (
    "driver",
    "lap",
    "tyre_class",
    "lap_time_s",
    "field_median_s",
    "racing",
    "neutralized",
    "support",
    "plain",
    "offset_s",
)
_CELL_COLUMNS: Final = ("tyre_class", "lap", "bridged", "error_s", "field_error_s")


def load_races(source: Path, keys: list[tuple[int, int]]) -> dict[str, pd.DataFrame]:
    """Read recorded race laps the way training reads them.

    Args:
        source: A lake root holding ``gold/year=…/round=…/session=R/laps.parquet``, or
            the legacy gold table, whose features are rebuilt as ``load_dataset`` does.
        keys: ``(year, round)`` of each race to read.

    Returns:
        Gold laps per race, keyed like ``"2024 R09"``.

    Raises:
        ValueError: If a requested race has no laps in ``source``.
    """
    legacy = None if source.is_dir() else pd.read_parquet(source)
    races: dict[str, pd.DataFrame] = {}
    for year, round_number in keys:
        if legacy is None:
            race = pd.read_parquet(source / build_parquet_key("gold", year, round_number, "R"))
        else:
            race = legacy[
                legacy["year"].eq(year)
                & legacy["round_number"].eq(round_number)
                & legacy["session"].eq("R")
            ]
        if race.empty:
            raise ValueError(f"No race laps for {year} round {round_number} in {source}")
        if legacy is not None:
            # The table's stored status codes differ from the ones training recomputes.
            race = rebuild_legacy_session(race)
        races[f"{year} R{round_number:02d}"] = race.reset_index(drop=True)
    return races


def recorded_laps(
    race_df: pd.DataFrame, assumptions: ClassPaceAssumptions | None = None
) -> pd.DataFrame:
    """Describe every recorded lap under the class-pace profile built for its own driver.

    Args:
        race_df: Gold laps for one race, all drivers.
        assumptions: Support rules of the profile; the defaults when omitted.

    Returns:
        One row per lap on a known compound: ``driver``, ``lap``, ``tyre_class``,
        ``lap_time_s``, ``field_median_s``, ``racing``, ``neutralized``, ``support``,
        ``plain`` and ``offset_s``.
    """
    frame = race_df.reset_index(drop=True)
    racing = frame.index.isin(racing_laps(frame).index)
    rows: list[dict[str, Any]] = []
    for driver, own in frame.groupby("driver_number"):
        profile = class_pace_profile(frame, simulated_driver=driver, assumptions=assumptions)
        for index, compound, number in zip(
            own.index, own["compound_encoded"], own["lap_number"], strict=True
        ):
            if pd.isna(compound) or pd.isna(number) or tyre_class(int(compound)) is None:
                continue
            lap = int(number)
            rows.append(
                {
                    "driver": str(driver),
                    "lap": lap,
                    "tyre_class": tyre_class(int(compound)),
                    "lap_time_s": float(frame.at[index, "lap_time_s"]),
                    "field_median_s": float(profile.field_median_s[lap]),
                    "racing": bool(racing[index]),
                    "neutralized": frame.at[index, "track_status_encoded"] in NEUTRALIZED_STATUS,
                    "support": profile.support_of(int(compound), lap).name,
                    "plain": profile.is_plain(int(compound), lap),
                    "offset_s": profile.offset_s(int(compound), lap),
                }
            )
    return pd.DataFrame(rows, columns=list(_LAP_COLUMNS))


def lap_residuals(laps: pd.DataFrame) -> pd.DataFrame:
    """Compare racing laps with the field median plus each driver's usual pace.

    A driver's usual pace is their median difference to the field median over plain
    racing laps. Drivers with fewer than five such laps are left out.

    Args:
        laps: The output of :func:`recorded_laps` for one race.

    Returns:
        The racing laps with ``without_s`` and ``with_s``, the residual before and after
        the class offset, and ``kind``: ``plain``, ``field, mixed lap``, or the support
        of the driver's tyre class.
    """
    racing = laps[laps["racing"]].copy()
    delta = racing["lap_time_s"] - racing["field_median_s"]
    plain = racing["plain"].astype(bool)
    usual = delta[plain].groupby(racing.loc[plain, "driver"]).agg(["median", "count"])
    usual = usual.loc[usual["count"] >= _MIN_PLAIN_LAPS, "median"]
    racing["without_s"] = delta - racing["driver"].map(usual)
    racing["with_s"] = racing["without_s"] - racing["offset_s"]
    support = racing["support"].str.lower().str.replace("_", " ")
    mixed = support.where(racing["support"].ne(Support.FIELD.name), "field, mixed lap")
    racing["kind"] = mixed.where(~plain, "plain")
    return racing.dropna(subset=["without_s"]).reset_index(drop=True)


def masked_bridging(
    race_df: pd.DataFrame, assumptions: ClassPaceAssumptions | None = None, run: int = 1
) -> pd.DataFrame:
    """Hide measured cells and compare their bridged pace with the hidden measurement.

    A cell is one tyre class on one lap. Hiding a cell marks its laps as out-laps, which
    is how a class goes untimed in a recorded race. Only cells off the field's tyre
    class are hidden.

    Args:
        race_df: Gold laps for one race, all drivers.
        assumptions: Support rules of the profile; the defaults when omitted.
        run: Number of consecutive laps of a class hidden together.

    Returns:
        One row per hidden lap: ``tyre_class``, ``lap``, whether it was ``bridged``,
        ``error_s`` (bridged minus measured class pace) and ``field_error_s`` (the
        error had the lap been left at the field's pace instead).
    """
    frame = race_df.reset_index(drop=True)
    truth = class_pace_profile(frame, assumptions=assumptions)
    classes = frame["compound_encoded"].map(
        lambda compound: None if pd.isna(compound) else tyre_class(int(compound))
    )
    total = truth.support.shape[1] - 1
    rows: list[dict[str, Any]] = []
    for tyre in (SLICK, INTERMEDIATE, WET):
        for first in range(1, total - run + 2):
            span = range(first, first + run)
            if any(truth.support[tyre, lap] != Support.MEASURED for lap in span):
                continue
            hidden = frame.copy()
            hidden.loc[classes.eq(tyre) & frame["lap_number"].isin(span), "pit_out_this_lap"] = True
            masked = class_pace_profile(hidden, assumptions=assumptions)
            for lap in span:
                measured = truth.field_median_s[lap] + truth.offsets_s[tyre, lap]
                bridged = masked.support[tyre, lap] == Support.BRIDGED
                pace = masked.field_median_s[lap] + masked.offsets_s[:, lap]
                rows.append(
                    {
                        "tyre_class": tyre,
                        "lap": lap,
                        "bridged": bool(bridged),
                        "error_s": float(pace[tyre] - measured) if bridged else np.nan,
                        "field_error_s": float(pace[masked.field_class[lap]] - measured),
                    }
                )
    return pd.DataFrame(rows, columns=list(_CELL_COLUMNS))


def _number(value: float) -> float | None:
    """Round a statistic for the report; an undefined one is recorded as null."""
    return round(float(value), 4) if np.isfinite(value) else None


def _stack(frames: dict[str, pd.DataFrame], columns: tuple[str, ...]) -> pd.DataFrame:
    filled = [frame.assign(race=race) for race, frame in frames.items() if not frame.empty]
    if not filled:
        return pd.DataFrame(columns=[*columns, "race"])
    return pd.concat(filled, ignore_index=True)


def _error_summary(residuals: pd.DataFrame) -> dict[str, Any]:
    without, corrected = residuals["without_s"], residuals["with_s"]
    return {
        "laps": len(residuals),
        "driver_races": len(residuals[["race", "driver"]].drop_duplicates()),
        "mae_without_s": _number(without.abs().mean()),
        "mae_with_s": _number(corrected.abs().mean()),
        "median_abs_without_s": _number(without.abs().median()),
        "median_abs_with_s": _number(corrected.abs().median()),
        "bias_without_s": _number(without.mean()),
        "bias_with_s": _number(corrected.mean()),
    }


def _bridging_summary(cells: pd.DataFrame) -> dict[str, Any]:
    bridged = cells[cells["bridged"].astype(bool)]
    error = bridged["error_s"].astype(float)
    return {
        "hidden_laps": len(cells),
        "bridged": len(bridged),
        "mae_s": _number(error.abs().mean()),
        "median_abs_s": _number(error.abs().median()),
        "bias_s": _number(error.mean()),
        "within_2s": _number((error.abs() <= 2.0).mean()),
        "worst_s": _number(error.abs().max()),
        "mae_at_field_pace_s": _number(bridged["field_error_s"].astype(float).abs().mean()),
    }


def validate(
    races: dict[str, pd.DataFrame], assumptions: ClassPaceAssumptions | None = None
) -> dict[str, Any]:
    """Run every lap-level check on recorded races and pool the results.

    Args:
        races: Gold laps per race, as returned by :func:`load_races`.
        assumptions: Support rules of the profiles; the defaults when omitted.

    Returns:
        A JSON-ready report: recorded laps by support, leave-one-driver-out residuals by
        kind of lap and by race, the size of measured offsets, and masked bridging.
    """
    assumptions = assumptions or ClassPaceAssumptions()
    described = {name: recorded_laps(race, assumptions) for name, race in races.items()}
    laps = _stack(described, _LAP_COLUMNS)
    residual_columns = (*_LAP_COLUMNS, "without_s", "with_s", "kind")
    residuals = _stack(
        {name: lap_residuals(frame) for name, frame in described.items()}, residual_columns
    )
    cells = _stack(
        {name: masked_bridging(race, assumptions) for name, race in races.items()}, _CELL_COLUMNS
    )
    measured = residuals[residuals["kind"].eq("measured")]
    share = (measured["offset_s"] / measured["field_median_s"]).astype(float)
    green = laps[~laps["neutralized"].astype(bool)]
    quantiles = (("median", 0.5), ("p90", 0.9), ("p95", 0.95), ("max", 1.0))
    return {
        "assumptions": asdict(assumptions),
        "races": list(races),
        "recorded_laps_by_support": {
            str(support): int(count)
            for support, count in green["support"].value_counts().sort_index().items()
        },
        "leave_one_driver_out": {
            str(kind): _error_summary(group) for kind, group in residuals.groupby("kind")
        },
        "measured_laps_by_race": {
            str(race): _error_summary(group) for race, group in measured.groupby("race")
        },
        "measured_offset_share_of_field_lap": {
            name: _number(share.quantile(level)) if len(share) else None
            for name, level in quantiles
        },
        "masked_bridging": _bridging_summary(cells),
    }


def main() -> None:
    """Validate class pace on the named races and write the report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source", type=Path, action="append", required=True, help="lake root or gold Parquet"
    )
    parser.add_argument(
        "--races", action="append", required=True, help="comma-separated year/round pairs"
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON report to write")
    args = parser.parse_args()
    if len(args.source) != len(args.races):
        parser.error("give one --races list for each --source")
    races: dict[str, pd.DataFrame] = {}
    for source, listed in zip(args.source, args.races, strict=True):
        keys = [
            (int(year), int(round_number))
            for year, round_number in (item.split("/") for item in listed.split(","))
        ]
        races.update(load_races(source, keys))
    report = validate(races)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
