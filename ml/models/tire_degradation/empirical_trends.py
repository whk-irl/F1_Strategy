"""Summarize observable within-stint pace trends on training races only."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd


def fit_stint_trends(
    laps: pd.DataFrame, age_reference: Literal["own", "field_relative"] = "own"
) -> dict[str, object]:
    """Estimate robust stint slopes relative to the same-lap field median.

    These observational pace trends are not measured tyre wear: fuel, driver
    management, track evolution and field composition can still confound them.

    Args:
        laps: Training laps for one or more races.
        age_reference: ``"own"`` regresses on the driver's tyre age. ``"field_relative"``
            regresses on tyre age minus the same-lap field mean tyre age.

    Returns:
        Per-compound event-median slopes and the per-stint records behind them.
    """
    needed = {
        "year",
        "round_number",
        "driver_number",
        "stint_number",
        "tyre_life_laps",
        "lap_delta_to_field_median_s",
        "compound_encoded",
        "is_accurate",
        "track_status_encoded",
        "pit_in_this_lap",
        "pit_out_this_lap",
    }
    if missing := needed.difference(laps.columns):
        raise ValueError(f"Missing pace fields: {sorted(missing)}")
    if age_reference not in ("own", "field_relative"):
        raise ValueError(f"Unknown tyre age reference: {age_reference}")
    laps = laps.copy()
    laps["trend_age"] = laps.tyre_life_laps
    if age_reference == "field_relative":
        if "lap_number" not in laps:
            raise ValueError("Field-relative tyre age requires lap_number")
        # The delta's reference, the field median, is itself set by ageing tyres; when
        # stints overlap, their wear cancels unless age is measured against the field's.
        laps["trend_age"] -= laps.groupby(["year", "round_number", "lap_number"])[
            "tyre_life_laps"
        ].transform("mean")
    clean = laps[
        laps.is_accurate.fillna(False)
        & laps.track_status_encoded.eq(0)
        & ~laps.pit_in_this_lap.fillna(False)
        & ~laps.pit_out_this_lap.fillna(False)
        & laps.compound_encoded.isin([0, 1, 2])
        & laps.tyre_life_laps.ge(2)
    ].copy()
    clean = clean.dropna(subset=["stint_number", "lap_delta_to_field_median_s", "trend_age"])
    records = []
    for key, stint in clean.groupby(
        ["year", "round_number", "driver_number", "stint_number", "compound_encoded"]
    ):
        if len(stint) < 6:
            continue
        x = stint.trend_age.to_numpy(dtype=float)
        y = stint.lap_delta_to_field_median_s.to_numpy(dtype=float)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        # Field-relative age moves in fractions of a lap; tiny steps only add noise.
        selected = dx > 0.5
        if selected.sum() < 10:
            continue
        slope = float(np.median(dy[selected] / dx[selected]))
        records.append(
            {
                "year": int(cast(Any, key[0])),
                "round": int(cast(Any, key[1])),
                "driver": str(key[2]),
                "stint": int(cast(Any, key[3])),
                "compound": int(cast(Any, key[4])),
                "laps": len(stint),
                "pace_trend_s_per_lap": slope,
            }
        )
    if not records:
        raise ValueError("No eligible stints for empirical pace trends")
    data = pd.DataFrame(records)
    compounds = {}
    for compound, group in data.groupby("compound"):
        event_medians = group.groupby(["year", "round"])["pace_trend_s_per_lap"].median()
        compounds[str(compound)] = {
            "stints": len(group),
            "events": len(event_medians),
            "median_s_per_lap": float(event_medians.median()),
            "event_q25_s_per_lap": float(event_medians.quantile(0.25)),
            "event_q75_s_per_lap": float(event_medians.quantile(0.75)),
        }
    return {
        "interpretation": "observational relative pace trend; not isolated tyre wear",
        "age_reference": age_reference,
        "compounds": compounds,
        "stints": records,
    }
