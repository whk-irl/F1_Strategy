"""Summarize observable within-stint pace trends on training races only."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_stint_trends(laps: pd.DataFrame) -> dict[str, object]:
    """Estimate robust stint slopes relative to the same-lap field median.

    These observational pace trends are not measured tyre wear: fuel, driver
    management, track evolution and field composition can still confound them.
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
    clean = laps[
        laps.is_accurate.fillna(False)
        & laps.track_status_encoded.eq(0)
        & ~laps.pit_in_this_lap.fillna(False)
        & ~laps.pit_out_this_lap.fillna(False)
        & laps.compound_encoded.isin([0, 1, 2])
        & laps.tyre_life_laps.ge(2)
    ].copy()
    clean = clean.dropna(subset=["stint_number", "lap_delta_to_field_median_s", "tyre_life_laps"])
    records = []
    for key, stint in clean.groupby(
        ["year", "round_number", "driver_number", "stint_number", "compound_encoded"]
    ):
        if len(stint) < 6:
            continue
        x = stint.tyre_life_laps.to_numpy(dtype=float)
        y = stint.lap_delta_to_field_median_s.to_numpy(dtype=float)
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        selected = dx > 0
        if selected.sum() < 10:
            continue
        slope = float(np.median(dy[selected] / dx[selected]))
        records.append(
            {
                "year": int(key[0]),
                "round": int(key[1]),
                "driver": str(key[2]),
                "stint": int(key[3]),
                "compound": int(key[4]),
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
        "compounds": compounds,
        "stints": records,
    }
