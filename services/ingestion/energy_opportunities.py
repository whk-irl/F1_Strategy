"""Derive observable braking and acceleration proxies from public car data.

These values are not battery charge, energy deployment, or measured recovery.
Coarse speed samples omit aerodynamic drag, axle torque and power-unit flows.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd


def energy_opportunities(
    laps: pd.DataFrame,
    telemetry: pd.DataFrame,
    *,
    mass_kg: float = 800.0,
    max_interval_s: float = 1.5,
) -> pd.DataFrame:
    """Aggregate sampled speed losses and power-limited throttle windows by lap.

    Input lap boundaries must have real UTC start times and durations. Only
    intervals entirely within a lap, with valid samples at both ends, contribute.
    The result is a public-telemetry proxy, not an estimate of real ERS flow.
    """
    lap_cols = {"driver_number", "lap_number", "date_start", "lap_duration"}
    car_cols = {"driver_number", "date", "speed", "throttle", "brake"}
    if missing := lap_cols.difference(laps.columns):
        raise ValueError(f"Missing lap fields: {sorted(missing)}")
    if missing := car_cols.difference(telemetry.columns):
        raise ValueError(f"Missing telemetry fields: {sorted(missing)}")
    if (
        not np.isfinite(mass_kg)
        or mass_kg <= 0
        or not np.isfinite(max_interval_s)
        or max_interval_s <= 0
    ):
        raise ValueError("Mass and interval limit must be positive")
    lap = laps[list(lap_cols)].copy()
    car = telemetry[list(car_cols)].copy()
    lap["driver_number"] = lap["driver_number"].astype(str)
    car["driver_number"] = car["driver_number"].astype(str)
    lap["date_start"] = pd.to_datetime(lap["date_start"], utc=True, errors="coerce")
    lap["lap_duration"] = pd.to_numeric(lap["lap_duration"], errors="coerce")
    car["date"] = pd.to_datetime(car["date"], utc=True, errors="coerce")
    for col in ("speed", "throttle", "brake"):
        car[col] = pd.to_numeric(car[col], errors="coerce")
    lap = lap.dropna(subset=["date_start", "lap_duration"])
    lap = lap[lap["lap_duration"].gt(0)].copy()
    if lap.duplicated(["driver_number", "lap_number"]).any():
        raise ValueError("Duplicate driver/lap keys")
    car = car.dropna(subset=["date", "speed", "throttle", "brake"])
    car = car[car.speed.between(0, 400) & car.throttle.between(0, 100) & car.brake.between(0, 100)]
    records = []
    for driver, driver_laps in lap.groupby("driver_number", sort=True):
        samples = car[car.driver_number.eq(driver)].sort_values("date").drop_duplicates("date")
        if len(samples) < 2:
            continue
        times = samples.date.astype("int64").to_numpy() / 1e9
        dt = np.diff(times)
        speed = samples.speed.to_numpy(dtype=float) / 3.6
        brake = samples.brake.to_numpy(dtype=float)
        throttle = samples.throttle.to_numpy(dtype=float)
        for row in driver_laps.itertuples(index=False):
            start = cast(pd.Timestamp, row.date_start).value / 1e9
            end = start + cast(float, row.lap_duration)
            left = np.searchsorted(times, start, side="left")
            right = np.searchsorted(times, end, side="right") - 1
            if right <= left:
                continue
            sl = slice(left, right)
            step = dt[sl]
            valid = (step > 0) & (step <= max_interval_s)
            braking = valid & ((brake[:-1][sl] > 0) | (brake[1:][sl] > 0))
            loss = np.maximum(0.0, 0.5 * mass_kg * (speed[:-1][sl] ** 2 - speed[1:][sl] ** 2) / 1e6)
            cap_mj = 0.35 * step
            traction = valid & (brake[:-1][sl] == 0) & (throttle[:-1][sl] >= 90)
            speed_kph = speed[:-1][sl] * 3.6
            # Published non-overtake speed ceiling is only one of several applicable limits.
            curve = np.where(speed_kph < 340, 1800 - 5 * speed_kph, 6900 - 20 * speed_kph)
            curve = np.where(speed_kph >= 345, 0, np.clip(curve, 0, 350))
            records.append(
                {
                    "driver_number": driver,
                    "lap_number": int(cast(Any, row.lap_number)),
                    "valid_duration_s": float(step[valid].sum()),
                    "coverage_fraction": float(min(1.0, step[valid].sum() / row.lap_duration)),
                    "braking_kinetic_proxy_mj": float(loss[braking].sum()),
                    "power_limited_braking_proxy_mj": float(
                        np.minimum(loss, cap_mj)[braking].sum()
                    ),
                    "throttle_power_window_mj": float(
                        (curve[traction] * step[traction] / 1000).sum()
                    ),
                }
            )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "driver_number",
            "lap_number",
            "valid_duration_s",
            "coverage_fraction",
            "braking_kinetic_proxy_mj",
            "power_limited_braking_proxy_mj",
            "throttle_power_window_mj",
        ],
    )
