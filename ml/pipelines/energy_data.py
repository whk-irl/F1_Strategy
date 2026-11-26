"""Join independently measured lap-level energy data without look-ahead.

This is an opt-in research interface. OpenF1 and FastF1 do not publish the
required energy measurements. Missing values are never filled with estimates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["year", "round_number", "session", "driver_number", "lap_number"]
GROUPS = KEYS[:-1]
MEASUREMENTS = ["energy_store_start_fraction", "deployment_mj", "recovery_mj"]
FEATURES = [
    "energy_store_start_fraction",
    "previous_deployment_mj",
    "previous_recovery_mj",
]


def join_measured_energy(laps: pd.DataFrame, energy: pd.DataFrame) -> pd.DataFrame:
    """Attach measured energy, exposing completed-lap quantities only on the next lap.

    The caller must supply real lap-start charge measurements and full-lap energy
    totals, with source and time alignment verified independently. This function
    checks the tabular contract; it cannot establish measurement authenticity.
    Older races are deliberately excluded from the energy sidecar.
    """
    required = set(KEYS + MEASUREMENTS)
    if missing := required.difference(energy.columns):
        raise ValueError(f"Energy data missing columns: {sorted(missing)}")
    if missing := set(KEYS).difference(laps.columns):
        raise ValueError(f"Lap data missing keys: {sorted(missing)}")
    if set(FEATURES).intersection(laps.columns):
        raise ValueError("Lap data already contains energy features")
    energy = energy[KEYS + MEASUREMENTS].copy()
    laps = laps.copy()
    for frame in (laps, energy):
        if frame[KEYS].isna().any().any():
            raise ValueError("Lap keys cannot be null")
        frame["driver_number"] = frame["driver_number"].astype(str)
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate lap keys")
    if (energy["year"] < 2023).any() or (energy["lap_number"] < 1).any():
        raise ValueError("Energy records must be from 2023 onward with positive lap numbers")
    for column in MEASUREMENTS:
        values = pd.to_numeric(energy[column], errors="raise")
        if not np.isfinite(values.dropna()).all() or (values.dropna() < 0).any():
            raise ValueError(f"Invalid energy measurement: {column}")
        energy[column] = values
    if (energy["energy_store_start_fraction"].dropna() > 1).any():
        raise ValueError("Energy store fraction must be in [0, 1]")
    membership = energy[KEYS].merge(laps[KEYS], on=KEYS, how="left", indicator=True)
    if membership["_merge"].ne("both").any():
        raise ValueError("Energy records contain laps absent from the dataset")
    energy = energy.sort_values(KEYS)
    grouped = energy.groupby(GROUPS, sort=False, dropna=False)
    consecutive = energy["lap_number"].sub(grouped["lap_number"].shift()).eq(1)
    energy["previous_deployment_mj"] = grouped["deployment_mj"].shift().where(consecutive)
    energy["previous_recovery_mj"] = grouped["recovery_mj"].shift().where(consecutive)
    return laps.merge(energy[KEYS + FEATURES], on=KEYS, how="left", validate="one_to_one")
