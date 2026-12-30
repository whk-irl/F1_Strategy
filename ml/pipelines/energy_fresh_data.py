"""Fresh sprint partitions and training-only calibration for energy research."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
from services.ingestion.acquire import FEATURE_VERSION, file_sha256
from services.ingestion.schemas.gold import GoldLapSchema
from services.simulator.energy_profile_env import EnergyProfile
from sklearn.linear_model import HuberRegressor

from ml.models.tire_degradation.empirical_trends import fit_stint_trends


def sprint_manifest(root: Path) -> dict[str, Any]:
    """Load and verify all sprint partitions without using their race outcomes."""
    manifest: dict[str, Any] = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for key, row in manifest["sessions"].items():
        year, rnd, session = key.split("/")
        path = root / f"gold/year={year}/round={int(rnd):02d}/session={session}/laps.parquet"
        if row["status"] != "complete" or row["feature_version"] != FEATURE_VERSION:
            raise ValueError(f"Incomplete sprint partition: {key}")
        if file_sha256(path) != row["files"]["gold"]["sha256"]:
            raise ValueError(f"Sprint checksum mismatch: {key}")
    return manifest


def load_sprints(root: Path, manifest: dict[str, Any]) -> pd.DataFrame:
    """Read canonical sprint races and attach stable circuit references."""
    frames = []
    for key, record in sorted(manifest["sessions"].items()):
        year, rnd, session = key.split("/")
        path = root / f"gold/year={year}/round={int(rnd):02d}/session={session}/laps.parquet"
        frame = GoldLapSchema.validate(pd.read_parquet(path))
        if frame.empty or not frame.session.eq("S").all():
            raise ValueError(f"Invalid sprint session: {key}")
        frame["circuit_reference_round"] = int(record["circuit_reference_round"])
        frames.append(frame)
    if not frames:
        raise ValueError("No sprint races available")
    return pd.concat(frames, ignore_index=True)


def attach_pace(
    laps: pd.DataFrame,
    pace: pd.DataFrame,
    slope: float,
    *,
    practice: pd.DataFrame | None = None,
    practice_model: dict[str, float] | None = None,
    history: pd.DataFrame | None = None,
    form_model: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Attach information recorded before each session, without using race pace."""
    keys = ["year", "round_number", "session", "driver_number"]
    values = pace[[*keys, "pre_event_pace_s", "pre_event_grid_proxy"]].copy()
    values["driver_number"] = values.driver_number.astype(str)
    if values.duplicated(keys).any():
        raise ValueError("Duplicate pre-event driver pace")
    if practice_model is not None:
        if practice is None:
            raise ValueError("Practice inputs are required for the fitted pace model")
        observations = practice[[*keys, "practice_relative_s"]].copy()
        observations["driver_number"] = observations.driver_number.astype(str)
        if observations.duplicated(keys).any():
            raise ValueError("Duplicate pre-event practice data")
        values = values.merge(observations, on=keys, how="left", validate="one_to_one")
        missing = values.practice_relative_s.isna().astype(float)
        values["pre_event_pace_s"] = (
            values.pre_event_pace_s * practice_model["qualifying"]
            + values.practice_relative_s.fillna(0.0) * practice_model["practice"]
            + missing * practice_model["practice_missing"]
        )
        values = values.drop(columns=["practice_relative_s"])
    elif form_model is not None:
        if history is None:
            raise ValueError("Prior race history is required for the fitted form model")
        form = prior_race_form(values, history)
        values["pre_event_pace_s"] = (
            values.pre_event_pace_s * form_model["qualifying"]
            + form.fillna(0.0) * form_model["prior_race"]
        )
    else:
        values["pre_event_pace_s"] *= slope
    return laps.merge(values, on=keys, how="left", validate="many_to_one")


def prior_race_form(targets: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Summarize at most three earlier clean GP pace offsets, never the target race."""
    clean = history[
        history.is_accurate.fillna(False)
        & history.track_status_encoded.eq(0)
        & ~history.pit_in_this_lap.fillna(False)
        & ~history.pit_out_this_lap.fillna(False)
        & history.session.eq("R")
    ].copy()
    clean["driver_number"] = clean.driver_number.astype(str)
    summaries = clean.groupby(["year", "round_number", "driver_number"], as_index=False).agg(
        pace=("lap_delta_to_field_median_s", "median"), laps=("lap_number", "count")
    )
    summaries = summaries[summaries.laps.ge(10) & summaries.pace.notna()]
    lookup = {
        (int(cast(Any, year)), str(driver)): group.sort_values("round_number")
        for (year, driver), group in summaries.groupby(["year", "driver_number"])
    }
    result = []
    for row in targets.itertuples(index=False):
        prior = lookup.get((int(cast(Any, row.year)), str(row.driver_number)))
        if prior is None:
            result.append(float("nan"))
            continue
        prior = prior[prior.round_number.lt(int(cast(Any, row.round_number)))].tail(3)
        result.append(float(prior.pace.median()) if not prior.empty else float("nan"))
    return pd.Series(result, index=targets.index, dtype=float)


def calibrate(
    train: pd.DataFrame,
    pace: pd.DataFrame,
    opportunities: pd.DataFrame,
    *,
    practice: pd.DataFrame | None = None,
    age_reference: Literal["own", "field_relative"] = "own",
) -> dict[str, Any]:
    """Fit observed stint trends and qualifying pace mapping on training races only."""
    event_keys = set(map(tuple, train[["year", "round_number"]].drop_duplicates().to_numpy()))
    opportunity_keys = set(
        map(tuple, opportunities[["year", "round_number"]].drop_duplicates().to_numpy())
    )
    if not opportunity_keys or not opportunity_keys.issubset(event_keys):
        raise ValueError("Telemetry calibration contains non-training events")
    trends = fit_stint_trends(train, age_reference)
    compounds = trends["compounds"]
    assert isinstance(compounds, dict)
    rates = []
    for compound in range(3):
        result = compounds.get(str(compound))
        if not result or result["stints"] < 20 or result["events"] < 3:
            raise ValueError(f"Insufficient training stints for compound {compound}")
        rate = float(result["median_s_per_lap"])
        if rate < 0:
            raise ValueError("Negative observed pace trend cannot define a degradation rate")
        rates.append(rate)
    clean = train[
        train.is_accurate.fillna(False)
        & train.track_status_encoded.eq(0)
        & ~train.pit_in_this_lap.fillna(False)
        & ~train.pit_out_this_lap.fillna(False)
    ].copy()
    grouped = clean.groupby(
        ["year", "round_number", "session", "driver_number"], as_index=False
    ).agg(observed_pace=("lap_delta_to_field_median_s", "median"), laps=("lap_number", "count"))
    grouped = grouped[grouped.laps >= 10]
    joined = attach_pace(grouped, pace, 1.0).dropna(subset=["observed_pace", "pre_event_pace_s"])
    if len(joined) < 30:
        raise ValueError("Insufficient qualifying/race pairs for pre-event pace calibration")
    fit = HuberRegressor(fit_intercept=False, max_iter=300)
    fit.fit(joined[["pre_event_pace_s"]], joined.observed_pace)
    slope = float(fit.coef_[0])
    if not 0.0 < slope <= 3.0:
        raise ValueError("Qualifying-to-race pace mapping is not plausible")
    joined["prior_race_pace_s"] = prior_race_form(joined, train)
    with_form = joined.dropna(subset=["prior_race_pace_s"])
    if len(with_form) < 30:
        raise ValueError("Insufficient training drivers with earlier race form")
    form_fit = HuberRegressor(fit_intercept=False, alpha=1.0, max_iter=500)
    form_fit.fit(with_form[["pre_event_pace_s", "prior_race_pace_s"]], with_form.observed_pace)
    form_coefficients = [float(x) for x in form_fit.coef_]
    if not (0.0 < form_coefficients[0] <= 3.0 and 0.0 <= form_coefficients[1] <= 1.5):
        raise ValueError("Prior race pace mapping is not plausible")
    form_model = dict(zip(["qualifying", "prior_race"], form_coefficients, strict=True))
    practice_model = None
    if practice is not None:
        keys = ["year", "round_number", "session", "driver_number"]
        observations = practice[[*keys, "practice_relative_s"]].copy()
        observations["driver_number"] = observations.driver_number.astype(str)
        if observations.duplicated(keys).any():
            raise ValueError("Duplicate pre-event practice data")
        combined = joined.merge(observations, on=keys, how="left", validate="one_to_one")
        combined["practice_missing"] = combined.practice_relative_s.isna().astype(float)
        combined["practice_relative_s"] = combined.practice_relative_s.fillna(0.0)
        features = ["pre_event_pace_s", "practice_relative_s", "practice_missing"]
        joint_fit = HuberRegressor(fit_intercept=False, max_iter=500)
        joint_fit.fit(combined[features], combined.observed_pace)
        coefficients = [float(x) for x in joint_fit.coef_]
        if not 0.0 < coefficients[0] <= 3.0:
            raise ValueError("Combined pre-event pace mapping is not plausible")
        practice_model = dict(
            zip(["qualifying", "practice", "practice_missing"], coefficients, strict=True)
        )
    clean_keys = clean[["year", "round_number", "driver_number", "lap_number"]].copy()
    clean_keys["driver_number"] = clean_keys.driver_number.astype(str)
    eligible = opportunities[opportunities.coverage_fraction.ge(0.8)].copy()
    eligible["driver_number"] = eligible.driver_number.astype(str)
    eligible = eligible.merge(
        clean_keys,
        on=["year", "round_number", "driver_number", "lap_number"],
        how="inner",
        validate="one_to_one",
    )
    # The publicly sampled braking proxy bounds opportunity, not actual electrical recovery.
    event_braking = eligible.groupby(["year", "round_number"])[
        "power_limited_braking_proxy_mj"
    ].median()
    event_traction = eligible.groupby(["year", "round_number"])["throttle_power_window_mj"].median()
    if len(event_braking) < 3 or (event_braking <= 0).any():
        raise ValueError("Insufficient public telemetry coverage")
    proxy = float(event_braking.median())
    # Fifty percent conversion is a scenario assumption, not an inferred efficiency.
    recovered = min(6.4, max(0.8, round(proxy * 0.5 / 0.8) * 0.8))
    requests = (recovered / 2, recovered, recovered * 1.5)
    if max(requests) > float(event_traction.min()):
        raise ValueError("Mode request exceeds observed median training throttle window")
    profile = EnergyProfile(recovery_mj=recovered, requests_mj=requests)
    return {
        "profile": {
            "capacity_mj": profile.capacity_mj,
            "initial_mj": profile.initial_mj,
            "recovery_mj": profile.recovery_mj,
            "requests_mj": list(profile.requests_mj),
            "segments": profile.segments,
            "pace_s_per_mj": profile.pace_s_per_mj,
            "excess_tyre_s_per_mj": profile.excess_tyre_s_per_mj,
            "safety_car_pace_fraction": profile.safety_car_pace_fraction,
            "virtual_safety_car_pace_fraction": profile.virtual_safety_car_pace_fraction,
        },
        "tyre_rates_s_per_lap": rates,
        "tyre_trends": trends,
        "qualifying_to_race_pace_slope": slope,
        "prior_race_pace_model": form_model,
        "prior_race_pace_training_drivers": len(with_form),
        "practice_pace_model": practice_model,
        "pace_training_drivers": len(joined),
        "braking_proxy_event_median_mj": proxy,
        "braking_proxy_event_q25_mj": float(event_braking.quantile(0.25)),
        "braking_proxy_event_q75_mj": float(event_braking.quantile(0.75)),
        "minimum_event_median_throttle_window_mj": float(event_traction.min()),
        "telemetry_laps_coverage_ge_0_8": len(eligible),
        "limitations": [
            "Sampled speed loss is not measured ERS recovery",
            "Recovery conversion and power-to-time effects are assumptions",
            "Relative pace trends do not identify tyre wear",
            "Four lap segments do not model actual FIA sector limits",
        ],
    }
