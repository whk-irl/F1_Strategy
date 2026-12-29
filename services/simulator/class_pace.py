"""Recorded tyre-class pace for wet and mixed races (ADR 0009).

The simulator builds a lap from the recorded field median, which describes the tyres
most of the field was running. During a wet/dry transition, drivers on another tyre
class lap at a very different pace. This module measures that difference from the
recorded race itself, lap by lap, and charges an assumed deficit for a tyre class that
the recorded race holds no evidence for.

Offsets are seconds to add to the field-median lap. They describe the recorded
environment and may use any recorded lap; they are never a policy observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
import pandas as pd

from services.simulator.lap_simulator import driver_baseline_delta, field_median_by_lap

SLICK: Final = 0
INTERMEDIATE: Final = 1
WET: Final = 2

_CLASS_OF_COMPOUND: Final[dict[int, int]] = {0: SLICK, 1: SLICK, 2: SLICK, 3: INTERMEDIATE, 4: WET}
# Safety car, virtual safety car and red flag: pace is not set by the tyres.
NEUTRALIZED_STATUS: Final[tuple[int, ...]] = (2, 3, 4)
# F1RaceEnv substitutes this lap time when a lap has no recorded field median.
_MISSING_FIELD_MEDIAN_S: Final = 90.0
# A driver effect needs this many racing laps on the field's tyre class to be trusted.
_MIN_EFFECT_LAPS: Final = 5


def tyre_class(compound_encoded: int) -> int | None:
    """Return the tyre class of an encoded compound, or ``None`` when it is unknown."""
    return _CLASS_OF_COMPOUND.get(int(compound_encoded))


class Support(IntEnum):
    """How the pace of a tyre class on a lap is known, strongest evidence first.

    Attributes:
        FIELD: The class the field median describes.
        MEASURED: Racing laps of enough other drivers on that lap.
        OWN_LAP: Too few other drivers; the simulated driver's own racing lap is included.
        BRIDGED: Held from a lap next to it that enough other drivers measured.
        UNTIMED: Run by recorded drivers but not timed nearby; taken at the field's pace.
        NEUTRALIZED: Safety car, virtual safety car or red flag; no tyre offset.
        UNSUPPORTED: No recorded evidence; charged the assumed deficit.
    """

    FIELD = 0
    MEASURED = 1
    OWN_LAP = 2
    BRIDGED = 3
    UNTIMED = 4
    NEUTRALIZED = 5
    UNSUPPORTED = 6


@dataclass(frozen=True, kw_only=True)
class ClassPaceAssumptions:
    """Stated assumptions for laps on which a tyre class was not measured.

    Attributes:
        min_drivers: Other drivers needed on a class before it counts as evidence.
            One car is not enough: a mislabelled compound or a single slow lap would
            otherwise pass for the pace of the whole class.
        unsupported_deficit_fraction: Deficit charged to a class without recorded
            evidence, as a fraction of the field-median lap. It is a guard that keeps
            counterfactual choices inside the recorded evidence, not a pace estimate.
            Conditions that no two cars ran are no kinder than conditions some did, so
            it sits above the largest deficit measured on racing laps (ADR 0009).
        max_bridge_laps: Farthest measured lap, in laps, from which an untimed lap
            (out-lap, in-lap, inaccurate lap) of a class still being run is bridged.
    """

    min_drivers: int = 2
    unsupported_deficit_fraction: float = 0.3
    max_bridge_laps: int = 1

    def __post_init__(self) -> None:
        """Reject assumptions that would credit an unsupported class."""
        if self.min_drivers < 1 or self.max_bridge_laps < 0:
            raise ValueError("Invalid class-pace support settings")
        if not np.isfinite(self.unsupported_deficit_fraction) or not (
            0.0 < self.unsupported_deficit_fraction <= 1.0
        ):
            raise ValueError("The unsupported-class deficit must be a positive fraction")


@dataclass(frozen=True)
class ClassPaceProfile:
    """Per-lap pace offsets of each tyre class relative to the recorded field median.

    Attributes:
        offsets_s: Seconds to add to the field-median lap, shape ``(3, total_laps + 1)``.
        support: :class:`Support` code for each class and lap, same shape.
        field_class: The tyre class the field median describes on each lap.
        field_median_s: The field-median lap the offsets are relative to, per lap.
        mixed_classes: Whether the race recorded more than one tyre class.
    """

    offsets_s: np.ndarray
    support: np.ndarray
    field_class: np.ndarray
    field_median_s: np.ndarray
    mixed_classes: bool

    def offset_s(self, compound_encoded: int, lap: int) -> float:
        """Return the offset for a compound on a lap; unknown compounds get none."""
        tyre = tyre_class(compound_encoded)
        if tyre is None or not 0 < lap < self.offsets_s.shape[1]:
            return 0.0
        return float(self.offsets_s[tyre, lap])

    def support_of(self, compound_encoded: int, lap: int) -> Support:
        """Return how the pace of a compound's class is known on a lap."""
        tyre = tyre_class(compound_encoded)
        if tyre is None or not 0 < lap < self.support.shape[1]:
            return Support.FIELD
        return Support(int(self.support[tyre, lap]))

    def is_plain(self, compound_encoded: int, lap: int) -> bool:
        """Return whether the field median alone describes a compound's class on a lap.

        A driver's pace against the field is only comparable across such laps: on any
        other lap the difference to the field median also contains a tyre-class gap.
        A lap on an unknown compound is never plain.
        """
        tyre = tyre_class(compound_encoded)
        if tyre is None or not 0 < lap < self.support.shape[1]:
            return False
        return bool(self.support[tyre, lap] == Support.FIELD and self.offsets_s[tyre, lap] == 0.0)


@dataclass(frozen=True)
class _Recorded:
    """Recorded quantities a profile is built from, indexed ``[class, lap]`` or ``[lap]``."""

    field_median: np.ndarray
    pace: np.ndarray
    own_lap: np.ndarray
    present: np.ndarray
    run: np.ndarray
    field_class: np.ndarray
    neutralized: np.ndarray


def _classified(race_df: pd.DataFrame, total: int) -> pd.DataFrame:
    laps = race_df.assign(tyre_class=race_df["compound_encoded"].map(_CLASS_OF_COMPOUND))
    laps = laps.dropna(subset=["tyre_class", "lap_number"])
    laps = laps.assign(
        tyre_class=laps["tyre_class"].astype(int), lap_number=laps["lap_number"].astype(int)
    )
    # Callers may pass concatenated frames; row labels must be unique for alignment.
    return laps[laps["lap_number"].between(1, total)].reset_index(drop=True)


def racing_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Keep the laps that measure pace: timed, not a pit lap, green and accurate or yellow.

    These are the laps the field median uses, without its neutralized laps.
    """
    status = laps["track_status_encoded"]
    return laps[
        laps["lap_time_s"].notna()
        & ~laps["pit_in_this_lap"].fillna(False).astype(bool)
        & ~laps["pit_out_this_lap"].fillna(False).astype(bool)
        & ((status.eq(0) & laps["is_accurate"].fillna(False).astype(bool)) | status.eq(1))
    ]


def _counts(laps: pd.DataFrame, total: int) -> np.ndarray:
    counts = np.zeros((3, total + 1), dtype=int)
    np.add.at(counts, (laps["tyre_class"].to_numpy(), laps["lap_number"].to_numpy()), 1)
    return counts


def _field_median(race_df: pd.DataFrame, total: int) -> np.ndarray:
    """Return the recorded field median per lap, NaN where no lap was timed."""
    median = np.full(total + 1, np.nan)
    for lap, value in field_median_by_lap(race_df).items():
        if 0 < int(lap) <= total and np.isfinite(value) and value:
            median[int(lap)] = float(value)
    return median


def _field_class(timed: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Pick the class the field median describes; ties keep the previous lap's class."""
    total = timed.shape[1] - 1
    current = int(present.sum(axis=1).argmax())
    field = np.full(total + 1, current, dtype=int)
    for lap in range(1, total + 1):
        counts = timed[:, lap] if timed[:, lap].any() else present[:, lap]
        if counts.any():
            leaders = np.flatnonzero(counts == counts.max())
            current = current if current in leaders else int(leaders[0])
        field[lap] = current
    return field


def _neutralized(laps: pd.DataFrame, own: pd.Series, total: int) -> np.ndarray:
    """Flag neutralized laps as the simulated driver recorded them, else by majority."""
    flagged = laps["track_status_encoded"].isin(NEUTRALIZED_STATUS)
    neutralized = np.zeros(total + 1, dtype=bool)
    for lap, share in flagged.groupby(laps["lap_number"]).mean().items():
        neutralized[int(lap)] = share > 0.5
    neutralized[laps.loc[own, "lap_number"].to_numpy()] = flagged[own].to_numpy()
    return neutralized


def _driver_effects(racing: pd.DataFrame, own: pd.Series, field_class: np.ndarray) -> pd.Series:
    """Estimate each driver's pace on the field's tyre class, against the other drivers."""
    on_field = racing[
        racing["tyre_class"].to_numpy() == field_class[racing["lap_number"].to_numpy()]
    ]
    reference = on_field[~own.loc[on_field.index]].groupby("lap_number")["lap_time_s"].median()
    delta = on_field["lap_time_s"] - on_field["lap_number"].map(reference)
    stats = delta.groupby(on_field["driver_number"].astype(str)).agg(["median", "count"])
    return stats.loc[stats["count"] >= _MIN_EFFECT_LAPS, "median"].astype(float)


def _held_pace(
    pace: np.ndarray, present: np.ndarray, lap: int, limit: int
) -> tuple[float, bool] | None:
    """Bridge an untimed lap of a class still being run from nearby measured laps.

    The class must be on track on this lap and every lap between. Between two measured
    laps the pace is interpolated; with a measured lap on one side only, it is held.

    Returns:
        The bridged pace and whether it is held from an earlier lap only, or ``None``.
    """
    total = len(pace) - 1
    measured = np.isfinite(pace)
    later = next(
        (
            other
            for other in range(lap + 1, min(lap + limit, total) + 1)
            if measured[other] and present[lap : other + 1].all()
        ),
        None,
    )
    earlier = next(
        (
            other
            for other in range(lap - 1, max(lap - limit, 1) - 1, -1)
            if measured[other] and present[other : lap + 1].all()
        ),
        None,
    )
    if earlier is None and later is None:
        return None
    if later is None:
        return float(pace[earlier]), True
    if earlier is None:
        return float(pace[later]), False
    weight = (lap - earlier) / (later - earlier)
    return float((1 - weight) * pace[earlier] + weight * pace[later]), False


def _record(
    race_df: pd.DataFrame, simulated_driver: int | str | None, min_drivers: int
) -> _Recorded:
    total = int(race_df["lap_number"].max())
    laps = _classified(race_df, total)
    own = laps["driver_number"].astype(str).eq(str(simulated_driver))
    if simulated_driver is None:
        own = pd.Series(False, index=laps.index)
    racing = racing_laps(laps)
    field_class = _field_class(_counts(racing, total), _counts(laps, total))

    effects = _driver_effects(racing, own, field_class)
    adjusted = (racing["lap_time_s"] - racing["driver_number"].astype(str).map(effects)).dropna()
    cells = [racing.loc[adjusted.index, "tyre_class"], racing.loc[adjusted.index, "lap_number"]]
    mine = own.loc[adjusted.index]
    pace = np.full((3, total + 1), np.nan)
    others = adjusted[~mine].groupby([cell[~mine] for cell in cells]).agg(["median", "count"])
    for (tyre, lap), row in others.iterrows():
        if row["count"] >= min_drivers:
            pace[tyre, lap] = float(row["median"])
    own_lap = np.zeros((3, total + 1), dtype=bool)
    with_own = adjusted.groupby(cells).median()
    for tyre, lap in zip(cells[0][mine], cells[1][mine], strict=True):
        if not np.isfinite(pace[tyre, lap]):
            pace[tyre, lap] = float(with_own.loc[(tyre, lap)])
            own_lap[tyre, lap] = True

    # The simulated driver's recorded class is evidence for their own replay even
    # when nobody else ran it.
    run = (_counts(laps[~own], total) >= min_drivers) | (_counts(laps[own], total) > 0)
    return _Recorded(
        field_median=_field_median(race_df, total),
        pace=pace,
        own_lap=own_lap,
        present=_counts(laps, total) > 0,
        run=run,
        field_class=field_class,
        neutralized=_neutralized(laps, own, total),
    )


def class_pace_profile(
    race_df: pd.DataFrame,
    simulated_driver: int | str | None = None,
    assumptions: ClassPaceAssumptions | None = None,
) -> ClassPaceProfile:
    """Measure each tyre class's pace per lap from the recorded race.

    Args:
        race_df: Gold laps for one race, all drivers.
        simulated_driver: The driver being simulated. Their own laps are left out wherever
            enough other drivers measured the same tyre class on that lap, so a replay
            cannot read its own lap times back. With fewer, the driver's own lap is
            part of the only evidence there is, and it is included.
        assumptions: Support rules and the deficit charged to an unsupported class.

    Returns:
        Offsets to the field-median lap for slick, intermediate and wet tyres. The
        offset of the field's class is exactly zero wherever it alone was measured.
    """
    assumptions = assumptions or ClassPaceAssumptions()
    recorded = _record(race_df, simulated_driver, assumptions.min_drivers)
    pace = recorded.pace
    timed = np.isfinite(recorded.field_median)
    median = np.where(timed, recorded.field_median, _MISSING_FIELD_MEDIAN_S)
    measured = np.isfinite(pace)
    # One car's own lap describes that lap only; it is never carried to another lap.
    shared = np.where(recorded.own_lap, np.nan, pace)
    offsets = np.zeros_like(pace)
    support = np.full(pace.shape, int(Support.UNSUPPORTED), dtype=np.int8)
    for lap in range(1, pace.shape[1]):
        field = int(recorded.field_class[lap])
        support[field, lap] = Support.FIELD
        if recorded.neutralized[lap]:
            support[np.arange(3) != field, lap] = Support.NEUTRALIZED
            continue
        # With one class measured, the field median stands for it: a dry race is untouched.
        if measured[field, lap] and measured[:, lap].sum() > 1:
            offsets[field, lap] = pace[field, lap] - median[lap]
        for tyre in range(3):
            if tyre == field:
                continue
            # The lap time substituted for a missing field median is no reference for
            # a pace recorded on another lap.
            held = (
                _held_pace(shared[tyre], recorded.present[tyre], lap, assumptions.max_bridge_laps)
                if timed[lap]
                else None
            )
            if measured[tyre, lap]:
                offsets[tyre, lap] = pace[tyre, lap] - median[lap]
                own = recorded.own_lap[tyre, lap]
                support[tyre, lap] = Support.OWN_LAP if own else Support.MEASURED
            elif held is not None:
                held_pace, from_earlier_only = held
                offsets[tyre, lap] = held_pace - median[lap]
                # With no measurement after it, the class is usually being abandoned
                # because it just got worse, so its earlier pace must not beat the field.
                if from_earlier_only:
                    offsets[tyre, lap] = max(offsets[tyre, lap], offsets[field, lap])
                support[tyre, lap] = Support.BRIDGED
            elif recorded.run[tyre, lap]:
                offsets[tyre, lap] = offsets[field, lap]
                support[tyre, lap] = Support.UNTIMED
            else:
                offsets[tyre, lap] = (
                    offsets[field, lap] + assumptions.unsupported_deficit_fraction * median[lap]
                )
    return ClassPaceProfile(
        offsets_s=offsets,
        support=support,
        field_class=recorded.field_class,
        field_median_s=median,
        mixed_classes=bool(recorded.present.any(axis=1).sum() > 1),
    )


def class_consistent_baseline(
    driver_df: pd.DataFrame, profile: ClassPaceProfile, laps: int = 10
) -> float:
    """Estimate a driver's pace against the field without a tyre-class gap in it.

    The simulator's usual baseline averages the driver's clean laps among the first ten
    of the race. When those laps were run on another tyre class than the field's, the
    class gap enters the baseline and is then charged on every lap of the race, on top
    of the class offsets. In a race with more than one tyre class, the baseline is
    therefore taken from the driver's first clean plain laps instead. A race with one
    tyre class keeps the usual baseline, unchanged.

    Args:
        driver_df: Gold rows for one driver in one race.
        profile: The class-pace profile built for that driver.
        laps: Number of plain laps to average.

    Returns:
        Mean ``lap_delta_to_field_median_s`` over those laps, or 0.0 when there are none.
    """
    if not profile.mixed_classes:
        return driver_baseline_delta(driver_df)
    rows = driver_df.sort_values("lap_number")
    clean = (
        rows["lap_delta_to_field_median_s"].notna()
        & rows["track_status_encoded"].eq(0)
        & ~rows["pit_in_this_lap"].astype(bool)
        & ~rows["pit_out_this_lap"].astype(bool)
    ).to_numpy()
    plain = np.array(
        [
            pd.notna(compound) and profile.is_plain(int(compound), int(lap))
            for compound, lap in zip(rows["compound_encoded"], rows["lap_number"], strict=True)
        ],
        dtype=bool,
    )
    chosen = rows.loc[clean & plain, "lap_delta_to_field_median_s"].head(laps)
    return float(chosen.mean()) if len(chosen) else 0.0
