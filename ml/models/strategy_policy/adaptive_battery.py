"""Causal recovery gate with a small, observable lap-time probe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd

from ml.models.strategy_policy.robust_battery import PriorEnergyObservation


def completed_field_laps(
    race: pd.DataFrame, lap: int, elapsed_s: float, driver: str
) -> dict[str, float]:
    """Use only clean opponent laps completed by the simulated decision time."""
    if "lap_end_time_s" not in race.columns:
        return {}
    rows = race[
        race.lap_number.eq(lap)
        & ~race.driver_number.astype(str).eq(str(driver))
        & race.lap_end_time_s.notna()
        & race.lap_end_time_s.le(elapsed_s)
        & race.lap_time_s.notna()
        & race.is_accurate.fillna(False)
        & race.track_status_encoded.eq(0)
        & ~race.pit_in_this_lap.fillna(False)
        & ~race.pit_out_this_lap.fillna(False)
    ]
    if rows.driver_number.astype(str).duplicated().any():
        raise ValueError("Duplicate completed opponent laps")
    return dict(zip(rows.driver_number.astype(str), rows.lap_time_s.astype(float), strict=True))


def race_start_offset(race: pd.DataFrame) -> float | None:
    """Align simulated elapsed lap time to the recorded session's clock."""
    if "lap_end_time_s" not in race.columns:
        return None
    first = race[race.lap_number.eq(1)].dropna(subset=["lap_end_time_s", "lap_time_s"])
    if first.empty:
        return None
    return float((first.lap_end_time_s - first.lap_time_s).min())


@dataclass
class AdaptiveBatteryGate:
    """Gate risky deployment until prior laps support recovery and pace benefit.

    The thresholds are synthetic research assumptions. A single exploratory
    push can still create tyre loss, especially if the pace effect is zero.
    """

    recovery_threshold_mj: float = 2.9
    charge_threshold_mj: float = 3.4
    required_pace_gain_s: float = 0.30
    max_stint_laps_to_probe: int = 12
    _high_recovery_seen: bool = False
    _samples: list[dict[str, float]] = field(default_factory=list)
    _pending_probe: bool = False
    _probe_complete: bool = False
    _pace_confirmed: bool = False
    probes: int = 0

    def matched_gain(self, relative_laps_s: dict[str, float]) -> float | None:
        """Compare the same completed opponents with two neutral reference laps."""
        if len(self._samples) < 2:
            return None
        common = set(self._samples[-2]) & set(self._samples[-1]) & set(relative_laps_s)
        if len(common) < 2:
            return None
        gains = [
            (self._samples[-2][key] + self._samples[-1][key]) / 2 - relative_laps_s[key]
            for key in common
        ]
        return float(np.median(gains))

    def choose(
        self,
        suggested: int,
        charge_mj: float,
        last_status: int,
        previous: PriorEnergyObservation | None,
        laps_to_stop_or_finish: int,
        pit: bool,
    ) -> int:
        """Select using only information available before the next lap."""
        if suggested not in (0, 1, 2):
            raise ValueError("Invalid suggested mode")
        if previous is not None and previous.recovered_mj >= self.recovery_threshold_mj:
            self._high_recovery_seen = True
        safe = min(suggested, 1)
        if not self._high_recovery_seen or last_status != 0 or pit:
            return safe
        if laps_to_stop_or_finish > self.max_stint_laps_to_probe:
            return 1
        if self._pace_confirmed and charge_mj >= self.charge_threshold_mj:
            return 2
        if not self._probe_complete and len(self._samples) >= 2 and laps_to_stop_or_finish > 3:
            self._pending_probe = True
            return 2
        # Collect neutral laps without additional battery-induced tyre wear.
        return 1 if not self._probe_complete else safe

    def observe(
        self,
        *,
        mode: int,
        relative_laps_s: dict[str, float],
        status: int,
        pit: bool,
        deployed_mj: float,
        balanced_request_mj: float,
    ) -> None:
        """Update from a completed lap; never use the next lap's conditions."""
        usable = status == 0 and not pit
        if self._pending_probe:
            self._pending_probe = False
            self.probes += 1
            self._probe_complete = True
            if usable and deployed_mj > balanced_request_mj + 0.1:
                gain = self.matched_gain(relative_laps_s)
                self._pace_confirmed = gain is not None and gain >= self.required_pace_gain_s
            return
        finite = {key: value for key, value in relative_laps_s.items() if np.isfinite(value)}
        if usable and len(finite) >= 2 and mode == 1 and deployed_mj >= balanced_request_mj - 0.05:
            self._samples.append(finite)
            self._samples = self._samples[-2:]


@dataclass
class BoundedBatteryGate(AdaptiveBatteryGate):
    """Limit assumed tyre exposure and release stored energy on the final lap.

    The budget is an upper bound only when the modeled tyre effect is at most
    ``tyre_upper_s_per_mj`` and the deployment increment respects the limit.
    It is not a guarantee about real tyre wear.
    """

    tyre_risk_budget_s: float = 0.60
    tyre_upper_s_per_mj: float = 0.03
    max_extra_deployment_mj: float = 1.2
    monitor_min_gain_s: float = 0.05
    monitor_followup: bool = True
    risk_spent_s: float = 0.0
    terminal_pushes: int = 0
    monitoring_stops: int = 0
    _pending_followup: bool = False

    def __post_init__(self) -> None:
        """Validate the explicit research risk assumptions."""
        values = (
            self.tyre_risk_budget_s,
            self.tyre_upper_s_per_mj,
            self.max_extra_deployment_mj,
            self.monitor_min_gain_s,
        )
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Invalid tyre-risk assumptions")

    def choose(
        self,
        suggested: int,
        charge_mj: float,
        last_status: int,
        previous: PriorEnergyObservation | None,
        laps_to_stop_or_finish: int,
        pit: bool,
    ) -> int:
        """Reserve the worst modeled stint cost before permitting a push."""
        confirmed_before = self._pace_confirmed
        proposed = super().choose(
            suggested, charge_mj, last_status, previous, laps_to_stop_or_finish, pit
        )
        terminal = (
            laps_to_stop_or_finish == 1
            and not pit
            and last_status == 0
            and charge_mj >= self.max_extra_deployment_mj
        )
        if terminal:
            proposed = 2
        if proposed != 2:
            return proposed
        exposure = self.max_extra_deployment_mj * self.tyre_upper_s_per_mj * laps_to_stop_or_finish
        if self.risk_spent_s + exposure > self.tyre_risk_budget_s + 1e-9:
            self._pending_probe = False
            return min(suggested, 1)
        self.risk_spent_s += exposure
        if terminal:
            self.terminal_pushes += 1
        elif confirmed_before and self.monitor_followup:
            self._pending_followup = True
        return 2

    def observe(
        self,
        *,
        mode: int,
        relative_laps_s: dict[str, float],
        status: int,
        pit: bool,
        deployed_mj: float,
        balanced_request_mj: float,
    ) -> None:
        """Stop follow-up pushes if completed laps no longer support a benefit."""
        if self._pending_followup:
            self._pending_followup = False
            gain = self.matched_gain(relative_laps_s) if status == 0 and not pit else None
            if gain is None or gain < self.monitor_min_gain_s:
                self._pace_confirmed = False
                self.monitoring_stops += 1
        super().observe(
            mode=mode,
            relative_laps_s=relative_laps_s,
            status=status,
            pit=pit,
            deployed_mj=deployed_mj,
            balanced_request_mj=balanced_request_mj,
        )


@dataclass
class RaceBatteryGate(BoundedBatteryGate):
    """Invalidate stale evidence before using the experimental policy in a race.

    This is a separate gate version so earlier checkpoints retain their recorded
    behavior. Recovery must be supported by completed laps. A prior high-recovery
    observation may persist across clean laps starting or ending with a nearly
    full store, where saturation limits observable harvest. Timing evidence cannot cross a
    pit stop, neutralization or missing lap. The assumed tyre-risk budget remains
    cumulative across all such evidence resets.
    """

    gate_version: ClassVar[str] = "race-v3"
    _last_observed_lap: int | None = None

    def _clear_evidence(self) -> None:
        self._samples.clear()
        self._high_recovery_seen = False
        self._pace_confirmed = False
        self._pending_probe = False
        self._pending_followup = False
        self._probe_complete = False

    def matched_gain(self, relative_laps_s: dict[str, float]) -> float | None:
        """Require finite observations of the same opponents on all three laps."""
        finite = {key: value for key, value in relative_laps_s.items() if np.isfinite(value)}
        gain = super().matched_gain(finite)
        return gain if gain is not None and np.isfinite(gain) else None

    def choose(
        self,
        suggested: int,
        charge_mj: float,
        last_status: int,
        previous: PriorEnergyObservation | None,
        laps_to_stop_or_finish: int,
        pit: bool,
    ) -> int:
        """Authorize exploratory deployment from current causal evidence only."""
        if not np.isfinite(charge_mj) or charge_mj < 0 or laps_to_stop_or_finish < 1:
            raise ValueError("Invalid current battery state or remaining distance")
        valid_previous = (
            previous is not None
            and previous.mode in (0, 1, 2)
            and np.isfinite(previous.charge_before_mj)
            and previous.charge_before_mj >= 0
            and np.isfinite(previous.recovered_mj)
            and previous.recovered_mj >= 0
        )
        # A near-full store can cap measured harvest even if recovery opportunity
        # remains high. Preserve an existing witness only across such clean laps;
        # saturation alone must never establish high recovery.
        high_recovery = (
            valid_previous
            and previous is not None
            and (
                previous.recovered_mj >= self.recovery_threshold_mj
                or (
                    self._high_recovery_seen
                    and (
                        previous.charge_before_mj >= self.charge_threshold_mj - 1e-9
                        or charge_mj >= self.charge_threshold_mj - 1e-9
                    )
                )
            )
        )
        if pit or last_status != 0 or not high_recovery:
            self._clear_evidence()
        self._high_recovery_seen = high_recovery
        # AdaptiveBatteryGate also reads previous; a nonfinite observation must
        # not re-enable its inherited recovery latch.
        usable_previous = previous if high_recovery else None
        return super().choose(
            suggested,
            charge_mj,
            last_status,
            usable_previous,
            laps_to_stop_or_finish,
            pit,
        )

    # The race gate must know which lap it is given, which the inherited signature
    # does not carry, so callers pass lap_number to this class only.
    def observe(  # type: ignore[override]
        self,
        *,
        mode: int,
        relative_laps_s: dict[str, float],
        status: int,
        pit: bool,
        deployed_mj: float,
        balanced_request_mj: float,
        lap_number: int,
    ) -> None:
        """Consume a completed lap, clearing evidence across timing discontinuities."""
        if type(lap_number) is not int or lap_number < 1:
            raise ValueError("Expected a positive completed-lap number")
        if mode not in (0, 1, 2):
            raise ValueError("Invalid completed-lap battery mode")
        if self._last_observed_lap is not None:
            if lap_number <= self._last_observed_lap:
                raise ValueError("Completed laps must arrive once in increasing order")
            if lap_number != self._last_observed_lap + 1:
                self._clear_evidence()
        self._last_observed_lap = lap_number
        if not all(
            np.isfinite(value) and value >= 0 for value in (deployed_mj, balanced_request_mj)
        ):
            self._clear_evidence()
            raise ValueError("Invalid completed-lap energy observation")
        if status != 0 or pit:
            self._clear_evidence()
            return
        finite = {key: value for key, value in relative_laps_s.items() if np.isfinite(value)}
        if mode == 1 and (len(finite) < 2 or deployed_mj < balanced_request_mj - 0.05):
            self._clear_evidence()
            return
        super().observe(
            mode=mode,
            relative_laps_s=finite,
            status=status,
            pit=pit,
            deployed_mj=deployed_mj,
            balanced_request_mj=balanced_request_mj,
        )
