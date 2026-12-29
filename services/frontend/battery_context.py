"""Validated race horizons and explicit battery assumptions for policy previews."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BatteryAssumptions(BaseModel):
    """Operator-supplied model inputs; none are measured race telemetry."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    recovery: float = Field(ge=0, le=5)
    pace: float = Field(ge=0, le=0.8)
    tyre: float = Field(ge=0, le=0.08)
    charge: float = Field(ge=0, le=4)
    target: Literal["current", "next"] = "current"
    completed_laps: int = Field(default=0, ge=0, le=100, strict=True)
    pit_lap: int = Field(default=0, ge=0, le=100, strict=True)
    last_status: Literal[0, 1, 2, 3, 4] = 0


class BatteryRaceContext(BaseModel):
    """Session identity and race distance supplied by the server."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    session_key: int = Field(gt=0)
    label: str
    total_laps: int = Field(ge=1, le=100, strict=True)
    completed_laps: int = Field(default=0, ge=0, strict=True)
    driver_number: int | None = None
    last_status: int = Field(default=0, ge=0, le=4, strict=True)
    distance_source: str

    @model_validator(mode="after")
    def unfinished_race(self) -> BatteryRaceContext:
        """Reject finished races instead of inventing an additional terminal lap."""
        if self.completed_laps >= self.total_laps:
            raise ValueError("The race is complete; there are no remaining laps")
        return self

    @property
    def remaining_laps(self) -> int:
        """Return the remaining distance after the last completed lap."""
        return self.total_laps - self.completed_laps

    def relative_pit_lap(self, race_lap: int) -> int:
        """Map an explicit next-stop assumption to the remaining-lap schedule."""
        if race_lap == 0:
            return 0
        if not self.completed_laps < race_lap < self.total_laps:
            raise ValueError("The next pit lap must be ahead and before the finish")
        return race_lap - self.completed_laps
