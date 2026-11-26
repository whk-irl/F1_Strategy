"""Interactive, explicitly hypothetical battery-policy demonstration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from ml.models.strategy_policy.adaptive_battery import BoundedBatteryGate
from ml.models.strategy_policy.robust_battery import PriorEnergyObservation, robust_features
from ml.pipelines.energy_robust_policy import RobustEnergyController

from services.simulator.energy_profile_env import EnergyProfile, energy_transition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "runs/energy-2023-monitor006-seed-42"
MODES = ("Conserve", "Balanced", "Push")


def load_policy(run: Path) -> tuple[RobustEnergyController, dict[str, Any]]:
    """Load the research checkpoint together with its validated gate settings."""
    summary = json.loads((run / "training_summary.json").read_text(encoding="utf-8"))
    checkpoint = run / "best.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != summary["checkpoint_sha256"]:
        raise ValueError("Battery checkpoint does not match its training summary")
    options = summary["gate_options"]
    BoundedBatteryGate(**options)
    model = RobustEnergyController()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return model, options


def simulate(
    profile: EnergyProfile,
    laps: int,
    pit_lap: int,
    safety_lap: int,
    model: RobustEnergyController | None,
    gate_options: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Simulate one battery-only comparison path with hypothetical opponents."""
    if laps < 1 or pit_lap < 0 or pit_lap > laps or safety_lap < 0 or safety_lap > laps:
        raise ValueError("Invalid simulated lap schedule")
    charge = profile.initial_mj
    previous = None
    last_status = 0
    wear = 0.0
    gate = BoundedBatteryGate(**(gate_options or {})) if model is not None else None
    rows = []
    for lap in range(1, laps + 1):
        pits = tuple(i == pit_lap for i in range(lap, laps + 1))
        pit = pits[0]
        before = charge
        mode = 1
        if model is not None and gate is not None:
            features = robust_features(before, profile.capacity_mj, pits, last_status, previous)
            with torch.no_grad():
                mode = int(model(torch.from_numpy(features).unsqueeze(0)).argmax(dim=1).item())
            to_stop = next((i + 1 for i, stop in enumerate(pits) if stop), len(pits))
            mode = gate.choose(mode, before, last_status, previous, to_stop, pit)
        status = 2 if lap == safety_lap else 0
        factor = profile.safety_car_pace_fraction if status == 2 else 1.0
        charge, recovered, deployed = energy_transition(charge, mode, profile)
        wear += max(0.0, deployed - profile.requests_mj[1]) * profile.excess_tyre_s_per_mj * factor
        delta = factor * ((profile.requests_mj[1] - deployed) * profile.pace_s_per_mj + wear)
        if gate is not None:
            # Two idealized reference cars isolate the battery model; they are not race data.
            gate.observe(
                mode=mode,
                relative_laps_s={"A": delta, "B": delta},
                status=status,
                pit=pit,
                deployed_mj=deployed,
                balanced_request_mj=profile.requests_mj[1],
            )
        rows.append(
            {
                "Lap": lap,
                "Mode": MODES[mode],
                "Charge (MJ)": charge,
                "Recovered (MJ)": recovered,
                "Deployed (MJ)": deployed,
                "Tyre effect (s)": wear,
                "Battery effect (s)": delta,
                "Track": "Safety car" if status == 2 else "Green",
                "Pit": pit,
            }
        )
        previous = PriorEnergyObservation(before, mode, recovered)
        last_status = status
        if pit:
            wear = 0.0
    return pd.DataFrame(rows)
