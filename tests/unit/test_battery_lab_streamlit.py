"""Check the inline Race Center battery scenario and input boundaries."""

import hashlib
import json

import pytest
import torch
from ml.pipelines.energy_robust_policy import RobustEnergyController
from services.frontend import race_center
from services.frontend.race_center import _battery_scenario


class FakeSession(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_inline_battery_scenario_uses_verified_policy(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    torch.save(RobustEnergyController().state_dict(), checkpoint)
    (tmp_path / "training_summary.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "gate_options": {},
                "policy_gate_version": "race-v3",
            }
        )
    )
    monkeypatch.setenv("PITWALL_BATTERY_RUN", str(tmp_path))
    inputs = {"recovery": 3.6, "pace": 0.0, "tyre": 0.0, "charge": 2.0}
    contexts = {
        "current": {
            "session_key": 1,
            "label": "Test race",
            "total_laps": 58,
            "distance_source": "fixture",
        }
    }
    result = _battery_scenario({**inputs, "completed_laps": 54, "pit_lap": 57}, contexts)
    assert result["settings"] == inputs
    assert result["remaining_laps"] == 4
    assert result["context"]["pit_lap"] == 57
    assert result["delta_s"] == 0.0
    assert 0 <= result["final_charge_mj"] <= 4
    assert result["start_mode"] in {"Conserve", "Balanced", "Push"}
    with pytest.raises(ValueError, match="finite number"):
        _battery_scenario({**inputs, "recovery": float("nan")}, contexts)
    with pytest.raises(ValueError, match="race is complete"):
        _battery_scenario({**inputs, "completed_laps": 58}, contexts)


def test_inline_button_returns_result_to_race_center(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(race_center.st, "session_state", session)
    monkeypatch.setattr(race_center.st, "rerun", lambda: None)
    monkeypatch.setattr(
        race_center, "_battery_scenario", lambda values, contexts: {"settings": values}
    )
    race_center._handle({"action": "battery-simulate", "nonce": 1, "value": {"charge": 2}})
    assert session["rc_battery_result"] == {"settings": {"charge": 2}}
    assert "workspace" not in session
