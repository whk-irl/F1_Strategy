"""Exercise the research UI's policy loading and energy accounting."""

import json

import pytest
import torch
from services.frontend.battery_lab import load_policy, simulate
from services.simulator.energy_profile_env import EnergyProfile


class ConserveModel(torch.nn.Module):
    def forward(self, values):
        return torch.tensor([[5.0, 0.0, 0.0]]).repeat(values.shape[0], 1)


def test_simulation_uses_policy_modes_and_conserves_energy():
    profile = EnergyProfile(pace_s_per_mj=0.0, excess_tyre_s_per_mj=0.0)
    candidate = simulate(profile, 8, 4, 3, ConserveModel())
    balanced = simulate(profile, 8, 4, 3, None)
    assert "Conserve" in candidate.Mode.tolist()
    assert candidate["Charge (MJ)"].between(0, profile.capacity_mj).all()
    assert candidate["Battery effect (s)"].sum() == 0.0
    assert balanced["Battery effect (s)"].sum() == 0.0
    assert candidate.loc[2, "Track"] == "Safety car"
    assert candidate.loc[3, "Pit"]


def test_checkpoint_hash_is_verified_before_load(tmp_path):
    (tmp_path / "training_summary.json").write_text(
        json.dumps({"checkpoint_sha256": "wrong", "gate_options": {}})
    )
    (tmp_path / "best.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="does not match"):
        load_policy(tmp_path)


def test_preview_raises_risk_bound_to_the_selected_tyre_assumption():
    profile = EnergyProfile(excess_tyre_s_per_mj=0.08)
    result = simulate(profile, 8, 0, 0, ConserveModel(), {"tyre_risk_budget_s": 0.04})
    assert "Push" not in result.Mode.tolist()
