"""All-weather replay scope (ADR 0008): wet stops replay; dry behaviour is unchanged."""

import numpy as np
import pandas as pd
import pytest
from ml.pipelines.policy import dry_races, gate_races, historical_actions
from services.ingestion.transforms import silver_to_gold
from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv
from services.simulator.env import F1RaceEnv


class ZeroTyreModel:
    def predict(self, frame):
        return np.zeros(len(frame))


@pytest.fixture
def race(silver_laps_df):
    one = silver_to_gold(silver_laps_df, total_laps=10)
    two = one.copy()
    two["driver_number"] = "2"
    two["position"] = 4.0
    return pd.concat([one, two], ignore_index=True)


def _events() -> pd.DataFrame:
    rows = []
    for rnd, compound, status in ((1, 1, 0), (2, 3, 0), (3, 1, 4)):
        for lap in (1, 2):
            rows.append(
                {
                    "year": 2024,
                    "round_number": rnd,
                    "lap_number": lap,
                    "compound_encoded": compound,
                    "track_status_encoded": status if lap == 2 else 0,
                }
            )
    return pd.DataFrame(rows)


def test_gate_races_keeps_wet_but_never_red_flagged_events():
    events = _events()
    assert set(gate_races(events, "dry").round_number) == {1}
    assert set(gate_races(events, "all").round_number) == {1, 2}
    assert gate_races(events, "dry").equals(dry_races(events))
    with pytest.raises(ValueError, match="Unknown weather scope"):
        gate_races(events, "snow")  # type: ignore[arg-type]


def test_intermediate_stop_is_labelled_only_when_requested():
    laps = pd.DataFrame(
        {
            "lap_number": [1, 2, 3],
            "pit_in_this_lap": [False, True, False],
            "compound_encoded": [1, 1, 3],
        }
    )
    assert historical_actions(laps)[2] == 0
    assert historical_actions(laps, wet_pit_actions=True)[2] == 4


def test_wet_pit_actions_fit_intermediates_and_are_rejected_by_default(race):
    dry = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    dry.reset(seed=1)
    assert dry.action_space.n == 4
    with pytest.raises(ValueError, match="Invalid action"):
        dry.step(4)
    wet = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0, wet_pit_actions=True)
    wet.reset(seed=1)
    assert wet.action_space.n == 6
    wet.step(4)
    assert wet._compound == 3


def test_wet_pit_actions_leave_dry_laps_unchanged(race):
    base = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    wet = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0, wet_pit_actions=True)
    base.reset(seed=1)
    wet.reset(seed=1)
    for action in (0, 2, 0, 0):
        _, reward_a, _, _, info_a = base.step(action)
        _, reward_b, _, _, info_b = wet.step(action)
        assert info_b["sim_lap_time_s"] == info_a["sim_lap_time_s"]
        assert reward_b == pytest.approx(reward_a)


def test_energy_env_multiplies_pit_actions_by_battery_modes(race):
    race = race.assign(pre_event_pace_s=0.0, pre_event_grid_proxy=1.0)
    common = {"profile": EnergyProfile(), "tyre_rates": (0.05, 0.03, 0.02), "noise_std": 0.0}
    assert ProfileEnergyEnv(race, "1", ZeroTyreModel(), **common).action_space.n == 12
    wet = ProfileEnergyEnv(race, "1", ZeroTyreModel(), wet_pit_actions=True, **common)
    assert wet.action_space.n == 18
    wet.reset(seed=1)
    wet.step(4 * 3 + 1)
    assert wet._compound == 3
