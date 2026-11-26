"""Synthetic energy transitions preserve the base simulator and energy bounds."""

import numpy as np
import pandas as pd
import pytest
from services.ingestion.transforms import silver_to_gold
from services.simulator.energy_env import EnergyAssumptions, EnergyRaceEnv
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


def test_balanced_mode_reproduces_base_simulation(race):
    base = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    battery = EnergyRaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    base.reset(seed=1)
    battery.reset(seed=1)
    for _ in range(5):
        _, reward_a, _, _, info_a = base.step(0)
        obs, reward_b, _, _, info_b = battery.step(1)
        assert info_b["sim_lap_time_s"] == info_a["sim_lap_time_s"]
        assert reward_b == pytest.approx(reward_a)
        assert obs.shape == (23,)
        assert battery.energy_mj == pytest.approx(2.0)


def test_energy_is_bounded_and_pitting_resets_accumulated_wear(race):
    env = EnergyRaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    env.reset(seed=1)
    for _ in range(3):
        env.step(2)
        assert 0 <= env.energy_mj <= env.assumptions.capacity_mj
    assert env.energy_tyre_loss_s > 0
    env.step(4)
    assert env.energy_tyre_loss_s == 0
    env.reset(seed=1)
    assert env.energy_mj == env.assumptions.initial_mj
    assert env.energy_tyre_loss_s == 0


def test_invalid_assumptions_and_actions_fail(race):
    with pytest.raises(ValueError, match="Invalid synthetic"):
        EnergyAssumptions(capacity_mj=0)
    env = EnergyRaceEnv(race, "1", ZeroTyreModel())
    env.reset(seed=1)
    with pytest.raises(ValueError, match="Invalid energy action"):
        env.step(12)


def test_policy_observation_and_actions_are_compatible(race):
    from ml.pipelines.energy_experiment import SampledEnergyEnv
    from stable_baselines3 import PPO

    env = SampledEnergyEnv([(race, "1")], ZeroTyreModel(), None, frames=4)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (104,)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=4, device="cpu")
    action, _ = model.predict(obs, deterministic=True)
    obs, _, _, _, _ = env.step(int(action))
    assert obs.shape == (104,)
    env.close()


def test_planned_pits_match_simulator_and_oracle_beats_balanced(race):
    from ml.models.strategy_policy.energy_planner import best_energy_action
    from ml.pipelines.energy_refinement import scheduled_pits
    from ml.pipelines.policy import DynamicProgramming

    outcomes = []
    for use_oracle in (False, True):
        inner = EnergyRaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
        inner.reset(seed=12)
        planner = DynamicProgramming(inner)
        schedule = scheduled_pits(inner, planner)
        total = 0.0
        for lap in range(len(schedule)):
            pit = planner.action()
            assert (pit > 0) == schedule[lap]
            mode = (
                best_energy_action(inner.energy_mj, schedule[lap:], inner.assumptions)
                if use_oracle
                else 1
            )
            _, _, done, _, info = inner.step(pit * 3 + mode)
            total += info["sim_lap_time_s"]
        assert done
        outcomes.append(total)
        planner.value.cache_clear()
        inner.close()
    assert outcomes[1] < outcomes[0]


def test_profile_env_uses_pre_event_pace_and_not_future_race_pace(race):
    from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv

    race = race.copy()
    race["pre_event_pace_s"] = race.driver_number.map({"1": -0.3, "2": 0.3})
    race["pre_event_grid_proxy"] = race.driver_number.map({"1": 1, "2": 2})
    first = ProfileEnergyEnv(
        race, "1", ZeroTyreModel(), profile=EnergyProfile(), tyre_rates=(0.02, 0.03, 0.04)
    )
    changed = race.copy()
    changed.loc[changed.driver_number.eq("1"), "lap_delta_to_field_median_s"] = 99.0
    second = ProfileEnergyEnv(
        changed, "1", ZeroTyreModel(), profile=EnergyProfile(), tyre_rates=(0.02, 0.03, 0.04)
    )
    first.reset(seed=1)
    second.reset(seed=1)
    assert first._baseline_delta == second._baseline_delta == -0.3
    assert first._position == second._position == 1
    assert first._degrade_rate[1] == pytest.approx(0.03)
    assert first._pit_loss_source == "legacy circuit assumption"
    first.close()
    second.close()


def test_profile_env_uses_explicit_training_only_pit_model(race):
    from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv

    race = race.copy()
    race["pre_event_pace_s"] = 0.0
    race["pre_event_grid_proxy"] = 1
    race["circuit_reference_round"] = 1
    model = {
        "global": {
            "lane_s": 21.0,
            "lane_low_s": 20.0,
            "lane_high_s": 22.0,
            "net_loss_s": 19.0,
            "net_low_s": 18.0,
            "net_high_s": 20.0,
            "sample_count": 25,
        },
        "venues": {},
    }
    env = ProfileEnergyEnv(
        race,
        "1",
        ZeroTyreModel(),
        profile=EnergyProfile(),
        tyre_rates=(0.02, 0.03, 0.04),
        pit_model=model,
    )
    assert env._pit_loss_s == 19.0
    assert env._pit_loss_source == "training-only pit-time model"
    env.close()


def test_fresh_sprint_evaluation_does_not_force_a_pit_stop(silver_laps_df):
    from ml.pipelines.config import TrainingConfig
    from ml.pipelines.energy_fresh_policy import evaluate
    from services.simulator.energy_profile_env import EnergyProfile

    frame = silver_to_gold(silver_laps_df, total_laps=10)
    frame["lap_time_s"] = frame.lap_time_s.fillna(90.0)
    frame["session"] = "S"
    frame["pit_in_this_lap"] = False
    frame["pit_out_this_lap"] = False
    races = []
    for driver in ("1", "2", "3"):
        copy = frame.copy()
        copy["driver_number"] = driver
        copy["pre_event_pace_s"] = 0.0
        copy["pre_event_grid_proxy"] = float(driver)
        copy["circuit_reference_round"] = 1
        races.append(copy)
    pit_model = {
        "global": {
            "lane_s": 21.0,
            "lane_low_s": 20.0,
            "lane_high_s": 22.0,
            "net_loss_s": 19.0,
            "net_low_s": 18.0,
            "net_high_s": 20.0,
            "sample_count": 25,
        },
        "venues": {},
    }
    result = evaluate(
        None,
        pd.concat(races, ignore_index=True),
        ZeroTyreModel(),
        None,
        TrainingConfig(),
        EnergyProfile(),
        (0.02, 0.03, 0.04),
        pit_model,
        sprint=True,
    )
    assert len(result["episodes"]) == 3
    assert all(row["stops"] == 0 and row["compound_compliant"] for row in result["episodes"])


def test_profile_sc_compresses_driver_pace_difference(race):
    from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv

    race = race.copy()
    race["pre_event_pace_s"] = -0.3
    race["pre_event_grid_proxy"] = 1
    env = ProfileEnergyEnv(
        race, "1", ZeroTyreModel(), profile=EnergyProfile(), tyre_rates=(0.02, 0.03, 0.04)
    )
    env.reset(seed=1)
    env._tyre_life = 0
    env._last_tire_delta = 0.0
    env._last_track_status = 0
    green = env._adjust_simulated_lap(100.0)
    env.energy_mj = 2.0
    env.energy_tyre_loss_s = 0.0
    env._last_track_status = 2
    safety_car = env._adjust_simulated_lap(100.0)
    assert safety_car - green == pytest.approx(0.24)
    env.close()


def test_opponent_missing_lap_does_not_drop_elapsed_time(race):
    race = race.copy()
    race["lap_time_s"] = 90.0
    race = race[~(race.driver_number.eq("2") & race.lap_number.eq(2))]
    env = F1RaceEnv(race, "1", ZeroTyreModel(), noise_std=0.0)
    opponent = env._field_drivers.index("2")
    assert np.isinf(env._field_cum_arr[opponent, 2])
    assert env._field_cum_arr[opponent, 3] == pytest.approx(270.0)
    env.close()


def test_bounded_gate_caps_zero_pace_tyre_cost_under_assumed_upper_bound(race):
    from ml.models.strategy_policy.adaptive_battery import BoundedBatteryGate
    from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv

    race = race.copy()
    race["pre_event_pace_s"] = 0.0
    race["pre_event_grid_proxy"] = 1
    race["track_status_encoded"] = 0
    profile = EnergyProfile(recovery_mj=3.6, pace_s_per_mj=0.0, excess_tyre_s_per_mj=0.03)
    times = []
    for bounded in (False, True):
        env = ProfileEnergyEnv(
            race, "1", ZeroTyreModel(), profile=profile, tyre_rates=(0.02, 0.03, 0.04), noise_std=0
        )
        env.reset(seed=1)
        gate = BoundedBatteryGate()
        gate._high_recovery_seen = True
        gate._pace_confirmed = True
        total = 0.0
        for remaining in range(env._total_laps, 0, -1):
            mode = gate.choose(2, env.energy_mj, 0, None, remaining, False) if bounded else 1
            _, _, _, _, info = env.step(mode)
            total += info["sim_lap_time_s"]
        times.append(total)
        assert gate.risk_spent_s <= gate.tyre_risk_budget_s
        env.close()
    assert 0 <= times[1] - times[0] <= 0.61
