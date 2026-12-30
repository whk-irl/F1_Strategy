"""Train a causal battery controller and evaluate previously inspected races.

Energy flows and effects are synthetic assumptions, not real ERS telemetry.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from services.ingestion.acquire import file_sha256, write_json
from services.simulator.energy_profile_env import EnergyProfile, ProfileEnergyEnv, energy_transition
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.models.strategy_policy.adaptive_battery import (
    AdaptiveBatteryGate,
    BoundedBatteryGate,
    RaceBatteryGate,
    completed_field_laps,
    race_start_offset,
)
from ml.models.strategy_policy.energy_planner import energy_features
from ml.models.strategy_policy.robust_battery import (
    PriorEnergyObservation,
    fit_status_transitions,
    robust_features,
    robust_mode_targets,
    status_index,
)
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset, split_events, split_manifest
from ml.pipelines.energy_fresh_data import attach_pace, load_sprints, sprint_manifest
from ml.pipelines.energy_fresh_policy import profile_from_record, verify_world
from ml.pipelines.energy_fresh_world import development_races, eligible_pool
from ml.pipelines.energy_refinement import EnergyController, event_weighted_delta, scheduled_pits
from ml.pipelines.policy import DynamicProgramming, HistoryEnv
from ml.pipelines.train import code_fingerprint
from ml.pipelines.world_models import BoosterPredictor

LOGGER = logging.getLogger(__name__)


class RobustEnergyController(nn.Module):
    """Select a mode from causal charge, flag, recovery and pit-plan features."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(13, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return mode logits."""
        return self.network(inputs)  # type: ignore[no-any-return]


def previous_observations(profile: EnergyProfile) -> dict[int, list[PriorEnergyObservation]]:
    """Enumerate physically possible previous-lap observations for a charge grid."""
    result: dict[int, list[PriorEnergyObservation]] = {}
    for before in range(round(profile.capacity_mj * 10) + 1):
        for mode in range(3):
            after, recovered, _ = energy_transition(before / 10, mode, profile)
            key = round(after * 10)
            if not np.isclose(key / 10, after, atol=1e-7):
                raise ValueError("Profile does not align to the training grid")
            result.setdefault(key, []).append(PriorEnergyObservation(before / 10, mode, recovered))
    return result


def examples(
    training: pd.DataFrame,
    tire: Any,
    sc: Any,
    rates: tuple[float, float, float],
    profile: EnergyProfile,
    pit_model: dict[str, Any],
    transitions: np.ndarray,
    *,
    gate_release_mj: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Generate regret-sensitive teacher examples from non-sprint GP schedules.

    Args:
        training: Training laps with pre-event pace attached.
        tire: Tyre-degradation predictor of the gated world.
        sc: Safety-car predictor of the gated world.
        rates: Tyre trend per compound, in seconds per lap.
        profile: Calibrated energy profile.
        pit_model: Training-only pit-time model.
        transitions: Flag transitions fitted on the training rounds.
        gate_release_mj: Store level from which the deployment gate pushes on the
            final lap. When given, the teacher plans only that push and labels only
            what a network can act on behind the gate. None plans every mode freely.

    Returns:
        Features, per-mode targets and a description of the teacher. An infinite
        target marks a mode that is never labelled.

    Raises:
        ValueError: If no schedule yields an example.
    """
    races: dict[tuple[int, int], tuple[pd.DataFrame, Any]] = {}
    for race, driver in eligible_pool(training):
        races.setdefault((int(race.year.iloc[0]), int(race.round_number.iloc[0])), (race, driver))
    schedules: set[tuple[bool, ...]] = set()
    for race, driver in races.values():
        inner = ProfileEnergyEnv(
            race, driver, tire, sc, profile=profile, tyre_rates=rates, pit_model=pit_model
        )
        inner.reset(seed=0)
        planner = DynamicProgramming(inner)
        for compound in range(3):
            inner._compound, inner._tyre_life, inner._used_compounds = compound, 1, {compound}
            schedules.add(scheduled_pits(inner, planner))
        planner.value.cache_clear()
        inner.close()
    recoveries = [profile.recovery_mj / 2, profile.recovery_mj, profile.recovery_mj * 1.5]
    wear_factors = [0.0, 1.0, 3.0]
    pace_factors = [0.0, 0.5, 1.0]
    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    statuses = [0, 2, 3]
    for schedule in sorted(schedules):
        for recovery in recoveries:
            base = replace(profile, recovery_mj=recovery)
            possibilities = previous_observations(base)
            robust = robust_mode_targets(
                schedule,
                base,
                transitions,
                wear_factors=wear_factors,
                pace_factors=pace_factors,
                gate_release_mj=gate_release_mj,
            )
            for lap in range(len(schedule)):
                for flag_index, flag in enumerate(statuses):
                    for charge in range(0, round(profile.capacity_mj * 10) + 1, 2):
                        choices = possibilities.get(charge, [])
                        selected: list[PriorEnergyObservation | None] = [None]
                        if choices:
                            selected.extend(
                                choices[i] for i in sorted({0, len(choices) // 2, len(choices) - 1})
                            )
                        value = robust[lap, flag_index, charge]
                        for previous in selected:
                            features.append(
                                robust_features(
                                    charge / 10, profile.capacity_mj, schedule[lap:], flag, previous
                                )
                            )
                            targets.append(value)
    if not features:
        raise ValueError("No robust teacher examples")
    return (
        torch.from_numpy(np.asarray(features, dtype=np.float32)),
        torch.from_numpy(np.asarray(targets, dtype=np.float32)),
        {
            "schedules": len(schedules),
            "recovery_mj": recoveries,
            "tyre_factors": wear_factors,
            "pace_factors": pace_factors,
            "teacher": "unrestricted" if gate_release_mj is None else "gate-aware",
            "gate_release_mj": gate_release_mj,
        },
    )


def evaluate(
    model: nn.Module | None,
    kind: str,
    data: pd.DataFrame,
    tire: Any,
    sc: Any,
    config: TrainingConfig,
    profile: EnergyProfile,
    rates: tuple[float, float, float],
    pit_model: dict[str, Any],
    *,
    sprint: bool,
    max_per_event: int | None = None,
    gate_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run matched episodes without observing future flags or latent parameters."""
    records = []
    counts: dict[tuple[int, int], int] = {}
    for index, (race, driver) in enumerate(eligible_pool(data)):
        event = (int(race.year.iloc[0]), int(race.round_number.iloc[0]))
        if max_per_event is not None and counts.get(event, 0) >= max_per_event:
            continue
        counts[event] = counts.get(event, 0) + 1
        inner = ProfileEnergyEnv(
            race,
            driver,
            tire,
            sc,
            profile=profile,
            tyre_rates=rates,
            pit_model=pit_model,
            noise_std=0.2,
        )
        env = HistoryEnv(inner, config.history_frames, require_two_compounds=not sprint)
        planner = DynamicProgramming(inner, require_two_compounds=not sprint)
        env.reset(seed=config.seed + index)
        pits = scheduled_pits(inner, planner)
        modes, status_modes = [0, 0, 0], [[0, 0, 0] for _ in range(3)]
        total, reward_sum, recovery, deployment = 0.0, 0.0, 0.0, 0.0
        previous: PriorEnergyObservation | None = None
        gate = (
            RaceBatteryGate(**(gate_options or {}))
            if kind == "race_bounded"
            else BoundedBatteryGate(**(gate_options or {}))
            if kind == "bounded"
            else AdaptiveBatteryGate(**(gate_options or {}))
            if kind == "adaptive"
            else None
        )
        start_offset = race_start_offset(race) if gate is not None else None
        for lap in range(len(pits)):
            pit = planner.action()
            if (pit > 0) != pits[lap]:
                raise RuntimeError("Pit plan changed unexpectedly")
            last_status = inner._last_track_status
            before = inner.energy_mj
            if kind == "balanced":
                mode = 1
            elif kind == "previous":
                assert model is not None
                values = energy_features(before, profile.capacity_mj, pits[lap:])
                with torch.no_grad():
                    mode = int(torch.argmax(model(torch.from_numpy(values))).item())
            elif kind in ("robust", "adaptive", "bounded", "race_bounded"):
                assert model is not None
                values = robust_features(
                    before, profile.capacity_mj, pits[lap:], last_status, previous
                )
                with torch.no_grad():
                    mode = int(torch.argmax(model(torch.from_numpy(values))).item())
                if gate is not None:
                    to_stop = next(
                        (i + 1 for i, scheduled in enumerate(pits[lap:]) if scheduled),
                        len(pits) - lap,
                    )
                    mode = gate.choose(mode, before, last_status, previous, to_stop, bool(pit))
            else:
                raise ValueError("Unknown controller")
            modes[mode] += 1
            status_modes[status_index(last_status)][mode] += 1
            _, reward, done, truncated, info = env.step(pit * 3 + mode)
            if gate is not None:
                field_laps = (
                    completed_field_laps(
                        race,
                        lap + 1,
                        start_offset + inner._cumulative_time_s,
                        str(driver),
                    )
                    if start_offset is not None
                    else {}
                )
                relative = {
                    driver: float(info["sim_lap_time_s"]) - time
                    for driver, time in field_laps.items()
                }
                gate.observe(
                    mode=mode,
                    relative_laps_s=relative,
                    status=inner._last_track_status,
                    pit=bool(pit),
                    deployed_mj=info["synthetic_deployment_mj"],
                    balanced_request_mj=profile.requests_mj[1],
                    **({"lap_number": lap + 1} if isinstance(gate, RaceBatteryGate) else {}),
                )
            previous = PriorEnergyObservation(before, mode, info["synthetic_recovery_mj"])
            total += info["sim_lap_time_s"]
            reward_sum += reward
            recovery += info["synthetic_recovery_mj"]
            deployment += info["synthetic_deployment_mj"]
            if done or truncated:
                break
        records.append(
            {
                "year": event[0],
                "round": event[1],
                "session": str(race.session.iloc[0]),
                "driver": str(driver),
                "seed": config.seed + index,
                "time_s": total,
                "position": info["position"],
                "stops": info["stops"],
                "reward": reward_sum,
                "compound_compliant": info["compound_compliant"],
                "energy_modes": modes,
                "modes_by_previous_status": status_modes,
                "synthetic_recovery_mj": recovery,
                "synthetic_deployment_mj": deployment,
                "exploratory_pushes": gate.probes if gate is not None else 0,
                "risk_spent_s": gate.risk_spent_s if isinstance(gate, BoundedBatteryGate) else 0.0,
                "terminal_pushes": gate.terminal_pushes
                if isinstance(gate, BoundedBatteryGate)
                else 0,
                "monitoring_stops": gate.monitoring_stops
                if isinstance(gate, BoundedBatteryGate)
                else 0,
            }
        )
        planner.value.cache_clear()
        inner.close()
    return {
        "episodes": records,
        "mean_time_s": float(np.mean([x["time_s"] for x in records])),
        "mean_position": float(np.mean([x["position"] for x in records])),
    }


def main() -> None:
    """Train and score a synthetic controller with no future flag information."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = TrainingConfig.load(args.config)
    data, provenance = load_dataset(config)
    manifest = verify_world(args.world, provenance, config)
    excluded = set(map(tuple, manifest["excluded_weekends"]))
    sprint_manifest_data = sprint_manifest(Path("data/sprint_lake"))
    actual = {
        (int(key.split("/")[0]), int(key.split("/")[1])) for key in sprint_manifest_data["sessions"]
    }
    if excluded != actual:
        raise ValueError("Sprint exclusion list changed")
    splits = split_events(data, config)
    for name, frame in splits.items():
        keep = [
            (int(y), int(r)) not in excluded
            for y, r in zip(frame.year, frame.round_number, strict=True)
        ]
        splits[name] = frame.loc[keep].copy()
    if split_manifest(splits) != json.loads((args.world / "splits.json").read_text()):
        raise ValueError("Training splits differ from gated world")
    calibration = json.loads((args.world / "calibration.json").read_text())
    if calibration["practice_pace_model"] is not None:
        raise ValueError("Expected the gated qualifying and prior-race pace model")
    pace = pd.read_parquet("data/pre_event_pace/pace.parquet")
    development = development_races(splits)
    pace_history = pd.concat([splits["finetune"], development], ignore_index=True)
    pace_options = {
        "history": pace_history,
        "form_model": calibration["prior_race_pace_model"],
    }
    slope = calibration["qualifying_to_race_pace_slope"]
    training_source = splits["finetune"][splits["finetune"].year.eq(2026)]
    training = attach_pace(training_source, pace, slope, **pace_options)
    validation = attach_pace(development, pace, slope, **pace_options)
    transitions = fit_status_transitions(training_source)
    profile = profile_from_record(calibration)
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit_model = json.loads((args.world / "pit_model.json").read_text())
    prior_summary = json.loads((args.previous / "training_summary.json").read_text())
    if file_sha256(args.previous / "best.pt") != prior_summary["checkpoint_sha256"]:
        raise ValueError("Previous battery checkpoint checksum mismatch")
    if prior_summary["world_gate_sha256"] != manifest["gate_sha256"]:
        raise ValueError("Previous checkpoint was trained with a different gate")
    previous = EnergyController()
    previous.load_state_dict(
        torch.load(args.previous / "best.pt", map_location="cpu", weights_only=True)
    )
    previous.eval()
    x, costs, training_meta = examples(training, tire, sc, rates, profile, pit_model, transitions)
    LOGGER.info("Generated %d training examples, metadata %s", len(x), training_meta)
    loader = DataLoader(
        TensorDataset(x, costs),
        batch_size=2048,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = RobustEnergyController()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    validation_profiles = {
        "nominal": profile,
        "low_recovery_high_tyre": replace(
            profile,
            recovery_mj=profile.recovery_mj / 2,
            excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3,
        ),
        "high_recovery_high_tyre": replace(
            profile,
            recovery_mj=profile.recovery_mj * 1.5,
            excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3,
        ),
        "zero_pace": replace(profile, pace_s_per_mj=0.0),
    }
    val_baselines = {
        name: evaluate(
            None,
            "balanced",
            validation,
            tire,
            sc,
            config,
            setting,
            rates,
            pit_model,
            sprint=False,
            max_per_event=3,
        )
        for name, setting in validation_profiles.items()
    }
    best = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch, values in loader:
            labels = torch.softmax(-(values - values.min(dim=1, keepdim=True).values) / 0.03, dim=1)
            loss = -(labels * torch.log_softmax(model(batch), dim=1)).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            deltas = {}
            for name, setting in validation_profiles.items():
                result = evaluate(
                    model,
                    "robust",
                    validation,
                    tire,
                    sc,
                    config,
                    setting,
                    rates,
                    pit_model,
                    sprint=False,
                    max_per_event=3,
                )
                deltas[name] = event_weighted_delta(result, val_baselines[name])
            score = float(np.mean(list(deltas.values())) + 0.5 * max(0.0, max(deltas.values())))
            history.append(
                {"epoch": epoch, "train_loss": loss_sum / len(x), "deltas": deltas, "score": score}
            )
            LOGGER.info("Epoch %d validation score %.4f deltas %s", epoch, score, deltas)
            if score < best:
                best = score
                torch.save(model.state_dict(), args.output / "best.pt")
            write_json(args.output / "validation_history.json", history)
    model.load_state_dict(
        torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    summary = {
        "synthetic": True,
        "seed": args.seed,
        "examples": len(x),
        "training": training_meta,
        "status_transitions": transitions.tolist(),
        "validation_history": history,
        "world_gate_sha256": manifest["gate_sha256"],
        "world_code_sha256": manifest["code_sha256"],
        "policy_code_sha256": code_fingerprint(),
        "checkpoint_sha256": file_sha256(args.output / "best.pt"),
        "previous_checkpoint_sha256": prior_summary["checkpoint_sha256"],
    }
    write_json(args.output / "training_summary.json", summary)
    if args.validation_only:
        return
    # These sprint results were inspected in the earlier experiment.
    sprints = attach_pace(
        load_sprints(Path("data/sprint_lake"), sprint_manifest_data), pace, slope, **pace_options
    )
    scenarios = {
        "nominal": (profile, rates),
        "low_recovery": (replace(profile, recovery_mj=profile.recovery_mj / 2), rates),
        "high_recovery": (replace(profile, recovery_mj=profile.recovery_mj * 1.5), rates),
        "intermediate_recovery": (replace(profile, recovery_mj=1.6), rates),
        "intermediate_recovery_high_tyre": (
            replace(
                profile, recovery_mj=3.2, excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 2
            ),
            rates,
        ),
        "high_energy_tyre_effect": (
            replace(profile, excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3),
            rates,
        ),
        "zero_energy_pace_effect": (replace(profile, pace_s_per_mj=0.0), rates),
        "half_energy_pace_effect": (
            replace(profile, pace_s_per_mj=profile.pace_s_per_mj / 2),
            rates,
        ),
        "low_tyre_trends": (
            profile,
            tuple(
                max(0.0, calibration["tyre_trends"]["compounds"][str(i)]["event_q25_s_per_lap"])
                for i in range(3)
            ),
        ),
        "high_tyre_trends": (
            profile,
            tuple(
                max(0.0, calibration["tyre_trends"]["compounds"][str(i)]["event_q75_s_per_lap"])
                for i in range(3)
            ),
        ),
    }
    outcomes = {}
    for name, (assumed, tyre_rates) in scenarios.items():
        candidate = evaluate(
            model, "robust", sprints, tire, sc, config, assumed, tyre_rates, pit_model, sprint=True
        )
        baseline = evaluate(
            None, "balanced", sprints, tire, sc, config, assumed, tyre_rates, pit_model, sprint=True
        )
        old = evaluate(
            previous,
            "previous",
            sprints,
            tire,
            sc,
            config,
            assumed,
            tyre_rates,
            pit_model,
            sprint=True,
        )
        outcomes[name] = {
            "profile": asdict(assumed),
            "tyre_rates": tyre_rates,
            "candidate": candidate,
            "baseline": baseline,
            "previous": old,
            "delta_vs_balanced_s": event_weighted_delta(candidate, baseline),
            "delta_vs_previous_s": event_weighted_delta(candidate, old),
        }
        LOGGER.info(
            "Sprint %s: balanced %.4f, previous %.4f",
            name,
            outcomes[name]["delta_vs_balanced_s"],
            outcomes[name]["delta_vs_previous_s"],
        )
    write_json(
        args.output / "report.json",
        {
            **summary,
            "promoted": False,
            "sprint_results_previously_inspected": True,
            "sprint_manifest_sha256": file_sha256(Path("data/sprint_lake/manifest.json")),
            "scenarios": outcomes,
        },
    )


if __name__ == "__main__":
    main()
