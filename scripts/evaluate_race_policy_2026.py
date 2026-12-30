"""Evaluate frozen race-v3 checkpoints on 2026 Grand Prix rounds acquired after the snapshot.

The race-v3 world, checkpoints and gate options are loaded unchanged. The gated world
is verified against its original frozen inputs (``data/lake``), and the executable
policy source is verified against the archived training snapshot. Only then are the
newly acquired target rounds read from a separate, full-season lake. Those rounds were
not available when the checkpoints were trained or selected.

Energy effects remain synthetic assumptions: the public timing feed does not measure
battery charge or recovery, so this is a retrospective simulator comparison against
balanced deployment, not a measured battery outcome.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from ml.pipelines.config import TrainingConfig
from ml.pipelines.data import load_dataset
from ml.pipelines.energy_fresh_data import attach_pace
from ml.pipelines.energy_fresh_policy import profile_from_record, verify_world
from ml.pipelines.energy_refinement import event_weighted_delta
from ml.pipelines.energy_robust_policy import RobustEnergyController, evaluate
from ml.pipelines.world_models import BoosterPredictor
from services.ingestion.acquire import file_sha256, write_json
from services.simulator.energy_profile_env import EnergyProfile

FROZEN_CONFIG = Path("configs/training.energy.json")
SOURCE_ROOTS = ("ml", "services")
# The Race Center UI changed after the training snapshot was frozen, and the OpenF1
# fetcher gained the cool-down-lap fix used to build the full-season lake. Neither is
# imported here (checked at runtime); all policy, simulator and world-model code must
# still match the gated snapshot byte for byte.
NOT_EXECUTED_PREFIXES = ("services/frontend/", "services/ingestion/openf1_archive.py")
NOT_EXECUTED_MODULES = ("services.frontend", "services.ingestion.openf1_archive")


def snapshot_fingerprint(snapshot: Path) -> tuple[str, dict[str, bytes]]:
    """Recompute ``code_fingerprint`` from an archived source tree.

    Args:
        snapshot: The ``tar.gz`` source archive submitted with the training jobs.

    Returns:
        The digest, computed exactly as on the Linux training host, and file contents.
    """
    files: dict[str, bytes] = {}
    with tarfile.open(snapshot) as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if member.isfile() and member.name.endswith(".py") and parts[0] in SOURCE_ROOTS:
                handle = archive.extractfile(member)
                if handle is None:
                    raise ValueError(f"Unreadable snapshot member {member.name}")
                files[member.name] = handle.read()
    digest = hashlib.sha256()
    for root in SOURCE_ROOTS:
        for name in sorted(
            (n for n in files if n.startswith(root + "/")), key=lambda n: PurePosixPath(n).parts
        ):
            digest.update(name.encode())
            digest.update(files[name])
    return digest.hexdigest(), files


def verify_source(snapshot: Path, world: dict[str, Any]) -> list[str]:
    """Fail closed unless executed code equals the gated snapshot; return allowed differences."""
    digest, files = snapshot_fingerprint(snapshot)
    if digest != world["code_sha256"]:
        raise ValueError("Source snapshot does not reproduce the gated world fingerprint")
    local = {
        path.as_posix()
        for root in SOURCE_ROOTS
        for path in Path(root).rglob("*.py")
        if "__pycache__" not in path.parts
    }
    differences = sorted(
        name
        for name in local | set(files)
        if name not in files or name not in local or Path(name).read_bytes() != files[name]
    )
    executable = [name for name in differences if not name.startswith(NOT_EXECUTED_PREFIXES)]
    if executable:
        raise ValueError(f"Executable source differs from the gated snapshot: {executable}")
    return differences


def load_checkpoint(run: Path, expected_gate: str | None) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a checkpoint after checking its recorded digest and gate version."""
    summary = json.loads((run / "training_summary.json").read_text())
    if file_sha256(run / "best.pt") != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch in {run}")
    if expected_gate is not None and summary.get("policy_gate_version") != expected_gate:
        raise ValueError(f"{run} is not a {expected_gate} checkpoint")
    model = RobustEnergyController()
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, summary


def classified_distances(root: Path, rounds: list[int]) -> dict[int, int]:
    """Return each target race's official winner distance from checksummed results."""
    manifest = json.loads((root / "manifest.json").read_text())
    if file_sha256(root / "results.parquet") != manifest["sha256"]:
        raise ValueError("Official classification checksum mismatch")
    results = pd.read_parquet(root / "results.parquet")
    winners = results[
        results.year.eq(2026) & results.round_number.isin(rounds) & results.position.eq(1)
    ]
    if sorted(winners.round_number.astype(int)) != sorted(rounds):
        raise ValueError("Official classification does not cover every target round")
    return {
        int(r): int(n) for r, n in zip(winners.round_number, winners.number_of_laps, strict=True)
    }


def load_targets(
    lake: Path,
    pace_root: Path,
    rounds: list[int],
    calibration: dict[str, Any],
    distances: dict[int, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read verified full-season partitions and attach pre-race information only."""
    config = TrainingConfig.load(FROZEN_CONFIG).model_copy(update={"lake_root": lake})
    data, provenance = load_dataset(config)
    manifest = json.loads((pace_root / "manifest.json").read_text())
    if file_sha256(pace_root / "pace.parquet") != manifest["sha256"]:
        raise ValueError("Full-season pre-event pace checksum mismatch")
    targets = data[data.year.eq(2026) & data.round_number.isin(rounds) & data.session.eq("R")]
    found = sorted(int(r) for r in targets.round_number.unique())
    if found != sorted(rounds):
        raise ValueError(f"Expected target rounds {rounds}; lake contains {found}")
    observed = {int(r): int(g.lap_number.max()) for r, g in targets.groupby("round_number")}
    if observed != distances:
        raise ValueError(f"Lake race distances {observed} differ from classification {distances}")
    # Prior-race form only reads rounds strictly before each target, so the full table is causal.
    targets = attach_pace(
        targets,
        pd.read_parquet(pace_root / "pace.parquet"),
        calibration["qualifying_to_race_pace_slope"],
        history=data,
        form_model=calibration["prior_race_pace_model"],
    )
    lake_manifest = json.loads((lake / "manifest.json").read_text())["sessions"]
    sessions = {f"2026/{r:02d}/R": lake_manifest[f"2026/{r:02d}/R"] for r in rounds}
    return targets, {
        "lake_manifest_sha256": file_sha256(lake / "manifest.json"),
        "pace_manifest_sha256": file_sha256(pace_root / "manifest.json"),
        "target_sessions": {
            key: {
                k: value[k]
                for k in (
                    "session_key",
                    "total_laps",
                    "session_origin_utc",
                    "circuit_reference_round",
                )
            }
            | {"gold_sha256": value["files"]["gold"]["sha256"]}
            for key, value in sessions.items()
        },
        "full_dataset_sources": len(provenance["sources"]),
    }


def scenarios(profile: EnergyProfile) -> dict[str, EnergyProfile]:
    """Use the same assumption grid as the race-v3 held-out report."""
    high = profile.recovery_mj * 1.5
    return {
        "nominal": profile,
        "low_recovery": replace(profile, recovery_mj=profile.recovery_mj / 2),
        "high_recovery": replace(profile, recovery_mj=high),
        "zero_pace": replace(profile, pace_s_per_mj=0.0),
        "high_recovery_zero_pace": replace(profile, recovery_mj=high, pace_s_per_mj=0.0),
        "high_recovery_high_tyre": replace(
            profile, recovery_mj=high, excess_tyre_s_per_mj=profile.excess_tyre_s_per_mj * 3
        ),
        "intermediate_recovery": replace(profile, recovery_mj=3.2),
        "half_pace": replace(profile, pace_s_per_mj=profile.pace_s_per_mj / 2),
    }


def per_event(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Summarize paired deltas and controller activity for each target round."""
    rows: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for left, right in zip(candidate["episodes"], baseline["episodes"], strict=True):
        rows.setdefault(int(left["round"]), []).append((left, right))
    return {
        str(rnd): {
            "drivers": len(pairs),
            "mean_delta_s": float(np.mean([a["time_s"] - b["time_s"] for a, b in pairs])),
            "min_delta_s": float(np.min([a["time_s"] - b["time_s"] for a, b in pairs])),
            "max_delta_s": float(np.max([a["time_s"] - b["time_s"] for a, b in pairs])),
            "exploratory_pushes": int(sum(a["exploratory_pushes"] for a, _ in pairs)),
            "mean_stops": float(np.mean([a["stops"] for a, _ in pairs])),
        }
        for rnd, pairs in sorted(rows.items())
    }


def main() -> None:
    """Verify every frozen input, then score the post-snapshot rounds once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=Path("runs/race-policy-world-v3"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--previous", type=Path, default=None)
    parser.add_argument(
        "--source-snapshot", type=Path, default=Path("runs/race-policy-v3-source-20261205.tar.gz")
    )
    parser.add_argument("--lake", type=Path, default=Path("data/lake_2026_full"))
    parser.add_argument("--pace", type=Path, default=Path("data/pre_event_pace_2026_full"))
    parser.add_argument(
        "--classification", type=Path, default=Path("data/race_v4_inputs/development_results")
    )
    parser.add_argument("--rounds", default="22,23")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    torch.set_num_threads(4)
    config = TrainingConfig.load(FROZEN_CONFIG)
    _, frozen_provenance = load_dataset(config)
    world = verify_world(args.world, frozen_provenance, config)
    source_differences = verify_source(args.source_snapshot, world)
    calibration = json.loads((args.world / "calibration.json").read_text())
    rounds = [int(x) for x in args.rounds.split(",")]
    excluded = {(int(y), int(r)) for y, r in world["excluded_weekends"]}
    trained_through = max(
        int(key.split("/")[1])
        for key in json.loads(Path("data/lake/manifest.json").read_text())["sessions"]
    )
    if any(rnd <= trained_through or (2026, rnd) in excluded for rnd in rounds):
        raise ValueError("Target rounds must be newer than every round in the frozen lake")
    models = {run.name: load_checkpoint(run, "race-v3") for run in args.runs}
    if len({s["world_gate_sha256"] for _, s in models.values()} | {world["gate_sha256"]}) != 1:
        raise ValueError("Checkpoints were not trained against this gated world")
    previous = load_checkpoint(args.previous, None) if args.previous else None
    distances = classified_distances(args.classification, rounds)
    targets, target_provenance = load_targets(args.lake, args.pace, rounds, calibration, distances)
    tire = BoosterPredictor(lgb.Booster(model_file=str(args.world / "tire/finetune/model.txt")))
    sc = BoosterPredictor(lgb.Booster(model_file=str(args.world / "sc/finetune/model.txt")))
    pit_model = json.loads((args.world / "pit_model.json").read_text())
    rates = tuple(calibration["tyre_rates_s_per_lap"])
    profile = profile_from_record(calibration)
    args.output.mkdir(parents=True)
    results: dict[str, Any] = {}
    for name, setting in scenarios(profile).items():
        baseline = evaluate(
            None, "balanced", targets, tire, sc, config, setting, rates, pit_model, sprint=False
        )
        entry: dict[str, Any] = {
            "profile": asdict(setting),
            "baseline_episodes": baseline["episodes"],
            "candidates": {},
        }
        controllers = [
            (run, "race_bounded", model, summary) for run, (model, summary) in models.items()
        ]
        if previous is not None:
            controllers.append(("previous", "bounded", previous[0], previous[1]))
        for label, kind, model, summary in controllers:
            candidate = evaluate(
                model,
                kind,
                targets,
                tire,
                sc,
                config,
                setting,
                rates,
                pit_model,
                sprint=False,
                gate_options=summary["gate_options"],
            )
            entry["candidates"][label] = {
                "kind": kind,
                "event_weighted_delta_s": event_weighted_delta(candidate, baseline),
                "per_event": per_event(candidate, baseline),
                "episodes": candidate["episodes"],
            }
            print(
                name,
                label,
                round(entry["candidates"][label]["event_weighted_delta_s"], 4),
                flush=True,
            )
        seeds = [entry["candidates"][run.name]["event_weighted_delta_s"] for run in args.runs]
        entry["race_v3_seed_mean_delta_s"] = float(np.mean(seeds))
        results[name] = entry
    loaded = [name for name in sys.modules if name.startswith(NOT_EXECUTED_MODULES)]
    if loaded:
        raise RuntimeError(f"Modules exempted from the source check were imported: {loaded}")
    write_json(
        args.output / "report.json",
        {
            "synthetic": True,
            "promoted": False,
            "policy_gate_version": "race-v3",
            "comparison": "frozen race-v3 vs balanced deployment on post-snapshot 2026 GPs",
            "target_rounds": rounds,
            "target_rounds_used_for_training_or_selection": False,
            "frozen_lake_last_round": trained_through,
            "classified_distances": distances,
            "classification_manifest_sha256": file_sha256(args.classification / "manifest.json"),
            "world_gate_sha256": world["gate_sha256"],
            "world_code_sha256": world["code_sha256"],
            "source_differences_not_executed": source_differences,
            "checkpoints": {
                run: summary["checkpoint_sha256"] for run, (_, summary) in models.items()
            },
            "previous_checkpoint_sha256": previous[1]["checkpoint_sha256"] if previous else None,
            "evaluation_script_sha256": file_sha256(Path(__file__)),
            **target_provenance,
            "limitations": [
                "Energy charge, recovery and pace effects are assumptions, not measured telemetry.",
                "Opponents replay recorded laps and do not respond to the controller.",
                "Two events; drivers within one race are not independent samples.",
            ],
            "scenarios": results,
        },
    )


if __name__ == "__main__":
    main()
