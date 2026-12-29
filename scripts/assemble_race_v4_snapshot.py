"""Assemble a self-contained race-v4 experiment snapshot with full-season 2026 data.

The energy pipeline reads its supporting inputs from fixed ``data/...`` paths, and the
race-v3 evidence must keep verifying against the frozen local copies. This script
therefore builds a separate directory, intended for submission to the training host,
in which the standard paths hold the full-season inputs. Every input is checked
against its manifest and against the chronological split in the v4 configuration
before anything is written, so a mismatched or incomplete bundle is never produced.

Run ``python -m scripts.assemble_race_v4_snapshot --output <new directory>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from ml.pipelines.config import TrainingConfig
from services.ingestion.acquire import file_sha256, write_json

CODE_ROOTS = ("ml", "services", "scripts", "configs")
CODE_FILES = ("pyproject.toml", "uv.lock", "README.md")
UNCHANGED_DATA = (
    "gold_2022_2025.parquet",
    "sprint_lake",
    "holdout_2023_sprints",
    "holdout_2023_pace",
    "holdout_2023_results",
    "holdout_2024_sprints",
    "holdout_2025_sprints",
)


def round_set(keys: list[str] | set[str]) -> set[int]:
    """Return 2026 round numbers from ``2026/RR/S`` manifest keys."""
    return {int(key.split("/")[1]) for key in keys if key.startswith("2026/")}


def verify_parquet_manifest(root: Path, name: str) -> pd.DataFrame:
    """Read a Parquet output only if it matches the checksum its manifest recorded."""
    manifest = json.loads((root / "manifest.json").read_text())
    if file_sha256(root / name) != manifest["sha256"]:
        raise ValueError(f"Checksum mismatch: {root / name}")
    return pd.read_parquet(root / name)


def planned_rounds(
    config: TrainingConfig, lake: dict[str, Any], sprints: set[int]
) -> dict[str, list[int]]:
    """Apply the configured chronological boundaries to complete, non-sprint 2026 races."""
    complete = {
        int(value["round_number"])
        for key, value in lake.items()
        if key.startswith("2026/") and value.get("status") == "complete"
    }
    races = sorted(complete - sprints)
    validation = config.finetune_validation_start[1]
    return {
        "all": sorted(complete),
        "training": [r for r in races if r < validation],
        "development": [r for r in races if r >= validation],
    }


def check_inputs(args: argparse.Namespace, config: TrainingConfig) -> dict[str, Any]:
    """Fail closed unless every staged input matches the v4 split exactly."""
    lake = json.loads((args.lake / "manifest.json").read_text())["sessions"]
    for key, value in lake.items():
        gold = Path(value["files"]["gold"]["path"])
        if (
            value.get("status") != "complete"
            or file_sha256(gold) != value["files"]["gold"]["sha256"]
        ):
            raise ValueError(f"Incomplete or modified lake partition: {key}")
    sprints = round_set(json.loads(Path("data/sprint_lake/manifest.json").read_text())["sessions"])
    rounds = planned_rounds(config, lake, sprints)
    pace = verify_parquet_manifest(args.pace, "pace.parquet")
    if set(pace[pace.session.eq("R")].round_number) != set(rounds["all"]):
        raise ValueError("Pre-event pace must cover every completed 2026 race")
    results = verify_parquet_manifest(args.inputs / "development_results", "results.parquet")
    if sorted(set(results.round_number)) != rounds["development"]:
        raise ValueError("Official results must cover exactly the development races")
    winners = results[results.position.eq(1)].set_index("round_number").number_of_laps
    for rnd in rounds["development"]:
        if int(winners[rnd]) != int(lake[f"2026/{rnd:02d}/R"]["total_laps"]):
            raise ValueError(f"Lake distance differs from official classification in round {rnd}")
    opportunities = verify_parquet_manifest(
        args.inputs / "energy_public", "training_lap_opportunities.parquet"
    )
    if sorted(set(opportunities.round_number)) != rounds["training"]:
        raise ValueError("Energy opportunities must cover exactly the training races")
    pit = json.loads((args.inputs / "pit_training" / "pit_sessions.json").read_text())["sessions"]
    if sorted(int(s["round_number"]) for s in pit) != rounds["training"]:
        raise ValueError("Pit-time cache must cover exactly the training races")
    for row in json.loads((args.inputs / "pit_training" / "manifest.json").read_text())["sources"]:
        if file_sha256(args.inputs / "pit_training" / "openf1_raw" / row["file"]) != row["sha256"]:
            raise ValueError(f"Pit-time source checksum mismatch: {row['file']}")
    return rounds


def copy_code(output: Path) -> list[str]:
    """Copy tracked and non-ignored source files, as they are in the working tree."""
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", *CODE_ROOTS, *CODE_FILES],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    copied = []
    for name in sorted(set(listed)):
        source = Path(name)
        if source.is_file() and "__pycache__" not in source.parts:
            (output / source).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, output / source)
            copied.append(PurePosixPath(source).as_posix())
    return copied


def copy_lake(lake: Path, target: Path) -> None:
    """Copy partitions and rewrite manifest paths relative to the snapshot root."""
    for layer in ("bronze", "silver", "gold"):
        shutil.copytree(lake / layer, target / layer)
    manifest = json.loads((lake / "manifest.json").read_text())
    for value in manifest["sessions"].values():
        for item in value["files"].values():
            relative = Path(item["path"]).resolve().relative_to(lake.resolve())
            item["path"] = (PurePosixPath("data/lake") / relative.as_posix()).as_posix()
    write_json(target / "manifest.json", manifest)


def fingerprint(root: Path) -> str:
    """Reproduce ``code_fingerprint`` as computed on the POSIX training host."""
    digest = hashlib.sha256()
    for top in ("ml", "services"):
        paths = sorted((root / top).rglob("*.py"), key=lambda p: p.relative_to(root).parts)
        for path in paths:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    """Validate the staged inputs, then write the snapshot and its manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/training.energy-v4.json"))
    parser.add_argument("--lake", type=Path, default=Path("data/lake_2026_full_v5"))
    parser.add_argument("--pace", type=Path, default=Path("data/pre_event_pace_2026_full"))
    parser.add_argument("--inputs", type=Path, default=Path("data/race_v4_inputs"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory")
    config = TrainingConfig.load(args.config)
    rounds = check_inputs(args, config)
    args.output.mkdir(parents=True)
    code = copy_code(args.output)
    data = args.output / "data"
    copy_lake(args.lake, data / "lake")
    shutil.copytree(args.pace, data / "pre_event_pace")
    for name in ("development_results", "energy_public", "pit_training"):
        shutil.copytree(args.inputs / name, data / name)
    for name in UNCHANGED_DATA:
        source = Path("data") / name
        if source.is_dir():
            shutil.copytree(source, data / name)
        else:
            shutil.copyfile(source, data / name)
    files = {
        path.relative_to(args.output).as_posix(): file_sha256(path)
        for path in sorted(data.rglob("*"))
        if path.is_file()
    }
    write_json(
        args.output / "SNAPSHOT.json",
        {
            "experiment": "race-v4",
            "config": args.config.as_posix(),
            "rounds_2026": rounds,
            "code_sha256": fingerprint(args.output),
            "code_files": len(code),
            "data_files": files,
            "note": "Full-season 2026 inputs; Qatar and Abu Dhabi become development races.",
        },
    )
    print(f"Snapshot written to {args.output}: {rounds}")


if __name__ == "__main__":
    main()
