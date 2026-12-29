"""Offline tests for the race-v3 post-snapshot evaluation and race-v4 snapshot tooling."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest
from ml.pipelines.config import TrainingConfig
from scripts.assemble_race_v4_snapshot import fingerprint, planned_rounds, round_set
from scripts.evaluate_race_policy_2026 import snapshot_fingerprint
from scripts.train_race_policy import recorded_holdout_manifests


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def _expected_digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for top in ("ml", "services"):
        for name in sorted(n for n in files if n.startswith(top + "/")):
            digest.update(name.encode())
            digest.update(files[name])
    return digest.hexdigest()


FILES = {
    "ml/a.py": b"A = 1\n",
    "ml/sub/b.py": b"B = 2\n",
    "services/c.py": b"C = 3\n",
    "scripts/ignored.py": b"not fingerprinted\n",
}


def test_snapshot_fingerprint_matches_posix_code_fingerprint(tmp_path):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for name, data in FILES.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            handle.addfile(info, io.BytesIO(data))
    digest, files = snapshot_fingerprint(archive)
    assert digest == _expected_digest(FILES)
    assert "scripts/ignored.py" not in files


def test_assembled_tree_fingerprint_uses_posix_names(tmp_path):
    _write_tree(tmp_path, FILES)
    assert fingerprint(tmp_path) == _expected_digest(FILES)


def test_planned_rounds_excludes_sprints_and_applies_boundary(tmp_path):
    config = TrainingConfig.model_validate(
        {
            "gold_path": "x.parquet",
            "lake_root": "lake",
            "output_dir": str(tmp_path),
            "pretrain_years": [2022],
            "finetune_years": [2026],
            "gate_years": [2024],
            "finetune_validation_start": [2026, 4],
            "test_start": [2026, 5],
        }
    )
    lake = {
        f"2026/{r:02d}/R": {"round_number": r, "status": "complete" if r != 6 else "failed"}
        for r in range(1, 7)
    }
    sprints = round_set(["2026/02/S", "2025/03/S"])
    assert sprints == {2}
    assert planned_rounds(config, lake, sprints) == {
        "all": [1, 2, 3, 4, 5],
        "training": [1, 3],
        "development": [4, 5],
    }


def test_recorded_holdouts_accept_either_path_separator():
    checksums = {"data/holdout_2025_sprints": "a", "data/holdout_2023_sprints": "b"}
    built_on_windows = {
        "additional_sprint_manifests": [
            {"path": "data\\holdout_2025_sprints", "sha256": "a"},
            {"path": "data\\holdout_2023_sprints", "sha256": "b"},
        ]
    }
    built_on_posix = {
        "additional_sprint_manifests": [
            {"path": path, "sha256": digest} for path, digest in checksums.items()
        ]
    }
    assert recorded_holdout_manifests(built_on_windows) == checksums
    assert recorded_holdout_manifests(built_on_posix) == checksums


def test_recorded_holdouts_reject_a_holdout_listed_twice():
    world = {
        "additional_sprint_manifests": [
            {"path": "data\\holdout_2025_sprints", "sha256": "a"},
            {"path": "data/holdout_2025_sprints", "sha256": "b"},
        ]
    }
    with pytest.raises(ValueError, match="listed twice"):
        recorded_holdout_manifests(world)
