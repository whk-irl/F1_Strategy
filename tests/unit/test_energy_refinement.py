"""Pairing and provenance guards for the battery refinement experiment."""

import json

import pytest
from ml.pipelines.energy_refinement import event_weighted_delta, verify_previous_run
from services.ingestion.acquire import file_sha256


def test_validation_metric_weights_events_and_requires_matched_episodes():
    base = [
        {"year": 2026, "round": 1, "driver": "1", "seed": 42, "time_s": 100},
        {"year": 2026, "round": 1, "driver": "2", "seed": 43, "time_s": 100},
        {"year": 2026, "round": 2, "driver": "1", "seed": 44, "time_s": 100},
    ]
    candidate = [
        dict(row, time_s=row["time_s"] + delta) for row, delta in zip(base, [1, 1, -2], strict=True)
    ]
    assert event_weighted_delta({"episodes": candidate}, {"episodes": base}) == pytest.approx(-0.5)
    candidate[0]["driver"] = "3"
    with pytest.raises(ValueError, match="identities"):
        event_weighted_delta({"episodes": candidate}, {"episodes": base})


def test_validated_artifact_and_dataset_checks_fail_closed(tmp_path):
    def write(relative, content):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    gate = write(
        "gate.json", {"legacy_replay": {"passed": True}, "policy_environment": {"passed": True}}
    )
    validation = write("simulator_validation.json", {"passed": True})
    tire = write("tire/finetune/model.txt", "tire")
    sc = write("sc/finetune/model.txt", "sc")
    write("dataset.json", {"sources": [{"sha256": "abc"}]})
    write(
        "run.json",
        {
            "stages": {
                "world_models": {"files": {str(tire): file_sha256(tire), str(sc): file_sha256(sc)}},
                "gate": {
                    "files": {
                        str(gate): file_sha256(gate),
                        str(validation): file_sha256(validation),
                    }
                },
            }
        },
    )
    verify_previous_run(tmp_path, {"sources": [{"sha256": "abc"}]})
    with pytest.raises(ValueError, match="dataset"):
        verify_previous_run(tmp_path, {"sources": [{"sha256": "different"}]})
    tire.write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        verify_previous_run(tmp_path, {"sources": [{"sha256": "abc"}]})
