"""Summarize paired, multi-seed results for the reserved sprint sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.analyze_energy_refinement import summarize


def main() -> None:
    """Verify matched episodes and record per-seed and event-weighted results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds: dict[str, Any] = {}
    reference: dict[str, list[tuple[Any, ...]]] | None = None
    for path in args.runs:
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        seed = str(report["seed"])
        if seed in seeds:
            raise ValueError(f"Duplicate seed {seed}")
        fields = ("year", "round", "session", "driver", "seed", "time_s", "position", "stops")
        baselines = {
            name: sorted(
                tuple(row[field] for field in fields) for row in item["baseline"]["episodes"]
            )
            for name, item in report["scenarios"].items()
        }
        if reference is None:
            reference = baselines
        elif reference != baselines:
            raise ValueError("Different baseline episodes across seeds")
        seeds[seed] = {
            "best_validation": min(
                report["validation_history"], key=lambda item: item["validation_delta_s"]
            ),
            "checkpoint_sha256": report["checkpoint_sha256"],
            "scenarios": summarize(report),
        }
    scenario_names = set(next(iter(seeds.values()))["scenarios"])
    if any(set(item["scenarios"]) != scenario_names for item in seeds.values()):
        raise ValueError("Different sensitivity scenarios across seeds")
    aggregate = {
        name: {
            "event_weighted_delta_s": mean(
                item["scenarios"][name]["event_weighted_delta_s"] for item in seeds.values()
            ),
            "seed_deltas_s": {
                seed: item["scenarios"][name]["event_weighted_delta_s"]
                for seed, item in seeds.items()
            },
        }
        for name in sorted(scenario_names)
    }
    result = {
        "synthetic": True,
        "test_outcomes_used_before_checkpoint_selection": False,
        "test_session_metadata_and_wet_scope_previously_inspected": True,
        "seeds": seeds,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
