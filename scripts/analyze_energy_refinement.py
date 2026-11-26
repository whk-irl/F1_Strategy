"""Summarize matched multi-seed synthetic energy-policy evaluations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Compare each candidate with its baseline using matched episode keys."""
    results: dict[str, Any] = {}
    keys = ("year", "round", "driver", "seed")
    for name, scenario in report["scenarios"].items():
        candidates = scenario["candidate"]["episodes"]
        baselines = scenario["baseline"]["episodes"]
        baseline_by_key = {tuple(row[k] for k in keys): row for row in baselines}
        candidate_keys = [tuple(row[k] for k in keys) for row in candidates]
        if (
            not candidates
            or len(baseline_by_key) != len(baselines)
            or len(set(candidate_keys)) != len(candidates)
            or set(candidate_keys) != set(baseline_by_key)
        ):
            raise ValueError(f"Invalid episode pairing for {name}")
        pairs = [(row, baseline_by_key[tuple(row[k] for k in keys)]) for row in candidates]
        groups: dict[tuple[int, int], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(
            list
        )
        for left, right in pairs:
            groups[(left["year"], left["round"])].append((left, right))
        events = []
        for (year, rnd), rows in sorted(groups.items()):
            events.append(
                {
                    "year": year,
                    "round": rnd,
                    "episodes": len(rows),
                    "time_delta_s": mean([a["time_s"] - b["time_s"] for a, b in rows]),
                    "candidate_position": mean([a["position"] for a, b in rows]),
                    "baseline_position": mean([b["position"] for a, b in rows]),
                    "candidate_stops": mean([a["stops"] for a, b in rows]),
                    "baseline_stops": mean([b["stops"] for a, b in rows]),
                    "faster": sum(a["time_s"] < b["time_s"] - 1e-7 for a, b in rows),
                    "slower": sum(a["time_s"] > b["time_s"] + 1e-7 for a, b in rows),
                    "modes": [sum(a["energy_modes"][i] for a, b in rows) for i in range(3)],
                }
            )
        results[name] = {
            "episodes": len(pairs),
            "events": len(events),
            "event_weighted_delta_s": mean([row["time_delta_s"] for row in events]),
            "episode_weighted_delta_s": mean([a["time_s"] - b["time_s"] for a, b in pairs]),
            "candidate_position": mean([a["position"] for a, b in pairs]),
            "baseline_position": mean([b["position"] for a, b in pairs]),
            "candidate_stops": mean([a["stops"] for a, b in pairs]),
            "baseline_stops": mean([b["stops"] for a, b in pairs]),
            "candidate_compliance": mean([a["compound_compliant"] for a, b in pairs]),
            "baseline_compliance": mean([b["compound_compliant"] for a, b in pairs]),
            "faster": sum(a["time_s"] < b["time_s"] - 1e-7 for a, b in pairs),
            "slower": sum(a["time_s"] > b["time_s"] + 1e-7 for a, b in pairs),
            "modes": [sum(a["energy_modes"][i] for a, b in pairs) for i in range(3)],
            "by_event": events,
        }
    return results


def main() -> None:
    """Read each completed run and write an auditable JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds: dict[str, Any] = {}
    reference_baselines: dict[str, list[tuple[Any, ...]]] | None = None
    for path in args.runs:
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        seed = str(report["seed"])
        if seed in seeds:
            raise ValueError(f"Duplicate training seed: {seed}")
        fields = ("year", "round", "driver", "seed", "time_s", "position", "stops")
        baselines = {
            name: sorted(
                tuple(row[field] for field in fields) for row in scenario["baseline"]["episodes"]
            )
            for name, scenario in report["scenarios"].items()
        }
        if reference_baselines is None:
            reference_baselines = baselines
        elif baselines != reference_baselines:
            raise ValueError("Seeds were not compared against identical baseline episodes")
        seeds[seed] = {
            "best_validation": min(
                report["validation_history"], key=lambda row: row["validation_delta_s"]
            ),
            "scenarios": summarize(report),
        }
    common = set.intersection(*(set(item["scenarios"]) for item in seeds.values()))
    aggregate = {
        name: {
            "mean_event_weighted_delta_s": mean(
                [item["scenarios"][name]["event_weighted_delta_s"] for item in seeds.values()]
            ),
            "seed_deltas_s": {
                seed: item["scenarios"][name]["event_weighted_delta_s"]
                for seed, item in seeds.items()
            },
        }
        for name in sorted(common)
    }
    result = {
        "synthetic": True,
        "test_previously_inspected": True,
        "seeds": seeds,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
