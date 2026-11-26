"""Check paired scenarios and summarize robust battery-policy experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def paired(
    scenario: dict[str, Any], reference: str
) -> tuple[float, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Pair complete episodes and average driver differences within each event."""
    keys = ("year", "round", "session", "driver", "seed")
    candidates = scenario["candidate"]["episodes"]
    others = scenario[reference]["episodes"]
    lookup = {tuple(row[k] for k in keys): row for row in others}
    candidate_keys = [tuple(row[k] for k in keys) for row in candidates]
    if (
        not candidates
        or len(lookup) != len(others)
        or len(set(candidate_keys)) != len(candidates)
        or set(candidate_keys) != set(lookup)
    ):
        raise ValueError("Invalid matched episodes")
    pairs = [(row, lookup[tuple(row[k] for k in keys)]) for row in candidates]
    events = {(row["year"], row["round"], row["session"]) for row in candidates}
    means = [
        mean(
            a["time_s"] - b["time_s"]
            for a, b in pairs
            if (a["year"], a["round"], a["session"]) == event
        )
        for event in events
    ]
    return mean(means), pairs


def main() -> None:
    """Aggregate trained seeds with matching balanced and prior-policy baselines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds: dict[str, Any] = {}
    references = None
    for path in args.runs:
        report = json.loads((path / "report.json").read_text())
        seed = str(report["seed"])
        if seed in seeds:
            raise ValueError("Duplicate seed")
        identity = ("year", "round", "session", "driver", "seed", "time_s", "position", "stops")
        signature = {
            (name, kind): sorted(
                tuple(row[k] for k in identity) for row in scenario[kind]["episodes"]
            )
            for name, scenario in report["scenarios"].items()
            for kind in ("baseline", "previous")
        }
        if references is None:
            references = signature
        elif signature != references:
            raise ValueError("Reference episodes differ between training seeds")
        results = {}
        for name, scenario in report["scenarios"].items():
            balance_delta, pairs = paired(scenario, "baseline")
            prior_delta, _ = paired(scenario, "previous")
            if (
                abs(balance_delta - scenario["delta_vs_balanced_s"]) > 1e-6
                or abs(prior_delta - scenario["delta_vs_previous_s"]) > 1e-6
            ):
                raise ValueError("Reported episode delta does not match pairing")
            modes = [sum(a["energy_modes"][i] for a, _ in pairs) for i in range(3)]
            flag_modes = [
                [sum(a["modes_by_previous_status"][s][i] for a, _ in pairs) for i in range(3)]
                for s in range(3)
            ]
            results[name] = {
                "episodes": len(pairs),
                "event_weighted_delta_vs_balanced_s": balance_delta,
                "event_weighted_delta_vs_previous_s": prior_delta,
                "candidate_stops": mean(a["stops"] for a, _ in pairs),
                "baseline_stops": mean(b["stops"] for _, b in pairs),
                "candidate_position": mean(a["position"] for a, _ in pairs),
                "baseline_position": mean(b["position"] for _, b in pairs),
                "candidate_modes": modes,
                "modes_by_previous_status": flag_modes,
            }
        seeds[seed] = {
            "selected_validation": min(report["validation_history"], key=lambda x: x["score"]),
            "checkpoint_sha256": report["checkpoint_sha256"],
            "scenarios": results,
        }
    scenario_names = set(next(iter(seeds.values()))["scenarios"])
    if any(set(value["scenarios"]) != scenario_names for value in seeds.values()):
        raise ValueError("Scenario sets differ")
    aggregate = {
        name: {
            "mean_delta_vs_balanced_s": mean(
                s["scenarios"][name]["event_weighted_delta_vs_balanced_s"] for s in seeds.values()
            ),
            "mean_delta_vs_previous_s": mean(
                s["scenarios"][name]["event_weighted_delta_vs_previous_s"] for s in seeds.values()
            ),
            "seed_deltas_vs_balanced_s": {
                seed: s["scenarios"][name]["event_weighted_delta_vs_balanced_s"]
                for seed, s in seeds.items()
            },
        }
        for name in sorted(scenario_names)
    }
    result = {
        "synthetic": True,
        "sprint_results_previously_inspected": True,
        "seeds": seeds,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
