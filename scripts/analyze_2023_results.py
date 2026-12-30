"""Validate and summarize paired results on reserved sprint sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.analyze_robust_battery import paired


def main() -> None:
    """Compare matching episodes across seeds and aggregate by event."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds: dict[str, Any] = {}
    reference = None
    corrected = None
    for path in args.runs:
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        corrected_this_run = bool(report.get("classified_lengths_applied_before_first_evaluation"))
        if corrected is None:
            corrected = corrected_this_run
        elif corrected != corrected_this_run:
            raise ValueError("Cannot mix original and distance-corrected evaluations")
        if (
            report["test_episodes_used_for_checkpoint_selection"]
            or report["test_year"] != 2023
            or not corrected_this_run
        ):
            raise ValueError("Unexpected holdout provenance")
        seed = str(report["seed"])
        if seed in seeds:
            raise ValueError("Duplicate training seed")
        fields = ("year", "round", "session", "driver", "seed", "time_s", "position", "stops")
        signature = {
            name: sorted(
                tuple(row[field] for field in fields) for row in scenario["baseline"]["episodes"]
            )
            for name, scenario in report["scenarios"].items()
        }
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError("Baseline episodes differ between seeds")
        scenarios = {}
        for name, item in report["scenarios"].items():
            delta, pairs = paired(item, "baseline")
            if abs(delta - item["event_weighted_delta_s"]) > 1e-6:
                raise ValueError("Reported delta differs from the episode pairs")
            events = sorted({(a["year"], a["round"], a["session"]) for a, _ in pairs})
            by_event = []
            for event in events:
                event_pairs = [
                    (a, b) for a, b in pairs if (a["year"], a["round"], a["session"]) == event
                ]
                by_event.append(
                    {
                        "year": event[0],
                        "round": event[1],
                        "session": event[2],
                        "episodes": len(event_pairs),
                        "delta_s": mean(a["time_s"] - b["time_s"] for a, b in event_pairs),
                    }
                )
            scenarios[name] = {
                "episodes": len(pairs),
                "events": len(events),
                "event_weighted_delta_s": delta,
                "candidate_position": mean(a["position"] for a, _ in pairs),
                "baseline_position": mean(b["position"] for _, b in pairs),
                "candidate_stops": mean(a["stops"] for a, _ in pairs),
                "baseline_stops": mean(b["stops"] for _, b in pairs),
                "candidate_modes": [sum(a["energy_modes"][i] for a, _ in pairs) for i in range(3)],
                "exploratory_pushes": sum(a["exploratory_pushes"] for a, _ in pairs),
                "terminal_pushes": sum(a["terminal_pushes"] for a, _ in pairs),
                "monitoring_stops": sum(a["monitoring_stops"] for a, _ in pairs),
                "mean_risk_budget_spent_s": mean(a["risk_spent_s"] for a, _ in pairs),
                "faster": sum(a["time_s"] < b["time_s"] - 1e-7 for a, b in pairs),
                "slower": sum(a["time_s"] > b["time_s"] + 1e-7 for a, b in pairs),
                "by_event": by_event,
            }
        seeds[seed] = {
            "checkpoint_sha256": report["checkpoint_sha256"],
            "selected_validation": min(report["validation_history"], key=lambda x: x["score"]),
            "scenarios": scenarios,
        }
    names = set(next(iter(seeds.values()))["scenarios"])
    if any(set(value["scenarios"]) != names for value in seeds.values()):
        raise ValueError("Scenario sets differ across seeds")
    aggregate = {
        name: {
            "mean_delta_s": mean(
                s["scenarios"][name]["event_weighted_delta_s"] for s in seeds.values()
            ),
            "seed_deltas_s": {
                seed: s["scenarios"][name]["event_weighted_delta_s"] for seed, s in seeds.items()
            },
        }
        for name in sorted(names)
    }
    result = {
        "synthetic": True,
        "2023_races_2026_counterfactual": True,
        "sprint_episodes_used_for_checkpoint_selection": False,
        "calendar_search_included_race_outcomes": False,
        "classified_lengths_applied_before_first_evaluation": corrected,
        "race_results_consulted_after_checkpoint_selection": corrected,
        "seeds": seeds,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
