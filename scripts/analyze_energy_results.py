"""Summarize paired held-out energy experiment outputs by event."""

import collections
import json
import random
import statistics
from pathlib import Path
from typing import Any

root = Path("runs/energy-research-20261124")
report = json.loads((root / "energy_policy/report.json").read_text())
validation = json.loads((root / "energy_policy/validation.json").read_text())
gates = json.loads((root / "gate.json").read_text())


def mean(values: list[Any]) -> float:
    """Return the arithmetic mean of a nonempty collection."""
    return float(statistics.mean(values))


def summarize(scenario: dict[str, Any]) -> dict[str, Any]:
    """Calculate paired episode and event summaries for one assumption set."""
    out = {}
    candidate = scenario["policy"]["episodes"]
    baseline = scenario["balanced_dp"]["episodes"]
    keys = ("year", "round", "driver", "seed")
    indexed = {tuple(x[k] for k in keys): x for x in baseline}
    candidate_keys = [tuple(x[k] for k in keys) for x in candidate]
    if (
        len(indexed) != len(baseline)
        or len(set(candidate_keys)) != len(candidate)
        or set(candidate_keys) != set(indexed)
        or not candidate
    ):
        raise ValueError("Missing or duplicate paired episodes")
    groups = collections.defaultdict(list)
    for a in candidate:
        key = tuple(a[k] for k in keys)
        if key not in indexed:
            raise ValueError(f"Missing baseline for {key}")
        b = indexed[key]
        groups[a["round"]].append((a, b))
    event_rows = []
    for rnd, pairs in sorted(groups.items()):
        a, b = zip(*pairs, strict=True)
        modes = [sum(row["energy_modes"][i] for row in a) for i in range(3)]
        event_rows.append(
            {
                "round": rnd,
                "episodes": len(a),
                "candidate_time": mean([x["time_s"] for x in a]),
                "baseline_time": mean([x["time_s"] for x in b]),
                "time_difference": mean([x["time_s"] - y["time_s"] for x, y in pairs]),
                "candidate_position": mean([x["position"] for x in a]),
                "baseline_position": mean([x["position"] for x in b]),
                "candidate_stops": mean([x["stops"] for x in a]),
                "baseline_stops": mean([x["stops"] for x in b]),
                "candidate_compliance": mean([x["compound_compliant"] for x in a]),
                "baseline_compliance": mean([x["compound_compliant"] for x in b]),
                "candidate_reward": mean([x["reward"] for x in a]),
                "baseline_reward": mean([x["reward"] for x in b]),
                "mode_counts": modes,
                "faster_count": sum(x["time_s"] < y["time_s"] for x, y in pairs),
            }
        )
    pairs = [(a, indexed[tuple(a[k] for k in keys)]) for a in candidate]
    rng = random.Random(42)
    event_diffs = [x["time_difference"] for x in event_rows]
    bootstrap = sorted(mean([rng.choice(event_diffs) for _ in event_diffs]) for _ in range(10000))
    out.update(
        {
            "episodes": len(pairs),
            "events": len(event_rows),
            "overall_time_delta_episode_weighted": mean(
                [a["time_s"] - b["time_s"] for a, b in pairs]
            ),
            "overall_time_delta_event_weighted": mean(event_diffs),
            "event_bootstrap_95_interval": [bootstrap[249], bootstrap[9749]],
            "candidate_position": mean([a["position"] for a, b in pairs]),
            "baseline_position": mean([b["position"] for a, b in pairs]),
            "candidate_stops": mean([a["stops"] for a, b in pairs]),
            "baseline_stops": mean([b["stops"] for a, b in pairs]),
            "candidate_compliance": mean([a["compound_compliant"] for a, b in pairs]),
            "baseline_compliance": mean([b["compound_compliant"] for a, b in pairs]),
            "candidate_reward": mean([a["reward"] for a, b in pairs]),
            "baseline_reward": mean([b["reward"] for a, b in pairs]),
            "faster_count": sum(a["time_s"] < b["time_s"] for a, b in pairs),
            "mode_counts": [sum(a["energy_modes"][i] for a, b in pairs) for i in range(3)],
            "by_event": event_rows,
        }
    )
    return out


summary = {
    "gates": {
        "legacy_rho": gates["legacy_replay"]["mean_rho"],
        "policy_rho": gates["policy_environment"]["mean_rho"],
    },
    "best_validation": max(validation, key=lambda x: x["mean_reward"]),
    "final_steps": validation[-1]["steps"],
    "scenarios": {name: summarize(result) for name, result in report["scenarios"].items()},
}
(root / "energy_policy/analysis.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
