"""Compare field voting and whole-rule voting on the same evidence worlds."""

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np

from probe_joint_rule_pac import (
    ACTIONS, DEVICES, TIMES, dump, questions, read, rule_action,
)

FIELDS = ("threshold", "backup_unavailable", "action")
DOMAINS = (TIMES, (False, True), ACTIONS)


def unique_winner(votes):
    """Abstain when evidence is absent or tied."""
    if not votes:
        return None
    highest = max(votes.values())
    winners = [value for value, count in votes.items() if count == highest]
    return winners[0] if len(winners) == 1 else None


def field_vote(rows):
    values = tuple(
        unique_winner(Counter(row[i] for row in rows if row[i] is not None))
        for i in range(len(FIELDS))
    )
    return None if None in values else values


def block_vote(rows):
    return unique_winner(Counter(row for row in rows if None not in row))


def apply_blocks(blocks, tasks):
    rule = {
        device: dict(zip(FIELDS, block))
        for device, block in blocks.items()
        if block is not None
    }
    outcomes = []
    for task in tasks:
        # A joint answer requires a rule for both devices.
        if len(rule) != len(DEVICES):
            outcomes.append(None)
            continue
        actions = [
            rule_action(rule, device, *task["state"][device])
            for device in DEVICES
        ]
        outcomes.append(actions == task["gold"])
    return outcomes


def score_world(rows_by_device, tasks, vote):
    blocks = {device: vote(rows) for device, rows in rows_by_device.items()}
    outcomes = apply_blocks(blocks, tasks)
    published = [
        (device, block) for device, block in blocks.items()
        if block is not None
    ]

    # A reconstructed block can be valid even if no single ticket states it.
    # Track this separately from direct contradictions and task errors.
    without_complete_support = 0
    without_compatible_ticket = 0
    partially_supported = 0
    for device, block in published:
        rows = rows_by_device[device]
        complete_support = block in rows
        compatible = any(
            all(observed is None or observed == selected
                for observed, selected in zip(row, block))
            for row in rows
        )
        without_complete_support += not complete_support
        without_compatible_ticket += not compatible
        partially_supported += not complete_support and compatible

    return {
        "device_slots": len(DEVICES),
        "device_rules_published": len(published),
        "device_rules_without_complete_ticket_support": without_complete_support,
        "device_rules_without_any_compatible_ticket": without_compatible_ticket,
        "device_rules_with_partial_but_no_complete_support": partially_supported,
        "tasks": len(tasks),
        "answered": sum(result is not None for result in outcomes),
        "correct": sum(result is True for result in outcomes),
    }


def summarize(counts):
    answered = counts["answered"]
    published = counts["device_rules_published"]
    return {
        "device_rule_coverage": published / counts["device_slots"],
        "joint_answer_coverage": answered / counts["tasks"],
        "joint_accuracy_abstention_counts_as_wrong": counts["correct"] / counts["tasks"],
        "joint_accuracy_when_answered": counts["correct"] / answered if answered else None,
        "no_complete_ticket_support_rate": (
            counts["device_rules_without_complete_ticket_support"] / published
            if published else None
        ),
        "no_compatible_ticket_rate": (
            counts["device_rules_without_any_compatible_ticket"] / published
            if published else None
        ),
        "partial_but_no_complete_support_rate": (
            counts["device_rules_with_partial_but_no_complete_support"] / published
            if published else None
        ),
        "counts": dict(counts),
    }


def run(args):
    data = read(args.extracted)
    # Share world draws and synthetic masks across both methods.
    rng = np.random.default_rng(args.seed)
    totals = defaultdict(Counter)
    per_rule = []

    for case in data:
        by_device = {device: [] for device in DEVICES}
        for ticket in case["tickets"]:
            fields = ticket.get("extracted")
            if (not isinstance(fields, list) or len(fields) != len(FIELDS)
                    or any(value not in domain for value, domain in zip(fields, DOMAINS))):
                raise ValueError(f"Invalid extraction in rule {case['rule_id']}: {fields!r}")
            by_device[ticket["device"]].append(tuple(fields))

        if any(len(rows) < 2 for rows in by_device.values()):
            raise ValueError(f"Rule {case['rule_id']} needs two or more tickets per device")

        # Keep the same partial version of a ticket across all sampled worlds.
        partial = {}
        for device, rows in by_device.items():
            masked = []
            for row in rows:
                if rng.random() < args.partial_rate:
                    kept = int(rng.integers(len(FIELDS)))
                    row = tuple(value if i == kept else None for i, value in enumerate(row))
                masked.append(row)
            partial[device] = masked

        tasks = questions(case)
        counts = defaultdict(Counter)
        for _ in range(args.worlds):
            indices = {
                device: rng.choice(len(rows), len(rows) // 2, replace=False)
                for device, rows in by_device.items()
            }

            for scenario, evidence in (("complete", by_device), ("partial", partial)):
                world = {
                    device: [evidence[device][int(i)] for i in indices[device]]
                    for device in DEVICES
                }
                for method, vote in (("field_vote", field_vote), ("block_vote", block_vote)):
                    key = f"{scenario}/{method}"
                    counts[key].update(score_world(world, tasks, vote))

        for key, metrics in counts.items():
            totals[key].update(metrics)
        per_rule.append({
            "rule_id": case["rule_id"],
            "metrics": {key: summarize(value) for key, value in counts.items()},
        })

    report = {
        "seed": args.seed,
        "worlds_per_rule": args.worlds,
        "partial_rate": args.partial_rate,
        "rules": len(per_rule),
        "summary": {key: summarize(value) for key, value in totals.items()},
        "per_rule": per_rule,
    }
    dump(args.out, report)
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", default="outputs/llama31_8b/extracted.json")
    parser.add_argument("--out", default="outputs/llama31_8b/rule_block_probe.json")
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partial-rate", type=float, default=0.8)
    args = parser.parse_args()
    if args.worlds < 1:
        parser.error("--worlds must be positive")
    if not math.isfinite(args.partial_rate) or not 0 <= args.partial_rate <= 1:
        parser.error("--partial-rate must be between 0 and 1")
    run(args)


if __name__ == "__main__":
    main()
