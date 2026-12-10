"""Compare downstream Llama decisions on matched PAC rule releases."""

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

from probe_decoded_rule_pac import (
    covariance, noise_factor, one_hot_rules, sample_codes, verify_bound,
)
from probe_joint_rule_pac import (
    ACTIONS, DEVICES, build_worlds, decode, dump, questions, read,
    rule_action, rule_json,
)

OPTIONS = ("noop", *ACTIONS)
METHODS = (
    "no_noise",
    "support_joint",
    "consensus_then_support",
    "decoded_subspace_iso",
    "decoded_joint",
)


def max_difference(first, second):
    return sum(a != b for a, b in zip(first, second))


def prepare(args):
    data = read(args.extracted)
    bundles = []

    for case in data:
        rule_id = case["rule_id"]
        if any(ticket.get("extracted") is None for ticket in case["tickets"]):
            raise ValueError(f"Rule {rule_id} has invalid extraction")

        # Preserve the finite-world prior used by probe_decoded_rule_pac.py.
        world_rng = np.random.default_rng([args.seed, rule_id])
        raw, _ = build_worlds(case, args.worlds, world_rng)
        no_noise = decode(raw)
        decoded = one_hot_rules(no_noise)
        consensus = np.unique(no_noise).size == 1

        releases = {"no_noise": no_noise}
        bounds = {"no_noise": None}
        for name, values, mode in (
            ("support_joint", raw, "joint"),
            ("decoded_subspace_iso", decoded, "subspace_iso"),
            ("decoded_joint", decoded, "joint"),
        ):
            cov = covariance(values)
            factor = noise_factor(cov, args.budget, mode)
            bounds[name] = verify_bound(cov, factor, args.budget)
            rng = np.random.default_rng([args.seed, rule_id, 701])
            releases[name] = sample_codes(values, factor, 1, rng)[:, 0]

        fallback = "no_noise" if consensus else "support_joint"
        releases["consensus_then_support"] = releases[fallback]
        bounds["consensus_then_support"] = 0.0 if consensus else bounds[fallback]

        tasks = questions(case)
        sample_rng = np.random.default_rng([args.seed, rule_id, 702])
        world_ids = sample_rng.choice(
            len(raw), size=min(len(raw), args.worlds_per_rule), replace=False
        )
        task_ids = sample_rng.choice(
            len(tasks), size=min(len(tasks), args.tasks_per_rule), replace=False
        )

        for world_id in world_ids:
            bundles.append({
                "rule_id": rule_id,
                "world_id": int(world_id),
                "consensus": bool(consensus),
                "unique_no_noise_rules": int(np.unique(no_noise).size),
                "trace_bounds_nats": bounds,
                "interfaces": {
                    name: rule_json(releases[name][world_id]) for name in METHODS
                },
                "tasks": [
                    dict(tasks[task_id], task_id=int(task_id), kind="original")
                    for task_id in task_ids
                ],
            })

    dump(args.bundle, {
        "budget_nats": args.budget,
        "finite_worlds_per_rule": args.worlds,
        "seed": args.seed,
        "bundles": bundles,
    })
    print(f"Saved {len(bundles)} matched release bundles to {args.bundle}")


class LlamaActionScorer:
    def __init__(self, args):
        import torch
        from probe_rule_interface import LocalLM

        self.torch = torch
        self.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lm = LocalLM(args.model, self.device)
        self.tokenizer = self.lm.tok
        self.labels = [
            self.tokenizer.encode(label, add_special_tokens=False)
            for label in ("A", "B", "C", "D")
        ]
        if any(len(tokens) != 1 for tokens in self.labels):
            raise ValueError("Expected A, B, C, and D to be single tokens")
        self.label_ids = [tokens[0] for tokens in self.labels]
        if len(set(self.label_ids)) != len(self.label_ids):
            raise ValueError("Option labels must have distinct token IDs")

    def choose(self, device, slot, state, options):
        duration, backup_available = state
        backup_policy = (
            "The backup must be unavailable."
            if slot["backup_unavailable"]
            else "The action applies whether or not the backup is available."
        )
        option_text = "\n".join(
            f"{label}. {action}" for label, action in zip("ABCD", options)
        )
        content = (
            f"Determine the required action for the {device}.\n"
            f"The alarm must have lasted at least {slot['threshold']} minutes. "
            f"{backup_policy} If both applicable conditions are met, "
            f"the action is {slot['action']}. Otherwise the action is noop.\n"
            f"Current alarm duration: {duration} minutes.\n"
            f"Backup available: {'yes' if backup_available else 'no'}.\n"
            f"{option_text}\n"
            "Answer with the letter of the correct action."
        )
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = encoded if self.torch.is_tensor(encoded) else encoded["input_ids"]
        ids = ids.to(self.device)
        with self.torch.inference_mode():
            logits = self.lm.model(input_ids=ids).logits[0, -1, self.label_ids]
        return options[int(logits.argmax().item())]


def flip_tasks(rule):
    """Check whether changing exactly one condition changes the answer."""
    tasks = []
    for device in DEVICES:
        slot = rule[device]
        starting = {d: [rule[d]["threshold"], False] for d in DEVICES}
        variants = [("duration_flip", (
            [slot["threshold"] - 1, False], [slot["threshold"], False],
        ))]
        if slot["backup_unavailable"]:
            variants.append(("backup_flip", (
                [slot["threshold"], False], [slot["threshold"], True],
            )))
        for kind, alternatives in variants:
            for side, state in enumerate(alternatives):
                tasks.append({
                    "task_id": f"{kind}:{device}:{side}",
                    "kind": kind,
                    "flip_pair": f"{kind}:{device}",
                    "state": dict(starting, **{device: state}),
                    "gold": None,
                })
    return tasks


def rate(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return float(np.mean(values)) if values else None


def aggregate(rows):
    by_rule = defaultdict(list)
    for row in rows:
        by_rule[row["rule_id"]].append(row)
    fields = ("llama_correct", "executor_correct", "agrees_with_executor")
    per_rule = {
        str(rule_id): {field: rate(group, field) for field in fields}
        for rule_id, group in sorted(by_rule.items())
    }
    result = {"tasks": len(rows), "rules": len(by_rule), "per_rule": per_rule}
    for field in fields:
        values = [r[field] for r in per_rule.values() if r[field] is not None]
        result[f"macro_{field}"] = float(np.mean(values)) if values else None
    return result


def evaluate(args):
    artifact = read(args.bundle)
    scorer = LlamaActionScorer(args)
    rows, cache = [], {}
    methods = ("no_noise",) if args.no_noise_only else METHODS

    for bundle_index, bundle in enumerate(artifact["bundles"]):
        for name in methods:
            rule = bundle["interfaces"][name]
            tasks = bundle["tasks"]
            if name == "no_noise":
                tasks = tasks + flip_tasks(rule)

            for task in tasks:
                expected = [
                    rule_action(rule, d, *task["state"][d]) for d in DEVICES
                ]
                predicted = []
                for device_index, d in enumerate(DEVICES):
                    slot = rule[d]
                    state = task["state"][d]
                    order_rng = np.random.default_rng([
                        artifact["seed"], bundle_index, device_index, 703
                    ])
                    # Each legal action occupies each letter once. All release
                    # methods use the same rotations for the matched case.
                    order = tuple(order_rng.permutation(OPTIONS).tolist())
                    rotations = [order[i:] + order[:i] for i in range(len(order))]
                    if args.single_order:
                        rotations = rotations[:1]

                    decisions = []
                    for options in rotations:
                        key = (
                            d, slot["threshold"], slot["backup_unavailable"],
                            slot["action"], tuple(state), options,
                        )
                        if key not in cache:
                            cache[key] = scorer.choose(d, slot, state, options)
                        decisions.append(cache[key])
                    votes = {action: decisions.count(action) for action in OPTIONS}
                    highest = max(votes.values())
                    winners = [action for action in OPTIONS if votes[action] == highest]
                    predicted.append(winners[0] if len(winners) == 1 else None)

                gold = task["gold"]
                rows.append({
                    "rule_id": bundle["rule_id"],
                    "world_id": bundle["world_id"],
                    "consensus": bundle["consensus"],
                    "method": name,
                    "kind": task["kind"],
                    "task_id": task["task_id"],
                    "flip_pair": task.get("flip_pair"),
                    "prediction": predicted,
                    "executor": expected,
                    "gold": gold,
                    "llama_correct": None if gold is None else predicted == gold,
                    "executor_correct": None if gold is None else expected == gold,
                    "agrees_with_executor": predicted == expected,
                    "llama_and_executor_differ_on_devices": max_difference(
                        predicted, expected
                    ),
                })
        print(f"Scored bundle {bundle_index + 1}/{len(artifact['bundles'])}", flush=True)

    original = [r for r in rows if r["kind"] == "original"]
    summary = {}
    for name in methods:
        subset = [r for r in original if r["method"] == name]
        summary[name] = aggregate(subset)
        summary[name]["by_consensus"] = {
            label: aggregate([r for r in subset if r["consensus"] == flag])
            for label, flag in (("stable", True), ("disputed", False))
            if any(r["consensus"] == flag for r in subset)
        }

    flip_summary = {}
    for kind in ("duration_flip", "backup_flip"):
        pairs = defaultdict(list)
        for r in rows:
            if r["kind"] == kind:
                pairs[(r["rule_id"], r["world_id"], r["flip_pair"])].append(r)
        flip_summary[kind] = {
            "pairs": len(pairs),
            "both_sides_correct": (
                float(np.mean([
                    len(pair) == 2 and all(r["agrees_with_executor"] for r in pair)
                    for pair in pairs.values()
                ])) if pairs else None
            ),
        }

    dump(args.out, {
        "model": args.model,
        "budget_nats": artifact["budget_nats"],
        "option_rotations": 1 if args.single_order else 4,
        "summary": summary,
        "flip_checks": flip_summary,
        "rows": rows,
    })
    for name, metrics in summary.items():
        print(
            f"{name:24s} "
            f"llama={metrics['macro_llama_correct']:.2%}  "
            f"executor={metrics['macro_executor_correct']:.2%}  "
            f"agreement={metrics['macro_agrees_with_executor']:.2%}"
        )
    for kind, metrics in flip_summary.items():
        print(f"{kind}: {metrics}")
    print(f"Saved {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "eval"))
    ap.add_argument("--extracted", default="outputs/llama31_8b/extracted.json")
    ap.add_argument("--bundle", default="outputs/llama31_8b/matched_release_b002.json")
    ap.add_argument("--out", default="outputs/llama31_8b/downstream_b002.json")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--device")
    ap.add_argument("--budget", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--worlds-per-rule", type=int, default=4)
    ap.add_argument("--tasks-per-rule", type=int, default=6)
    ap.add_argument("--no-noise-only", action="store_true")
    ap.add_argument("--single-order", action="store_true")
    args = ap.parse_args()
    if args.worlds < 2 or args.worlds % 2:
        ap.error("--worlds must be even and >= 2")
    if min(args.worlds_per_rule, args.tasks_per_rule) < 1:
        ap.error("sample sizes must be positive")
    if not np.isfinite(args.budget) or args.budget <= 0:
        ap.error("--budget must be positive and finite")
    {"prepare": prepare, "eval": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
