"""Run rule aggregation checks and a matched finite-world PAC comparison."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from probe_decoded_rule_pac import covariance, noise_factor, verify_bound
from probe_joint_rule_pac import (
    ACTIONS, DEVICES, TIMES, dump, questions, read, rule_action,
)
from probe_rule_blocks import block_vote, field_vote


FIELDS = ("threshold", "backup_unavailable", "action")
DOMAINS = (TIMES, (False, True), ACTIONS)

# Public output vocabulary. Each device can publish a whole rule or abstain.
CANDIDATES = (None, *itertools.product(*DOMAINS))
INDEX = {block: index for index, block in enumerate(CANDIDATES)}
NUM_CODES = len(CANDIDATES) ** len(DEVICES)


def hybrid_vote(rows):
    complete = [row for row in rows if None not in row]
    if complete:
        # A tie between complete blocks remains an abstention.
        return block_vote(complete)
    return field_vote(rows)


VOTERS = {
    "field": field_vote,
    "block": block_vote,
    "hybrid": hybrid_vote,
}


def select_evidence(records, query_key):
    applicable = [record for record in records if record[0] == query_key]
    if not applicable:
        return []
    highest = max(record[1] for record in applicable)
    return [fields for _, authority, fields in applicable if authority == highest]


def checks():
    current = ("pump", "pressure", "v2")
    old = ("pump", "pressure", "v1")
    other_alert = ("pump", "temperature", "v2")
    ticket = (15, False, "ticket")
    dispatch = (15, False, "dispatch")

    examples = [
        (
            "conflicting_complete_tickets",
            [(current, 1, ticket)] * 3
            + [(current, 1, (15, True, "dispatch"))] * 2
            + [(current, 1, (20, False, "dispatch"))] * 2,
            (dispatch, ticket, ticket),
        ),
        (
            "complementary_fragments",
            [
                (current, 1, (15, None, None)),
                (current, 1, (None, False, None)),
                (current, 1, (None, None, "dispatch")),
            ],
            (dispatch, None, dispatch),
        ),
        (
            "incompatible_fragments",
            [
                (old, 1, (15, None, None)),
                (current, 1, (None, False, None)),
                (other_alert, 1, (None, None, "dispatch")),
            ],
            (None, None, None),
        ),
        (
            "obsolete_majority",
            [(old, 1, dispatch)] * 5 + [(current, 1, ticket)] * 2,
            (ticket, ticket, ticket),
        ),
        (
            "authoritative_fragments",
            [
                (current, 1, dispatch),
                (current, 2, (15, False, None)),
                (current, 2, (None, None, "ticket")),
            ],
            (ticket, None, ticket),
        ),
    ]

    report = {}
    for name, records, expected in examples:
        rows = select_evidence(records, current)
        actual = tuple(vote(rows) for vote in VOTERS.values())
        if actual != expected:
            raise AssertionError(f"{name}: got {actual}, expected {expected}")
        report[name] = dict(zip(VOTERS, actual))
        print(f"PASS {name}: {report[name]}", flush=True)
    return report


def make_world_indices(rows_by_device, worlds, rng):
    masks_by_device = {}
    for device, rows in rows_by_device.items():
        if len(rows) < 2 or len(rows) % 2:
            raise ValueError(f"{device}: expected an even number of tickets >= 2")

        masks = np.zeros((worlds, len(rows)), dtype=bool)
        for world in range(0, worlds, 2):
            chosen = rng.choice(len(rows), len(rows) // 2, replace=False)
            masks[world, chosen] = True
            masks[world + 1] = ~masks[world]
        masks_by_device[device] = masks

    # Complementary worlds keep every membership bit balanced.
    members = np.concatenate([masks_by_device[d] for d in DEVICES], axis=1)
    return masks_by_device, members


def get_rows(case, partial_rate, rng):
    complete = {device: [] for device in DEVICES}
    partial = {device: [] for device in DEVICES}
    for item in case["tickets"]:
        fields = item.get("extracted")
        if (
            not isinstance(fields, list)
            or len(fields) != len(FIELDS)
            or any(value not in domain for value, domain in zip(fields, DOMAINS))
        ):
            raise ValueError(f"Rule {case['rule_id']}: invalid extraction {fields!r}")
        device = item["device"]
        row = tuple(fields)
        complete[device].append(row)
        if rng.random() < partial_rate:
            kept = int(rng.integers(len(FIELDS)))
            row = tuple(value if i == kept else None for i, value in enumerate(row))
        partial[device].append(row)
    return complete, partial


def aggregate_worlds(rows_by_device, masks, voter, worlds):
    codes = np.empty((worlds, len(DEVICES)), dtype=np.int64)
    for column, device in enumerate(DEVICES):
        rows = rows_by_device[device]
        for world, mask in enumerate(masks[device]):
            evidence = [rows[i] for i in np.flatnonzero(mask)]
            codes[world, column] = INDEX[voter(evidence)]
    return codes


def pack(device_codes):
    return np.ravel_multi_index(
        tuple(np.moveaxis(device_codes, -1, 0)),
        (len(CANDIDATES),) * len(DEVICES),
    )


def noisy_codes(device_codes, factor, draws, rng):
    worlds = len(device_codes)
    if not factor.shape[1]:
        return np.repeat(pack(device_codes)[:, None], draws, axis=1)

    width = len(CANDIDATES)
    values = np.eye(width)[device_codes].reshape(worlds, -1)
    result = np.empty((worlds, draws), dtype=np.int64)

    # Chunk draws to limit memory usage.
    for start in range(0, draws, 128):
        end = min(start + 128, draws)
        standard = rng.standard_normal((worlds, end - start, factor.shape[1]))
        noisy = values[:, None, :] + standard @ factor.T
        labels = noisy.reshape(worlds, end - start, len(DEVICES), width).argmax(axis=-1)
        result[:, start:end] = pack(labels)
    return result


def channel_counts(outputs):
    worlds, draws = outputs.shape
    counts = np.zeros((worlds, NUM_CODES), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(worlds), draws), outputs.ravel()), 1)
    return counts


def privacy_metrics(fit, test, members, deterministic):
    fit_counts, test_counts = map(channel_counts, (fit, test))
    member_rows = members.T.astype(np.int64)

    fit_yes = member_rows @ fit_counts
    fit_no = fit_counts.sum(axis=0) - fit_yes
    test_yes = member_rows @ test_counts
    test_no = test_counts.sum(axis=0) - test_yes

    # Select the attacker and the target record on fit samples.
    # Score both on independent test releases for randomized mechanisms.
    selected = int(np.argmax(np.maximum(fit_yes, fit_no).sum(axis=1)))
    correct = np.where(
        fit_yes > fit_no, test_yes,
        np.where(fit_yes < fit_no, test_no, (test_yes + test_no) / 2),
    ).sum(axis=1) / test.size

    exact_mi = None
    if deterministic:
        probabilities = test_counts.sum(axis=0) / test.size
        positive = probabilities[probabilities > 0]
        # Since release is a deterministic function of S, I(S; Y) = H(Y).
        exact_mi = float(-np.sum(positive * np.log(positive)))

    return {
        "mean_member_attack": float(correct.mean()),
        "selected_member_attack": float(correct[selected]),
        "selected_member_index": selected,
        "exact_world_mi_nats_if_deterministic": exact_mi,
    }


def utility_metrics(outputs, tasks, cache):
    frequencies = Counter(outputs.ravel().tolist())
    answered = correct = 0
    for code, count in frequencies.items():
        if code not in cache:
            indices = np.unravel_index(
                code, (len(CANDIDATES),) * len(DEVICES)
            )
            blocks = [CANDIDATES[index] for index in indices]
            if None in blocks:
                cache[code] = (0, 0)
            else:
                rule = {
                    device: dict(zip(FIELDS, block))
                    for device, block in zip(DEVICES, blocks)
                }
                hits = sum(
                    [rule_action(rule, device, *task["state"][device])
                     for device in DEVICES] == task["gold"]
                    for task in tasks
                )
                cache[code] = (len(tasks), hits)
        covered, hits = cache[code]
        answered += covered * count
        correct += hits * count

    total = outputs.size * len(tasks)
    return {
        "coverage": answered / total,
        "accuracy_abstention_as_wrong": correct / total,
        "accuracy_when_answered": correct / answered if answered else None,
        "answered": answered,
        "correct": correct,
        "total": total,
    }


def simulate_case(case, args):
    rule_id = case["rule_id"]
    complete, partial = get_rows(
        case, args.partial_rate, np.random.default_rng([args.seed, rule_id, 1])
    )
    masks, members = make_world_indices(
        complete, args.worlds, np.random.default_rng([args.seed, rule_id, 2])
    )
    tasks = questions(case)
    if not tasks:
        raise ValueError(f"Rule {rule_id}: no evaluation tasks")

    methods = {}
    utility_cache = {}
    for scenario_index, (scenario, evidence) in enumerate(
        (("complete", complete), ("partial", partial))
    ):
        for name, voter in VOTERS.items():
            device_codes = aggregate_worlds(evidence, masks, voter, args.worlds)
            noiseless = pack(device_codes)[:, None]
            values = np.eye(len(CANDIDATES))[device_codes].reshape(args.worlds, -1)
            cov = covariance(values)
            factor = noise_factor(cov, args.budget, "joint")
            bound = verify_bound(cov, factor, args.budget)

            prefix = f"{scenario}/{name}"
            num_releases = int(np.unique(noiseless).size)
            methods[f"{prefix}/no_noise"] = {
                **utility_metrics(noiseless, tasks, utility_cache),
                **privacy_metrics(noiseless, noiseless, members, deterministic=True),
                "trace_upper_bound_nats": None,
                "no_noise_distinct_releases": num_releases,
            }

            # Fit and test are independent. Methods share the same seed schedule.
            seed = [args.seed, rule_id, scenario_index]
            deterministic = not factor.shape[1]
            draws = 1 if deterministic else args.draws
            fit = noisy_codes(
                device_codes, factor, draws, np.random.default_rng([*seed, 10])
            )
            test = noisy_codes(
                device_codes, factor, draws, np.random.default_rng([*seed, 11])
            )
            methods[f"{prefix}/pac"] = {
                **utility_metrics(test, tasks, utility_cache),
                **privacy_metrics(fit, test, members, deterministic),
                "trace_upper_bound_nats": bound,
                "no_noise_distinct_releases": num_releases,
            }

    return {"rule_id": rule_id, "methods": methods}


def summarize(rows):
    summary = {}
    for key in rows[0]["methods"]:
        items = [row["methods"][key] for row in rows]
        answered = sum(item["answered"] for item in items)
        correct = sum(item["correct"] for item in items)
        bounds = [item["trace_upper_bound_nats"] for item in items]
        exact_mi = [item["exact_world_mi_nats_if_deterministic"] for item in items]
        worst_index = max(
            range(len(items)), key=lambda i: items[i]["selected_member_attack"]
        )
        paired_changes = [
            100 * (
                row["methods"][key]["accuracy_abstention_as_wrong"]
                - row["methods"][
                    key.rsplit("/", 1)[0] + "/no_noise"
                ]["accuracy_abstention_as_wrong"]
            )
            for row in rows
        ]
        summary[key] = {
            "macro_coverage": float(np.mean([i["coverage"] for i in items])),
            "macro_accuracy_abstention_as_wrong": float(np.mean([
                i["accuracy_abstention_as_wrong"] for i in items
            ])),
            "pooled_accuracy_when_answered": correct / answered if answered else None,
            "macro_mean_member_attack": float(np.mean([
                i["mean_member_attack"] for i in items
            ])),
            "highest_observed_selected_member_attack": items[worst_index][
                "selected_member_attack"
            ],
            "highest_observed_attack_rule": rows[worst_index]["rule_id"],
            "max_trace_upper_bound_nats": max(bounds) if all(
                b is not None for b in bounds
            ) else None,
            "macro_exact_world_mi_nats_if_all_deterministic": float(np.mean(exact_mi))
            if all(value is not None for value in exact_mi) else None,
            "mean_accuracy_change_from_own_no_noise_pp": float(np.mean(paired_changes)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", default="outputs/llama31_8b/extracted.json")
    parser.add_argument("--out", default="outputs/llama31_8b/rule_block_pac_all.json")
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--draws", type=int, default=1024)
    parser.add_argument("--budget", type=float, default=0.02)
    parser.add_argument("--partial-rate", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.worlds < 2 or args.worlds % 2 or args.draws < 2:
        parser.error("--worlds must be even and >= 2; --draws must be >= 2")
    if not np.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be positive and finite")
    if not 0 <= args.partial_rate <= 1:
        parser.error("--partial-rate must be between 0 and 1")
    if not Path(args.extracted).is_file():
        parser.error(f"Missing Llama extraction cache: {args.extracted}")

    check_results = checks()
    data = read(args.extracted)
    if not data:
        parser.error("The extraction cache is empty")

    rows = []
    for case in data:
        rows.append(simulate_case(case, args))
        print(f"Finished rule {case['rule_id']}", flush=True)

    summary = summarize(rows)
    print("\nMethod                        coverage   accuracy   member attack   highest")
    for key, metrics in summary.items():
        print(
            f"{key:29s} "
            f"{metrics['macro_coverage']:8.2%} "
            f"{metrics['macro_accuracy_abstention_as_wrong']:10.2%} "
            f"{metrics['macro_mean_member_attack']:15.2%} "
            f"{metrics['highest_observed_selected_member_attack']:9.2%}"
        )

    dump(args.out, {
        "configuration": vars(args),
        "logic_checks": check_results,
        "rules": len(rows),
        "summary": summary,
        "per_rule": rows,
    })
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
