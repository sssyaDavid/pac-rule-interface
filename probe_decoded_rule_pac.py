"""Decode-first PAC, held-out membership attacks, and a no-noise LLM check."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from probe_joint_rule_pac import (
    ACTIONS, DEVICES, SLOTS, TIMES, build_worlds, decode, dump,
    executor_score, open_model, questions, read, rule_action, rule_json,
)


def one_hot_rules(codes):
    sizes = tuple(len(candidates) for _, _, candidates in SLOTS)
    labels = np.unravel_index(codes, sizes)
    return np.concatenate(
        [np.eye(size)[label] for size, label in zip(sizes, labels)], axis=1
    )


def covariance(values):
    centered = values - values.mean(axis=0)
    return centered.T @ centered / len(values)


def eigen_support(matrix):
    eigenvalues, basis = np.linalg.eigh(matrix)
    max_eigenvalue = max(float(eigenvalues[-1]), 0.0)
    tolerance = np.finfo(float).eps * len(matrix) * max_eigenvalue
    active = eigenvalues > tolerance
    return eigenvalues[active], basis[:, active]


def noise_factor(cov, budget, mode):
    """Return L with Sigma = L L.T and trace(C Sigma^+) / 2 <= budget."""
    eigenvalues, basis = eigen_support(cov)
    if eigenvalues.size == 0:
        return np.empty((len(cov), 0))

    if mode == "subspace_iso":
        return basis * math.sqrt(float(eigenvalues.sum()) / (2 * budget))

    if mode == "joint":
        roots = np.sqrt(eigenvalues)
        return basis * np.sqrt(roots * roots.sum() / (2 * budget))

    if mode != "block":
        raise ValueError(f"Unknown noise mode: {mode}")

    # Project each slot onto its own active subspace, then minimize trace(Sigma)
    # among block-diagonal noise covariances. Cross-block terms of C contribute
    # zero to trace(C Sigma^+) because Sigma^+ is block diagonal.
    blocks = []
    offset = 0
    for _, _, candidates in SLOTS:
        end = offset + len(candidates)
        slot_eigenvalues, slot_basis = eigen_support(cov[offset:end, offset:end])
        if slot_eigenvalues.size:
            embedded = np.zeros((len(cov), len(slot_eigenvalues)))
            embedded[offset:end] = slot_basis
            blocks.append((np.sqrt(slot_eigenvalues), embedded))
        offset = end

    roots = np.concatenate([root for root, _ in blocks])
    basis = np.concatenate([block for _, block in blocks], axis=1)
    return basis * np.sqrt(roots * roots.sum() / (2 * budget))


def verify_bound(cov, factor, budget):
    active_eigenvalues, active_basis = eigen_support(cov)
    if not factor.shape[1]:
        if active_eigenvalues.size:
            raise ValueError("Zero noise with nonzero covariance")
        return 0.0

    noise_basis, scales, _ = np.linalg.svd(factor, full_matrices=False)
    residual = active_basis - noise_basis @ (noise_basis.T @ active_basis)
    if np.linalg.norm(residual) > 1e-7:
        raise ValueError("Noise support omits a varying direction")
    projected_cov = noise_basis.T @ cov @ noise_basis
    bound = float(np.sum(np.diag(projected_cov) / (scales ** 2)) / 2)
    if bound > budget + 1e-8:
        raise ValueError(f"Trace bound exceeds budget: {bound} > {budget}")
    return bound


def sample_codes(values, factor, draws, rng):
    if not factor.shape[1]:
        return np.repeat(decode(values)[:, None], draws, axis=1)
    standard = rng.standard_normal((len(values), draws, factor.shape[1]))
    return decode(values[:, None, :] + standard @ factor.T)


def counts_by_world(codes):
    worlds, draws = codes.shape
    num_outputs = math.prod(len(candidates) for _, _, candidates in SLOTS)
    counts = np.zeros((worlds, num_outputs), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(worlds), draws), codes.ravel()), 1)
    return counts


def plugin_world_mi(counts):
    channel = counts / counts.sum(axis=1, keepdims=True)
    marginal = channel.mean(axis=0)
    rows, cols = np.nonzero(channel)
    return float(
        np.sum(channel[rows, cols] * np.log(channel[rows, cols] / marginal[cols]))
        / len(channel)
    )


def attack_metrics(fit_codes, eval_codes, members, deterministic=False):
    """Fit on one release sample and score on independent releases."""
    fit_counts, eval_counts = map(counts_by_world, (fit_codes, eval_codes))
    membership = members.T.astype(np.int64)
    fit_yes = membership @ fit_counts
    eval_yes = membership @ eval_counts
    fit_no = fit_counts.sum(axis=0) - fit_yes
    eval_no = eval_counts.sum(axis=0) - eval_yes
    fit_bayes_success = np.maximum(fit_yes, fit_no).sum(axis=1)

    # At ties, the fitted attacker guesses uniformly.
    advantage_predictions = np.where(
        fit_yes > fit_no, eval_yes,
        np.where(fit_yes < fit_no, eval_no, 0.5 * (eval_yes + eval_no)),
    )
    correct = advantage_predictions.sum(axis=1) / eval_codes.size

    # Pick the most exposed member using fit samples only. Using eval samples
    # to select the member would inflate the reported held-out maximum.
    selected_member = int(np.argmax(fit_bayes_success))
    result = {
        "mean_member_attack": float(correct.mean()),
        "fit_selected_member_attack": float(correct[selected_member]),
        "fit_selected_member_index": selected_member,
    }
    if deterministic:
        result["exact_world_mi_nats"] = plugin_world_mi(eval_counts)
    else:
        # Diagnostic only. A sparse-channel plug-in estimate can exceed the
        # analytic bound. Compare the two sample sizes to check its sensitivity.
        result["plugin_mi_full_draws_nats"] = plugin_world_mi(eval_counts)
        result["plugin_mi_half_draws_nats"] = plugin_world_mi(
            counts_by_world(eval_codes[:, : max(1, eval_codes.shape[1] // 2)])
        )
    return result


def simulate(args):
    data = read(args.extracted)
    results = []
    for case in data:
        rule_id = case["rule_id"]
        if any(ticket.get("extracted") is None for ticket in case["tickets"]):
            raise ValueError(f"Rule {rule_id} has missing or invalid extraction")
        world_rng = np.random.default_rng([args.seed, rule_id])
        raw, members = build_worlds(case, args.worlds, world_rng)
        noiseless = decode(raw)
        decoded = one_hot_rules(noiseless)
        tasks = questions(case)
        raw_cov, decoded_cov = covariance(raw), covariance(decoded)
        scores = {}
        row = {
            "rule_id": rule_id,
            "unique_no_noise_rules": int(np.unique(noiseless).size),
            "raw_covariance_rank": int(eigen_support(raw_cov)[0].size),
            "decoded_covariance_rank": int(eigen_support(decoded_cov)[0].size),
            "gold_only_attack": 0.5,
            "methods": {},
        }

        def record(name, fit, test, bound=None, deterministic=False):
            histogram = Counter(test.ravel().tolist())
            for code in histogram.keys() - scores.keys():
                scores[code] = executor_score(code, tasks)
            result = attack_metrics(fit, test, members, deterministic)
            result["executor_accuracy"] = sum(
                scores[code] * count for code, count in histogram.items()
            ) / test.size
            result["trace_upper_bound_nats"] = bound
            row["methods"][name] = result

        exact = noiseless[:, None]
        record("no_noise", exact, exact, deterministic=True)
        for width in args.bins:
            rounded = decode((np.rint(raw / width) * width)[:, None, :])
            record(f"bucket_{width:g}", rounded, rounded, deterministic=True)

        variants = (
            ("support_joint", raw, raw_cov, "joint"),
            ("decoded_joint", decoded, decoded_cov, "joint"),
            ("decoded_subspace_iso", decoded, decoded_cov, "subspace_iso"),
            ("decoded_slot_block", decoded, decoded_cov, "block"),
        )
        for budget_index, budget in enumerate(args.budgets):
            for name, values, cov, mode in variants:
                factor = noise_factor(cov, budget, mode)
                bound = verify_bound(cov, factor, budget)
                # Sharing seeds across mechanisms reduces avoidable MC
                # differences. Fit and evaluation use distinct streams.
                fit_rng = np.random.default_rng([args.seed, rule_id, budget_index, 1])
                eval_rng = np.random.default_rng([args.seed, rule_id, budget_index, 2])
                deterministic = factor.shape[1] == 0
                fit = sample_codes(values, factor, 1 if deterministic else args.draws, fit_rng)
                test = sample_codes(values, factor, 1 if deterministic else args.draws, eval_rng)
                record(f"{name}_{budget:g}", fit, test, bound, deterministic)

        baseline = row["methods"]["no_noise"]
        for metrics in row["methods"].values():
            metrics["utility_delta_pp"] = 100 * (
                metrics["executor_accuracy"] - baseline["executor_accuracy"]
            )
            metrics["mean_attack_delta_pp"] = 100 * (
                metrics["mean_member_attack"] - baseline["mean_member_attack"]
            )
        results.append(row)
        print(
            f"Rule {rule_id}: {row['unique_no_noise_rules']} decoded rules; "
            f"rank {row['raw_covariance_rank']} -> {row['decoded_covariance_rank']}",
            flush=True,
        )

    summary = {}
    for name in results[0]["methods"]:
        rows = [row["methods"][name] for row in results]
        worst = max(rows, key=lambda row: row["fit_selected_member_attack"])
        summary[name] = {
            "executor_accuracy": float(np.mean([r["executor_accuracy"] for r in rows])),
            "utility_delta_pp": float(np.mean([r["utility_delta_pp"] for r in rows])),
            "mean_member_attack": float(np.mean([r["mean_member_attack"] for r in rows])),
            "mean_attack_delta_pp": float(np.mean([r["mean_attack_delta_pp"] for r in rows])),
            "max_observed_rule_attack": worst["fit_selected_member_attack"],
        }
    dump(args.out, {
        "worlds": args.worlds, "draws_each_for_fit_and_eval": args.draws,
        "summary": summary, "per_rule": results,
    })
    for name, row in summary.items():
        print(
            f"{name:26s} executor={row['executor_accuracy']:.2%}  "
            f"mean_attack={row['mean_member_attack']:.2%}  "
            f"max_observed_attack={row['max_observed_rule_attack']:.2%}"
        )


def parse_actions(raw):
    import json
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj) != set(DEVICES):
        return None
    if any(obj[device] not in ("noop", *ACTIONS) for device in DEVICES):
        return None
    return [obj[device] for device in DEVICES]


def llm_check(args):
    import json
    cases = read(args.llm_input)
    generate = open_model(args)
    rows = []
    for case in cases:
        rule = case["interfaces"]["no_noise"]
        tasks = [dict(task, kind="original") for task in case["tasks"]]

        # Add two counterfactual pairs. Each pair changes only one condition.
        # Gold labels for the added pairs come from the supplied interface.
        device = next((d for d in DEVICES if rule[d]["backup_unavailable"]), None)
        if device is not None:
            state = {d: [rule[d]["threshold"], False] for d in DEVICES}
            for available in (False, True):
                updated = dict(state, **{device: [rule[device]["threshold"], available]})
                tasks.append({"state": updated, "kind": "backup_flip"})

        device = DEVICES[0]
        state = {d: [rule[d]["threshold"], False] for d in DEVICES}
        for delta in (-1, 0):
            updated = dict(state, **{device: [rule[device]["threshold"] + delta, False]})
            tasks.append({"state": updated, "kind": "duration_flip"})

        for task in tasks:
            named_state = {
                d: {"duration_minutes": task["state"][d][0],
                    "backup_available": task["state"][d][1]}
                for d in DEVICES
            }
            expected = [rule_action(rule, d, *task["state"][d]) for d in DEVICES]
            gold = task.get("gold", expected)
            prompt = (
                "For each device independently apply these steps in order:\n"
                "1. If duration_minutes < threshold, return noop.\n"
                "2. Else if backup_unavailable is true AND backup_available is "
                "true, return noop.\n"
                "3. Else return the rule's action.\n"
                'Return one JSON object only, with keys "pump" and "valve". '
                "Do not return a list or explanations.\n"
                f"Rules: {json.dumps(rule)}\nState: {json.dumps(named_state)}"
            )
            raw = generate(prompt, 96)
            pred = parse_actions(raw)
            rows.append({
                "rule_id": case["rule_id"], "kind": task["kind"],
                "valid_format": pred is not None, "correct": pred == gold,
                "agrees_with_executor": pred == expected, "gold": gold,
                "executor": expected, "state": named_state, "raw": raw,
            })
    summary = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        summary[kind] = {
            "tasks": len(subset),
            **{
                field: float(np.mean([row[field] for row in subset]))
                for field in ("valid_format", "correct", "agrees_with_executor")
            },
        }
    dump(args.llm_out, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


def make_sweep(args):
    """Comparable field error rates with different amounts of shared dispute."""
    root = Path(args.sweep_dir)
    for rho in (0.0, 0.5, 1.0):
        data = []
        for rule_id in range(args.rules):
            # Share gold rules, alternatives, and underlying draws across rho.
            rng = np.random.default_rng([args.seed, rule_id])
            case = {"rule_id": rule_id, "family": "rho_sweep", "gold": {}, "tickets": []}
            for device in DEVICES:
                t, alt_t = rng.choice(TIMES, size=2, replace=False)
                action, alt_action = rng.choice(ACTIONS, size=2, replace=False)
                backup = bool(rng.integers(2))
                gold = [int(t), backup, str(action)]
                alternative = [int(alt_t), not backup, str(alt_action)]
                case["gold"][device] = gold
                for _ in range(args.tickets_per_device):
                    shared = rng.random() < args.dispute_rate
                    separate = rng.random(3) < args.dispute_rate
                    use_shared = rng.random() < rho
                    flips = [shared] * 3 if use_shared else separate
                    fields = [
                        alternative[i] if flip else gold[i]
                        for i, flip in enumerate(flips)
                    ]
                    minutes, required, operation = fields
                    condition = (
                        "only if the backup is unavailable" if required
                        else "regardless of whether the backup is available"
                    )
                    text = (
                        f"For the {device}, after {minutes} minutes of continuous "
                        f"alarm, the approved action is {operation}, {condition}."
                    )
                    case["tickets"].append({"device": device, "text": text, "gold": fields})
            data.append(case)
        path = root / f"rho_{rho:g}.json"
        dump(path, data)
        print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("simulate", "llm-check", "make-sweep"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--draws", type=int, default=2048)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.1])
    ap.add_argument("--bins", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--extracted", default="outputs/joint_extracted.json")
    ap.add_argument("--out", default="outputs/decoded_rule_pac.json")
    ap.add_argument("--llm-input", default="outputs/joint_llm_input.json")
    ap.add_argument("--llm-out", default="outputs/decoded_no_noise_llm_check.json")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device")
    ap.add_argument("--rules", type=int, default=12)
    ap.add_argument("--tickets-per-device", type=int, default=24)
    ap.add_argument("--dispute-rate", type=float, default=0.35)
    ap.add_argument("--sweep-dir", default="outputs/decoded_sweep")
    args = ap.parse_args()
    if args.worlds < 2 or args.worlds % 2 or args.draws < 2:
        ap.error("worlds must be even and >= 2; draws must be >= 2")
    if args.rules < 1 or args.tickets_per_device < 4 or args.tickets_per_device % 2:
        ap.error("rules must be positive; tickets-per-device must be even and >= 4")
    if not 0 < args.dispute_rate < 0.5:
        ap.error("dispute-rate must be between 0 and 0.5")
    if any(not math.isfinite(x) or x <= 0 for x in args.budgets + args.bins):
        ap.error("budgets and bins must be positive and finite")
    {"simulate": simulate, "llm-check": llm_check,
     "make-sweep": make_sweep}[args.stage](args)


if __name__ == "__main__":
    main()
