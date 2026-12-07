"""Cached text extraction and a five-way PAC rule release pilot."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


DEVICES = ("pump", "valve")
TIMES = (15, 20, 30)
ACTIONS = ("dispatch", "ticket", "monitor")
FAMILIES = ("cooling", "intake", "return", "reserve")
# Each slot is one categorical marginal. Slots are tied to named devices.
SLOTS = tuple(
    (device, field, values)
    for device in DEVICES
    for field, values in (
        ("threshold", TIMES),
        ("backup_unavailable", (False, True)),
        ("action", ACTIONS),
    )
)
DIM = sum(len(values) for _, _, values in SLOTS)
PAC_NAMES = ("isotropic_pac", "diagonal_pac", "joint_pac")


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_data(args):
    if args.tickets_per_device < 4 or args.tickets_per_device % 2:
        raise ValueError("--tickets-per-device must be even and at least 4")

    rng = np.random.default_rng(args.seed)
    data = []
    for rule_id in range(args.rules):
        family = FAMILIES[rule_id % len(FAMILIES)]
        gold, tickets = {}, []
        for device in DEVICES:
            # Each device has a majority rule and a disputed alternative.
            # A disputed report can change related fields together.
            threshold, alt_threshold = rng.choice(TIMES, 2, replace=False)
            action, alt_action = rng.choice(ACTIONS, 2, replace=False)
            needs_backup = bool(rng.integers(2))
            gold[device] = [int(threshold), needs_backup, str(action)]
            alternative = [int(alt_threshold), not needs_backup, str(alt_action)]
            for _ in range(args.tickets_per_device):
                fields = gold[device] if rng.random() < 0.72 else alternative
                minutes, backup, operation = fields
                condition = (
                    "only if the backup is unavailable"
                    if backup else "regardless of whether the backup is available"
                )
                # Wording variation is independent of majority/disputed status.
                templates = (
                    f"For the {device}, after {minutes} minutes of continuous alarm, "
                    f"the approved action is {operation}, {condition}.",
                    f"The {device} procedure calls for {operation} once the alarm "
                    f"has persisted for {minutes} minutes, {condition}.",
                    f"An alarm lasting at least {minutes} minutes on the {device} "
                    f"triggers {operation}, {condition}.",
                )
                tickets.append({
                    "device": device,
                    "text": f"{family.capitalize()} operations note. "
                            + templates[int(rng.integers(len(templates)))],
                    "gold": fields,
                })
        data.append({"rule_id": rule_id, "family": family, "gold": gold,
                     "tickets": tickets})
    dump(args.data, data)
    print(f"Saved {len(data)} rule families/cases to {args.data}")


def extract_json(text):
    decoder = json.JSONDecoder()
    for offset, char in enumerate(text):
        if char != "{":
            continue
        try:
            row, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        threshold = row.get("threshold")
        backup = row.get("backup_unavailable")
        action = row.get("action")
        if (type(threshold) is int and threshold in TIMES
                and type(backup) is bool and action in ACTIONS):
            return [threshold, backup, action]
    return None


def open_model(args):
    import torch
    from probe_rule_interface import LocalLM

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lm = LocalLM(args.model, device)

    def generate(instruction, max_tokens):
        messages = [{"role": "user", "content": instruction}]
        prompt = lm.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        return lm.generate(prompt, max_tokens=max_tokens)

    return generate


def extract(args):
    data = read(args.data)
    cache_path = Path(args.cache)
    cache = read(cache_path) if cache_path.exists() else {}
    generate = None
    for case in data:
        for ticket in case["tickets"]:
            instruction = (
                'Extract three fields from this note. Return only JSON with keys '
                '"threshold", "backup_unavailable", and "action". '
                'threshold is 15, 20, or 30. backup_unavailable is true if and '
                'only if the backup must be unavailable. '
                'action is "dispatch", "ticket", or "monitor".\n\n'
                + ticket["text"]
            )
            key = hashlib.sha256(
                (args.model + "\n" + instruction).encode()
            ).hexdigest()
            if key not in cache:
                if generate is None:
                    generate = open_model(args)
                raw = generate(instruction, 96)
                cache[key] = {"raw": raw, "fields": extract_json(raw)}
            fields = cache[key]["fields"]
            if fields is None:
                # The first completion sometimes lists several hypothetical
                # notes or stops before the JSON object is closed.
                repair = (
                    "Convert this one support note into one JSON object. "
                    'Use keys "threshold", "backup_unavailable", and "action". '
                    "threshold is 15, 20, or 30. backup_unavailable is true "
                    "only if the note requires the backup to be unavailable. "
                    'action is "dispatch", "ticket", or "monitor". '
                    "Do not invent other notes. Output the JSON object only.\n\n"
                    + ticket["text"]
                )
                repair_key = hashlib.sha256(
                    (args.model + "\nrepair\n" + repair).encode()
                ).hexdigest()
                if repair_key not in cache:
                    if generate is None:
                        generate = open_model(args)
                    raw = generate(repair, 256)
                    cache[repair_key] = {"raw": raw, "fields": extract_json(raw)}
                fields = cache[repair_key]["fields"]
            ticket["extracted"] = fields
        dump(args.cache, cache)
        print(f"Extracted case {case['rule_id']}", flush=True)

    tickets = [ticket for case in data for ticket in case["tickets"]]
    valid = sum(ticket["extracted"] is not None for ticket in tickets)
    correct = sum(ticket["extracted"] == ticket["gold"] for ticket in tickets)
    dump(args.extracted, data)
    print(f"Valid JSON: {valid}/{len(tickets)}")
    print(f"All three fields correct: {correct}/{len(tickets)}")


def device_vector(fields):
    return np.concatenate([
        np.array([float(value == observed) for value in values])
        for observed, values in zip(fields, (TIMES, (False, True), ACTIONS))
    ])


def build_worlds(case, count, rng):
    blocks = []
    for device in DEVICES:
        rows = [ticket for ticket in case["tickets"] if ticket["device"] == device]
        vectors = np.array([device_vector(ticket["extracted"]) for ticket in rows])
        half = len(rows) // 2
        masks = np.zeros((count, len(rows)), dtype=bool)
        # Complements make each member bit balanced in the finite prior.
        for i in range(0, count, 2):
            indices = rng.choice(len(rows), half, replace=False)
            masks[i, indices] = True
            masks[i + 1] = ~masks[i]
        blocks.append((masks @ vectors / half, masks))

    values = np.concatenate([block[0] for block in blocks], axis=1)
    members = np.concatenate([block[1] for block in blocks], axis=1)
    return values, members


def decode(values):
    # A deterministic, legal schema shared by every mechanism.
    offset = 0
    labels = []
    for _, _, candidates in SLOTS:
        width = len(candidates)
        labels.append(values[..., offset:offset + width].argmax(axis=-1))
        offset += width
    sizes = tuple(len(candidates) for _, _, candidates in SLOTS)
    return np.ravel_multi_index(tuple(labels), sizes)


def rule_json(code):
    sizes = tuple(len(values) for _, _, values in SLOTS)
    indices = np.unravel_index(int(code), sizes)
    result = {device: {} for device in DEVICES}
    for index, (device, field, values) in zip(indices, SLOTS):
        result[device][field] = values[index]
    return result


def rule_action(rule, device, duration, backup_available):
    row = rule[device]
    if duration < row["threshold"]:
        return "noop"
    if row["backup_unavailable"] and backup_available:
        return "noop"
    return row["action"]


def questions(case):
    # Each query contains both devices and asks for the two actions jointly.
    gold = {
        device: dict(zip(("threshold", "backup_unavailable", "action"),
                         case["gold"][device]))
        for device in DEVICES
    }
    cases = []
    for offsets in itertools.product((-3, 0, 3), repeat=2):
        for backups in itertools.product((False, True), repeat=2):
            state = {
                device: [gold[device]["threshold"] + delta, backup]
                for device, delta, backup in zip(DEVICES, offsets, backups)
            }
            # Exclude cases in which both gold actions are trivial no-ops.
            target = [rule_action(gold, d, *state[d]) for d in DEVICES]
            if target != ["noop", "noop"]:
                cases.append({"state": state, "gold": target})
    return cases


def executor_score(code, tasks):
    rule = rule_json(code)
    return float(np.mean([
        [rule_action(rule, d, *task["state"][d]) for d in DEVICES] == task["gold"]
        for task in tasks
    ]))


def gaussian_draws(values, budget, standard):
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / len(values)
    eigenvalues, basis = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0)
    # Numerical tolerance only removes roundoff-scale eigendirections.
    tol = np.finfo(float).eps * DIM * eigenvalues.max()
    eigenvalues[eigenvalues <= tol] = 0
    diag = np.maximum(np.diag(covariance), 0)
    isotropic_var = np.trace(covariance) / (2 * budget)
    diagonal_var = np.sqrt(diag) * np.sqrt(diag).sum() / (2 * budget)
    joint_var = np.sqrt(eigenvalues) * np.sqrt(eigenvalues).sum() / (2 * budget)
    mean = values[:, None, :]

    yield "isotropic_pac", mean + standard * math.sqrt(isotropic_var)
    yield "diagonal_pac", mean + standard * np.sqrt(diagonal_var)
    yield "joint_pac", mean + (standard * np.sqrt(joint_var)) @ basis.T


def channel_metrics(codes, members):
    # Estimate the released JSON channel, averaging over noise draws per world.
    # In deterministic methods this is exact for the finite world prior.
    worlds, draws = codes.shape
    _, index = np.unique(codes, return_inverse=True)
    cells = int(index.max()) + 1
    counts = np.zeros((worlds, cells), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(worlds), draws), index.ravel()), 1)
    channel = counts / draws
    marginal = channel.mean(axis=0)

    def relative_entropy(joint, independent):
        positive = joint > 0
        denominator = np.broadcast_to(independent, joint.shape)
        return float(np.sum(joint[positive] * np.log(
            joint[positive] / denominator[positive]
        )))

    full_mi = relative_entropy(channel / worlds, marginal / worlds)
    yes = members.T.astype(float) @ channel / worlds
    no = np.maximum(marginal - yes, 0)
    attack = np.maximum(yes, no).sum(axis=1)
    member_mi = [
        relative_entropy(np.stack([a, b]), marginal / 2)
        for a, b in zip(yes, no)
    ]
    return {
        "world_mi_nats": full_mi,
        "mean_membership_mi_nats": float(np.mean(member_mi)),
        "max_membership_mi_nats": float(np.max(member_mi)),
        "mean_membership_attack": float(attack.mean()),
        "max_membership_attack": float(attack.max()),
    }


def simulate(args):
    data = read(args.extracted)
    rng = np.random.default_rng(args.seed)
    results, llm_cases = [], []
    for case in data:
        if any(ticket["extracted"] is None for ticket in case["tickets"]):
            raise ValueError(
                f"Case {case['rule_id']} has invalid extraction. "
                "Inspect the cached output before comparing mechanisms."
            )
        values, members = build_worlds(case, args.worlds, rng)
        tasks = questions(case)
        scores = {}
        row = {
            "rule_id": case["rule_id"],
            "family": case["family"],
            "world_variance_trace": float(np.var(values, axis=0).sum()),
            # Task gold does not depend on which sampled world is used.
            "gold_only_membership_attack": 0.5,
            "methods": {},
        }

        def record(name, codes, bound=None):
            histogram = Counter(codes.ravel().tolist())
            for code in histogram.keys() - scores.keys():
                scores[code] = executor_score(code, tasks)
            metrics = channel_metrics(codes, members)
            metrics["executor_accuracy"] = sum(
                scores[code] * n for code, n in histogram.items()
            ) / codes.size
            metrics["world_mi_upper_bound_nats"] = bound
            row["methods"][name] = metrics
            return codes

        codes = {
            "no_noise": record("no_noise", decode(values[:, None, :])),
        }
        for width in args.bins:
            key = f"bucket_{width:g}"
            bucketed = np.round(values / width) * width
            codes[key] = record(key, decode(bucketed[:, None, :]))

        for budget in args.budgets:
            standard = rng.standard_normal((args.worlds, args.draws, DIM))
            for method, published in gaussian_draws(values, budget, standard):
                key = f"{method}_{budget:g}"
                codes[key] = record(key, decode(published), bound=budget)

        # Choose a fixed sample of cases, worlds and tasks before seeing scores.
        # One release per selected world is reused across its downstream tasks.
        if len(llm_cases) < args.llm_cases:
            sample_id = case["rule_id"]
            sample_rng = np.random.default_rng(args.seed + 10000 + sample_id)
            world = int(sample_rng.integers(args.worlds))
            task_ids = sample_rng.choice(len(tasks), min(4, len(tasks)), replace=False)
            llm_cases.append({
                "rule_id": sample_id,
                "tasks": [tasks[i] for i in task_ids],
                "interfaces": {
                    key: rule_json(out[world, 0]) for key, out in codes.items()
                },
            })
        results.append(row)
        if len(results) % 4 == 0:
            print(f"Simulated {len(results)}/{len(data)} rules", flush=True)

    summary = {}
    for mode in results[0]["methods"]:
        rows = [case["methods"][mode] for case in results]
        summary[mode] = {
            "mean_executor_accuracy": float(np.mean([r["executor_accuracy"] for r in rows])),
            "mean_world_mi_nats": float(np.mean([r["world_mi_nats"] for r in rows])),
            "mean_membership_attack": float(np.mean([r["mean_membership_attack"] for r in rows])),
            "worst_rule_max_membership_attack": max(r["max_membership_attack"] for r in rows),
            "worst_rule_max_membership_mi_nats": max(r["max_membership_mi_nats"] for r in rows),
            "world_mi_upper_bound_nats": rows[0]["world_mi_upper_bound_nats"],
        }
    dump(args.out, {
        "seed": args.seed, "sampled_worlds_per_rule": args.worlds,
        "draws_per_world": args.draws, "summary": summary, "per_rule": results,
    })
    dump(args.llm_input, llm_cases)
    print(json.dumps(summary, indent=2))


def llm_eval(args):
    cases = read(args.llm_input)
    if not cases:
        raise ValueError("No downstream cases. Set --llm-cases when simulating.")
    generate = open_model(args)
    rows = []
    for case in cases:
        for method, rule in case["interfaces"].items():
            for task in case["tasks"]:
                prompt = (
                    "Apply the rules separately to the pump and the valve. "
                    "Return only a JSON list of two strings in pump, valve order. "
                    'Each string must be "noop", "dispatch", "ticket", or "monitor". '
                    "Use noop if the time threshold or the backup requirement "
                    "is not met. In each state pair, the first value is duration "
                    "in minutes and the second value is backup availability.\n"
                    f"Rules: {json.dumps(rule)}\n"
                    f"State: {json.dumps(task['state'])}"
                )
                raw = generate(prompt, 64)
                start, end = raw.find("["), raw.find("]")
                try:
                    pred = (
                        json.loads(raw[start:end + 1])
                        if 0 <= start < end else None
                    )
                except json.JSONDecodeError:
                    pred = None
                rows.append({
                    "rule_id": case["rule_id"], "method": method,
                    "correct": pred == task["gold"],
                    "executor_correct": [
                        rule_action(rule, d, *task["state"][d])
                        for d in DEVICES
                    ] == task["gold"],
                    "gold": task["gold"], "raw": raw,
                })
        print(f"Downstream case {case['rule_id']} done", flush=True)

    summary = {}
    for method in cases[0]["interfaces"]:
        subset = [r for r in rows if r["method"] == method]
        summary[method] = {
            "tasks": len(subset),
            "llm_accuracy": float(np.mean([r["correct"] for r in subset])),
            "executor_accuracy": float(np.mean([r["executor_correct"] for r in subset])),
        }
    dump(args.llm_out, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


def main():
    import math
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("make", "extract", "simulate", "llm"))
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rules", type=int, default=8)
    ap.add_argument("--tickets-per-device", type=int, default=24)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.1])
    ap.add_argument("--bins", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--llm-cases", type=int, default=4)
    ap.add_argument("--data", default="outputs/joint_tickets.json")
    ap.add_argument("--cache", default="outputs/joint_extraction_cache.json")
    ap.add_argument("--extracted", default="outputs/joint_extracted.json")
    ap.add_argument("--out", default="outputs/joint_pac_results.json")
    ap.add_argument("--llm-input", default="outputs/joint_llm_input.json")
    ap.add_argument("--llm-out", default="outputs/joint_llm_results.json")
    args = ap.parse_args()
    if args.rules < 1 or args.draws < 1 or args.llm_cases < 0:
        ap.error("rules and draws must be positive; llm-cases must be nonnegative")
    if args.worlds < 2 or args.worlds % 2:
        ap.error("worlds must be an even integer >= 2")
    if any(not math.isfinite(x) or x <= 0 for x in args.budgets + args.bins):
        ap.error("budgets and bin widths must be positive and finite")
    {"make": make_data, "extract": extract,
     "simulate": simulate, "llm": llm_eval}[args.stage](args)


if __name__ == "__main__":
    main()
