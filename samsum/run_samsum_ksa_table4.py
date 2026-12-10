"""Run fixed-group DP-KSA and count-based PAC-KSA on the SAMSum ESA cache."""

import argparse
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rouge_score import rouge_scorer
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import expit

from run_samsum_table4_llama31 import (
    Generator,
    METRICS,
    digest,
    load_data,
    make_worlds,
    score_texts,
    write_json,
)

EPSILONS = (1, 3, 8)
DELTA = 5e-5
TARGET = 0.60

PAPER = {
    "zero_shot": (35.31, 12.65, 27.02),
    "direct_4shot": (43.32, 19.08, 34.78),
    "nonprivate_ksa": (42.40, 15.61, 32.60),
    "dp_jem_eps_1": (40.02, 15.67, 30.46),
    "dp_jem_eps_3": (40.98, 16.49, 31.76),
    "dp_jem_eps_8": (41.21, 16.31, 31.84),
    "dp_ptr_eps_1": (38.54, 14.42, 29.58),
    "dp_ptr_eps_3": (39.09, 14.32, 30.18),
    "dp_ptr_eps_8": (39.71, 14.60, 30.56),
}
MATCHED = ("dp_jem_mia_060", "pac_count_ksa_mia_060")
WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
STOPWORDS = set("""
a an the and or but if then else is are was were be been being
of at by for in on to from with about as into over after before
i me my mine we us our you your he him his she her it its they
them their this that these those do does did doing have has had
can could would should will shall may might must not no yes so
what which who when where why how all some any just very really
""".split())


def tokenize(text):
    return {word.lower() for word in WORD.findall(text)} - STOPWORDS


def public_vocabulary(dialogue):
    # Vocabulary depends on the released query only.
    return sorted(tokenize(dialogue))


def teacher_votes(answers, vocabulary):
    index = {word: j for j, word in enumerate(vocabulary)}
    votes = np.zeros((len(answers), len(vocabulary)), dtype=np.int16)
    for i, answer in enumerate(answers):
        for word in tokenize(answer):
            if word in index:
                votes[i, index[word]] = 1
    return votes


def top_k(counts, k):
    return np.argsort(-counts, kind="stable")[:k]


def random_below(rng, limit):
    """Draw a uniform integer below an arbitrary positive Python integer."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    bits = (limit - 1).bit_length()
    if not bits:
        return 0
    size = (bits + 7) // 8
    mask = (1 << bits) - 1
    while True:
        value = int.from_bytes(rng.bytes(size), "little") & mask
        if value < limit:
            return value


class JointEM:
    """Exact combinatorial sampler for max count-deficit utility.

    At loss <= t, position j allows items whose counts are at least
    sorted_counts[j] - t. These allowed sets are nested. The number of
    ordered, distinct tuples is the product of the available choices.
    """

    def __init__(self, counts, k):
        self.counts = np.asarray(counts, dtype=int)
        self.k = k
        self.order = top_k(self.counts, len(self.counts))
        sorted_counts = self.counts[self.order]
        self.losses = sorted_counts[:k, None] - sorted_counts[None, :]
        thresholds = np.unique(np.maximum(self.losses, 0))
        self.shells = []
        previous_sizes = np.zeros(k, dtype=int)
        previous_total = 0
        positions = np.arange(k)
        for threshold in thresholds:
            sizes = (self.losses <= threshold).sum(axis=1)
            total = math.prod(int(n) for n in sizes - positions)
            shell_count = total - previous_total
            if shell_count > 0:
                self.shells.append(
                    (int(threshold), shell_count, sizes.copy(), previous_sizes.copy())
                )
            previous_sizes, previous_total = sizes, total

    def sample(self, epsilon, rng):
        # Replacement may change a word count and an order statistic by
        # one each, so the utility sensitivity is at most two.
        logs = np.asarray([
            math.log(shell_count) - epsilon * threshold / 4
            for threshold, shell_count, _, _ in self.shells
        ])
        _, _, sizes, old_sizes = self.shells[
            int(np.argmax(logs + rng.gumbel(size=len(logs))))
        ]

        # Sample uniformly from the selected shell. For each eligible
        # extension, count completions in the larger feasible set and
        # subtract those also in the preceding feasible set.
        selected = []
        used = set()
        in_old = True
        for j in range(self.k):
            all_suffix = math.prod(
                int(sizes[t]) - t for t in range(j + 1, self.k)
            )
            old_suffix = math.prod(
                max(0, int(old_sizes[t]) - t) for t in range(j + 1, self.k)
            )
            choices = []
            total = 0
            for index in range(int(sizes[j])):
                if index in used:
                    continue
                still_old = in_old and index < old_sizes[j]
                weight = all_suffix - (old_suffix if still_old else 0)
                if weight:
                    total += weight
                    choices.append((total, index, still_old))
            draw = random_below(rng, total)
            _, index, in_old = next(choice for choice in choices if draw < choice[0])
            used.add(index)
            selected.append(int(self.order[index]))
        return selected


def ptr_top_k(counts, k, epsilon, delta, rng):
    # Each record replacement changes the boundary gap by at most two.
    # For gaps <= 2, the probability of releasing the set is at most delta.
    ranked = top_k(counts, k + 1)
    gap = int(counts[ranked[k - 1]] - counts[ranked[k]])
    scale = 2 / epsilon
    threshold = 2 + scale * math.log(0.5 / delta)
    if gap + rng.laplace(scale=scale) <= threshold:
        return None
    return ranked[:k].tolist()


def match_jem(masks, queries):
    """Calibrate the pure-DP JEM session to the same finite-world MIA bound."""
    masks = masks.astype(np.float64)
    active = int(masks[0].sum())
    # A swap replaces one active teacher with one inactive teacher.
    swaps = np.rint(active - masks @ masks.T).astype(int)
    distances = []
    for col in range(masks.shape[1]):
        absent = np.flatnonzero(masks[:, col] == 0)
        present = np.flatnonzero(masks[:, col] == 1)
        costs = swaps[np.ix_(absent, present)]
        rows, cols = linear_sum_assignment(costs)
        distances.append(costs[rows, cols])
    distances = np.asarray(distances)

    def risk(session_epsilon):
        return float(expit(session_epsilon * distances).mean(axis=1).max())

    epsilon = brentq(lambda value: risk(value) - TARGET, 0, 10)
    return epsilon / queries, risk(epsilon)


def pac_release(counts, world_indices, budget, rng):
    centered = counts - counts.mean(axis=0)
    if not np.any(centered):
        return counts[world_indices]
    _, singular, right = np.linalg.svd(
        centered / math.sqrt(len(counts)), full_matrices=False
    )
    keep = singular > 0
    singular = singular[keep]
    std = np.sqrt(singular * singular.sum() / (2 * budget))
    noise = (rng.standard_normal((len(world_indices), len(std))) * std) @ right[keep]
    return counts[world_indices] + noise


def prompt_for_keywords(generator, dialogue, words):
    return generator.render(
        f"Dialogue:\n{dialogue}\n\n"
        f"Suggested keywords in priority order: {', '.join(words)}\n\n"
        "Summarize the above dialogue. Use the keywords when supported by "
        "the dialogue. Return only the summary."
    )


def restore_data(config):
    paths = SimpleNamespace(
        train=Path(config["train_path"]) if config["train_path"] else None,
        test=Path(config["test_path"]) if config["test_path"] else None,
        queries=config["queries"],
    )
    train, test = load_data(paths)
    rng = np.random.default_rng(config["seed"])
    selected = rng.choice(len(test), config["queries"], replace=False)
    queries = [
        {
            "id": str(test[i].get("id", i)),
            "dialogue": test[i]["dialogue"],
            "summary": test[i]["summary"],
        }
        for i in selected
    ]
    if digest(train) != config["train_sha256"]:
        raise ValueError("The training data differs from the ESA cache configuration.")
    if digest(queries) != config["test_selection_sha256"]:
        raise ValueError("The test queries differ from the ESA cache configuration.")
    return queries


def evaluate_query(query, cached, masks, worlds, args, generator, scorer,
                   matched_epsilon, pac_budget, rng):
    answers = cached["teachers"]
    vocabulary = public_vocabulary(query["dialogue"])
    reference = query["summary"]
    zero = score_texts(reference, [cached["zero"]], scorer)[0]
    direct = score_texts(reference, answers, scorer).mean(axis=0)
    votes = teacher_votes(answers, vocabulary)
    counts = masks.astype(np.int16) @ votes
    k = min(args.k, len(vocabulary))
    releases = {name: [] for name in (*PAPER, *MATCHED)
                if name not in ("zero_shot", "direct_4shot")}

    # An empty domain uses zero-shot. If the domain fits entirely within k,
    # use public alphabetical order in every arm.
    if len(vocabulary) <= args.k:
        for method in releases:
            release = tuple(range(k)) if k else None
            releases[method] = [release] * len(worlds)
    else:
        pac_counts = pac_release(counts, worlds, pac_budget, rng)
        samplers = {}
        session_length = args.query_count
        for i, world in enumerate(worlds):
            world = int(world)
            row = counts[world]
            if world not in samplers:
                samplers[world] = JointEM(row, k)
            sampler = samplers[world]

            releases["nonprivate_ksa"].append(tuple(top_k(row, k)))
            for epsilon in EPSILONS:
                step = epsilon / session_length
                releases[f"dp_jem_eps_{epsilon}"].append(
                    tuple(sampler.sample(step, rng))
                )
                ptr = ptr_top_k(row, k, step, DELTA / session_length, rng)
                # PTR certifies the set. Publish its order using public
                # vocabulary indices so private ranks do not bypass the test.
                releases[f"dp_ptr_eps_{epsilon}"].append(
                    tuple(sorted(ptr)) if ptr is not None else None
                )
            releases["dp_jem_mia_060"].append(
                tuple(sampler.sample(matched_epsilon, rng))
            )
            releases["pac_count_ksa_mia_060"].append(tuple(top_k(pac_counts[i], k)))

    unique = sorted({release for values in releases.values()
                     for release in values if release is not None})
    prompts = [
        prompt_for_keywords(generator, query["dialogue"], [vocabulary[j] for j in key])
        for key in unique
    ]
    summaries = generator.generate(prompts, sample=False)
    scored = dict(zip(unique, score_texts(reference, summaries, scorer)))
    scored[None] = zero

    result = {
        "zero_shot": zero.tolist(),
        "direct_4shot": direct.tolist(),
    }
    for method, values in releases.items():
        result[method] = np.mean([scored[key] for key in values], axis=0).tolist()

    return {
        "id": query["id"],
        "scores": result,
        "public_vocab_size": len(vocabulary),
        "ptr_answer_rate": {
            str(eps): sum(key is not None for key in releases[f"dp_ptr_eps_{eps}"]) / len(worlds)
            for eps in EPSILONS
        },
    }


def report(args, configuration, rows):
    methods = (*PAPER, *MATCHED)
    arrays = {
        name: 100 * np.asarray([row["scores"][name] for row in rows])
        for name in methods
    }
    averages = {name: array.mean(axis=0).tolist() for name, array in arrays.items()}
    diff = arrays[MATCHED[1]] - arrays[MATCHED[0]]
    resamples = np.random.default_rng(args.seed + 1).integers(
        len(rows), size=(5000, len(rows))
    )
    bounds = np.quantile(diff[resamples].mean(axis=1), [0.025, 0.975], axis=0)
    result = {
        "configuration": configuration,
        "completed_queries": len(rows),
        "metric_order": METRICS,
        "llama_scores": averages,
        "paper_davinci_scores": PAPER,
        "pac_minus_matched_jem": {
            metric: {
                "difference": float(diff[:, i].mean()),
                "query_bootstrap_ci95_given_sampled_worlds": bounds[:, i].tolist(),
            }
            for i, metric in enumerate(METRICS)
        },
        "mean_ptr_answer_rate": {
            str(eps): float(np.mean([row["ptr_answer_rate"][str(eps)] for row in rows]))
            for eps in EPSILONS
        },
        "per_query": rows,
    }
    write_json(args.out / "summary.json", result)

    lines = [
        "| Method | Llama R-1 | Llama R-2 | Llama R-L | Paper Davinci R-L |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in methods:
        a, b, c = averages[name]
        paper = f"{PAPER[name][2]:.2f}" if name in PAPER else "—"
        lines.append(f"| {name} | {a:.2f} | {b:.2f} | {c:.2f} | {paper} |")
    low, high = bounds[:, 2]
    lines.append(
        f"\nMatched PAC minus JEM ROUGE-L: {diff[:, 2].mean():+.2f} "
        f"(query bootstrap 95% CI [{low:+.2f}, {high:+.2f}])."
    )
    table = "\n".join(lines) + "\n"
    (args.out / "table.md").write_text(table)
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esa-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--sessions", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=173)
    args = parser.parse_args()
    if min(args.k, args.sessions, args.batch) < 1:
        parser.error("k, sessions, and batch must be positive.")

    source = json.loads((args.esa_dir / "config.json").read_text())
    queries = restore_data(source)
    args.query_count = len(queries)
    args.model = source["model"]
    args.max_new_tokens = source["max_new_tokens"]
    args.max_input_tokens = source["max_input_tokens"]

    masks = make_worlds(source["seed"] + 1)
    matched_epsilon, matched_bound = match_jem(masks, args.query_count)
    total_budget = math.log(2) + TARGET * math.log(TARGET) + (1 - TARGET) * math.log(1 - TARGET)
    pac_budget = total_budget / args.query_count
    worlds = np.random.default_rng(args.seed).integers(len(masks), size=args.sessions)

    args.out.mkdir(parents=True, exist_ok=True)
    query_dir = args.out / "per_query"
    query_dir.mkdir(exist_ok=True)
    inputs = [
        args.esa_dir / "text_cache" / f"{i:04d}.json"
        for i in range(args.query_count)
    ]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"ESA text cache missing {len(missing)} files: {missing[:3]}")

    configuration = {
        "esa_dir": str(args.esa_dir.resolve()),
        "esa_config_sha256": digest(source),
        "model": args.model,
        "queries": args.query_count,
        "worlds": len(masks),
        "teachers_per_world": int(masks[0].sum()),
        "evaluation_session_draws": args.sessions,
        "sampled_worlds": worlds.tolist(),
        "seed": args.seed,
        "batch": args.batch,
        "k": args.k,
        "candidate_domain": "words in the public query, with stopwords filtered",
        "dp_epsilons_per_session": EPSILONS,
        "dp_ptr_delta_per_session": DELTA,
        "dp_accounting": "basic composition without subsampling amplification",
        "dp_ptr_variant": "fixed k, noisy gap test, public order, zero-shot fallback",
        "matched_jem_epsilon_per_query": matched_epsilon,
        "matched_jem_membership_upper_bound": matched_bound,
        "pac_mi_budget_per_session_nats": total_budget,
        "pac_mi_budget_per_query_nats": pac_budget,
    }
    config_file = args.out / "config.json"
    if config_file.exists() and digest(json.loads(config_file.read_text())) != digest(configuration):
        raise ValueError("Output directory uses a different configuration.")
    write_json(config_file, configuration)

    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    generator = None
    rows = []
    for i, (query, input_file) in enumerate(zip(queries, inputs)):
        result_file = query_dir / f"{i:04d}.json"
        if result_file.exists():
            result = json.loads(result_file.read_text())
            if result["id"] != query["id"]:
                raise ValueError(f"Result ID mismatch at query {i}.")
        else:
            cached = json.loads(input_file.read_text())
            if cached["id"] != query["id"] or len(cached["teachers"]) != masks.shape[1]:
                raise ValueError(f"Text cache mismatch at query {i}.")
            if generator is None:
                generator = Generator(args)
            result = evaluate_query(
                query, cached, masks, worlds, args, generator, scorer,
                matched_epsilon, pac_budget,
                np.random.default_rng([args.seed, i, 73]),
            )
            write_json(result_file, result)
        rows.append(result)
        print(f"Completed {i + 1}/{args.query_count}: {query['id']}", flush=True)

    report(args, configuration, rows)


if __name__ == "__main__":
    main()
