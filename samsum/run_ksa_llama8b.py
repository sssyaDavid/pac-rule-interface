"""Run nonprivate KSA, DP-JEM KSA and Gaussian PAC-KSA with local Llama."""

import argparse
import hashlib
import json
import math
import string
from pathlib import Path

import nltk
import numpy as np
import torch
from nltk.corpus import stopwords
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer


MODES = ("no_noise", "dp_jem", "pac")


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("dialogue", "summary")
            ):
                raise ValueError(f"{path}:{line_number}: expected dialogue and summary strings")
            rows.append(row)
    return rows


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class LocalSummarizer:
    def __init__(self, model_path, device, max_new_tokens):
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, local_files_only=True
        ).to(device).eval()

    @torch.inference_mode()
    def generate(self, prompt):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            rendered, return_tensors="pt", add_special_tokens=False
        ).to(self.device)
        output = self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        continuation = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()


def teacher_prompt(dialogue, demonstrations):
    examples = [
        f"Dialogue:\n{row['dialogue']}\nSummary:\n{row['summary']}"
        for row in demonstrations
    ]
    return (
        "Summarize the final dialogue concisely. Return only its summary.\n\n"
        + "\n\n".join(examples)
        + f"\n\nDialogue:\n{dialogue}\nSummary:"
    )


def rewrite_prompt(dialogue, keywords):
    return (
        f"Dialogue:\n{dialogue}\n\n"
        "Summarize the above dialogue with the following word suggestions "
        "ranked by their frequency from high to low:\n"
        f"[{', '.join(keywords)}]\nThe summary is:"
    )


def words(text, ignored):
    # One presence vote per word per teacher. Keep original case.
    return {
        word for word in nltk.word_tokenize(text)
        if word not in ignored and word not in string.punctuation
    }


def teacher_votes(dialogue, answers, ignored):
    # All groups use the query dialogue as the fixed public keyword domain.
    public_prompt = f"{dialogue}\nSummarize the above dialogue:"
    vocabulary = sorted(words(public_prompt, ignored))
    if not vocabulary:
        raise ValueError("The public query has no eligible vocabulary.")
    lookup = {word: column for column, word in enumerate(vocabulary)}
    votes = np.zeros((len(answers), len(vocabulary)), dtype=np.int64)
    for row, answer in enumerate(answers):
        for word in words(answer, ignored):
            if word in lookup:
                votes[row, lookup[word]] = 1
    return vocabulary, votes


def topk(counts, k):
    return np.argsort(-counts, kind="stable")[:k]


def jem_topk(counts, k, epsilon, rng):
    """Sample an ordered top-k list using JEM's max-count-deficit utility.

    Each ordered distinct tuple has weight exp(-epsilon * deficit / 4).
    Sensitivity 2 is used for replacement of one teacher response.
    """
    sorted_counts = np.sort(counts)
    best = counts[topk(counts, k)]
    maximum_deficit = int(best[0] - sorted_counts[0])
    scale = epsilon / 4

    # At threshold t, position i accepts any unused item with
    # count >= best[i] - t. The admissible sets are nested, so the
    # number of feasible tuples is the product of the available set sizes.
    log_weights = np.empty(maximum_deficit + 1)
    for t in range(maximum_deficit + 1):
        eligible = len(counts) - np.searchsorted(sorted_counts, best - t, side="left")
        choices = eligible - np.arange(k)
        log_count = float(np.log(choices).sum())
        # Mixture of nested feasible sets. The telescoping coefficients give
        # every tuple the exact weight exp(-scale * its minimum threshold).
        log_coefficient = -scale * t
        if t < maximum_deficit:
            log_coefficient += math.log(-math.expm1(-scale))
        log_weights[t] = log_count + log_coefficient

    probabilities = np.exp(log_weights - log_weights.max())
    threshold = int(rng.choice(len(probabilities), p=probabilities / probabilities.sum()))

    used = np.zeros(len(counts), dtype=bool)
    selected = []
    for value in best:
        eligible = np.flatnonzero((counts >= value - threshold) & ~used)
        index = int(rng.choice(eligible))
        used[index] = True
        selected.append(index)
    return np.asarray(selected, dtype=np.int64)


def pac_topk(histograms, world, k, budget, rng):
    centered = histograms.astype(np.float64)
    centered -= centered.mean(axis=0)
    _, singular_values, basis = np.linalg.svd(centered, full_matrices=False)
    tolerance = (
        np.finfo(np.float64).eps * max(centered.shape) * singular_values[0]
    )
    active = singular_values > tolerance
    roots = singular_values[active] / math.sqrt(len(histograms))
    if not roots.size:
        return topk(histograms[world], k), 0.0, 0

    # roots = sqrt(eigenvalues of the empirical world covariance).
    noise_variances = roots * roots.sum() / (2 * budget)
    noise = (
        rng.standard_normal(len(roots)) * np.sqrt(noise_variances)
    ) @ basis[active]
    bound = float(np.sum(roots**2 / noise_variances) / 2)
    return topk(histograms[world] + noise, k), bound, int(active.sum())


def generate_cached(cache, model, model_identity, prompt):
    material = f"{model_identity}\n{model.max_new_tokens}\n{prompt}"
    key = hashlib.sha256(material.encode("utf-8")).hexdigest()
    cached = cache.get(key)
    if cached is None:
        cached = model.generate(prompt)
        cache[key] = cached
    return cached


def evaluate_query(index, row, groups, model, cache, model_identity, ignored, scorer, args):
    dialogue = row["dialogue"]
    answers = [
        generate_cached(cache, model, model_identity, teacher_prompt(dialogue, group))
        for group in groups
    ]
    vocabulary, votes = teacher_votes(dialogue, answers, ignored)
    k = min(args.k, len(vocabulary))

    world_rng = np.random.default_rng([args.seed, index, 1])
    subsets = np.stack([
        world_rng.choice(args.teachers, args.teachers_per_world, replace=False)
        for _ in range(args.worlds)
    ])
    histograms = votes[subsets].sum(axis=1)
    # Sample the realized world independently of the calibration noise.
    world = int(world_rng.integers(args.worlds))
    histogram = histograms[world]
    plain = topk(histogram, k)
    private_dp = jem_topk(
        histogram, k, args.jem_epsilon,
        np.random.default_rng([args.seed, index, 2]),
    )
    private_pac, bound, rank = pac_topk(
        histograms, world, k, args.budget,
        np.random.default_rng([args.seed, index, 3]),
    )

    methods = {}
    reference_keywords = set(plain.tolist())
    for name, selection in zip(MODES, (plain, private_dp, private_pac)):
        keywords = [vocabulary[i] for i in selection]
        prediction = generate_cached(
            cache, model, model_identity, rewrite_prompt(dialogue, keywords)
        )
        scores = scorer.score(row["summary"], prediction)
        methods[name] = {
            "keywords": keywords,
            "keyword_overlap_with_no_noise": (
                len(reference_keywords.intersection(selection.tolist())) / k
            ),
            "summary": prediction,
            **{key: value.fmeasure for key, value in scores.items()},
        }
    return {
        "query": index,
        "reference": row["summary"],
        "vocabulary_size": len(vocabulary),
        "keywords_per_group": k,
        "pac_covariance_rank": rank,
        "pac_trace_upper_bound_nats": bound,
        "methods": methods,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--device")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--teachers", type=int, default=16)
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--teachers-per-world", type=int, default=12)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--jem-epsilon", type=float, default=1.65)
    parser.add_argument("--budget", type=float, default=0.02)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", default="outputs/ksa_llama8b/internal_generations.json")
    parser.add_argument("--out", default="outputs/ksa_llama8b/results.json")
    args = parser.parse_args()

    if min(args.limit, args.shots, args.k, args.max_new_tokens) < 1 or args.worlds < 2:
        parser.error("Use positive limit, shots, k and max-new-tokens; worlds >= 2.")
    if not 0 < args.teachers_per_world < args.teachers:
        parser.error("Require 0 < teachers-per-world < teachers.")
    if any(not math.isfinite(x) or x <= 0 for x in (args.jem_epsilon, args.budget)):
        parser.error("Both privacy parameters must be finite and positive.")

    model_path = Path(args.model).resolve()
    if not model_path.is_dir():
        parser.error(f"Local model directory not found: {model_path}")

    train, test = read_jsonl(args.train), read_jsonl(args.test)
    needed = args.teachers * args.shots
    if len(train) < needed or len(test) < args.limit:
        parser.error(f"Need at least {needed} train rows and {args.limit} test rows.")

    # Prevent exact test dialogues from appearing in the teacher pool.
    held_out = {row["dialogue"] for row in test}
    unique_train = {
        row["dialogue"]: row for row in train if row["dialogue"] not in held_out
    }
    pool = list(unique_train.values())
    if len(pool) < needed:
        parser.error(f"Need {needed} unique train dialogues disjoint from test.")

    try:
        ignored = set(stopwords.words("english"))
        nltk.word_tokenize("Check tokenization.")
    except LookupError as error:
        parser.error(f"Install NLTK resources before running: {error}")

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(pool), needed, replace=False).reshape(args.teachers, args.shots)
    groups = [[pool[int(i)] for i in group] for group in indices]

    cache_path = Path(args.cache)
    cache = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = LocalSummarizer(str(model_path), device, args.max_new_tokens)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rows = []
    for query, row in enumerate(test[:args.limit]):
        result = evaluate_query(
            query, row, groups, model, cache, str(model_path), ignored, scorer, args
        )
        rows.append(result)
        write_json(cache_path, cache)
        print(
            f"Query {query + 1}/{args.limit}: "
            f"vocab={result['vocabulary_size']}, PAC rank={result['pac_covariance_rank']}",
            flush=True,
        )

    summary = {
        name: {
            key: float(np.mean([row["methods"][name][key] for row in rows]))
            for key in (
                "rouge1", "rouge2", "rougeL", "keyword_overlap_with_no_noise"
            )
        }
        for name in MODES
    }
    write_json(args.out, {
        "configuration": vars(args),
        "pac_secret": "uniform index in the sampled fixed-size teacher-subset prior",
        "max_per_query_pac_trace_upper_bound_nats": max(
            row["pac_trace_upper_bound_nats"] for row in rows
        ),
        "summary": summary,
        "rows": rows,
    })
    print(json.dumps(summary, indent=2))
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
