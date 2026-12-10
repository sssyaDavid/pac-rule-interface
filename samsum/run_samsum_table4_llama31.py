"""SAMSum Table 4 conditions and a paired mean-embedding PAC–ESA comparison."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import log_ndtr, ndtr

METRICS = ("rouge1", "rouge2", "rougeL")
PAPER_ESA = {
    "zero_shot": [35.31, 12.65, 27.02],
    "dp_esa_eps_1": [38.21, 14.55, 29.85],
    "dp_esa_eps_3": [38.92, 15.18, 30.86],
    "dp_esa_eps_8": [39.62, 15.43, 31.24],
    "nonprivate_esa": [40.27, 16.52, 32.29],
    "direct_4shot": [43.32, 19.08, 34.78],
}
N_TEACHERS = 100
N_CANDIDATES = 100
N_WORLDS = 128
SHOTS = 4
DELTA = 5e-5
TARGET = 0.60


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def read_jsonl(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def load_data(args):
    if args.train:
        train, test = read_jsonl(args.train), read_jsonl(args.test)
    else:
        from datasets import load_dataset

        data = load_dataset("knkarthick/samsum")
        train, test = list(data["train"]), list(data["test"])

    for rows in (train, test):
        if not rows or any(
            not isinstance(row.get("dialogue"), str)
            or not isinstance(row.get("summary"), str)
            for row in rows
        ):
            raise ValueError("Each SAMSum row must have dialogue and summary strings.")

    test_dialogues = {" ".join(row["dialogue"].split()) for row in test}
    train = [
        row for row in train
        if " ".join(row["dialogue"].split()) not in test_dialogues
    ]
    if len(train) < 2 * N_TEACHERS * SHOTS or len(test) < args.queries:
        raise ValueError("Need at least 800 distinct train rows by index and enough test rows.")
    return train, test


def digest(rows):
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def make_worlds(seed):
    rng = np.random.default_rng(seed)
    masks = []
    seen = set()
    while len(masks) < N_WORLDS:
        mask = np.zeros(2 * N_TEACHERS, dtype=np.int8)
        mask[rng.choice(len(mask), N_TEACHERS, replace=False)] = 1
        inverse = 1 - mask
        if mask.tobytes() in seen:
            continue
        masks.extend((mask, inverse))
        seen.update((mask.tobytes(), inverse.tobytes()))
    return np.asarray(masks)


def composed_gaussian_sigma(epsilon, delta, sensitivity, queries):
    """Exact Gaussian trade-off for fixed-group composition."""
    def delta_for_mu(mu):
        first = ndtr(mu / 2 - epsilon / mu)
        second = math.exp(epsilon + log_ndtr(-mu / 2 - epsilon / mu))
        return first - second

    mu = brentq(lambda value: delta_for_mu(value) - delta, 1e-5, 100)
    return sensitivity * math.sqrt(queries) / mu


def membership_matched_sigma(masks, queries):
    """Finite-prior, whole-session bound via a coupling for each membership bit."""
    # Changing h active-slot indicators changes the normalized mean by at
    # most h / N_TEACHERS. Candidate vectors and masks are fixed.
    masks_float = masks.astype(np.float64)
    overlap = masks_float @ masks_float.T
    hamming = 2 * (N_TEACHERS - overlap)
    sensitivities = []
    for teacher in range(masks.shape[1]):
        absent = np.flatnonzero(masks[:, teacher] == 0)
        present = np.flatnonzero(masks[:, teacher] == 1)
        costs = hamming[np.ix_(absent, present)]
        left, right = linear_sum_assignment(costs)
        sensitivities.append(
            math.sqrt(queries) * costs[left, right] / N_TEACHERS
        )
    distances = np.asarray(sensitivities)

    def bound(sigma):
        return float(ndtr(distances / (2 * sigma)).mean(axis=1).max())

    high = float(distances.max() / (2 * 0.01))
    sigma = brentq(lambda value: bound(value) - TARGET, 1e-9, high)
    return sigma, bound(sigma)


def prompt(dialogue, examples):
    sections = [
        f"Dialogue:\n{row['dialogue']}\nSummary: {row['summary']}"
        for row in examples
    ]
    sections.append(
        f"Dialogue:\n{dialogue}\n"
        "Summarize the above dialogue. Return only the summary."
    )
    return "\n\n".join(sections)


class Generator:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Launch this on the GPU server.")
        self.torch = torch
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype
        ).to("cuda").eval()
        self.end_ids = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot is not None and eot != self.tokenizer.unk_token_id:
            self.end_ids.append(eot)

    def render(self, text):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate(self, prompts, sample):
        outputs = []
        for start in range(0, len(prompts), self.args.batch):
            batch = prompts[start:start + self.args.batch]
            tokens = self.tokenizer(
                batch, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            if tokens.input_ids.shape[1] > self.args.max_input_tokens:
                raise ValueError(
                    f"Prompt exceeds --max-input-tokens={self.args.max_input_tokens}. "
                    "Increase the limit if supported by available GPU memory."
                )
            options = {
                "max_new_tokens": self.args.max_new_tokens,
                "do_sample": sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.end_ids,
            }
            if sample:
                options.update(temperature=0.7, top_p=0.95)
            with self.torch.inference_mode():
                predictions = self.model.generate(**tokens, **options)
            continuation = predictions[:, tokens.input_ids.shape[1]:]
            outputs.extend(
                text.strip()
                for text in self.tokenizer.batch_decode(
                    continuation, skip_special_tokens=True
                )
            )
        return outputs


def generate_query(args, index, query, train, generator):
    rng = np.random.default_rng([args.seed, index])
    generator.torch.manual_seed(args.seed + index)
    # Disjoint, randomly assigned 4-shot groups. Each world activates 100.
    example_ids = rng.choice(
        len(train), 2 * N_TEACHERS * SHOTS, replace=False
    ).reshape(2 * N_TEACHERS, SHOTS)
    zero_prompt = generator.render(prompt(query["dialogue"], []))
    teacher_prompts = [
        generator.render(prompt(query["dialogue"], [train[i] for i in group]))
        for group in example_ids
    ]
    zero = generator.generate([zero_prompt], sample=False)[0]
    candidates = [zero] + generator.generate(
        [zero_prompt] * (N_CANDIDATES - 1), sample=True
    )
    teachers = generator.generate(teacher_prompts, sample=False)
    return {
        "id": query["id"],
        "zero": zero,
        "candidates": candidates,
        "teachers": teachers,
    }


def score_texts(reference, texts, scorer):
    rows = []
    for text in texts:
        score = scorer.score(reference, text)
        rows.append([score[key].fmeasure for key in METRICS])
    return np.asarray(rows)


def evaluate_query(args, index, cached, reference, encoder, scorer, masks,
                   dp_sigmas, matched_sigma, budget, sessions):
    teacher_count = masks.shape[1]
    candidate_count = len(cached["candidates"])
    nonempty_teacher = [bool(text.strip()) for text in cached["teachers"]]
    if not any(nonempty_teacher) or not any(text.strip() for text in cached["candidates"]):
        raise ValueError(f"Empty generation cache at query {index}.")
    texts = cached["teachers"] + cached["candidates"]
    embedded = encoder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float64)
    teachers = embedded[:teacher_count]
    teachers[np.logical_not(nonempty_teacher)] = 0
    candidates = embedded[teacher_count:]
    if len(candidates) != candidate_count:
        raise ValueError("Cached teacher and candidate dimensions do not match.")

    means = (masks @ teachers) / N_TEACHERS
    active = means[sessions]
    candidate_scores = score_texts(reference, cached["candidates"], scorer)
    teacher_scores = score_texts(reference, cached["teachers"], scorer)
    deterministic = (means @ candidates.T).argmax(axis=1)
    rng = np.random.default_rng([args.seed, index, 41])

    results = {
        "zero_shot": candidate_scores[0],
        "direct_4shot": (masks @ teacher_scores / N_TEACHERS).mean(axis=0),
        "nonprivate_esa": candidate_scores[deterministic].mean(axis=0),
    }
    gaussian_draws = rng.standard_normal(active.shape)
    for name, sigma in {**dp_sigmas, "dp_esa_mia_060": matched_sigma}.items():
        noisy = active + sigma * gaussian_draws
        picks = (noisy @ candidates.T).argmax(axis=1)
        results[name] = candidate_scores[picks].mean(axis=0)

    centered = means - means.mean(axis=0)
    _, singular, right = np.linalg.svd(
        centered / math.sqrt(len(masks)), full_matrices=False
    )
    keep = singular > 0
    std = np.sqrt(singular[keep] * singular[keep].sum() / (2 * budget))
    noise = (rng.standard_normal((len(sessions), len(std))) * std) @ right[keep]
    picks = ((active + noise) @ candidates.T).argmax(axis=1)
    results["pac_mean_esa_mia_060"] = candidate_scores[picks].mean(axis=0)
    return {name: values.tolist() for name, values in results.items()}


def run(args):
    from sentence_transformers import SentenceTransformer

    args.out.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out / "text_cache"
    cache_dir.mkdir(exist_ok=True)

    train, test = load_data(args)
    rng = np.random.default_rng(args.seed)
    selected = rng.choice(len(test), args.queries, replace=False)
    queries = [
        {
            "id": str(test[i].get("id", i)),
            "dialogue": test[i]["dialogue"],
            "summary": test[i]["summary"],
        }
        for i in selected
    ]
    masks = make_worlds(args.seed + 1)
    sessions = rng.integers(N_WORLDS, size=args.draws)
    dp_sigmas = {
        f"dp_esa_eps_{eps}": composed_gaussian_sigma(
            eps, DELTA, 2 / N_TEACHERS, args.queries
        )
        for eps in (1, 3, 8)
    }
    matched_sigma, matched_bound = membership_matched_sigma(masks, args.queries)
    mi_total = math.log(2) + TARGET * math.log(TARGET) + (1 - TARGET) * math.log(1 - TARGET)
    budget = mi_total / args.queries

    config = {
        "model": args.model,
        "encoder": args.encoder,
        "train_path": str(args.train) if args.train else None,
        "test_path": str(args.test) if args.test else None,
        "train_sha256": digest(train),
        "test_selection_sha256": digest(queries),
        "test_ids": [q["id"] for q in queries],
        "queries": args.queries,
        "teachers_per_world": N_TEACHERS,
        "cached_teachers_per_query": masks.shape[1],
        "shots": SHOTS,
        "candidates": N_CANDIDATES,
        "worlds": N_WORLDS,
        "seed": args.seed,
        "batch": args.batch,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
    }
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Cached configuration differs. Use a new --out directory.")
    write_json(config_path, config)

    missing = [
        index for index in range(len(queries))
        if not (cache_dir / f"{index:04d}.json").exists()
    ]
    if missing:
        generator = Generator(args)
        torch = generator.torch
        for index in missing:
            record = generate_query(args, index, queries[index], train, generator)
            write_json(cache_dir / f"{index:04d}.json", record)
            print(f"Cached query {index + 1}/{len(queries)}", flush=True)
        del generator
        torch.cuda.empty_cache()

    encoder = SentenceTransformer(args.encoder, device=args.encoder_device)
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    per_query = []
    for index, query in enumerate(queries):
        cached = json.loads((cache_dir / f"{index:04d}.json").read_text())
        if (
            cached["id"] != query["id"]
            or len(cached["teachers"]) != masks.shape[1]
            or len(cached["candidates"]) != N_CANDIDATES
        ):
            raise ValueError(f"Invalid cache at query {index}.")
        scores = evaluate_query(
            args, index, cached, query["summary"], encoder, scorer, masks,
            dp_sigmas, matched_sigma, budget, sessions,
        )
        per_query.append({"id": query["id"], "scores": scores})
        if (index + 1) % 10 == 0 or index + 1 == len(queries):
            print(f"Scored query {index + 1}/{len(queries)}", flush=True)

    names = list(PAPER_ESA) + ["dp_esa_mia_060", "pac_mean_esa_mia_060"]
    arrays = {
        name: 100 * np.asarray([row["scores"][name] for row in per_query])
        for name in names
    }
    results = {name: values.mean(axis=0).tolist() for name, values in arrays.items()}
    delta = arrays["pac_mean_esa_mia_060"] - arrays["dp_esa_mia_060"]
    idx = np.random.default_rng(args.seed + 2).integers(
        len(queries), size=(5000, len(queries))
    )
    ci = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975], axis=0)
    summary = {
        "config": config,
        "metrics_in_order": METRICS,
        "dp_delta": DELTA,
        "dp_accounting": "fixed 4-shot groups, replacement sensitivity 2/100, "
                         "Gaussian composition without subsampling amplification",
        "dp_sigma_by_method": dp_sigmas,
        "matched_world_membership_mia_upper_bound": matched_bound,
        "matched_gaussian_sigma": matched_sigma,
        "pac_mi_upper_bound_nats_per_session": mi_total,
        "pac_budget_nats_per_query": budget,
        "evaluation_session_draws": args.draws,
        "llama_scores": results,
        "paper_davinci_scores": PAPER_ESA,
        "pac_minus_matched_dp": {
            name: {"difference": float(delta[:, j].mean()),
                   "query_bootstrap_ci95_fixed_world_pool": ci[:, j].tolist()}
            for j, name in enumerate(METRICS)
        },
        "per_query": per_query,
    }
    write_json(args.out / "summary.json", summary)
    lines = [
        "| Method | Llama ROUGE-1 | Llama ROUGE-2 | Llama ROUGE-L | Davinci paper ROUGE-L |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        a, b, c = results[name]
        paper = f"{PAPER_ESA[name][2]:.2f}" if name in PAPER_ESA else "—"
        lines.append(f"| {name} | {a:.2f} | {b:.2f} | {c:.2f} | {paper} |")
    lines.append(f"\nMatched PAC − DP ROUGE-L: {delta[:, 2].mean():+.2f}")
    table = "\n".join(lines) + "\n"
    (args.out / "table.md").write_text(table)
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--encoder-device", default="cuda")
    args = parser.parse_args()
    if bool(args.train) != bool(args.test):
        parser.error("Provide both --train and --test for local SAMSum.")
    if min(args.queries, args.batch, args.draws) < 1:
        parser.error("queries, batch and draws must be positive.")
    run(args)


if __name__ == "__main__":
    main()
