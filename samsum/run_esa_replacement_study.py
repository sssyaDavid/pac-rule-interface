"""Replacement-world ESA: headroom, matched sequence budgets, and held-out evaluation."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from rouge_score import rouge_scorer

from run_ksa_llama8b import LocalSummarizer, generate_cached, read_jsonl, teacher_prompt
from run_esa_no_noise import Encoder
from compare_dp_pac_ksa_esa import gaussian_sigma


METRICS = ("rouge1", "rouge2", "rougeL")
TARGETS = (0.55, 0.60, 0.65, 0.70, 0.75)
CAPS = (0.005, 0.01, 0.02, 0.05)
ENCODERS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-base-en-v1.5",
    "intfloat/e5-base-v2",
    "thenlper/gte-base",
)
MECHANISMS = (
    "pac_decode",
    "pac_embedding",
    "pac_isotropic",
    "pac_uniform_fixed",
    "dp_esa",
    "gnmax",
    "confident_gnmax",
    "dp_esa_full",
    "gnmax_full",
    "confident_gnmax_full",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def dataset(args):
    train = read_jsonl(args.train)
    test = read_jsonl(args.test)
    test_text = {" ".join(row["dialogue"].split()) for row in test}
    pool = list({
        " ".join(row["dialogue"].split()): row for row in train
        if " ".join(row["dialogue"].split()) not in test_text
    }.values())
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pool))
    half = len(order) // 2
    required = args.max_teachers * 4
    if half < required + 4:
        raise ValueError("Not enough disjoint demonstrations for both pools.")
    private = [pool[i] for i in order[:required]]
    public = [pool[i] for i in order[half:half + required]]
    public_prompt_demos = [pool[i] for i in order[half + required:half + required + 4]]
    if args.test_start < args.dev_start + args.dev_size:
        raise ValueError("Development and test ranges overlap.")
    if args.test_start + args.test_size > len(test):
        raise ValueError("The SAMSum test file is shorter than the requested range.")
    dev_text = {
        " ".join(test[i]["dialogue"].split())
        for i in range(args.dev_start, args.dev_start + args.dev_size)
    }
    if any(
        " ".join(test[i]["dialogue"].split()) in dev_text
        for i in range(args.test_start, args.test_start + args.test_size)
    ):
        raise ValueError("The test range repeats a development dialogue.")
    return test, private, public, public_prompt_demos


def world_masks(m, worlds, seed):
    rng = np.random.default_rng([seed, m, worlds])
    masks = np.zeros((worlds, m), dtype=bool)
    for i in range(0, worlds, 2):
        masks[i, rng.choice(m, size=m // 2, replace=False)] = True
        masks[i + 1] = ~masks[i]
    assert np.all(masks.sum(axis=1) == m // 2)
    assert np.all(masks.sum(axis=0) == worlds // 2)
    return masks


def public_prompt(dialogue):
    return (
        f"Dialogue:\n{dialogue}\n\n"
        "Write a concise factual summary in one or two sentences. "
        "Return only the summary."
    )


@torch.inference_mode()
def sample(lm, prompt, n, seed, batch):
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = lm.tokenizer(
        rendered, return_tensors="pt", add_special_tokens=False
    ).to(lm.device)
    torch.manual_seed(seed)
    start = inputs["input_ids"].shape[1]
    candidates, seen = [], set()
    attempts = 0
    while len(candidates) < n and attempts < 4 * n:
        count = min(batch, n - len(candidates), 4 * n - attempts)
        output = lm.model.generate(
            **inputs, do_sample=True, temperature=0.8, top_p=0.95,
            max_new_tokens=lm.max_new_tokens, num_return_sequences=count,
            pad_token_id=lm.tokenizer.eos_token_id,
        )
        attempts += count
        for text in lm.tokenizer.batch_decode(output[:, start:], skip_special_tokens=True):
            text = text.strip()
            key = " ".join(text.split()).casefold()
            if key and key not in seen:
                seen.add(key)
                candidates.append(text)
    if not candidates:
        raise ValueError("Llama returned no usable candidate summaries.")
    return candidates


class Study:
    def __init__(self, args):
        self.args = args
        self.test, self.private, self.public, self.public_demos = dataset(args)
        self.model_path = str(Path(args.model).resolve())
        self.lm = None
        self.encoders = {}
        self.scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)

    def generation(self, query, m, n, pools):
        args = self.args
        row = self.test[query]
        pools = tuple(sorted(pools))
        design = digest([
            self.model_path, row, self.private[:4 * m], self.public[:4 * m],
            self.public_demos, m, n, pools, args.seed, args.max_new_tokens,
            args.generation_batch,
        ])
        path = args.out / "generated" / f"{query:04d}_{design[:16]}.json"
        if path.is_file():
            return read(path), design

        if self.lm is None:
            device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.lm = LocalSummarizer(self.model_path, device, args.max_new_tokens)

        lm = self.lm
        cache_path = args.out / "generated" / f"{query:04d}_internal.json"
        cache = read(cache_path) if cache_path.is_file() else {}
        dialogue = row["dialogue"]

        def answers(pool):
            return [
                generate_cached(
                    cache, lm, self.model_path, teacher_prompt(dialogue, pool[i:i + 4])
                ).strip()
                for i in range(0, 4 * m, 4)
            ]

        private_answers = answers(self.private)
        replacement_answers = answers(self.public)
        direct = generate_cached(
            cache, lm, self.model_path, public_prompt(dialogue)
        ).strip()
        save(cache_path, cache)
        if not direct or any(not text for text in private_answers + replacement_answers):
            raise ValueError(f"Query {query}: empty direct or teacher output.")

        prompts = {
            "zero": public_prompt(dialogue),
            "public_fewshot": teacher_prompt(dialogue, self.public_demos),
        }
        result = {
            "query": query,
            "dialogue": dialogue,
            "reference": row["summary"],
            "direct": direct,
            "private": private_answers,
            "replacement": replacement_answers,
            "candidates": {
                pool: sample(
                    lm, prompts[pool], n, args.seed + 10000 * (i + 1) + query,
                    args.generation_batch,
                )
                for i, pool in enumerate(("zero", "public_fewshot")) if pool in pools
            },
        }
        save(path, result)
        print(f"Generated query {query}: {2 * m} teacher answers", flush=True)
        return result, design

    def encode(self, query, generation_m, generation_n, pools, encoder_name):
        row, generation_id = self.generation(query, generation_m, generation_n, pools)
        encoder_id = digest([encoder_name, generation_id])[:16]
        path = self.args.out / "embeddings" / f"{query:04d}_{encoder_id}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as cached:
                return row, {key: cached[key] for key in cached.files}

        if encoder_name not in self.encoders:
            self.encoders[encoder_name] = Encoder(encoder_name, self.args.encoder_device)
        encoder = self.encoders[encoder_name]

        def encode_texts(texts):
            # E5 recommends task prefixes. The same prefix is used on both
            # sides because ESA compares summaries symmetrically.
            if "e5-" in encoder_name.lower():
                texts = ["query: " + text for text in texts]
            vectors = encoder.encode(texts)
            if not np.isfinite(vectors).all():
                raise ValueError(f"Query {query}: non-finite embeddings.")
            return unit(vectors)

        teacher_vectors = encode_texts(row["private"] + row["replacement"])
        arrays = {
            "private": teacher_vectors[:generation_m],
            "replacement": teacher_vectors[generation_m:],
        }
        for pool, texts in row["candidates"].items():
            arrays[pool] = encode_texts(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        return row, arrays

    def item(self, query, spec, development):
        args = self.args
        m, n, pool = spec["m"], spec["n"], spec["pool"]
        gen_m = args.max_teachers if development else m
        gen_n = max(args.candidate_grid) if development else n
        pools = ("zero", "public_fewshot") if development else ("public_fewshot", pool)
        row, arrays = self.encode(query, gen_m, gen_n, pools, spec["encoder"])
        texts = row["candidates"][pool][:n]
        candidates = arrays[pool][:n]
        private = arrays["private"][:m]
        replacement = arrays["replacement"][:m]
        masks = world_masks(m, args.worlds, args.seed)

        means = (masks @ private + (~masks) @ replacement) / m
        embed_scores = means @ candidates.T
        choices = embed_scores.argmax(axis=1)
        consensus = np.unique(choices).size == 1
        public_choice = int((candidates.mean(axis=0) @ candidates.T).argmax())
        all_private_choice = int((private.mean(axis=0) @ candidates.T).argmax())

        # Per-teacher voting, as a separate baseline from average embeddings.
        private_votes = np.eye(len(candidates))[(private @ candidates.T).argmax(axis=1)]
        replacement_votes = np.eye(len(candidates))[
            (replacement @ candidates.T).argmax(axis=1)
        ]
        world_votes = masks @ private_votes + (~masks) @ replacement_votes

        def rouge(text):
            scores = self.scorer.score(row["reference"], text)
            return np.array([scores[key].fmeasure for key in METRICS])

        candidate_rouge = np.stack([rouge(text) for text in texts])
        public_texts = row["candidates"]["public_fewshot"][:n]
        public_vectors = arrays["public_fewshot"][:n]
        strongest_public_id = int((public_vectors.mean(axis=0) @ public_vectors.T).argmax())
        strong_public_text = public_texts[strongest_public_id]
        return {
            "query": query,
            "dialogue": row["dialogue"],
            "reference": row["reference"],
            "texts": texts,
            "candidates": candidates,
            "means": means,
            "choices": choices,
            "choice_vectors": np.eye(len(candidates))[choices],
            "consensus": bool(consensus),
            "votes": world_votes,
            "full_mean": private.mean(axis=0),
            "full_votes": private_votes.sum(axis=0),
            "public_choice": public_choice,
            "fallback": rouge(strong_public_text),
            "fallback_text": strong_public_text,
            "candidate_rouge": candidate_rouge,
            "direct": rouge(row["direct"]),
            "all_private": candidate_rouge[all_private_choice],
            "random_teacher": np.mean([rouge(text) for text in row["private"][:m]], axis=0),
            "oracle": candidate_rouge[candidate_rouge[:, 2].argmax()],
            "no_noise": candidate_rouge[choices].mean(axis=0),
            "consensus_then_public": (
                candidate_rouge[choices[0]] if consensus else rouge(strong_public_text)
            ),
        }


def paired_ci(values, seed):
    values = np.asarray(values, dtype=float)
    samples = np.random.default_rng(seed).integers(len(values), size=(4000, len(values)))
    return {
        "mean_points": float(values.mean()),
        "ci95_points": np.quantile(values[samples].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def headroom(items, seed):
    gain = 100 * np.array([item["no_noise"][2] - item["fallback"][2] for item in items])
    gap = 100 * np.array([
        item["no_noise"][2] - item["consensus_then_public"][2] for item in items
    ])
    return {
        "gain_vs_public_fewshot": paired_ci(gain, seed),
        "gain_vs_consensus_fallback": paired_ci(gap, seed),
        "disputed": sum(not item["consensus"] for item in items),
    }


def posterior(log_weights):
    weights = np.exp(log_weights - np.max(log_weights))
    return weights / weights.sum()


def update(log_weights, distances):
    # Dropping a common log-likelihood constant preserves the posterior.
    log_weights = log_weights - distances / 2
    return log_weights - log_weights.max()


def membership_scores(log_weights, masks, actual):
    mass = posterior(log_weights) @ masks
    guesses = mass > 0.5
    return np.where(np.abs(mass - 0.5) < 1e-12, 0.5, guesses == masks[actual])


def pac_channel(values, weights, budget, isotropic=False):
    # Use the affine support of ALL configured worlds. Tiny posterior
    # eigenvalues get a numerical floor so support is never dropped on that basis.
    centered = values - values.mean(axis=0)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    tol = np.finfo(float).eps * max(centered.shape) * singular[0]
    basis = basis[singular > tol]
    if len(basis) == 0:
        return None

    coords = centered @ basis.T
    residual = coords - weights @ coords
    cov = (residual * weights[:, None]).T @ residual
    eigenvalues, axes = np.linalg.eigh(cov)
    eigenvalues = np.maximum(eigenvalues, 0)
    floor = max(float(eigenvalues.max()), 1.0) * 1e-14
    upper = np.maximum(eigenvalues, floor)
    if isotropic:
        variance = np.full(len(upper), upper.sum() / (2 * budget))
    else:
        roots = np.sqrt(upper)
        variance = roots * roots.sum() / (2 * budget)
    projected = coords @ axes
    return projected, values.mean(axis=0), axes.T @ basis, variance


def dp_rdp_total_rho(epsilon, delta):
    # For a Gaussian channel: RDP(alpha) = alpha * rho.
    # Composition followed by optimization over alpha gives
    # epsilon <= rho + 2 * sqrt(rho * log(1/delta)).
    root_log = math.sqrt(math.log(1 / delta))
    return (epsilon / (math.sqrt(root_log**2 + epsilon) + root_log))**2


def risk_parameters(target, delta):
    budget = math.log(2) + target * math.log(target) + (1 - target) * math.log1p(-target)
    epsilon = math.log((target - delta) / (1 - target))
    return budget, epsilon


def session(items, masks, name, target, cap, delta, seed, audit=False):
    rng = np.random.default_rng(seed)
    worlds, m = masks.shape
    actual = int(rng.integers(worlds))
    order = rng.permutation(len(items))
    log_weights = np.zeros(worlds)
    uniform = np.full(worlds, 1 / worlds)
    total_budget, epsilon = risk_parameters(target, delta)
    rho = dp_rdp_total_rho(epsilon, delta)
    full = name.endswith("_full")
    method = name.removesuffix("_full")
    spent = budgeted_releases = public_fallbacks = 0
    scores = np.empty((len(items), len(METRICS)))
    outputs = {} if audit else None

    for step, index in enumerate(order):
        item = items[index]
        candidates = item["candidates"]
        pick = None

        if method.startswith("pac_"):
            values = item["means"] if method == "pac_embedding" else item["choice_vectors"]
            common = np.array_equal(values, np.broadcast_to(values[0], values.shape))
            if common:
                pick = int(
                    (values[0] @ candidates.T).argmax()
                    if method == "pac_embedding" else values[0].argmax()
                )
            else:
                # Uniform calibration uses a fixed allocation. Adaptive
                # calibration can reserve unused budget for later queries.
                charge = min(cap, total_budget / len(items)) if method == "pac_uniform_fixed" else min(
                    cap, max(total_budget - spent, 0)
                )
                if charge > 1e-12:
                    weights = uniform if method == "pac_uniform_fixed" else posterior(log_weights)
                    channel = pac_channel(
                        values, weights, charge, isotropic=method == "pac_isotropic"
                    )
                    if channel is None:
                        raise ValueError("Nonconstant PAC input lost its numerical support.")
                    coords, center, basis, variance = channel
                    observation = coords[actual] + rng.normal(size=len(variance)) * np.sqrt(variance)
                    log_weights = update(
                        log_weights, np.sum((coords - observation)**2 / variance, axis=1)
                    )
                    noisy = center + observation @ basis
                    pick = int(
                        (noisy @ candidates.T).argmax()
                        if method == "pac_embedding" else noisy.argmax()
                    )
                    spent += charge
                    budgeted_releases += 1

        elif method == "dp_esa":
            sigma = (2 / m) * math.sqrt(len(items) / (2 * rho))
            values = item["means"]
            center = item["full_mean"] if full else values[actual]
            observation = center + rng.normal(size=len(center)) * sigma
            pick = int((observation @ candidates.T).argmax())
            if not full:
                log_weights = update(
                    log_weights, np.sum(((values - observation) / sigma)**2, axis=1)
                )
            budgeted_releases += 1

        elif method in ("gnmax", "confident_gnmax"):
            has_gate = method == "confident_gnmax"
            values = item["votes"]
            center = item["full_votes"] if full else values[actual]
            # Reserve half the per-query RDP allowance for the gate when used.
            # max vote count has sensitivity 1, the histogram has sensitivity sqrt(2).
            sigma = math.sqrt(2) * math.sqrt(
                len(items) * (2 if has_gate else 1) / (2 * rho)
            )
            passed = True
            if has_gate:
                gate_sigma = math.sqrt(len(items) / rho)
                gate = float(center.max() + rng.normal() * gate_sigma)
                passed = gate >= m / 2
                if not full:
                    log_weights = update(
                        log_weights, ((values.max(axis=1) - gate) / gate_sigma)**2
                    )
            if passed:
                observation = center + rng.normal(size=len(center)) * sigma
                pick = int(observation.argmax())
                if not full:
                    log_weights = update(
                        log_weights, np.sum(((values - observation) / sigma)**2, axis=1)
                    )
                budgeted_releases += 1
        else:
            raise ValueError(f"Unknown mechanism {name}")

        if pick is None:
            scores[index] = item["fallback"]
            public_fallbacks += 1
            if audit:
                outputs[index] = item["fallback_text"]
        else:
            scores[index] = item["candidate_rouge"][pick]
            if audit:
                outputs[index] = item["texts"][pick]

    return {
        "scores": scores,
        "attack": None if full else membership_scores(log_weights, masks, actual),
        "spent_nats": spent if method.startswith("pac_") else None,
        "budgeted_releases": budgeted_releases,
        "fallbacks": public_fallbacks,
        "outputs": outputs,
    }


def run_frontier(items, spec, args, session_count, split):
    masks = world_masks(spec["m"], args.worlds, args.seed)
    public = np.stack([item["fallback"] for item in items])
    fallback = np.stack([item["consensus_then_public"] for item in items])
    results = []
    audit_by_method = {}
    for target in TARGETS:
        total_budget, epsilon = risk_parameters(target, args.delta)
        for name in MECHANISMS:
            sessions = [
                session(
                    items, masks, name, target, spec["cap"], args.delta,
                    [args.seed, 71 if split == "dev" else 72, trial],
                    audit=(split == "test" and target == 0.60 and trial == 0),
                )
                for trial in range(session_count)
            ]
            mean_query_scores = np.stack([run["scores"] for run in sessions]).mean(axis=0)
            attacks = [run["attack"] for run in sessions if run["attack"] is not None]
            attack_by_teacher = np.stack(attacks).mean(axis=0) if attacks else None
            private = name.startswith("pac_")
            results.append({
                "method": name,
                "target_mia_bound": target,
                "budget_scope": (
                    "all_private_utility_reference" if name.endswith("_full")
                    else "single_persistent_world_session"
                ),
                "total_dp_epsilon": None if private else epsilon,
                "total_dp_delta": None if private else args.delta,
                "total_pac_budget_nats": total_budget if private else None,
                "observed_mean_spent_nats": float(np.mean([
                    run["spent_nats"] for run in sessions
                ])) if private else None,
                "mean": dict(zip(METRICS, map(float, mean_query_scores.mean(axis=0)))),
                "rougeL_vs_public": paired_ci(
                    100 * (mean_query_scores[:, 2] - public[:, 2]), args.seed
                ),
                "rougeL_vs_consensus_fallback": paired_ci(
                    100 * (mean_query_scores[:, 2] - fallback[:, 2]), args.seed
                ),
                "empirical_mean_teacher_attack": (
                    float(attack_by_teacher.mean()) if attacks else None
                ),
                "empirical_max_teacher_attack": (
                    float(attack_by_teacher.max()) if attacks else None
                ),
                "empirical_attack_by_teacher": (
                    attack_by_teacher.tolist() if attacks else None
                ),
                "mean_paid_or_released_steps": float(np.mean([
                    run["budgeted_releases"] for run in sessions
                ])),
                "mean_public_fallbacks": float(np.mean([
                    run["fallbacks"] for run in sessions
                ])),
            })
            if split == "test" and target == 0.60:
                audit_by_method[name] = sessions[0]["outputs"]
        print(f"{split}: finished target MIA {target:.0%}", flush=True)

    baselines = {
        "public_fewshot_centroid": public,
        "consensus_then_public": fallback,
        "direct": np.stack([item["direct"] for item in items]),
        "all_private_esa": np.stack([item["all_private"] for item in items]),
        "random_private_teacher": np.stack([item["random_teacher"] for item in items]),
        "oracle": np.stack([item["oracle"] for item in items]),
        "no_noise_world_esa": np.stack([item["no_noise"] for item in items]),
    }
    report = {
        "queries": len(items),
        "sessions": session_count,
        "decode_disputed_queries": sum(not item["consensus"] for item in items),
        "attack_observation": "internal Gaussian transcript, including gates when used",
        "interval_scope": "query bootstrap conditional on sampled sessions; not a session-level interval",
        "uniform_ablation_scope": (
            "nonadaptive allocation and calibration; fixed per-step sum bound"
        ),
        "baselines": {
            name: dict(zip(METRICS, map(float, matrix.mean(axis=0))))
            for name, matrix in baselines.items()
        },
        "rows": results,
    }
    return report, audit_by_method


def write_test_outputs(out, report, items, audit, seed):
    save(out / "test_frontier.json", report)
    main_rows = [row for row in report["rows"] if row["target_mia_bound"] == 0.60]
    columns = (
        "method", "rouge1", "rouge2", "rougeL",
        "rougeL_vs_public_pp", "ci_low", "ci_high",
        "mean_teacher_attack", "max_teacher_attack",
    )
    with (out / "main_table_mia060.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in main_rows:
            change = row["rougeL_vs_public"]
            writer.writerow([
                row["method"], *[100 * row["mean"][metric] for metric in METRICS],
                change["mean_points"], *change["ci95_points"],
                row["empirical_mean_teacher_attack"], row["empirical_max_teacher_attack"],
            ])

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(items), size=min(50, len(items)), replace=False)
    audit_methods = ("public_fewshot_centroid", "pac_decode", "dp_esa", "confident_gnmax")
    jobs = [(int(index), name) for index in selected for name in audit_methods]
    key = {}
    with (out / "fact_audit_blind.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "audit_id", "query", "dialogue", "reference", "answer",
            "actor_correct", "action_correct", "outcome_correct", "unsupported_claim", "notes",
        ])
        for audit_id, job in enumerate(rng.permutation(len(jobs)), 1):
            index, name = jobs[int(job)]
            item = items[index]
            answer = item["fallback_text"] if name == "public_fewshot_centroid" else audit[name][index]
            writer.writerow([
                audit_id, item["query"], item["dialogue"], item["reference"],
                answer, "", "", "", "", "",
            ])
            key[str(audit_id)] = {"query": item["query"], "method": name}
    save(out / "fact_audit_key.json", key)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for axis, filename, label in (
        ("target_mia_bound", "frontier_theoretical.png", "Theoretical MIA success upper bound (%)"),
        ("empirical_mean_teacher_attack", "frontier_empirical.png", "Observed MIA success (%) — internal transcript"),
    ):
        fig, ax = plt.subplots()
        for name in MECHANISMS:
            points = [
                row for row in report["rows"]
                if row["method"] == name
                and row["budget_scope"] != "all_private_utility_reference"
                and row[axis] is not None
            ]
            points.sort(key=lambda row: row[axis])
            ax.plot([100 * row[axis] for row in points],
                    [100 * row["mean"]["rougeL"] for row in points],
                    marker="o", label=name)
        ax.axhline(100 * report["baselines"]["public_fewshot_centroid"]["rougeL"],
                   linestyle="--", color="gray", label="public few-shot centroid")
        ax.set(xlabel=label, ylabel="ROUGE-L", title="SAMSum ESA privacy–utility comparison")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    ap.add_argument("--candidate-grid", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--teacher-grid", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--dev-start", type=int, default=0)
    ap.add_argument("--dev-size", type=int, default=64)
    ap.add_argument("--test-start", type=int, default=96)
    ap.add_argument("--test-size", type=int, default=300)
    ap.add_argument("--worlds", type=int, default=128)
    ap.add_argument("--dev-sessions", type=int, default=12)
    ap.add_argument("--test-sessions", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--generation-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delta", type=float, default=5e-5)
    ap.add_argument("--device")
    ap.add_argument("--encoder-device", default="cpu")
    args = ap.parse_args()
    if (
        args.worlds < 2 or args.worlds % 2
        or any(m < 2 or m % 2 for m in args.teacher_grid)
        or min(*args.candidate_grid, args.dev_size, args.test_size,
               args.dev_sessions, args.test_sessions, args.generation_batch) < 1
        or not 0 < args.delta < 0.1
    ):
        ap.error("Check world counts, teacher counts, sample sizes, and delta.")
    args.max_teachers = max(args.teacher_grid)
    args.out.mkdir(parents=True, exist_ok=True)

    study = Study(args)
    dev_queries = range(args.dev_start, args.dev_start + args.dev_size)
    frozen_path = args.out / "frozen.json"
    run_id = digest({
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    })

    if frozen_path.exists():
        frozen = read(frozen_path)
        if frozen["run_id"] != run_id:
            raise ValueError("Frozen configuration differs. Use a new output directory.")
        spec = frozen["setting"]
    else:
        scans = []
        for encoder in args.encoders:
            for n in args.candidate_grid:
                for m in args.teacher_grid:
                    for pool in ("zero", "public_fewshot"):
                        spec = {"encoder": encoder, "n": n, "m": m, "pool": pool}
                        items = [study.item(q, spec, True) for q in dev_queries]
                        result = headroom(items, args.seed)
                        scans.append({"setting": spec, **result})
                        print(f"Headroom: {spec} {result}", flush=True)
                        save(args.out / "development_headroom.json", scans)
        eligible = [
            row for row in scans
            if row["gain_vs_public_fewshot"]["ci95_points"][0] > 0
            and row["gain_vs_consensus_fallback"]["mean_points"] >= 0
        ]
        if not eligible:
            print(
                "STOP: no development configuration passed the headroom gate. "
                "See development_headroom.json. Holdout evaluation was skipped.",
                flush=True,
            )
            return

        best = max(eligible, key=lambda x: x["gain_vs_public_fewshot"]["mean_points"])
        spec = best["setting"]
        dev_items = [study.item(q, spec, True) for q in dev_queries]
        scans = []
        for cap in CAPS:
            trial_spec = {**spec, "cap": cap}
            report, _ = run_frontier(dev_items, trial_spec, args, args.dev_sessions, "dev")
            scans.append({"cap": cap, "report": report})
            save(args.out / "development_mechanisms.json", scans)
        winner = max(scans, key=lambda scan: next(
            row["mean"]["rougeL"] for row in scan["report"]["rows"]
            if row["method"] == "pac_decode" and row["target_mia_bound"] == 0.60
        ))
        spec = {**spec, "cap": winner["cap"]}
        save(frozen_path, {
            "run_id": run_id,
            "setting": spec,
            "headroom": best,
            "primary_theoretical_mia_target": 0.60,
            "all_targets": TARGETS,
        })
    print(f"Frozen setting: {spec}", flush=True)

    test_items = [
        study.item(q, spec, False)
        for q in range(args.test_start, args.test_start + args.test_size)
    ]
    report, audit = run_frontier(test_items, spec, args, args.test_sessions, "test")
    write_test_outputs(args.out, report, test_items, audit, args.seed)
    print(f"Finished. Results saved under {args.out}", flush=True)


if __name__ == "__main__":
    main()
