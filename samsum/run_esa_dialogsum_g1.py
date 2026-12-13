"""Test whether target-domain demonstrations improve noiseless ESA."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

from run_samsum_table4_llama31 import Generator, digest, write_json


METRICS = ("rouge1", "rouge2", "rougeL")
LABEL = re.compile(r"#\s*person\s*(\d+)\s*#", re.IGNORECASE)
METHODS = (
    "zero_shot",
    "format_zero_shot",
    "public_fewshot_centroid",
    "public_teacher_esa",
    "replacement_world_esa",
    "full_private_esa",
    "consensus_then_public",
    "direct_private_4shot",
    "pool_oracle_rougeL",
    "zero_pool_public_centroid",
    "zero_pool_replacement_world_esa",
    "zero_pool_oracle_rougeL",
)
GATE_BASELINES = (
    "zero_shot",
    "format_zero_shot",
    "public_fewshot_centroid",
)
GATE_METHOD = "replacement_world_esa"
FORMAT_RULE = (
    "Use the dialogue's speaker labels, such as #Person1# and #Person2#, "
    "when referring to the speakers. Write a concise third-person summary "
    "that preserves the key actions and outcomes."
)


def load_rows(path, dataset, split):
    if path is None:
        from datasets import load_dataset

        rows = list(load_dataset(dataset, split=split))
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]

    clean = []
    seen = set()
    for index, row in enumerate(rows):
        dialogue, summary = row.get("dialogue"), row.get("summary")
        if not isinstance(dialogue, str) or not isinstance(summary, str):
            raise ValueError(f"{path or dataset}/{split}: expected dialogue and summary.")
        dialogue, summary = dialogue.strip(), summary.strip()
        key = dialogue_key(dialogue)
        if dialogue and summary and key not in seen:
            seen.add(key)
            clean.append({
                "id": str(row.get("id") or row.get("fname") or f"{split}_{index}"),
                "dialogue": dialogue,
                "summary": summary,
            })
    if not clean:
        raise ValueError(f"No usable rows in {path or dataset}/{split}.")
    return clean


def dialogue_key(dialogue):
    return " ".join(dialogue.casefold().split())


def fixed_inputs(args):
    target = "knkarthick/dialogsum"
    public = "knkarthick/samsum"
    dev = load_rows(args.dialog_dev, target, "validation")
    target_train = load_rows(args.dialog_train, target, "train")
    public_train = load_rows(args.samsum_train, public, "train")
    dev_keys = {dialogue_key(row["dialogue"]) for row in dev}
    target_train = [
        row for row in target_train if dialogue_key(row["dialogue"]) not in dev_keys
    ]
    target_keys = {dialogue_key(row["dialogue"]) for row in target_train}
    public_train = [
        row for row in public_train
        if dialogue_key(row["dialogue"]) not in dev_keys
        and dialogue_key(row["dialogue"]) not in target_keys
    ]

    m = args.teachers
    needed = 4 * m
    if len(dev) < args.queries or len(target_train) < needed or len(public_train) < needed + 4:
        raise ValueError("Insufficient distinct dialogues after overlap filtering.")

    rng = np.random.default_rng(args.seed)
    # Select once. Every query uses the same grouping and the same world list.
    selected_dev = rng.permutation(len(dev))[:args.queries]
    private_ids = rng.choice(len(target_train), needed, replace=False)
    public_ids = rng.choice(len(public_train), needed + 4, replace=False)
    private_groups = [
        [target_train[i] for i in group] for group in private_ids.reshape(m, 4)
    ]
    replacement_groups = [
        [public_train[i] for i in group] for group in public_ids[:needed].reshape(m, 4)
    ]
    public_examples = [public_train[i] for i in public_ids[needed:]]
    return [dev[i] for i in selected_dev], private_groups, replacement_groups, public_examples


def complementary_worlds(teachers, count, seed):
    if count % 2 or count > 2**teachers:
        raise ValueError("World count must be even and <= 2**teachers.")
    rng = np.random.default_rng(seed)
    used, masks = set(), []
    while len(masks) < count:
        row = rng.integers(0, 2, size=teachers, dtype=np.int8)
        other = 1 - row
        if row.tobytes() in used:
            continue
        used.update((row.tobytes(), other.tobytes()))
        masks.extend((row, other))
    result = np.stack(masks)
    assert np.all(result.sum(axis=0) * 2 == count)
    return result


def make_prompt(dialogue, examples=(), use_format=False):
    parts = [
        f"Dialogue:\n{row['dialogue']}\nSummary: {row['summary']}"
        for row in examples
    ]
    instruction = "Summarize the dialogue. Return only the summary."
    if use_format:
        instruction += " " + FORMAT_RULE
    parts.append(f"Dialogue:\n{dialogue}\n\n{instruction}")
    return "\n\n".join(parts)


def generate_record(args, generator, query, index, private, replacement, public):
    generator.torch.manual_seed(args.seed + index)
    dialogue = query["dialogue"]
    render = generator.render
    zero_prompt = render(make_prompt(dialogue))
    format_prompt = render(make_prompt(dialogue, use_format=True))
    public_prompt = render(make_prompt(dialogue, public, use_format=True))

    zero, format_zero = generator.generate([zero_prompt, format_prompt], sample=False)
    # Both pools use the same target-format instruction. Each includes its
    # greedy candidate followed by identically configured sampled candidates.
    zero_pool = [format_zero] + generator.generate(
        [format_prompt] * (args.candidates - 1), sample=True
    )
    public_greedy = generator.generate([public_prompt], sample=False)[0]
    public_pool = [public_greedy] + generator.generate(
        [public_prompt] * (args.candidates - 1), sample=True
    )
    teacher_prompts = [
        render(make_prompt(dialogue, examples, use_format=True))
        for examples in private + replacement
    ]
    answers = generator.generate(teacher_prompts, sample=False)
    return {
        "id": query["id"],
        "zero": zero,
        "format_zero": format_zero,
        "private": answers[:args.teachers],
        "replacement": answers[args.teachers:],
        "zero_pool": zero_pool,
        "public_fewshot_pool": public_pool,
    }


def score_texts(scorer, reference, texts, normalize_labels=False):
    if normalize_labels:
        reference = LABEL.sub(" speaker ", reference)
        texts = [LABEL.sub(" speaker ", text) for text in texts]
    values = []
    for text in texts:
        scores = scorer.score(reference, text)
        values.append([scores[metric].fmeasure * 100 for metric in METRICS])
    return np.asarray(values)


def embed(encoder, texts):
    encoded = encoder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float64)
    if not np.isfinite(encoded).all():
        raise ValueError("Encoder returned a non-finite value.")
    # A blank teacher answer contributes no semantic vector.
    encoded[[not text.strip() for text in texts]] = 0
    return encoded


def pool_picks(vectors, texts, world_means, private_center, public_center):
    valid = np.asarray([bool(text.strip()) for text in texts])
    if not valid.any():
        raise ValueError("All candidates in one pool are empty.")

    def choose(queries):
        similarity = queries @ vectors.T
        similarity[..., ~valid] = -np.inf
        return similarity.argmax(axis=-1)

    return (
        choose(vectors[valid].mean(axis=0)),
        choose(world_means),
        choose(private_center),
        choose(public_center),
        valid,
    )


def evaluate_record(record, query, masks, encoder, scorer):
    private, replacement = record["private"], record["replacement"]
    zero_pool = record["zero_pool"]
    public_pool = record["public_fewshot_pool"]
    all_texts = private + replacement + zero_pool + public_pool
    vectors = embed(encoder, all_texts)
    m = masks.shape[1]
    private_v = vectors[:m]
    public_v = vectors[m:2 * m]
    zero_v = vectors[2 * m:2 * m + len(zero_pool)]
    pool_v = vectors[2 * m + len(zero_pool):]

    private_center = private_v.mean(axis=0)
    public_center = public_v.mean(axis=0)
    world_means = public_center + masks @ (private_v - public_v) / m

    public_pick, world_picks, full_private_pick, public_teacher_pick, valid = pool_picks(
        pool_v, public_pool, world_means, private_center, public_center
    )
    zero_pick, zero_world_picks, _, _, zero_valid = pool_picks(
        zero_v, zero_pool, world_means, private_center, public_center
    )
    consensus = bool(np.all(world_picks == world_picks[0]))
    fallback = world_picks[0] if consensus else public_pick
    reference = query["summary"]

    def results(normalize):
        base = score_texts(
            scorer, reference, [record["zero"], record["format_zero"]], normalize
        )
        teacher_scores = score_texts(scorer, reference, private, normalize)
        public_scores = score_texts(scorer, reference, public_pool, normalize)
        zero_scores = score_texts(scorer, reference, zero_pool, normalize)
        public_oracle = np.where(valid, public_scores[:, 2], -np.inf).argmax()
        zero_oracle = np.where(zero_valid, zero_scores[:, 2], -np.inf).argmax()
        items = (
            base[0],
            base[1],
            public_scores[public_pick],
            public_scores[public_teacher_pick],
            public_scores[world_picks].mean(axis=0),
            public_scores[full_private_pick],
            public_scores[fallback],
            teacher_scores.mean(axis=0),
            public_scores[public_oracle],
            zero_scores[zero_pick],
            zero_scores[zero_world_picks].mean(axis=0),
            zero_scores[zero_oracle],
        )
        return {name: values.tolist() for name, values in zip(METHODS, items)}

    return {
        "id": query["id"],
        "rouge": results(False),
        "rouge_speaker_normalized": results(True),
        "full_private_pick": int(full_private_pick),
        "public_centroid_pick": int(public_pick),
        "public_teacher_pick": int(public_teacher_pick),
        "world_picks": world_picks.tolist(),
        "zero_pool_world_picks": zero_world_picks.tolist(),
        "consensus": consensus,
        "support_size": int(len(np.unique(world_picks))),
    }


def summarize(rows, args, key):
    values = {
        method: np.asarray([row[key][method] for row in rows])
        for method in METHODS
    }
    means = {method: array.mean(axis=0).tolist() for method, array in values.items()}
    rng = np.random.default_rng(args.seed + 21)
    samples = rng.integers(len(rows), size=(args.bootstrap, len(rows)))
    world = values[GATE_METHOD][:, 2]
    baselines = np.stack([values[name][:, 2] for name in GATE_BASELINES], axis=1)

    # Compare against the baseline with the highest dataset-level mean.
    # In each resample find the strongest baseline again using paired rows.
    diff = float(world.mean() - baselines.mean(axis=0).max())
    bootstrap_diff = world[samples].mean(axis=1) - baselines[samples].mean(axis=1).max(axis=1)
    ci = np.quantile(bootstrap_diff, [0.025, 0.975]).tolist()
    comparisons = {}
    for left, right in (
        (GATE_METHOD, "public_fewshot_centroid"),
        (GATE_METHOD, "public_teacher_esa"),
        (GATE_METHOD, "consensus_then_public"),
        ("full_private_esa", "public_teacher_esa"),
        ("direct_private_4shot", "format_zero_shot"),
        ("pool_oracle_rougeL", "public_fewshot_centroid"),
    ):
        delta = values[left][:, 2] - values[right][:, 2]
        comparisons[f"{left}_minus_{right}"] = {
            "rougeL_difference": float(delta.mean()),
            "paired_query_ci95": np.quantile(
                delta[samples].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }

    return {
        "scores": {name: dict(zip(METRICS, mean)) for name, mean in means.items()},
        "gate": {
            "treatment": GATE_METHOD,
            "strongest_baseline": GATE_BASELINES[int(baselines.mean(axis=0).argmax())],
            "rougeL_difference": diff,
            "paired_query_ci95": ci,
            "passed": bool(diff >= 2 and ci[0] > 0),
        },
        "comparisons": comparisons,
    }


def run(args):
    queries, private, replacement, public = fixed_inputs(args)
    masks = complementary_worlds(args.teachers, args.worlds, args.seed + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    text_dir = args.out / "text_cache"
    text_dir.mkdir(exist_ok=True)
    groups = {
        "private_group_ids": [[row["id"] for row in group] for group in private],
        "replacement_group_ids": [[row["id"] for row in group] for group in replacement],
        "public_fewshot_ids": [row["id"] for row in public],
    }
    manifest = {
        "version": 1,
        "model": args.model,
        "encoder": args.encoder,
        "encoder_device": args.encoder_device,
        "split": "DialogSum validation",
        "seed": args.seed,
        "test_or_dev_ids": [row["id"] for row in queries],
        "selected_data_sha256": digest([queries, private, replacement, public]),
        "teachers": args.teachers,
        "world_masks": masks.tolist(),
        "groups": groups,
        "candidates_per_pool": args.candidates,
        "batch": args.batch,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "format_instruction": FORMAT_RULE,
        "stage": "noiseless G1",
    }
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Cached configuration differs. Use a new output directory.")
    write_json(manifest_path, manifest)

    generator = None
    paths = [text_dir / f"{i:04d}.json" for i in range(len(queries))]
    for i, (query, path) in enumerate(zip(queries, paths)):
        if path.exists():
            continue
        if generator is None:
            generator = Generator(args)
        record = generate_record(args, generator, query, i, private, replacement, public)
        write_json(path, record)
        print(f"Generated and cached {i + 1}/{len(queries)}: {query['id']}", flush=True)

    if generator is not None:
        torch = generator.torch
        del generator
        torch.cuda.empty_cache()

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.encoder, device=args.encoder_device)
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    rows = []
    for i, (query, path) in enumerate(zip(queries, paths)):
        record = json.loads(path.read_text())
        if (
            query["id"] != record["id"]
            or len(record["private"]) != args.teachers
            or len(record["replacement"]) != args.teachers
            or len(record["zero_pool"]) != args.candidates
            or len(record["public_fewshot_pool"]) != args.candidates
        ):
            raise ValueError(f"Generation cache mismatch at query {i}.")
        rows.append(evaluate_record(record, query, masks, encoder, scorer))
        if (i + 1) % 10 == 0 or i + 1 == len(queries):
            print(f"Scored {i + 1}/{len(queries)}", flush=True)

    raw = summarize(rows, args, "rouge")
    normalized = summarize(rows, args, "rouge_speaker_normalized")
    summary = {
        "completed_queries": len(rows),
        "consensus_queries": sum(row["consensus"] for row in rows),
        "mean_support_size": float(np.mean([row["support_size"] for row in rows])),
        "primary_raw_rouge": raw,
        "speaker_normalized_diagnostic": normalized,
        "per_query": rows,
    }
    write_json(args.out / "summary.json", summary)
    lines = [
        "| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Speaker-normalized ROUGE-L |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, scores in raw["scores"].items():
        norm_l = normalized["scores"][name]["rougeL"]
        lines.append(
            f"| {name} | {scores['rouge1']:.2f} | {scores['rouge2']:.2f} | "
            f"{scores['rougeL']:.2f} | {norm_l:.2f} |"
        )
    gate = raw["gate"]
    low, high = gate["paired_query_ci95"]
    lines.append(
        f"\nG1 {'PASS' if gate['passed'] else 'FAIL'}: {gate['treatment']} minus "
        f"{gate['strongest_baseline']} = {gate['rougeL_difference']:+.2f} ROUGE-L "
        f"(paired query bootstrap 95% CI [{low:+.2f}, {high:+.2f}])."
    )
    lines.append(f"Consensus: {summary['consensus_queries']}/{len(rows)} queries.")
    table = "\n".join(lines) + "\n"
    (args.out / "table.md").write_text(table)
    print(table, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dialog-train", type=Path)
    parser.add_argument("--dialog-dev", type=Path)
    parser.add_argument("--samsum-train", type=Path)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--teachers", type=int, default=32)
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--encoder-device", default="cuda")
    args = parser.parse_args()
    if min(args.queries, args.teachers, args.worlds, args.candidates) < 2:
        parser.error("queries, teachers, worlds, and candidates must be at least 2.")
    if min(args.batch, args.bootstrap, args.max_input_tokens, args.max_new_tokens) < 1:
        parser.error("Batch, bootstrap, and token limits must be positive.")
    run(args)


if __name__ == "__main__":
    main()
