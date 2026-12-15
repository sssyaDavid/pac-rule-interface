"""Round 23 noiseless BANKING77 private-demonstration utility pilot.

Official test split is never opened. Worlds are evaluated later on CPU from
cached public/private teacher predictions.

Smoke:
    /home/sleep/miniforge3/envs/tianyu/bin/python -u banking77/run_round23.py --smoke --resume

Full pilot should be launched through banking77/run_round23.sh with nohup.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import (  # noqa: E402
    build_dataset_bundle,
    dataset_manifest,
    load_banking77_split,
    write_json,
)
from label_mapping import (  # noqa: E402
    apply_label_map,
    build_label_view,
    business_rule_remap,
    parse_prediction,
)
from shard_protocol import (  # noqa: E402
    check_query_leakage,
    class_balanced_from_pool,
    pair_public_private_shards,
    select_demos,
    selection_seed,
    take_limited_public,
)
from teacher_inference import IntentScorer, MockIntentScorer, label_tokenization_table  # noqa: E402
from world_analysis import balanced_half_private_worlds, replacement_worlds  # noqa: E402


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another Round 23 process holds {path}") from exc
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def release_lock(handle) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def apply_smoke(config: dict) -> dict:
    smoke = dict(config.get("smoke") or {})
    config = dict(config)
    config["queries"] = int(smoke.get("queries", 4))
    config["teachers"] = int(smoke.get("teachers", 4))
    config["smoke"] = True
    return config


def scientific_config(config: dict, output: Path) -> dict:
    keys = [
        "round", "pilot", "n_classes", "class_sample_seed", "queries", "teachers",
        "demos_per_teacher", "seed", "model", "length_normalize", "demo_selection",
        "run_bm25_extension", "generation_control", "settings", "c_public_per_class",
        "d_rule_fractions", "worlds", "primary_aggregation", "tie_break", "pac_dp",
        "test_split_opened", "smoke",
    ]
    payload = {key: config.get(key) for key in keys}
    payload["output"] = str(Path(output).resolve())
    payload["length_normalize"] = bool(config.get("length_normalize", True))
    payload["pac_dp"] = False
    payload["test_split_opened"] = False
    return payload


def display_examples(rows: list[dict], view, mode: str, label_map=None) -> list[dict]:
    out = []
    for row in rows:
        label = apply_label_map(int(row["label"]), label_map)
        text_label = view.display(label, "opaque" if mode == "opaque" else "natural")
        out.append({"text": row["text"], "display_label": text_label, "label": label})
    return out


def pack_result(result, demo_ids=None) -> dict:
    payload = {
        "label_id": int(result.label_id),
        "scores": list(result.scores),
        "probs": list(result.probs),
        "generation": result.generation,
        "parsed_label": result.parsed_label,
        "invalid_generation": bool(result.invalid_generation),
        "method": result.method,
    }
    if demo_ids is not None:
        payload["demo_ids"] = list(demo_ids)
    return payload


def classify_with_oom(scorer, batch: int, **kwargs):
    import torch

    local_batch = max(1, int(batch))
    while True:
        try:
            return scorer.classify(batch_size=local_batch, **kwargs), local_batch
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if local_batch <= 1:
                raise
            local_batch = max(1, local_batch // 2)
            print(f"CUDA OOM; retry batch_size={local_batch}", flush=True)


def make_job_list(config: dict) -> list[dict]:
    jobs = []
    for setting in config["settings"]:
        if setting == "A":
            jobs.append({"setting": "A", "variant": "natural", "mode": "natural"})
        elif setting == "B":
            jobs.append({"setting": "B", "variant": "opaque", "mode": "opaque"})
        elif setting == "C":
            for k in config["c_public_per_class"]:
                jobs.append({
                    "setting": "C",
                    "variant": f"public_{int(k)}",
                    "mode": "natural",
                    "public_per_class": int(k),
                })
        elif setting == "D":
            for frac in config["d_rule_fractions"]:
                jobs.append({
                    "setting": "D",
                    "variant": f"rule_{frac}",
                    "mode": "natural",
                    "rule_fraction": float(frac),
                })
        else:
            raise ValueError(f"Unknown setting {setting}")
    return jobs


def cache_path(pred_root: Path, config_fp: str, job: dict, query_index: int) -> Path:
    return pred_root / config_fp / f"{job['setting']}_{job['variant']}" / f"{query_index:04d}.json"


def preflight(config: dict, output: Path) -> dict:
    report = {
        "python": sys.executable,
        "model_path": config["model"],
        "model_exists": Path(config["model"]).exists(),
        "output": str(output),
        "test_split_opened": False,
    }
    try:
        import torch
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["gpu_memory_allocated"] = int(torch.cuda.memory_allocated())
    except Exception as exc:  # pragma: no cover - environment probe
        report["cuda_error"] = str(exc)
    try:
        load_banking77_split("test")
        report["test_split_rejected"] = False
    except ValueError:
        report["test_split_rejected"] = True
    if not report["model_exists"] and not config.get("mock_inference"):
        raise FileNotFoundError(f"Model path not found: {config['model']}")
    if not report["test_split_rejected"]:
        raise RuntimeError("Test split loader did not reject the official test split.")
    return report


def score_teachers(
    scorer,
    query,
    view,
    mode,
    label_texts,
    shards,
    side,
    config,
    job,
    batch,
    label_map=None,
    extra_examples=None,
    generate_first_only=True,
    mapping_lines=None,
):
    teachers = []
    demo_ids = []
    parse_fn = lambda text, mode=mode, view=view: parse_prediction(text, view, mode)
    extra_examples = extra_examples or []
    for teacher in range(int(config["teachers"])):
        ids = select_demos(
            shards[side]["groups"][teacher],
            shards[side]["records"],
            int(config["demos_per_teacher"]),
            seed=selection_seed(int(config["seed"]), job["variant"], query["id"], side, teacher),
            query_text=query["text"],
            method=config.get("demo_selection", "balanced_random"),
        )
        rows = [shards[side]["records"][i] for i in ids]
        examples = display_examples(list(extra_examples) + rows, view, mode, label_map)
        generate = (not generate_first_only) or teacher == 0
        if not config.get("generation_control", True):
            generate = False
        result, batch = classify_with_oom(
            scorer,
            batch,
            query=query["text"],
            examples=examples,
            label_texts=label_texts,
            label_mode=mode,
            parse_fn=parse_fn,
            generate_control=generate,
            max_new_tokens=int(config.get("max_new_tokens", 16)),
            mapping_lines=mapping_lines,
        )
        packed = pack_result(result, ids)
        packed["n_examples"] = len(examples)
        teachers.append(packed)
        demo_ids.append(ids)
    return teachers, demo_ids, batch


def run(config: dict, args) -> None:
    if args.smoke or args.smoke_test:
        config = apply_smoke(config)
    else:
        config["smoke"] = False
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.mock_inference:
        config["mock_inference"] = True
    output = Path(args.output or config["output"])
    if not output.is_absolute():
        output = (REPO / output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "teacher_predictions").mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)

    lock = acquire_lock(output / "round23.lock")
    started = time.perf_counter()
    peak_mem = 0
    progress = {"status": "starting", "completed": []}
    try:
        cfg_out = scientific_config(config, output)
        cfg_out["batch_size"] = int(args.batch_size or config["batch_size"])
        cfg_out["device"] = args.device or config.get("device", "cuda")
        cfg_out["bootstrap"] = int(config.get("bootstrap", 10000))
        cfg_out["mock_inference"] = bool(config.get("mock_inference", False))
        config_fp = fingerprint(cfg_out)
        cfg_out["config_fingerprint"] = config_fp
        config_path = output / "config.json"
        if config_path.exists() and args.resume:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
            if existing.get("config_fingerprint") not in (None, config_fp):
                # Resume is allowed only for a matching scientific fingerprint.
                comparable = {k: existing.get(k) for k in cfg_out if k != "config_fingerprint"}
                current = {k: cfg_out.get(k) for k in cfg_out if k != "config_fingerprint"}
                if comparable != current:
                    raise ValueError("Existing config fingerprint does not match this run.")
        write_json(config_path, cfg_out)
        write_json(output / "preflight.json", preflight(cfg_out, output))

        bundle = build_dataset_bundle(
            n_classes=int(config["n_classes"]),
            n_queries=int(config["queries"]),
            seed=int(config["seed"]),
            class_sample_seed=int(config["class_sample_seed"]),
            pilot=bool(config["pilot"]),
        )
        write_json(output / "dataset_manifest.json", dataset_manifest(bundle))

        shards = pair_public_private_shards(
            bundle["splits"]["public_pool"],
            bundle["splits"]["private_pool"],
            teacher_count=int(config["teachers"]),
            demos_per_teacher=int(config["demos_per_teacher"]),
            seed=int(config["seed"]),
        )
        leakage = check_query_leakage(bundle["splits"]["queries"], shards)
        write_json(output / "shard_manifest.json", {
            "public_groups": shards["public"]["groups"],
            "private_groups": shards["private"]["groups"],
            "shard_size": shards["shard_size"],
            "public_fingerprint": shards["public"]["fingerprint"],
            "private_fingerprint": shards["private"]["fingerprint"],
            "protected_unit": "persistent teacher shard membership",
            "secret": shards["secret"],
            "record_level_privacy_claimed": False,
            "query_leakage": leakage,
            "paired": True,
        })

        view = build_label_view(bundle["label_names"], seed=int(config["seed"]) + 7)
        write_json(output / "label_view.json", view.to_dict())

        jobs = make_job_list(config)
        queries = bundle["splits"]["queries"]
        pred_root = output / "teacher_predictions"
        worlds = replacement_worlds(int(config["teachers"]))
        worlds50 = balanced_half_private_worlds(int(config["teachers"]))
        write_json(output / "worlds_50.json", {
            "worlds": worlds50,
            "count": len(worlds50),
            "note": "Exact enumeration; not resampled to 128.",
        })
        write_json(output / "worlds.json", {key: {"count": len(value)} for key, value in worlds.items()})

        progress = {
            "total_jobs": len(jobs) * len(queries),
            "total_queries": len(queries),
            "completed": [],
            "status": "running",
            "config_fingerprint": config_fp,
        }
        write_json(output / "progress.json", progress)

        scorer = None
        batch = int(args.batch_size or config["batch_size"])
        limited_cache = {}

        for job in jobs:
            for q_index, query in enumerate(queries):
                path = cache_path(pred_root, config_fp, job, q_index)
                done_key = f"{job['setting']}_{job['variant']}_{q_index:04d}"
                if args.resume and path.exists():
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    if cached.get("config_fingerprint") == config_fp:
                        progress["completed"].append(done_key)
                        progress["completed_count"] = len(progress["completed"])
                        write_json(output / "progress.json", progress)
                        continue

                if scorer is None:
                    if config.get("mock_inference"):
                        scorer = MockIntentScorer(length_normalize=True)
                    else:
                        scorer = IntentScorer(
                            config["model"],
                            device=args.device or config.get("device", "cuda"),
                            max_input_tokens=int(config["max_input_tokens"]),
                            length_normalize=bool(config.get("length_normalize", True)),
                        )

                mode = job["mode"]
                label_texts = list(view.texts(mode))
                parse_fn = lambda text, mode=mode, view=view: parse_prediction(text, view, mode)
                eval_label = int(query["label"])
                remap = None
                public_map = None
                private_map = None
                extra_public = []
                extra_private = []
                job_shards = shards

                if job["setting"] == "C":
                    k = int(job["public_per_class"])
                    if k not in limited_cache:
                        limited, remainder = take_limited_public(
                            bundle["splits"]["public_pool"], k, int(config["seed"]) + 11 + k
                        )
                        additional = pair_public_private_shards(
                            remainder,
                            bundle["splits"]["private_pool"],
                            teacher_count=int(config["teachers"]),
                            demos_per_teacher=int(config["demos_per_teacher"]),
                            seed=int(config["seed"]) + 50 + k,
                        )
                        check_query_leakage(queries, additional)
                        limited_cache[k] = {"limited": limited, "shards": additional}
                    extra_public = limited_cache[k]["limited"]
                    extra_private = limited_cache[k]["limited"]
                    job_shards = limited_cache[k]["shards"]

                if job["setting"] == "D":
                    remap = business_rule_remap(
                        len(view.names), job["rule_fraction"], int(config["seed"])
                    )
                    private_map = remap["new_from_old"]
                    eval_label = apply_label_map(query["label"], private_map)

                public_teachers, public_demo_ids, batch = score_teachers(
                    scorer, query, view, mode, label_texts, job_shards, "public",
                    config, job, batch, label_map=public_map, extra_examples=extra_public,
                )
                private_teachers, private_demo_ids, batch = score_teachers(
                    scorer, query, view, mode, label_texts, job_shards, "private",
                    config, job, batch, label_map=private_map, extra_examples=extra_private,
                )

                generate_zero = bool(config.get("generation_control", True))
                zero, batch = classify_with_oom(
                    scorer, batch,
                    query=query["text"], examples=[], label_texts=label_texts,
                    label_mode=mode, parse_fn=parse_fn, generate_control=generate_zero,
                    max_new_tokens=int(config.get("max_new_tokens", 16)),
                )

                public_fewshot_rows = class_balanced_from_pool(
                    extra_public or bundle["splits"]["public_pool"],
                    min(int(config["demos_per_teacher"]), len(extra_public or bundle["splits"]["public_pool"])),
                    int(config["seed"]) + 17,
                )
                private_fewshot_rows = class_balanced_from_pool(
                    bundle["splits"]["private_pool"],
                    int(config["demos_per_teacher"]),
                    int(config["seed"]) + 19,
                )
                public_fs, batch = classify_with_oom(
                    scorer, batch,
                    query=query["text"],
                    examples=display_examples(public_fewshot_rows, view, mode, public_map),
                    label_texts=label_texts, label_mode=mode, parse_fn=parse_fn,
                    generate_control=False,
                )
                if job["setting"] == "C":
                    c1, batch = classify_with_oom(
                        scorer, batch,
                        query=query["text"],
                        examples=display_examples(extra_public, view, mode, None),
                        label_texts=label_texts, label_mode=mode, parse_fn=parse_fn,
                        generate_control=False,
                    )
                    baselines_c1 = pack_result(c1, [row["id"] for row in extra_public])
                else:
                    baselines_c1 = None
                private_fs, batch = classify_with_oom(
                    scorer, batch,
                    query=query["text"],
                    examples=display_examples(
                        private_fewshot_rows, view, mode, private_map if job["setting"] == "D" else None
                    ),
                    label_texts=label_texts, label_mode=mode, parse_fn=parse_fn,
                    generate_control=False,
                )

                baselines = {
                    "zero_shot": pack_result(zero),
                    "public_fewshot": pack_result(public_fs, [row["id"] for row in public_fewshot_rows]),
                    "private_fewshot": pack_result(private_fs, [row["id"] for row in private_fewshot_rows]),
                }
                if baselines_c1 is not None:
                    baselines["C1_limited_public"] = baselines_c1

                if job["setting"] == "B":
                    natural_texts = list(view.names)
                    natural_parse = lambda text, view=view: parse_prediction(text, view, "natural")
                    natural_zero, batch = classify_with_oom(
                        scorer, batch,
                        query=query["text"], examples=[], label_texts=natural_texts,
                        label_mode="natural", parse_fn=natural_parse, generate_control=False,
                    )
                    baselines["natural_lookup_zero_shot"] = pack_result(natural_zero)
                    natural_fs, batch = classify_with_oom(
                        scorer, batch,
                        query=query["text"],
                        examples=display_examples(public_fewshot_rows, view, "natural", None),
                        label_texts=natural_texts, label_mode="natural", parse_fn=natural_parse,
                        generate_control=False,
                    )
                    baselines["natural_lookup_public_fewshot"] = pack_result(natural_fs)

                d_baselines = {}
                if job["setting"] == "D":
                    natural_texts = list(view.names)
                    natural_parse = lambda text, view=view: parse_prediction(text, view, "natural")
                    d1, batch = classify_with_oom(
                        scorer, batch,
                        query=query["text"], examples=[], label_texts=natural_texts,
                        label_mode="natural", parse_fn=natural_parse, generate_control=False,
                    )
                    d_baselines["D1_zero_shot_natural"] = pack_result(d1)
                    # D5: public demos keep old labels; the updated mapping is given as an oracle table.
                    mapping_lines = [
                        f"{view.names[old]} -> {view.names[new]}"
                        for old, new in enumerate(private_map)
                    ]
                    d5_teachers, d5_ids, batch = score_teachers(
                        scorer, query, view, "natural", natural_texts, job_shards, "public",
                        config, job, batch, label_map=None, extra_examples=[],
                        mapping_lines=mapping_lines,
                    )
                    d_baselines["D5_public_updated_mapping_oracle"] = d5_teachers
                    # D6: natural-label public few-shot, then lookup through new_from_old.
                    d6, batch = classify_with_oom(
                        scorer, batch,
                        query=query["text"],
                        examples=display_examples(public_fewshot_rows, view, "natural", None),
                        label_texts=natural_texts, label_mode="natural", parse_fn=natural_parse,
                        generate_control=False,
                    )
                    mapped = apply_label_map(d6.label_id, private_map)
                    d6_pack = pack_result(d6)
                    d6_pack["mapped_label_id"] = mapped
                    d_baselines["D6_natural_plus_updated_lookup"] = d6_pack
                    # D7: public examples with updated labels, matched demo volume.
                    d7_teachers, d7_ids, batch = score_teachers(
                        scorer, query, view, "natural", natural_texts, job_shards, "public",
                        config, job, batch, label_map=private_map, extra_examples=[],
                    )
                    d_baselines["D7_updated_public_matched_volume"] = d7_teachers
                    d_baselines["D5_demo_ids"] = d5_ids
                    d_baselines["D7_demo_ids"] = d7_ids

                if hasattr(scorer, "torch"):
                    peak_mem = max(peak_mem, int(scorer.torch.cuda.max_memory_allocated()))

                record = {
                    "key": done_key,
                    "setting": job["setting"],
                    "variant": job["variant"],
                    "mode": mode,
                    "query_id": query["id"],
                    "query_index": q_index,
                    "query_text": query["text"],
                    "gold_label": int(eval_label),
                    "gold_label_original": int(query["label"]),
                    "zero_shot": baselines["zero_shot"],
                    "public_teachers": public_teachers,
                    "private_teachers": private_teachers,
                    "baselines": baselines,
                    "d_baselines": d_baselines,
                    "demo_ids": {"public": public_demo_ids, "private": private_demo_ids},
                    "remap": remap,
                    "label_mode": mode,
                    "length_normalize": True,
                    "config_fingerprint": config_fp,
                    "membership_changes_gold": False,
                }
                write_json(path, record)
                progress["completed"].append(done_key)
                progress["completed_count"] = len(progress["completed"])
                progress["last_key"] = done_key
                write_json(output / "progress.json", progress)
                print(f"Cached {done_key} ({len(progress['completed'])}/{progress['total_jobs']})", flush=True)

        if scorer is not None and getattr(scorer, "tokenizer", None) is not None:
            write_json(output / "label_tokenization.json", {
                "natural": label_tokenization_table(scorer.tokenizer, list(view.names)),
                "opaque": label_tokenization_table(scorer.tokenizer, list(view.codes)),
                "length_normalize": True,
            })
    finally:
        elapsed = time.perf_counter() - started
        write_json(output / "compute_cost.json", {
            "elapsed_seconds": elapsed,
            "peak_cuda_memory_bytes": peak_mem,
            "smoke": bool(config.get("smoke")),
            "device": args.device or config.get("device", "cuda"),
            "mock_inference": bool(config.get("mock_inference", False)),
            "llama_generation_performed": not bool(config.get("mock_inference", False)),
        })
        progress_path = output / "progress.json"
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            progress["status"] = "inference_complete"
            write_json(progress_path, progress)
        release_lock(lock)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("banking77/config_round23.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--mock-inference", action="store_true")
    parser.add_argument("--skip-analyze", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config_path = args.config
    if not config_path.is_absolute():
        config_path = (REPO / config_path).resolve()
    config = load_config(config_path)
    output = Path(args.output or config["output"])
    if not output.is_absolute():
        output = (REPO / output).resolve()
    try:
        run(config, args)
        if not args.skip_analyze:
            from analyze_round23 import run_analysis
            run_analysis(
                output,
                bootstrap_n=int(config.get("bootstrap", 10000)),
                seed=int(args.seed or config.get("seed", 42)),
            )
        (output / "COMPLETED").write_text("ok\n", encoding="utf-8")
        failed = output / "FAILED"
        if failed.exists():
            failed.unlink()
    except Exception:
        output.mkdir(parents=True, exist_ok=True)
        (output / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
