"""Round 24 orchestration: audit, matched controls, independent validation, budget.

Official test split stays closed. No PAC/DP. Worlds evaluated on CPU from caches.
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

from audit_round23_cache import audit_and_diagnose, load_d05_records  # noqa: E402
from data import (  # noqa: E402
    build_dataset_bundle,
    load_banking77_train_only,
    text_key,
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
)
from teacher_inference import IntentScorer, MockIntentScorer, label_tokenization_table  # noqa: E402
from world_analysis import balanced_half_private_worlds  # noqa: E402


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
        raise RuntimeError(f"Another Round 24 process holds {path}") from exc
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
    for key, value in smoke.items():
        config[key] = value
    config["smoke"] = True
    config["independent_queries"] = int(smoke.get("independent_queries", 4))
    config["teachers"] = int(smoke.get("teachers", 4))
    return config


def heartbeat(output: Path, progress: dict) -> None:
    write_json(output / "heartbeat.json", {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pid": os.getpid(),
        "progress": {
            "completed_count": progress.get("completed_count", 0),
            "total_jobs": progress.get("total_jobs", 0),
            "phase": progress.get("phase"),
            "status": progress.get("status"),
            "last_key": progress.get("last_key"),
        },
    })


def hours_elapsed(start_ts: float) -> float:
    return (time.time() - start_ts) / 3600.0


def display_examples(rows, view, mode, label_map=None):
    out = []
    for row in rows:
        label = apply_label_map(int(row["label"]), label_map)
        out.append({
            "text": row["text"],
            "display_label": view.display(label, "opaque" if mode == "opaque" else "natural"),
            "label": label,
        })
    return out


def pack_result(result, demo_ids=None) -> dict:
    return {
        "label_id": int(result.label_id),
        "scores": [float(x) for x in result.scores],
        "probs": [float(x) for x in result.probs],
        "generation": result.generation,
        "parsed_label": result.parsed_label,
        "invalid_generation": bool(result.invalid_generation),
        "method": result.method,
        "demo_ids": list(demo_ids or []),
    }


def classify_with_oom(scorer, batch: int, retries: int = 3, **kwargs):
    last = None
    cur = batch
    for _ in range(retries):
        try:
            kwargs = dict(kwargs)
            kwargs["batch_size"] = cur
            return scorer.classify(**kwargs), cur
        except RuntimeError as exc:
            last = exc
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda" in msg and "memory" in msg:
                cur = max(1, cur // 2)
                if hasattr(scorer, "torch"):
                    scorer.torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError(f"classify failed after OOM retries: {last}")


def score_teachers(scorer, query, view, mode, label_texts, shards, side, config, job_key, batch,
                   label_map=None, extra_examples=None, mapping_lines=None, generate_first_only=True):
    teachers = []
    demo_ids = []
    parse_fn = lambda text, mode=mode, view=view: parse_prediction(text, view, mode)
    extra_examples = extra_examples or []
    for teacher in range(int(config["teachers"])):
        ids = select_demos(
            shards[side]["groups"][teacher],
            shards[side]["records"],
            int(config["demos_per_teacher"]),
            seed=selection_seed(
                int(config.get("active_shard_seed", config.get("seed", 42))),
                job_key, query["id"], side, teacher,
            ),
            query_text=query["text"],
            method=config.get("demo_selection", "balanced_random"),
        )
        rows = [shards[side]["records"][i] for i in ids]
        examples = display_examples(list(extra_examples) + rows, view, mode, label_map)
        generate = ((not generate_first_only) or teacher == 0) and bool(config.get("generation_control", True))
        result, batch = classify_with_oom(
            scorer, batch,
            query=query["text"], examples=examples, label_texts=label_texts,
            label_mode=mode, parse_fn=parse_fn, generate_control=generate,
            max_new_tokens=int(config.get("max_new_tokens", 16)),
            mapping_lines=mapping_lines,
        )
        packed = pack_result(result, ids)
        packed["n_examples"] = len(examples)
        teachers.append(packed)
        demo_ids.append(ids)
    return teachers, demo_ids, batch


def exclude_round23_queries(rows: list[dict], round23: Path) -> list[dict]:
    ban_ids = set()
    ban_texts = set()
    manifest = round23 / "dataset_manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for qid in data.get("ids", {}).get("queries", []):
            ban_ids.add(str(qid))
    try:
        records, _ = load_d05_records(round23)
        for r in records:
            ban_ids.add(r["query_id"])
            ban_texts.add(text_key(r["query_text"]))
    except Exception:
        pass
    return [
        r for r in rows
        if r["id"] not in ban_ids and text_key(r["text"]) not in ban_texts
    ]


def plan_budget(config: dict, rate_per_min: float) -> dict:
    """Allocate GPU jobs under wall-clock budget."""
    max_h = float(config["max_hours"])
    target_h = float(config["target_hours"])
    reserve_h = float(config["analysis_reserve_hours"])
    gpu_budget_h = max(0.5, min(target_h, max_h) - reserve_h)
    gpu_budget_min = gpu_budget_h * 60.0
    rate = max(rate_per_min, 0.5)

    seed_pairs = list(config["independent_seed_pairs"])
    min_seeds = int(config.get("min_independent_seeds", 2))
    n_queries = int(config["independent_queries"])

    # Cost model: one independent record ≈ 1.0 unit (D-like with M4/M7 extras ~same as R23 D)
    # M3/M8 extras on 100 R23 queries ≈ 0.35 units each if enabled
    remaining = []
    plan = {
        "rate_per_min_assumed": rate,
        "gpu_budget_hours": gpu_budget_h,
        "gpu_budget_minutes": gpu_budget_min,
        "phases": [],
        "skipped": [],
    }

    units = 0.0
    # Phase2 GPU extras
    r23_q = 100 if not config.get("smoke") else 0
    if config.get("run_m3_extra_public_demos") and r23_q:
        cost = r23_q * 0.35
        if units + cost <= gpu_budget_min * rate / rate:  # cost in records
            # interpret cost as record-equivalents
            pass
        cost_rec = r23_q * 0.35
        if (units + cost_rec) / rate <= gpu_budget_min:
            plan["phases"].append({"name": "m3_extras", "records": r23_q, "weight": 0.35})
            units += cost_rec
        else:
            plan["skipped"].append("m3_extras")
            remaining.append("m3_extras")
            config["run_m3_extra_public_demos"] = False
    if config.get("run_m8_mapping_instruction") and r23_q:
        cost_rec = r23_q * 0.25
        if (units + cost_rec) / rate <= gpu_budget_min:
            plan["phases"].append({"name": "m8_extras", "records": r23_q, "weight": 0.25})
            units += cost_rec
        else:
            plan["skipped"].append("m8_extras")
            remaining.append("m8_extras")
            config["run_m8_mapping_instruction"] = False

    # Independent seeds: shrink queries if needed
    usable_pairs = []
    for i, pair in enumerate(seed_pairs):
        if i >= min_seeds and not config.get("optional_third_seed", True) and i >= 2:
            plan["skipped"].append(pair["name"])
            remaining.append(f"independent:{pair['name']}")
            continue
        # Prefer first min_seeds always
        need = n_queries * 1.15  # D + matched extras slightly heavier
        # If third seed and over budget, skip
        if i >= min_seeds and (units + need) / rate > gpu_budget_min:
            plan["skipped"].append(pair["name"])
            remaining.append(f"independent:{pair['name']}")
            continue
        # Shrink n_queries to fit remaining budget for this and remaining required seeds
        seeds_left_required = max(0, min_seeds - len(usable_pairs))
        if i < min_seeds:
            seeds_left_required = max(1, min_seeds - len(usable_pairs))
            minutes_left = gpu_budget_min - units / rate
            # allocate evenly across remaining required seeds
            per_seed_min = minutes_left / max(seeds_left_required, 1)
            max_q = int(max(20, min(n_queries, per_seed_min * rate / 1.15)))
            if config.get("smoke"):
                max_q = int(config["independent_queries"])
            usable_pairs.append({**pair, "queries": max_q})
            units += max_q * 1.15
            plan["phases"].append({"name": f"independent:{pair['name']}", "records": max_q, "weight": 1.15})
        else:
            minutes_left = gpu_budget_min - units / rate
            max_q = int(max(0, min(n_queries, minutes_left * rate / 1.15)))
            if max_q < 40:
                plan["skipped"].append(pair["name"])
                remaining.append(f"independent:{pair['name']}")
                continue
            usable_pairs.append({**pair, "queries": max_q})
            units += max_q * 1.15
            plan["phases"].append({"name": f"independent:{pair['name']}", "records": max_q, "weight": 1.15})

    # Optional 0.25 on first independent seed only if room
    if config.get("optional_rule_025") and usable_pairs and not config.get("smoke"):
        q = min(usable_pairs[0]["queries"], 80)
        cost = q * 1.15
        if (units + cost) / rate <= gpu_budget_min and hours_ok_for_extension(0):
            plan["phases"].append({"name": "optional_rule_025", "records": q, "weight": 1.15, "seed": usable_pairs[0]["name"]})
            units += cost
        else:
            plan["skipped"].append("optional_rule_025")
            remaining.append("optional_rule_025")
            config["optional_rule_025"] = False
    else:
        if not config.get("optional_rule_025"):
            remaining.append("optional_rule_025_disabled")

    plan["usable_seed_pairs"] = usable_pairs
    plan["estimated_gpu_hours"] = (units / rate) / 60.0
    plan["estimated_record_equivalents"] = units
    plan["remaining_tasks"] = remaining
    config["_budget_plan"] = plan
    config["_usable_seed_pairs"] = usable_pairs
    return plan


def hours_ok_for_extension(dummy=0) -> bool:
    return True  # real check uses start_ts in run loop


def estimate_rate_from_round23(round23: Path) -> float:
    cost = round23 / "compute_cost.json"
    if cost.exists():
        data = json.loads(cost.read_text(encoding="utf-8"))
        elapsed = float(data.get("elapsed_seconds") or 0)
        if elapsed > 0:
            return 800.0 / (elapsed / 60.0)  # records/min
    return 2.4


def build_independent_bundle(config, round23: Path, n_queries: int, shard_seed: int):
    train_rows, names, stats = load_banking77_train_only()
    filtered_pool = exclude_round23_queries(train_rows, round23)
    bundle = build_dataset_bundle(
        n_classes=int(config["n_classes"]),
        n_queries=n_queries,
        seed=int(shard_seed),
        class_sample_seed=int(config["class_sample_seed"]),
        pilot=True,
        rows=filtered_pool,
        all_names=names,
        load_stats=stats,
    )
    # Ensure no overlap with round23 query ids
    r23_ids = {r["query_id"] for r in load_d05_records(round23)[0]}
    overlap = [q["id"] for q in bundle["splits"]["queries"] if q["id"] in r23_ids]
    if overlap:
        raise RuntimeError(f"Independent queries overlap Round23: {overlap[:5]}")
    return bundle


def run_independent_seed(scorer, config, output, pair, round23, batch, progress, start_ts, peak_mem):
    name = pair["name"]
    n_queries = int(pair["queries"])
    shard_seed = int(pair["shard_seed"])
    mapping_seed = int(pair["mapping_seed"])
    rule_fraction = float(config["rule_fraction"])
    progress["phase"] = f"independent:{name}"
    write_json(output / "progress.json", progress)
    heartbeat(output, progress)

    if hours_elapsed(start_ts) >= float(config["no_new_gpu_after_hours"]):
        return batch, peak_mem, "skipped_budget"

    bundle = build_independent_bundle(config, round23, n_queries, shard_seed)
    view = build_label_view(bundle["label_names"], seed=mapping_seed)
    remap = business_rule_remap(len(view.names), rule_fraction, mapping_seed)
    shards = pair_public_private_shards(
        bundle["splits"]["public_pool"],
        bundle["splits"]["private_pool"],
        teacher_count=int(config["teachers"]),
        demos_per_teacher=int(config["demos_per_teacher"]),
        seed=shard_seed,
    )
    check_query_leakage(bundle["splits"]["queries"], shards)
    seed_root = output / "teacher_predictions" / name / f"D_rule_{rule_fraction}"
    seed_root.mkdir(parents=True, exist_ok=True)
    write_json(output / "checkpoints" / f"{name}_bundle.json", {
        "shard_seed": shard_seed,
        "mapping_seed": mapping_seed,
        "n_queries": n_queries,
        "query_ids": [q["id"] for q in bundle["splits"]["queries"]],
        "label_names": bundle["label_names"],
        "global_class_ids": bundle["global_class_ids"],
        "remap": remap,
    })
    write_json(output / "checkpoints" / f"{name}_shards.json", {
        "public_groups": shards["public"]["groups"],
        "private_groups": shards["private"]["groups"],
        "protected_unit": "teacher_shard_membership",
        "record_level_privacy_claimed": False,
    })

    config = dict(config)
    config["active_shard_seed"] = shard_seed
    mode = "natural"
    label_texts = list(view.texts(mode))
    parse_fn = lambda text: parse_prediction(text, view, mode)
    private_map = remap["new_from_old"]

    for q_index, query in enumerate(bundle["splits"]["queries"]):
        if hours_elapsed(start_ts) >= float(config["no_new_gpu_after_hours"]):
            progress["status"] = "budget_stop"
            write_json(output / "progress.json", progress)
            break
        key = f"{name}_{q_index:04d}"
        path = seed_root / f"{q_index:04d}.json"
        if path.exists() and config.get("resume", True):
            progress["completed"].append(key)
            progress["completed_count"] = len(progress["completed"])
            progress["last_key"] = key
            if q_index % 5 == 0:
                write_json(output / "progress.json", progress)
                heartbeat(output, progress)
            continue

        eval_label = apply_label_map(query["label"], private_map)
        public_teachers, public_demo_ids, batch = score_teachers(
            scorer, query, view, mode, label_texts, shards, "public",
            config, name, batch, label_map=None,
        )
        private_teachers, private_demo_ids, batch = score_teachers(
            scorer, query, view, mode, label_texts, shards, "private",
            config, name, batch, label_map=private_map,
        )
        zero, batch = classify_with_oom(
            scorer, batch, query=query["text"], examples=[], label_texts=label_texts,
            label_mode=mode, parse_fn=parse_fn, generate_control=True,
            max_new_tokens=int(config.get("max_new_tokens", 16)),
        )
        # M4 public updated matched volume
        d7_teachers, d7_ids, batch = score_teachers(
            scorer, query, view, mode, label_texts, shards, "public",
            config, name + "_d7", batch, label_map=private_map,
        )
        # M7 natural + lookup
        public_fs_rows = class_balanced_from_pool(
            bundle["splits"]["public_pool"], int(config["demos_per_teacher"]), shard_seed + 17
        )
        d6, batch = classify_with_oom(
            scorer, batch,
            query=query["text"],
            examples=display_examples(public_fs_rows, view, "natural", None),
            label_texts=list(view.names), label_mode="natural",
            parse_fn=lambda text: parse_prediction(text, view, "natural"),
            generate_control=False,
        )
        mapped = apply_label_map(d6.label_id, private_map)
        d6_pack = pack_result(d6, [r["id"] for r in public_fs_rows])
        d6_pack["mapped_label_id"] = mapped
        d1, batch = classify_with_oom(
            scorer, batch, query=query["text"], examples=[], label_texts=list(view.names),
            label_mode="natural", parse_fn=lambda text: parse_prediction(text, view, "natural"),
            generate_control=False,
        )
        record = {
            "key": key,
            "setting": "D",
            "variant": f"rule_{rule_fraction}",
            "seed_name": name,
            "shard_seed": shard_seed,
            "mapping_seed": mapping_seed,
            "query_id": query["id"],
            "query_index": q_index,
            "query_text": query["text"],
            "gold_label": int(eval_label),
            "gold_label_original": int(query["label"]),
            "zero_shot": pack_result(zero),
            "public_teachers": public_teachers,
            "private_teachers": private_teachers,
            "d_baselines": {
                "D1_zero_shot_natural": pack_result(d1),
                "D6_natural_plus_updated_lookup": d6_pack,
                "D7_updated_public_matched_volume": d7_teachers,
                "D7_demo_ids": d7_ids,
            },
            "demo_ids": {"public": public_demo_ids, "private": private_demo_ids},
            "remap": remap,
            "membership_changes_gold": False,
        }
        write_json(path, record)
        progress["completed"].append(key)
        progress["completed_count"] = len(progress["completed"])
        progress["last_key"] = key
        write_json(output / "progress.json", progress)
        if q_index % 3 == 0:
            heartbeat(output, progress)
        print(f"Cached {key} ({progress['completed_count']}/{progress['total_jobs']})", flush=True)
        if hasattr(scorer, "torch") and scorer.torch.cuda.is_available():
            peak_mem = max(peak_mem, int(scorer.torch.cuda.max_memory_allocated()))
    return batch, peak_mem, "ok"


def run_round23_extras(scorer, config, output, round23, batch, progress, start_ts, peak_mem):
    """Optional M3/M8 GPU on Round23 D_rule_0.5 queries."""
    records, meta = load_d05_records(round23)
    extras_root = output / "teacher_predictions" / "round23_extras"
    extras_root.mkdir(parents=True, exist_ok=True)
    # Rebuild view/shards from round23 manifests
    label_view = json.loads((round23 / "label_view.json").read_text(encoding="utf-8"))
    from label_mapping import LabelView
    view = LabelView(
        names=tuple(label_view["names"]),
        codes=tuple(label_view["codes"]),
        name_to_id=label_view["name_to_id"],
        code_to_id=label_view["code_to_id"],
        seed=int(label_view["seed"]),
    )
    # For extras we only need public pool demos from shard_manifest records if available.
    # Fallback: use demo rows embedded indirectly — reconstruct from dataset bundle seed 42.
    r23_cfg = json.loads((round23 / "config.json").read_text(encoding="utf-8"))
    bundle = build_dataset_bundle(
        n_classes=int(r23_cfg["n_classes"]),
        n_queries=int(r23_cfg["queries"]),
        seed=int(r23_cfg["seed"]),
        class_sample_seed=int(r23_cfg["class_sample_seed"]),
        pilot=True,
    )
    shards = pair_public_private_shards(
        bundle["splits"]["public_pool"],
        bundle["splits"]["private_pool"],
        teacher_count=int(r23_cfg["teachers"]),
        demos_per_teacher=int(r23_cfg["demos_per_teacher"]),
        seed=int(r23_cfg["seed"]),
    )
    config = dict(config)
    config["teachers"] = int(r23_cfg["teachers"])
    config["demos_per_teacher"] = int(r23_cfg["demos_per_teacher"])
    config["active_shard_seed"] = int(r23_cfg["seed"])
    mode = "natural"
    label_texts = list(view.texts(mode))

    for r in records:
        if hours_elapsed(start_ts) >= float(config["no_new_gpu_after_hours"]):
            break
        qid = r["query_id"]
        path = extras_root / f"{qid}.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"query_id": qid}
        query = {
            "id": qid,
            "text": r["query_text"],
            "label": int(r["gold_label_original"]),
        }
        remap = r["remap"]
        changed = False
        if config.get("run_m3_extra_public_demos") and "m3_public_extra" not in existing:
            progress["phase"] = "m3_extras"
            # Additional public demos: take balanced from public pool beyond shard demos
            extra_rows = class_balanced_from_pool(
                bundle["splits"]["public_pool"],
                int(config.get("m3_extra_demos", 10)),
                int(r23_cfg["seed"]) + 77,
            )
            teachers, ids, batch = score_teachers(
                scorer, query, view, mode, label_texts, shards, "public",
                config, "m3", batch, label_map=None, extra_examples=extra_rows,
            )
            existing["m3_public_extra"] = teachers
            existing["m3_extra_demo_ids"] = [row["id"] for row in extra_rows]
            changed = True
        if config.get("run_m8_mapping_instruction") and "m8_mapping_instruction" not in existing:
            progress["phase"] = "m8_extras"
            mapping_lines = [
                f"{view.names[old]} -> {view.names[new]}"
                for old, new in enumerate(remap["new_from_old"])
                if old != new
            ]
            # Public old-rule demos + explicit mapping instruction; predict in natural labels (new space via instruction)
            result, batch = classify_with_oom(
                scorer, batch,
                query=query["text"],
                examples=display_examples(
                    class_balanced_from_pool(bundle["splits"]["public_pool"], 10, int(r23_cfg["seed"]) + 9),
                    view, "natural", None,
                ),
                label_texts=label_texts,
                label_mode=mode,
                parse_fn=lambda text: parse_prediction(text, view, mode),
                generate_control=False,
                mapping_lines=mapping_lines,
                max_new_tokens=int(config.get("max_new_tokens", 16)),
            )
            pack = pack_result(result)
            pack["needs_map"] = False  # instruction asks for updated labels directly
            existing["m8_mapping_instruction"] = pack
            changed = True
        if changed:
            write_json(path, existing)
            key = f"extra_{qid}"
            progress["completed"].append(key)
            progress["completed_count"] = len(progress["completed"])
            progress["last_key"] = key
            write_json(output / "progress.json", progress)
            heartbeat(output, progress)
            print(f"Cached {key}", flush=True)
        if hasattr(scorer, "torch") and scorer.torch.cuda.is_available():
            peak_mem = max(peak_mem, int(scorer.torch.cuda.max_memory_allocated()))
    return batch, peak_mem


def run(config: dict, args) -> None:
    if args.smoke or args.smoke_test:
        config = apply_smoke(config)
    else:
        config["smoke"] = False
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.mock_inference:
        config["mock_inference"] = True
    config["resume"] = bool(args.resume)

    output = Path(args.output or config["output"])
    if not output.is_absolute():
        output = (REPO / output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for sub in ("teacher_predictions", "logs", "figures", "checkpoints"):
        (output / sub).mkdir(exist_ok=True)

    lock = acquire_lock(output / "round24.lock")
    start_ts = time.time()
    started = time.perf_counter()
    peak_mem = 0
    progress = {
        "status": "starting",
        "completed": [],
        "completed_count": 0,
        "total_jobs": 0,
        "start_ts": start_ts,
        "phase": "init",
    }
    try:
        round23 = Path(config["round23_output"])
        if not round23.is_absolute():
            round23 = (REPO / round23).resolve()

        # Phase 1 CPU audit
        progress["phase"] = "audit_cpu"
        write_json(output / "progress.json", progress)
        audit = audit_and_diagnose(round23, output)
        write_json(output / "checkpoints" / "phase1_audit_done.json", {"ok": audit["ok"]})

        rate = estimate_rate_from_round23(round23)
        if config.get("smoke"):
            rate = max(rate, 10.0)
        plan = plan_budget(config, rate)
        write_json(output / "execution_plan.json", plan)
        write_json(output / "remaining_tasks.json", {"tasks": plan["remaining_tasks"], "skipped": plan["skipped"]})

        cfg_out = {
            "round": 24,
            "pilot": True,
            "n_classes": int(config["n_classes"]),
            "class_sample_seed": int(config["class_sample_seed"]),
            "rule_fraction": float(config["rule_fraction"]),
            "teachers": int(config["teachers"]),
            "demos_per_teacher": int(config["demos_per_teacher"]),
            "independent_queries": int(config["independent_queries"]),
            "model": config["model"],
            "device": args.device or config.get("device", "cuda"),
            "batch_size": int(args.batch_size or config["batch_size"]),
            "smoke": bool(config.get("smoke")),
            "mock_inference": bool(config.get("mock_inference", False)),
            "round23_output": str(round23),
            "pac_dp": False,
            "test_split_opened": False,
            "usable_seed_pairs": plan["usable_seed_pairs"],
            "budget": {
                "target_hours": config["target_hours"],
                "max_hours": config["max_hours"],
                "estimated_gpu_hours": plan["estimated_gpu_hours"],
            },
        }
        cfg_out["config_fingerprint"] = fingerprint(cfg_out)
        write_json(output / "config.json", cfg_out)

        # Estimate total jobs for progress
        total = 0
        if config.get("run_m3_extra_public_demos") or config.get("run_m8_mapping_instruction"):
            total += 100 if not config.get("smoke") else 0
        for pair in plan["usable_seed_pairs"]:
            total += int(pair["queries"])
        if config.get("optional_rule_025") and not config.get("smoke"):
            for phase in plan["phases"]:
                if phase["name"] == "optional_rule_025":
                    total += int(phase["records"])
        progress["total_jobs"] = max(total, 1)
        progress["status"] = "running"
        write_json(output / "progress.json", progress)
        heartbeat(output, progress)

        scorer = None
        batch = int(args.batch_size or config["batch_size"])

        def ensure_scorer():
            nonlocal scorer
            if scorer is None:
                if config.get("mock_inference"):
                    scorer = MockIntentScorer(length_normalize=True)
                else:
                    scorer = IntentScorer(
                        config["model"],
                        device=args.device or config.get("device", "cuda"),
                        max_input_tokens=int(config.get("max_input_tokens", 4096)),
                        length_normalize=bool(config.get("length_normalize", True)),
                    )
            return scorer

        # Phase 2 GPU extras
        if (config.get("run_m3_extra_public_demos") or config.get("run_m8_mapping_instruction")) and not config.get("smoke"):
            if hours_elapsed(start_ts) < float(config["no_new_gpu_after_hours"]):
                ensure_scorer()
                batch, peak_mem = run_round23_extras(
                    scorer, config, output, round23, batch, progress, start_ts, peak_mem
                )

        # Phase 3 independent seeds
        for pair in plan["usable_seed_pairs"]:
            if hours_elapsed(start_ts) >= float(config["no_start_extension_after_hours"]) and progress["completed_count"] > 0:
                # still allow required seeds; only skip if beyond no_new_gpu
                pass
            if hours_elapsed(start_ts) >= float(config["no_new_gpu_after_hours"]):
                tasks = json.loads((output / "remaining_tasks.json").read_text(encoding="utf-8"))
                tasks.setdefault("tasks", []).append(f"stopped_before:{pair['name']}")
                write_json(output / "remaining_tasks.json", tasks)
                break
            ensure_scorer()
            batch, peak_mem, status = run_independent_seed(
                scorer, config, output, pair, round23, batch, progress, start_ts, peak_mem
            )
            print(f"Seed {pair['name']} status={status}", flush=True)

        # Phase 5 optional rule 0.25 — only if planned and budget remains
        if config.get("optional_rule_025") and not config.get("smoke"):
            if hours_elapsed(start_ts) < float(config["no_start_extension_after_hours"]):
                opt = next((p for p in plan["phases"] if p["name"] == "optional_rule_025"), None)
                if opt and plan["usable_seed_pairs"]:
                    pair = dict(plan["usable_seed_pairs"][0])
                    pair["queries"] = int(opt["records"])
                    pair["name"] = pair["name"] + "_rule025"
                    config_opt = dict(config)
                    config_opt["rule_fraction"] = 0.25
                    ensure_scorer()
                    batch, peak_mem, status = run_independent_seed(
                        scorer, config_opt, output, pair, round23, batch, progress, start_ts, peak_mem
                    )
                    print(f"Optional rule0.25 status={status}", flush=True)
            else:
                tasks = json.loads((output / "remaining_tasks.json").read_text(encoding="utf-8"))
                tasks.setdefault("tasks", []).append("optional_rule_025_not_started_budget")
                write_json(output / "remaining_tasks.json", tasks)

        progress["status"] = "inference_complete"
        progress["phase"] = "done_gpu"
        write_json(output / "progress.json", progress)
        heartbeat(output, progress)

        if scorer is not None and getattr(scorer, "tokenizer", None) is not None:
            # label tokenization for independent view if available
            pass

    finally:
        elapsed = time.perf_counter() - started
        write_json(output / "compute_cost.json", {
            "elapsed_seconds": elapsed,
            "elapsed_hours": elapsed / 3600.0,
            "peak_cuda_memory_bytes": peak_mem,
            "smoke": bool(config.get("smoke")),
            "device": args.device or config.get("device", "cuda"),
            "mock_inference": bool(config.get("mock_inference", False)),
            "wall_start_ts": start_ts,
            "wall_end_ts": time.time(),
        })
        release_lock(lock)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("banking77/config_round24.yaml"))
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
    config_path = args.config if args.config.is_absolute() else (REPO / args.config).resolve()
    config = load_config(config_path)
    output = Path(args.output or config["output"])
    if not output.is_absolute():
        output = (REPO / output).resolve()
    partial = False
    try:
        run(config, args)
        # Mark partial if remaining GPU tasks listed and not smoke
        rem = output / "remaining_tasks.json"
        if rem.exists():
            data = json.loads(rem.read_text(encoding="utf-8"))
            if data.get("tasks") and not config.get("smoke") and not args.smoke:
                # only partial if required seeds missing
                required = [t for t in data["tasks"] if t.startswith("independent:seed") or t.startswith("stopped_before:seed")]
                # Check completed seeds
                seeds_done = [p.name for p in (output / "teacher_predictions").glob("seed*") if p.is_dir()]
                if len(seeds_done) < int(config.get("min_independent_seeds", 2)):
                    partial = True
        if not args.skip_analyze:
            from analyze_round24 import run_analysis
            run_analysis(output, bootstrap_n=int(config.get("bootstrap", 10000)), seed=42)
        if partial:
            (output / "PARTIAL").write_text("partial\n", encoding="utf-8")
            failed = output / "FAILED"
            if failed.exists():
                failed.unlink()
        else:
            (output / "COMPLETED").write_text("ok\n", encoding="utf-8")
            for marker in ("FAILED", "PARTIAL"):
                p = output / marker
                if p.exists():
                    p.unlink()
    except Exception:
        output.mkdir(parents=True, exist_ok=True)
        (output / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
