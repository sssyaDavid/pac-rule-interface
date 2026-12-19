"""Round 26 runner: environment checks, reproduction, and simulation stages.

Usage (from the repository root):

    python samsum/run_round26.py validate-env
    python samsum/run_round26.py smoke
    python samsum/run_round26.py reproduce
    python samsum/run_round26.py run --stage main|curve|scaling
    python samsum/run_round26.py status

Completed cells are skipped on resume when their stored parameters match.
``ROUND26_DEADLINE`` (Unix seconds) stops new cells from starting after the
compute budget is exhausted; skipped cells are reported as remaining.
"""

from __future__ import annotations

import argparse
import argparse as _argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import round26_core as core  # noqa: E402

CONFIG_PATH = Path(os.environ.get("ROUND26_CONFIG", HERE / "config_round26.json"))


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def out_dir(cfg) -> Path:
    return ROOT / cfg["output"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def deadline() -> float:
    value = os.environ.get("ROUND26_DEADLINE")
    return float(value) if value else math.inf


# --------------------------------------------------------------------------
# Step 1: environment validation
# --------------------------------------------------------------------------

def validate_env(cfg) -> int:
    out = out_dir(cfg)
    checks = {}
    problems = []
    for mod in ("numpy", "scipy", "matplotlib", "rouge_score"):
        try:
            m = __import__(mod)
            checks[mod] = getattr(m, "__version__", "ok")
        except Exception as exc:  # pragma: no cover - environment specific
            checks[mod] = f"MISSING: {exc}"
            problems.append(f"python package {mod} missing")
    legacy = Path(cfg["legacy_npz"])
    checks["legacy_npz_exists"] = legacy.is_file()
    if legacy.is_file():
        sha = core.sha256_file(legacy)
        checks["legacy_npz_sha256"] = sha
        checks["legacy_npz_sha256_matches"] = sha == cfg["legacy_npz_sha256"]
        if sha != cfg["legacy_npz_sha256"]:
            problems.append("legacy NPZ hash differs from the Round 21 audit")
    else:
        problems.append("legacy NPZ missing")
    note = Path(cfg["round16_note"])
    checks["round16_note_exists"] = note.is_file()
    if note.is_file():
        data = json.loads(note.read_text(encoding="utf-8"))
        root = Path(cfg["round16_root"])
        missing = [
            f for item in data["files"]
            for f in (root / "embeddings" / item["embedding"], root / "generated" / item["generation"])
            if not f.is_file()
        ]
        checks["round16_files"] = len(data["files"])
        checks["round16_missing_files"] = [str(x) for x in missing]
        if missing:
            problems.append(f"{len(missing)} Round 16 cache files missing")
    else:
        problems.append("Round 16 cache_note.json missing")
    recorded = ROOT / cfg["round17_recorded"]
    checks["round17_recorded_exists"] = recorded.is_file()
    if not recorded.is_file():
        problems.append("Round 17 recorded results missing")
    usage = shutil.disk_usage(ROOT)
    checks["disk_free_gb"] = round(usage.free / 1e9, 1)
    if usage.free < 5e9:
        problems.append("less than 5 GB free disk")
    checks["cpu_count"] = os.cpu_count()
    checks["load_average"] = os.getloadavg()
    checks["workers"] = cfg["workers"]

    def git(*args):
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout.strip(), r.stderr.strip()

    _, remote, _ = git("remote", "get-url", "origin")
    _, branch, _ = git("rev-parse", "--abbrev-ref", "HEAD")
    _, upstream, _ = git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    _, head, _ = git("rev-parse", "HEAD")
    _, status, _ = git("status", "--porcelain", "--untracked-files=no")
    _, staged, _ = git("diff", "--cached", "--name-only")
    code, lsremote, err = git("ls-remote", "origin", f"refs/heads/{branch}")
    checks["git"] = {
        "remote": remote,
        "remote_is_target": remote.rstrip("/").removesuffix(".git").endswith("sssyaDavid/pac-rule-interface"),
        "branch": branch,
        "upstream": upstream,
        "head": head,
        "tracked_modifications": status.splitlines(),
        "staged_files": staged.splitlines(),
        "ls_remote_ok": code == 0,
        "remote_head": lsremote.split()[0] if lsremote else None,
        "ls_remote_error": err if code else "",
    }
    git_problems = []
    if not checks["git"]["remote_is_target"]:
        git_problems.append("origin is not sssyaDavid/pac-rule-interface")
    if code != 0:
        git_problems.append("cannot reach origin")
    if checks["git"]["staged_files"]:
        git_problems.append("index already has staged files unrelated to Round 26")
    checks["problems"] = problems
    checks["git_problems"] = git_problems
    checks["time"] = now_iso()
    write_json(out / "environment.json", checks)
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    # Git problems do not block the experiment; the publish step reports them.
    return 1 if problems else 0


# --------------------------------------------------------------------------
# Step 3: Round 17 reproduction and cache rebuild
# --------------------------------------------------------------------------

def _numeric_leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield prefix, float(obj)


def compare_reports(new: dict, old: dict) -> dict:
    a, b = dict(_numeric_leaves(new)), dict(_numeric_leaves(old))
    keys = sorted(set(a) | set(b))
    missing = [k for k in keys if k not in a or k not in b]
    diffs = {k: abs(a[k] - b[k]) for k in keys if k in a and k in b}
    worst = max(diffs.items(), key=lambda kv: kv[1]) if diffs else (None, 0.0)
    return {
        "numeric_fields": len(diffs),
        "missing_fields": missing,
        "max_abs_diff": worst[1],
        "worst_field": worst[0],
        "exact": not missing and worst[1] <= 1e-9,
    }


def run_original(cache_path: Path, out_path: Path, r17: dict) -> dict:
    import compare_replacement_esa as r17mod

    if out_path.exists():
        out_path.unlink()
    args = _argparse.Namespace(
        cache=cache_path, out=out_path, mia=r17["mia"], sessions=r17["sessions"],
        bootstrap=r17["bootstrap"], seed=r17["seed"],
    )
    started = time.time()
    r17mod.evaluate(args)
    report = json.loads(out_path.read_text())
    report["_runtime_seconds"] = time.time() - started
    return report


def reproduce(cfg) -> int:
    out = out_dir(cfg)
    rep_dir = out / "reproduction"
    rep_dir.mkdir(parents=True, exist_ok=True)
    status = read_json(rep_dir / "reproduction.json", {}) or {}
    recorded = json.loads((ROOT / cfg["round17_recorded"]).read_text())
    legacy = Path(cfg["legacy_npz"])

    # (a) original script on the legacy NPZ
    if not status.get("legacy_rerun"):
        new = run_original(legacy, rep_dir / "round17_legacy_rerun.json", cfg["round17_args"])
        cmp = compare_reports({k: v for k, v in new.items() if not k.startswith("_")}, recorded)
        status["legacy_rerun"] = {"comparison": cmp, "runtime_seconds": new["_runtime_seconds"]}
        write_json(rep_dir / "reproduction.json", status)
        print("legacy rerun:", cmp, flush=True)

    # (b) rebuild from Round 16 per-query caches
    rebuilt_path = out / "cache" / "round16_rebuilt.npz"
    if not status.get("rebuild"):
        arrays, manifest = core.rebuild_round16_cache(Path(cfg["round16_note"]), Path(cfg["round16_root"]))
        rebuilt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rebuilt_path.with_name("round16_rebuilt.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(rebuilt_path)
        with np.load(legacy, allow_pickle=False) as z:
            legacy_arrays = {k: z[k] for k in z.files}
        cmp = core.compare_arrays(arrays, legacy_arrays)
        manifest["rebuilt_npz_sha256"] = core.sha256_file(rebuilt_path)
        manifest["legacy_npz_sha256"] = core.sha256_file(legacy)
        manifest["array_comparison_vs_legacy"] = cmp
        write_json(out / "round16_manifest.json", manifest)
        status["rebuild"] = {
            "rebuilt_npz": str(rebuilt_path),
            "rebuilt_npz_sha256": manifest["rebuilt_npz_sha256"],
            "comparison": cmp,
            "max_abs_diff": max(v["max_abs_diff"] for v in cmp.values() if v["max_abs_diff"] is not None),
            "all_shapes_equal": all(v["shape_equal"] for v in cmp.values()),
        }
        write_json(rep_dir / "reproduction.json", status)
        print("rebuild:", status["rebuild"]["max_abs_diff"], flush=True)

    # (c) original script on the rebuilt cache
    if not status.get("rebuilt_rerun"):
        new = run_original(rebuilt_path, rep_dir / "round17_rebuilt_rerun.json", cfg["round17_args"])
        cmp = compare_reports({k: v for k, v in new.items() if not k.startswith("_") and k != "cache"}, recorded)
        status["rebuilt_rerun"] = {"comparison": cmp, "runtime_seconds": new["_runtime_seconds"]}
        write_json(rep_dir / "reproduction.json", status)
        print("rebuilt rerun:", cmp, flush=True)

    rebuild_ok = status["rebuild"]["all_shapes_equal"] and status["rebuild"]["max_abs_diff"] <= 1e-6
    choice = {
        "path": str(rebuilt_path if rebuild_ok else legacy),
        "source": "round16_rebuilt" if rebuild_ok else "legacy_npz",
        "sha256": core.sha256_file(rebuilt_path if rebuild_ok else legacy),
        "reason": (
            "Rebuilt cache equals the legacy NPZ and carries per-query provenance."
            if rebuild_ok else
            "Rebuilt cache differs from the legacy NPZ; the legacy NPZ is used and the mismatch is reported."
        ),
    }
    status["cache_choice"] = choice
    status["legacy_exact"] = status["legacy_rerun"]["comparison"]["exact"]
    status["rebuilt_exact"] = status["rebuilt_rerun"]["comparison"]["exact"]
    status["rebuild_equal"] = rebuild_ok
    status["finished"] = now_iso()
    write_json(rep_dir / "reproduction.json", status)
    write_json(out / "cache_choice.json", choice)
    return 0


# --------------------------------------------------------------------------
# Simulation cells
# --------------------------------------------------------------------------

def session_order(order_seed) -> np.ndarray:
    if order_seed == "natural":
        return np.arange(64)
    return np.random.default_rng([26, int(order_seed)]).permutation(64)


def cell_specs(cfg, stage: str) -> list[dict]:
    specs = []
    if stage == "main":
        m = cfg["main"]
        specs.append(dict(stage="main", name=f"main/L{m['length']}_t{m['target']:.3f}_s{m['seed']}",
                          length=m["length"], target=m["target"], seed=m["seed"], order="natural",
                          sessions=m["sessions"], keep_full=True))
        c = cfg["consistency"]
        specs.append(dict(stage="main", name=f"main/consistency_L{c['length']}_t{c['target']:.3f}_s{c['seed']}",
                          length=c["length"], target=c["target"], seed=c["seed"], order="natural",
                          sessions=c["sessions"], keep_full=False))
    elif stage == "curve":
        c = cfg["curve"]
        for t in c["targets"]:
            for s in c["seeds"]:
                specs.append(dict(stage="curve", name=f"curve/t{t:.3f}_s{s}", length=c["length"], target=t,
                                  seed=s, order="natural", sessions=c["sessions"], keep_full=False))
    elif stage == "scaling":
        c = cfg["scaling"]
        for L in c["lengths"]:
            for t in c["targets"]:
                for o in c["order_seeds"]:
                    for s in c["sim_seeds"]:
                        specs.append(dict(stage="scaling", name=f"scaling/L{L:02d}_t{t:.3f}_o{o}_s{s}",
                                          length=L, target=t, seed=int(o) * 1000 + int(s) * 10 + L,
                                          order=o, sim_seed=s, sessions=c["sessions"], keep_full=False))
    elif stage == "smoke":
        for L, t in ((8, 0.6), (4, 0.9)):
            specs.append(dict(stage="smoke", name=f"smoke/L{L}_t{t:.3f}", length=L, target=t, seed=5,
                              order=101, sessions=6, keep_full=True))
    else:
        raise ValueError(stage)
    # Larger cells first for better packing.
    specs.sort(key=lambda s: -s["sessions"] * s["length"])
    return specs


def spec_digest(spec: dict, cache_sha: str) -> str:
    payload = {k: spec[k] for k in sorted(spec)}
    payload["cache_sha256"] = cache_sha
    payload["methods"] = list(core.METHODS)
    payload["core_sha256"] = core.sha256_file(Path(core.__file__))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cell_done(path: Path, digest: str) -> bool:
    meta = read_json(path.with_suffix(".json"))
    return bool(meta) and meta.get("digest") == digest and path.is_file()


_CACHE = None
_PROBLEMS: dict = {}


def _init_worker(cache_path: str):
    global _CACHE
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _CACHE = core.load_cache(Path(cache_path))


def _run_cell(args):
    spec, path, digest, stop_at = args
    if time.time() > stop_at:
        return spec["name"], "skipped_budget", 0.0, None
    key = (str(spec["order"]), spec["length"])
    if key not in _PROBLEMS:
        _PROBLEMS[key] = core.build_problem(_CACHE, session_order(spec["order"])[: spec["length"]])
    problem = _PROBLEMS[key]
    last_error = None
    for attempt in range(1, 4):
        try:
            started = time.time()
            result = core.simulate(problem, spec["target"], spec["sessions"], spec["seed"],
                                   keep_full=spec.get("keep_full", False))
            elapsed = time.time() - started
            meta = dict(spec, digest=digest, runtime_seconds=elapsed, finished=now_iso(),
                        attempts=attempt, pid=os.getpid())
            core.save_cell(Path(path), result, meta)
            return spec["name"], "done", elapsed, None
        except (MemoryError, OSError) as exc:  # transient: retry
            last_error = f"attempt {attempt}: {exc!r}"
            time.sleep(5 * attempt)
        except Exception:  # deterministic error: record and stop retrying
            return spec["name"], "failed", 0.0, traceback.format_exc()
    return spec["name"], "failed", 0.0, last_error


def run_stage(cfg, stage: str, workers: int | None = None, out: Path | None = None) -> int:
    out = out or out_dir(cfg)
    choice = read_json(out_dir(cfg) / "cache_choice.json")
    if not choice:
        print("cache_choice.json missing: run the reproduce step first.", file=sys.stderr)
        return 2
    cache_path = choice["path"]
    if core.sha256_file(Path(cache_path)) != choice["sha256"]:
        print("chosen cache hash changed since reproduction.", file=sys.stderr)
        return 2
    specs = cell_specs(cfg, stage)
    todo, done_names = [], []
    for spec in specs:
        path = out / "cells" / f"{spec['name']}.npz"
        digest = spec_digest(spec, choice["sha256"])
        if cell_done(path, digest):
            done_names.append(spec["name"])
        else:
            todo.append((spec, str(path), digest, deadline()))
    units_total = sum(s["sessions"] * s["length"] for s in specs)
    units_done = sum(s["sessions"] * s["length"] for s in specs if s["name"] in done_names)
    progress_path = out / "progress.json"
    progress = read_json(progress_path, {}) or {}
    stage_info = {
        "stage": stage,
        "cells_total": len(specs),
        "cells_done": len(done_names),
        "cells_skipped_existing": len(done_names),
        "cells_failed": 0,
        "cells_skipped_budget": 0,
        "units_total": units_total,
        "units_done": units_done,
        "started": now_iso(),
        "eta": None,
    }
    progress.setdefault("stages", {})[stage] = stage_info
    progress["current_stage"] = stage
    progress["updated"] = now_iso()
    write_json(progress_path, progress)
    print(f"[{stage}] {len(specs)} cells, {len(done_names)} already done, {len(todo)} to run", flush=True)
    if not todo:
        rem_all = read_json(out / "remaining_tasks.json", {}) or {}
        rem_all[stage] = []
        write_json(out / "remaining_tasks.json", rem_all)
        return 0

    workers = workers or cfg["workers"]
    failures = read_json(out / "failures.json", []) or []
    started = time.time()
    units_new = 0
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(workers, len(todo)), initializer=_init_worker, initargs=(cache_path,)) as pool:
        for name, state, elapsed, error in pool.imap_unordered(_run_cell, todo):
            spec = next(s for s, *_ in todo if s["name"] == name)
            if state == "done":
                stage_info["cells_done"] += 1
                stage_info["units_done"] += spec["sessions"] * spec["length"]
                units_new += spec["sessions"] * spec["length"]
            elif state == "failed":
                stage_info["cells_failed"] += 1
                failures.append({"stage": stage, "cell": name, "error": error, "time": now_iso()})
                write_json(out / "failures.json", failures)
            else:
                stage_info["cells_skipped_budget"] += 1
            rate = units_new / max(time.time() - started, 1e-6)
            remaining = stage_info["units_total"] - stage_info["units_done"]
            stage_info["units_per_second"] = rate
            stage_info["eta"] = (
                datetime.fromtimestamp(time.time() + remaining / rate).astimezone().isoformat(timespec="seconds")
                if rate > 0 and remaining > 0 else now_iso()
            )
            progress["updated"] = now_iso()
            write_json(progress_path, progress)
            print(f"[{stage}] {state:15s} {name} ({elapsed:.1f}s) "
                  f"{stage_info['cells_done']}/{stage_info['cells_total']} ETA {stage_info['eta']}", flush=True)
    stage_info["finished"] = now_iso()
    stage_info["runtime_seconds"] = time.time() - started
    write_json(progress_path, progress)
    remaining = [s["name"] for s in specs if not cell_done(out / "cells" / f"{s['name']}.npz",
                                                       spec_digest(s, choice["sha256"]))]
    rem_all = read_json(out / "remaining_tasks.json", {}) or {}
    rem_all[stage] = remaining
    write_json(out / "remaining_tasks.json", rem_all)
    if stage_info["cells_failed"]:
        return 4
    return 3 if remaining else 0


def smoke(cfg) -> int:
    """Small end-to-end simulation; checks finiteness and bounds."""
    out = ROOT / "outputs/samsum/round26_smoke"
    if out.exists():
        shutil.rmtree(out)
    choice = read_json(out_dir(cfg) / "cache_choice.json")
    cache_path = choice["path"] if choice else cfg["legacy_npz"]
    cache = core.load_cache(Path(cache_path))
    problems = []
    for spec in cell_specs(cfg, "smoke"):
        pb = core.build_problem(cache, session_order(spec["order"])[: spec["length"]])
        res = core.simulate(pb, spec["target"], spec["sessions"], spec["seed"], keep_full=True)
        if not np.isfinite(res["query_means"]).all():
            problems.append(f"{spec['name']}: non-finite scores")
        cal = res["calibration"]
        for key in ("dp_mean_r17_bound", "dp_mean_fw_bound", "dp_select_fw_bound"):
            if cal[key] > spec["target"] + 1e-6:
                problems.append(f"{spec['name']}: {key}={cal[key]} above target")
        # deterministic methods must not depend on the session
        for m in ("public_centroid", "consensus_then_public"):
            i = core.METHODS.index(m)
            if np.ptp(res["session_scores"][:, i, 0, :], axis=0).max() > 1e-9:
                problems.append(f"{spec['name']}: {m} varies across sessions")
        core.save_cell(out / f"{spec['name']}.npz", res, dict(spec))
    # Reproducibility: the same seed gives identical results.
    pb = core.build_problem(cache, np.arange(6))
    a = core.simulate(pb, 0.6, 3, 9)
    b = core.simulate(pb, 0.6, 3, 9)
    if not np.array_equal(a["session_scores"], b["session_scores"]):
        problems.append("simulation is not reproducible for a fixed seed")
    write_json(out / "smoke.json", {"problems": problems, "time": now_iso()})
    print(json.dumps({"problems": problems}, indent=2))
    return 1 if problems else 0


def status_cmd(cfg) -> int:
    out = out_dir(cfg)
    for name in ("progress.json", "heartbeat.json", "remaining_tasks.json", "failures.json"):
        print(f"=== {name}")
        print(json.dumps(read_json(out / name), indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["validate-env", "smoke", "reproduce", "run", "status"])
    parser.add_argument("--stage", choices=["main", "curve", "scaling"])
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    cfg = load_config()
    if args.command == "validate-env":
        return validate_env(cfg)
    if args.command == "smoke":
        return smoke(cfg)
    if args.command == "reproduce":
        return reproduce(cfg)
    if args.command == "status":
        return status_cmd(cfg)
    if not args.stage:
        parser.error("run needs --stage")
    return run_stage(cfg, args.stage, args.workers)


if __name__ == "__main__":
    sys.exit(main())
