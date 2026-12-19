"""Round 27 pipeline: stages 1-11 (everything except the git steps, which publish_round27.sh runs).

    python samsum/run_round27.py [--smoke] [--out DIR]
    python samsum/run_round27.py --finalize        # writes STATUS.json after the git steps

Every stage is idempotent: a stage marker in OUT/stages/ lets a restart skip finished work, and
the long LLM stage resumes at query granularity.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import round27_core as C  # noqa: E402

REPO = C.REPO
PY = sys.executable
REPORT_NAME = "26-原始DP-ESA与Select-first-PAC-ESA直接对比.md"


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


class Stages:
    def __init__(self, out: Path):
        self.out = out
        (out / "stages").mkdir(parents=True, exist_ok=True)
        self.times = C.read_json(out / "runtime" / "stage_seconds.json", {})

    def done(self, name):
        return (self.out / "stages" / f"{name}.done").exists()

    def run(self, name, fn):
        if self.done(name):
            log(f"=== {name}: already done, skipping")
            return
        log(f"=== stage: {name} ===")
        write_status(self.out, stage=name, experiment_status="RUNNING")
        t0 = time.time()
        fn()
        self.times[name] = self.times.get(name, 0.0) + time.time() - t0
        C.write_json(self.out / "runtime" / "stage_seconds.json", self.times)
        (self.out / "stages" / f"{name}.done").write_text(time.strftime("%F %T") + "\n")
        log(f"=== {name} done in {time.time() - t0:.0f}s")


def write_status(out: Path, **updates):
    path = out / "STATUS.json"
    st = C.read_json(path, {}) or {}
    st.update(updates)
    st["updated"] = time.strftime("%F %T")
    C.write_json(path, st)


def sh(cmd, env=None, log_path=None, check=True):
    e = {**os.environ, **(env or {})}
    log("$ " + " ".join(str(c) for c in cmd))
    r = subprocess.run(cmd, cwd=REPO, env=e, text=True, capture_output=True)
    text = (r.stdout or "") + (r.stderr or "")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as fh:
            fh.write(text)
    sys.stdout.write(text[-4000:])
    sys.stdout.flush()
    if check and r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r


# ----------------------------------------------------------------------------- stages
def stage_environment(out, args):
    import platform
    info = {"time": time.strftime("%F %T"), "host": platform.node(), "python": sys.version, "python_executable": PY}
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    info["nvidia_smi_exit"] = r.returncode
    info["nvidia_smi"] = (r.stdout or r.stderr)[:1500]
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_free_gb"] = free / 2**30
            info["gpu_total_gb"] = total / 2**30
    except Exception as exc:
        info["torch_error"] = str(exc)
    du = shutil.disk_usage(REPO)
    info["disk_free_gb"] = du.free / 2**30
    info["model_dir_exists"] = Path(C.MODEL_PATH).exists()
    info["encoder_cached"] = any("all-MiniLM-L6-v2" in p.name for p in (Path.home() / ".cache/huggingface/hub").glob("models--*"))
    info["official_archive_dir_exists"] = (REPO / "data_external" / "dpicl_official").exists()
    ps = subprocess.run(["bash", "-c", "ps -eo pid,comm,args | grep -E 'ollama|vllm' | grep -v grep | head -5"],
                        capture_output=True, text=True).stdout
    info["other_gpu_related_processes"] = ps.strip()
    info["existing_round_caches"] = sorted(p.name for p in (REPO / "outputs" / "samsum").iterdir())[:40]
    if not info.get("cuda_available") or info.get("gpu_free_gb", 0) < 32 or info["disk_free_gb"] < 20 or not info["model_dir_exists"]:
        C.write_json(out / "environment.json", info)
        raise RuntimeError(f"environment check failed: {json.dumps({k: info.get(k) for k in ('cuda_available', 'gpu_free_gb', 'disk_free_gb', 'model_dir_exists')})}")
    C.write_json(out / "environment.json", info)
    config = {
        "round": C.ROUND, "dataset": "SAMSum", "model": C.MODEL_PATH, "encoder": C.ENCODER, "queries": args.queries,
        "shots": C.SHOTS, "dp_teachers_per_query": C.N_TEACHERS, "pac_fixed_groups": C.N_PAC_GROUPS,
        "pac_active_teachers_per_world": C.N_TEACHERS, "candidates": C.N_CANDIDATES, "worlds": C.N_WORLDS,
        "session_length": args.queries, "delta": C.DELTA, "dp_eps": list(C.DP_EPS),
        "mia_target": C.MIA_TARGET, "pac_budgets_nats": C.pac_budgets(), "dp_repeats": args.dp_reps,
        "pac_sessions": args.pac_sessions, "decoding": "greedy teachers; candidate 0 greedy, 99 sampled (T=0.7, top-p 0.95)",
        "max_new_tokens": 96, "rouge": {"primary": "rouge_score, no stemmer", "supplementary": "rouge_score, stemmer"},
        "seeds": C.SEEDS, "smoke": bool(args.smoke), "out": str(out),
    }
    C.write_json(out / "config.json", config)
    from round27_validate import write_manifest
    write_manifest(out, config)


def stage_protocol_audit(out, args):
    import round27_generate as G
    import round27_report as R
    _, _, chosen, _, plan, usage = G.build_plan(out, args.queries)
    C.write_json(out / "generation_plan.json", plan) if not (out / "generation_plan.json").exists() else None
    R.protocol_audit(out, plan, usage, None)
    C.write_json(out / "query_overlap_audit.json", {
        "selected_query_indices": chosen, "historical_usage": usage,
        "overlap_counts": {k: len(set(chosen) & set(v)) for k, v in usage.items()},
        "unused_eligible_queries": plan["unused_eligible_queries"], "selection_seed": C.SEEDS["query_selection"]})


def stage_tests(out, args):
    r = sh([PY, "-m", "unittest", "tests.test_round27", "-v"], log_path=out / "tests.log", check=False)
    if r.returncode:
        raise RuntimeError("unit tests failed; see tests.log")


def stage_official(out, args):
    env = {"PYTHONPATH": f"{REPO / '.deps_official'}:{REPO / '.deps'}"}
    data = REPO / "data_external" / "dpicl_official"
    target = out / "official_reproduction.json"
    r = sh([PY, str(HERE / "round27_official.py"), "--data", str(data), "--out", str(target)], env=env,
           log_path=out / "logs" / "official.log", check=False)
    if not target.exists():
        C.write_json(target, {"status": "FAILED", "reproduced": False,
                              "error": f"official script exited {r.returncode} without writing results",
                              "stderr_tail": (r.stderr or "")[-800:]})
    st = C.read_json(target, {})
    log(f"official reproduction status: {st.get('status')} reproduced={st.get('reproduced')}")


def stage_inference(out, args):
    last = None
    for attempt in range(1, 4):
        r = sh([PY, str(HERE / "round27_generate.py"), "--out", str(out), "--queries", str(args.queries)],
               log_path=out / "logs" / "inference.log", check=False)
        if r.returncode == 0:
            return
        last = r
        log(f"inference attempt {attempt} failed; resuming from the per-query cache")
        time.sleep(30)
    raise RuntimeError("local inference failed three times: " + (last.stderr or "")[-400:])


def stage_evaluation(out, args):
    sh([PY, str(HERE / "round27_eval.py"), "--out", str(out), "--dp-reps", str(args.dp_reps),
        "--pac-sessions", str(args.pac_sessions), "--workers", str(args.workers)],
       log_path=out / "logs" / "evaluation.log")


def stage_analysis(out, args):
    import round27_report as R
    f = R.load(out)
    info = R.make_tables(out, f)
    R.make_figures(out, f)
    f["retention"] = info["retention"]


def stage_report(out, args):
    import round27_report as R
    import round27_report_text as T
    from round27_validate import validate
    f = R.load(out)
    f["retention"] = C.read_json(out / "retention_cache.json")
    prelim = validate(out, expect_queries=args.queries, strict_report=False)
    text = T.build_report(out, f, prelim, None)
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    (out / "report_path.txt").write_text(str(report_path) + "\n")
    update_readme(f, args)
    write_status(out, report_path=str(report_path.relative_to(REPO)) if report_path.is_relative_to(REPO) else str(report_path))


def update_readme(f, args):
    if args.smoke:
        return
    path = REPO / "实验总结" / "README.md"
    text = path.read_text(encoding="utf-8")
    if "| 27 |" in text:
        return
    res = f["res"]["plain"]
    row = ("| 27 | 本地 Llama 与同一嵌入、同一公开候选下，原始 DP-ESA 与 Select-first PAC-ESA 的 ROUGE 直接对比 | "
           "SAMSum 100 条未使用测试 Query；官方存档复现与本地实验 | "
           f"[26-原始DP-ESA与Select-first-PAC-ESA直接对比]({REPORT_NAME.replace(' ', '%20')}) |")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("| 26 |"):
            lines.insert(i + 1, row)
            break
    else:
        raise RuntimeError("README row 26 not found")
    para = ("\n第 27 轮在 100 条此前从未使用过的 SAMSum 测试 Query 上，用同一个本地 Llama-3.1-8B-Instruct、同一嵌入和同一批 100 条公开候选，"
            "直接比较官方原论文的 DP-ESA 与 Select-first PAC-ESA。官方存档的复现、两种方法的 ROUGE、成对置信区间和效用保留率见报告；"
            f"DP-ESA ε=1/3/8 的 R-L 为 {res['dp_esa_eps1']['mean'][2]:.2f}/{res['dp_esa_eps3']['mean'][2]:.2f}/{res['dp_esa_eps8']['mean'][2]:.2f}，"
            f"Select-first PAC-ESA 在 60% 成员上界下的 R-L 为 {res['pac_select_mia060']['mean'][2]:.2f}。"
            "PAC 的预算对应点只是成员推断上界参考点，不是等价 DP 保证。\n")
    path.write_text("\n".join(lines).rstrip("\n") + "\n" + para, encoding="utf-8")


def stage_validation(out, args):
    import round27_report as R
    from round27_validate import validate
    v = validate(out, expect_queries=args.queries, strict_report=not args.smoke)
    write_status(out, validation_status="PASSED" if v["passed"] else f"FAILED: {v['failed']}")
    log(f"validation: {v['n_passed']}/{v['n_checks']} passed {v['failed']}")
    if not v["passed"]:
        raise RuntimeError(f"validation failed: {v['failed']}")


def finalize(out, args, error=None):
    gen = C.read_json(out / "runtime" / "generation.json", {})
    stages = C.read_json(out / "runtime" / "stage_seconds.json", {})
    st = C.read_json(out / "STATUS.json", {}) or {}
    names = ["zero_shot", "direct_4shot", "nonprivate_esa_dp", "nonprivate_esa_pac", "dp_esa_eps1", "dp_esa_eps3",
             "dp_esa_eps8", "pac_mean_mia060", "pac_select_mia060", "pac_select_eps1", "pac_select_eps3", "pac_select_eps8"]
    methods = C.read_json(out / "all_method_results.json", {}).get("results", {}).get("plain", {})
    extras = C.read_json(out / "evaluation_extras.json", {})
    nq = len(C.read_json(out / "generation_plan.json", {}).get("query_indices", []))
    done_q = len([p for p in (out / "arrays").glob("0*.npz")]) if (out / "arrays").exists() else 0
    runtime = {
        "stage_seconds": stages, "total_seconds": sum(stages.values()) if stages else None,
        "generation": gen, "peak_gpu_memory_gb": gen.get("peak_gpu_gb"), "llm_calls": gen.get("llm_calls"),
        "gpu_hours_generation": gen.get("seconds", 0) / 3600,
        "teacher_generation_cost": {"teacher_calls_per_query": C.N_PAC_GROUPS + C.N_TEACHERS,
                                    "candidate_calls_per_query": C.N_CANDIDATES},
        "evaluation": extras.get("runtime", {}),
    }
    C.write_json(out / "runtime_summary.json", runtime)
    ok = error is None
    status = "SUCCESS" if ok and st.get("validation_status") == "PASSED" else ("FAILED" if error else "PARTIAL")
    sessions = extras.get("pac", {}).get("main", {}).get("n_sessions", 0)
    write_status(out, experiment_status=status,
                 completed_queries=done_q, total_queries=nq, completed_sessions=sessions,
                 completed_methods=[n for n in methods] if methods else [],
                 total_runtime_seconds=runtime["total_seconds"], peak_gpu_memory_gb=runtime["peak_gpu_memory_gb"],
                 error_messages=[error] if error else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "outputs" / "samsum" / "round27"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--dp-reps", type=int, default=1000)
    ap.add_argument("--pac-sessions", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--report-path", default=None)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.out = str(REPO / "outputs" / "samsum" / "round27_smoke")
        args.queries, args.dp_reps, args.pac_sessions, args.workers = 3, 20, 8, 4
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_path is None:
        args.report_path = str(out / "report_smoke.md") if args.smoke else str(REPO / "实验总结" / REPORT_NAME)
    if args.finalize:
        finalize(out, args)
        return
    st = Stages(out)
    started = time.time()
    if not (out / "STATUS.json").exists():
        write_status(out, started=time.strftime("%F %T"), experiment_status="RUNNING", git_commit=None,
                     git_push_status="not_started", report_path=None, validation_status="pending")
    try:
        st.run("1_environment", lambda: stage_environment(out, args))
        st.run("2_protocol_audit", lambda: stage_protocol_audit(out, args))
        st.run("3_tests", lambda: stage_tests(out, args))
        st.run("4_official_reproduction", lambda: stage_official(out, args))
        st.run("5_local_inference", lambda: stage_inference(out, args))
        st.run("6_7_dp_pac_evaluation", lambda: stage_evaluation(out, args))
        st.run("8_9_statistics_tables_figures", lambda: stage_analysis(out, args))
        # runtime summary must exist before the report and validation read it
        finalize_partial = lambda: None  # noqa: E731
        finalize(out, args)
        st.run("10_chinese_report", lambda: stage_report(out, args))
        st.run("11_final_validation", lambda: stage_validation(out, args))
        finalize(out, args)
        log(f"pipeline stages 1-11 finished in {(time.time() - started) / 60:.1f} min")
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        log("PIPELINE FAILED: " + err)
        traceback.print_exc()
        finalize(out, args, error=err)
        sys.exit(1)


if __name__ == "__main__":
    main()
