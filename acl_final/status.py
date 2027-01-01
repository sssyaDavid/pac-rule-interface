from acl_final.base import *
import psutil


def snapshot():
    jobs_all = list(jobs())
    now = time.time()
    pid = int(Path("logs/acl_final.pid").read_text())
    started = Path("logs/acl_final.pid").stat().st_mtime
    data = dict(
        pid=pid,
        updated=now,
        elapsed=now - started,
        gpu=shell(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv,noheader"
        ),
        publish=shell("cat logs/acl_final_publish.status"),
        workers=read(J / "cpu_benchmark.json")["workers"],
    )
    if (L / "gpu.json").exists():
        data["last_gpu"] = read(L / "gpu.json")
    data["services"] = {
        x: shell("systemctl --user is-active " + x)
        for x in ["acl-final-gpu", "acl-final-watch"]
    }
    data["live_workers"] = {
        role: int(shell("pgrep -fc '^python -m acl_final.eval " + role + "'") or 0)
        for role in ["shift", "robust", "new"]
    }
    manifest = {}
    eta = 0
    for r in R:
        batch = [j for j in jobs_all if j[0] == r]
        ready = [
            L / label(*j) / "ready.json"
            for j in batch
            if (L / label(*j) / "ready.json").exists()
        ]
        for p in ready:
            manifest[p.parent.name] = read(p)
        rate = read(J / ("qwen_benchmark.json" if r == 37 else "llama_benchmark.json"))[
            "best"
        ]["rate"]
        rates = [read(p)["rate"] for p in ready if read(p)["rate"] > 0]
        if rates:
            rate = np.mean(rates)
        inferred = sum(len(list((L / label(*j)).glob("[0-9]*.json"))) for j in batch)
        n = sum((L / label(*j) / "metrics.json").exists() for j in batch)
        total = len(batch)
        status = dict(inferred=inferred, target_queries=len(batch) * 100)
        eta += max(0, len(batch) * 100 - inferred) * 49 / rate
        if r == 38:
            n = len(list(L.glob("shift_*.json")))
            total = 9
        if r == 39:
            a = len(list(L.glob("old_*.npz")))
            b = len(list(L.glob("stability_*/*.json")))
            status.update(utility_replays=a, stability=b, teacher_blocks=n)
            n += int((L / "utility.csv").exists()) + b
            total += 131
        status.update(
            validated_units=n,
            total=total,
            updated=now,
            state=(
                "COMPLETED"
                if n == total
                and (R[r] / "validation.json").exists()
                and read(R[r] / "validation.json")["status"] == "COMPLETED"
                else (
                    "RUNNING"
                    if n or inferred or status.get("utility_replays")
                    else "QUEUED"
                )
            ),
        )
        data[str(r)] = status
        write(R[r] / "progress.json", status)
    data["gpu_remaining_seconds"] = eta
    wall = [read(p)["seconds"] for p in L.glob("*/metrics.json")]
    remaining = sum(
        data[str(r)]["target_queries"] // 100
        - sum((L / label(*j) / "metrics.json").exists() for j in jobs_all if j[0] == r)
        for r in [36, 37, 39]
    )
    stability = [read(p)["seconds"] for p in L.glob("stability_*/*.json")]
    if wall and stability:
        data["estimated_remaining_seconds"] = max(
            eta + (np.mean(wall) if remaining else 0),
            remaining * np.mean(wall),
            max(0, 130 - len(stability)) * np.mean(stability),
        )
    if not psutil.pid_exists(pid) and data["services"]["acl-final-gpu"] != "active":
        for r in R:
            rec = data[str(r)]
            if rec["state"] != "COMPLETED":
                rec["state"] = "PARTIAL" if rec["validated_units"] else "FAILED"
                write(R[r] / "progress.json", rec)
    data["errors"] = [
        str(x) for x in list(L.glob("error_*.json")) + list(L.glob("*/failed.json"))
    ]
    write(L / "cache_manifest.json", manifest)
    write(J / "progress.json", data)


if __name__ == "__main__":
    snapshot()
