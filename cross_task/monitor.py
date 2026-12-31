"""Read checkpoints without inspecting prompts, answers or references."""

from cross_task.common import *
import psutil


def snapshot():
    pid = int(Path("logs/acl_joint.pid").read_text())
    process = psutil.Process(pid)
    workers = process.children(recursive=True)
    state = dict(
        pid=pid,
        start=process.create_time(),
        elapsed=time.time() - process.create_time(),
        updated=time.time(),
        gpu=shell(
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv,noheader"
        ),
        cpu_memory=sum(p.memory_info().rss for p in workers if p.is_running()),
        publish=shell("cat logs/publish.status"),
    )
    for r, out in dirs.items():
        log = Path(f"logs/round{r}.log")
        p = out / "progress.json"
        if not p.exists():
            write(p, dict(stage="QUEUED", completed=0, total=100))
        rec = read(p)
        rec.pop("missing", None)
        rec["errors"] = (
            [
                line[:120]
                for line in log.read_text().splitlines()
                if "Error:" in line or "Missing Round" in line
            ][-3:]
            if log.exists()
            else []
        )
        rec["validation"] = (
            read(out / "validation.json") if (out / "validation.json").exists() else {}
        )
        rec["queries_cached"] = len(list(out.glob("local/*/[0-9][0-9][0-9][0-9].json")))
        rec["total_queries"] = {32: 800, 33: 100, 34: 100}[r]
        state[str(r)] = rec
    write(joint / "progress.json", state)


if __name__ == "__main__":
    import sys

    while True:
        try:
            snapshot()
        except psutil.NoSuchProcess:
            break
        if "--once" in sys.argv:
            break
        time.sleep(60)
