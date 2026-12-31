"""Verify private Round 27 release data in staging before exclusive local installation."""

import re, shutil, tarfile, tempfile, zipfile
from cross_task.common import *

repo = "sssyaDavid/pac-rule-cache"
tag = "round27-cache-v1"
base = Path("/tmp/round27_cache_restore")
out = dirs[33]


def check(cond, label):
    if not cond:
        raise ValueError(label)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def download(folder):
    release = json.loads(
        command("gh", "release", "view", tag, "--repo", repo, "--json", "url,assets")
    )
    assets = release["assets"]
    check(assets, "empty release")
    command("gh", "release", "download", tag, "--repo", repo, "--dir", str(folder))
    for a in assets:
        p = folder / a["name"]
        check(p.is_file() and p.stat().st_size == a["size"], "size")
        check(a["digest"] == "sha256:" + C.sha256_file(p), "release SHA256")
    return dict(
        source=release["url"],
        bytes=sum(a["size"] for a in assets),
        verified_assets=len(assets),
    )


def unpack(folder, dest):
    parts = {}
    files = []
    for p in folder.iterdir():
        m = re.fullmatch(r"(.+?)(?:[.-]part[._-]?|\.)(\d+|[a-z]{2})", p.name)
        if m and not p.name.endswith((".gz", ".xz")):
            parts.setdefault(m[1], []).append((m[2], p))
        else:
            files.append(p)
    for name, group in parts.items():
        target = folder / name
        with target.open("xb") as f:
            for _, p in sorted(
                group, key=lambda x: int(x[0]) if x[0].isdigit() else x[0]
            ):
                with p.open("rb") as src:
                    shutil.copyfileobj(src, f)
        files.append(target)
    for p in files:
        if p.name.lower().startswith("sha256sums") or p.suffix == ".sha256":
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                h, n = line.split(maxsplit=1)
                q = folder / n.lstrip("*")
                check(
                    q.resolve().parent == folder.resolve() and C.sha256_file(q) == h,
                    "SHA256SUMS",
                )
    total = 0

    def extract(name, size, stream):
        nonlocal total
        total += size
        check(total < 8 * 1024**3 and size < 256 * 1024**2, "archive limits")
        target = dest / name
        check(target.resolve().is_relative_to(dest.resolve()), "unsafe path")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            shutil.copyfileobj(stream, f)

    for p in files:
        if p.suffix == ".zst":
            target = p.with_suffix(".decompressed")
            command("zstd", "-q", "-d", str(p), "-o", str(target))
            p = target
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as z:
                for entry in z.infolist():
                    if not entry.is_dir():
                        extract(entry.filename, entry.file_size, z.open(entry))
        elif tarfile.is_tarfile(p):
            with tarfile.open(p) as z:
                for entry in z:
                    if entry.isdir():
                        continue
                    check(entry.isfile(), "unexpected archive entry")
                    extract(entry.name, entry.size, z.extractfile(entry))
        elif p.name == "generation_plan.json":
            shutil.copyfile(p, dest / p.name)


def verify(src):
    import round28_core as core

    plan = read(old / "generation_plan.json")
    if (src / "generation_plan.json").exists():
        check(
            C.sha256_file(src / "generation_plan.json")
            == C.sha256_file(old / "generation_plan.json"),
            "plan mismatch",
        )
    check(len(set(plan["query_indices"])) == 100, "duplicate queries")
    expected = read(dirs[34] / "sam_manifest.json")["groups"]
    check(len(set(sum(expected, []))) == 800, "teacher IDs")
    files = {}
    for k, ext in [("arrays", "npz"), ("text_cache", "json")]:
        paths = [src / k / f"{i:04}.{ext}" for i in range(100)]
        check(set(paths) == set((src / k).glob("[0-9]*." + ext)), k)
        for p in paths:
            dst = old / k / p.name
            h = C.sha256_file(p)
            check(
                not dst.exists() or C.sha256_file(dst) == h, "existing cache conflict"
            )
            files[dst] = (p, h)
    for i, q in enumerate(plan["query_indices"]):
        rec = read(src / "text_cache" / f"{i:04}.json")
        check(rec["slot"] == i and rec["query_index"] == q, "query mismatch")
        check(rec["pac_demo_train_indices"] == expected, "teacher mismatch")
        check(
            len(rec["pac_teachers"]) == 200 and len(rec["dp_teachers"]) == 100,
            "teacher count",
        )
        check(
            len(rec["candidates"]) == 100
            and C.sha256_json(rec["candidates"]) == rec["candidate_sha256"],
            "candidate mismatch",
        )
        with np.load(src / "arrays" / f"{i:04}.npz", allow_pickle=False) as a:
            check(a["empty"].shape == (400,), "empty flags")
            for k, n in [("cand", 100), ("pac", 200), ("dp", 100)]:
                x = a[k + "_emb"]
                norm = np.linalg.norm(x, axis=1)
                check(
                    x.shape == (n, 384)
                    and np.isfinite(x).all()
                    and np.all((norm == 0) | (np.abs(norm - 1) < 1e-4)),
                    "embedding",
                )
                for v in ["plain", "stem"]:
                    y = a[k + "_rouge_" + v]
                    check(y.shape == (n, 3) and np.all((y >= 0) & (y <= 1)), "ROUGE")
    check(np.array_equal(masks(200), read(out / "world_audit.json")["masks"]), "masks")
    return files


def install(files):
    for dst, (p, h) in files.items():
        if dst.exists():
            continue
        dst.parent.mkdir(mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
            with p.open("rb") as f:
                shutil.copyfileobj(f, tmp)
            tmp.flush()
            check(C.sha256_file(tmp.name) == h, "copy")
            os.link(tmp.name, dst)


def restore():
    os.umask(0o077)
    base.mkdir(exist_ok=True, mode=0o700)
    check(
        not base.is_symlink()
        and base.stat().st_uid == os.getuid()
        and not base.stat().st_mode & 0o077,
        "private staging permissions",
    )
    if all(
        (old / k / f"{i:04}.{ext}").exists()
        for i in range(100)
        for k, ext in [("arrays", "npz"), ("text_cache", "json")]
    ):
        meta = dict(source="local Round27")
        files = verify(old)
    else:
        work = Path(tempfile.mkdtemp(dir=base))
        folder = work / "release"
        folder.mkdir()
        dest = work / "unpacked"
        dest.mkdir()
        meta = download(folder)
        unpack(folder, dest)
        candidates = list(dest.rglob("arrays/0000.npz"))
        check(len(candidates) == 1, "archive layout")
        files = verify(candidates[0].parent.parent)
        install(files)
    verify(old)
    audit = dict(
        **meta,
        missing=[],
        verified_queries=100,
        sha256=digest(sorted(h for p, h in files.values())),
        source_commit=shell("git rev-parse HEAD"),
        seeds=read(out / "config.json")["seeds"],
        numpy=np.__version__,
        precision="float64",
    )
    if (out / "cache_audit.json").exists() and read(out / "cache_audit.json").get(
        "sha256"
    ) == audit["sha256"]:
        return
    write(out / "cache_audit.json", audit)
    if not (out / "existing_0_60.json").exists():
        write(out / "reproduction_audit.json", dict(**audit, status="ready"))
    write(
        out / "progress.json", dict(stage="Round27 verified", completed=100, total=100)
    )
    print(audit)


if __name__ == "__main__":
    restore()
