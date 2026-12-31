"""Frozen workload definitions. No private text is written to publishable files."""

from cross_task.common import *
from cross_task import sim as s
import pandas as pd
import sys, traceback, resource

J = root / "acl_final_evaluation"
L = J / "local"
R = {
    36: root / "cross_task/round36",
    37: root / "cross_model/round37",
    38: root / "prior_shift/round38",
    39: root / "robustness/round39",
}
names = ["ag", "sst", "qa", "bank"]
titles = dict(
    ag="AG News",
    sst="SST-2",
    qa="CommonsenseQA",
    bank="BANKING77-10",
    sam="SAMSum",
    existing="SAMSum-dev",
)
qwen = "Qwen/Qwen2.5-7B-Instruct"
qrev = "a09a35458c702b33eeacc393d103063234e8bc28"
B = 0.02013551355068882
oldblocks = [(n, b) for n in names for b in range(2)] + [("sam", 0)]
stability = [("existing", 0), ("sam", 0), ("ag", 0), ("ag", 1)]
contrasts = [
    ("Uniform", "Original"),
    ("Uniform", "Prior"),
    ("Uniform", "Public"),
    ("Optimized", "Original"),
    ("Optimized", "Prior"),
    ("Optimized", "Top3"),
    ("Optimized", "Nonprivate"),
]


def olddata(n, b):
    return s.taskdata(34 if n == "sam" else 33 if n == "existing" else 32, n, b)


def result(n, b):
    r = 34 if n == "sam" else 33 if n == "existing" else 32
    return read(dirs[r] / f"{n}_{b}_60.json")


def group(m):
    return np.where(
        m == 0, 0, np.searchsorted([0.05, 0.1, 0.2, 0.5, 1.0], m, side="right") + 1
    )


def audit():
    checked = {}
    for n, b in oldblocks + [("existing", 0)]:
        d = olddata(n, b)
        v = d["picks"]
        k = d["onehot"].shape[-1]
        assert v.shape == (100, 128) and np.all((v >= 0) & (v < k))
        f = s.features(v, k)
        np.testing.assert_allclose(
            [x["margin"] for x in result(n, b)["diag"] if x["method"] == "Uniform"],
            f["margin"],
        )
        checked[f"{n}{b}"] = dict(
            winners=digest(v.tolist()),
            shape=list(v.shape),
            K=k,
            utility=digest(d.get("y", d.get("rouge")).tolist()),
            schedule=digest(result(n, b)["allocations"]),
        )
    write(
        J / "cache_audit.json",
        dict(
            verified=checked,
            cpu=["36 historical", "38", "39A", "39B", "39C original"],
            gpu=["36 independent", "37 Qwen", "39C new partitions"],
            limitations="Round32 stores decisions, not token likelihoods. Trajectories replayed from seeds and frozen allocations.",
        ),
    )


def system():
    import torch

    c = torch.cuda
    quota = []
    here = Path(
        "/sys/fs/cgroup" + Path("/proc/self/cgroup").read_text().split("::")[-1].strip()
    )
    for p in [here, *here.parents]:
        if (p / "cpu.max").exists():
            quota.append((p / "cpu.max").read_text().strip())
    cores = min(
        [len(os.sched_getaffinity(0)), int(os.getenv("SLURM_CPUS_PER_TASK", "999"))]
        + [
            int(x.split()[0]) // int(x.split()[1])
            for x in quota
            if not x.startswith("max")
        ]
    )
    assert cores >= 6 and c.is_available() and c.is_bf16_supported()
    d = dict(
        cores=cores,
        quota=quota,
        affinity=sorted(os.sched_getaffinity(0)),
        slurm=os.getenv("SLURM_JOB_ID"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=c.get_device_name(),
        memory=c.mem_get_info(),
        python=sys.version,
    )
    for cmd in [
        "uname -m",
        "lscpu",
        "free -h",
        "df -h .",
        "nvidia-smi",
        "nvidia-smi -L",
        "which sbatch",
    ]:
        d[cmd] = shell(cmd)
    write(J / "hardware_manifest.json", d)


def norm(t):
    return C.norm_text(t).casefold()


def sample(train, test, m, name):
    used = set(m["queries"] + [m["smoke"]])
    # Exclude every training text and duplicate, independently of evaluation labels.
    excluded = {norm(x) for x, _ in train} | {norm(test[i][0]) for i in used}
    candidates = unique([x for x, _ in test], excluded)
    count = min(2000 if name == "ag" else 500, len(candidates) // 100 * 100)
    ids = np.random.default_rng(36001).choice(candidates, count, replace=False).tolist()
    assert not used.intersection(ids) and len(set(ids)) == count
    return dict(
        m, queries=ids, eligible=len(candidates), seed=36001, excluded_ids=sorted(used)
    )


def register():
    audit()
    data = {r: {} for r in R}
    for n in names:
        tr, te, m = prepare(n)
        assert m == read(dirs[32] / f"{n}_manifest.json")
        if n != "bank":
            data[36][n] = sample(tr, te, m, n)
        data[37][n] = m
        if n == "ag":
            pool = unique([x for x, y in tr], {norm(x) for x, y in te})
            pool = sorted(set(pool) - set(sum(m["groups"][32:], [])))
            for seed in [39001, 39002]:
                g = (
                    np.random.default_rng(seed)
                    .choice(pool, 128, replace=False)
                    .reshape(32, 4)
                    .tolist()
                    + m["groups"][32:]
                )
                assert len(set(sum(g, []))) == 192
                data[39][str(seed)] = dict(m, groups=g, seed=seed)
    for r in R:
        cfg = dict(
            round=r,
            models=[[model, revision], [qwen, qrev]],
            backend="BF16 SDPA native chat, answer-only mean token log likelihood, lowest index",
            worlds=128,
            T=100,
            B=B,
            seed_batches="31001..31005 + 100*block (zero based)",
            sessions=400,
            bootstrap=[31008, 10000],
            grid=[200, 48],
            reference=256,
            margin_epsilon=0.05,
            margin_bins=[
                "0",
                "(0,.05)",
                "[.05,.1)",
                "[.1,.2)",
                "[.2,.5)",
                "[.5,1)",
                "1",
            ],
            threshold=0.05,
            random3_seed=33001,
            estimator_seeds=list(range(39101, 39106)),
            draws=[48, 128, 256, 512, 1024],
            grid_sensitivity=[48, 128, 256],
            shift_seeds=list(range(38001, 38011)),
            concentration=0.2,
            lambdas=[0, 0.1, 0.25, 0.5, 0.75],
            contrasts=contrasts,
            main="Optimized minus Prior by margin; Uniform minus Original within model; decoder degradation at measured TV; downstream tests per task and metric, Holm within family",
        )
        out = R[r]
        if r in (38, 39):
            data[r]["reuse"] = read(J / "cache_audit.json")["verified"]
        for p in [Path(f"configs/round{r}/config.json"), out / "config.json"]:
            freeze(p, json.loads(json.dumps(cfg)))
        freeze(out / "dataset_manifest.json", data[r])
        freeze(
            out / "world_audit.json",
            {str(k): masks(k).astype(int).tolist() for k in [32, 200]},
        )
        freeze(out / "cache_audit.json", read(J / "cache_audit.json"))
        p = out / "pre_registration.md"
        if not p.exists():
            p.write_text(f"""# Round {r}
Source {shell('git rev-parse HEAD')}. Config {digest(cfg)}. Inputs {digest(data[r])}. See frozen JSON and source for all IDs and algorithms.
36 historical exploratory, independent natural blocks low <.05 vs other and nonunanimous other, ties excluded sensitivity, Optimized vs Threshold (fallback Top3) and Top3. Ratio withheld for net <= 1. Cluster bootstrap blocks.
37 Qwen vs Llama on identical IDs and partitions. Compare within-model gains. Historical Weighted uses 48 reference draws and is labeled separately.
38 Uniform true world, mechanism posterior unchanged. Decoder joint or complementary Dirichlet mixtures, ten seeds. True-to-assumed KL. Frozen original schedules.
39A paired session and conditional query bootstrap, pooled confusion Macro-F1 for fixed labels. SAMSum has no matched Public comparator. 39B five estimator seeds, independent evaluation streams, grid sensitivities historical SAMSum and first AG block. 39C fixed public groups.
P0 AG first 10 blocks, Qwen AG/SST, prior, utility, reference sensitivity. P1 remaining independent, Qwen QA, partitions. P2 banking and extra grid checks. No outcome-based pruning. Group membership only.
""")
    print({n: len(m["queries"]) for n, m in data[36].items()})


def jobs():
    for r, keys in [(36, names[:3]), (39, ["39001", "39002"]), (37, names)]:
        for key in keys:
            m = read(R[r] / "dataset_manifest.json")[key]
            for b in range(len(m["queries"]) // 100):
                yield r, key, b


def label(r, key, b):
    return f"{r}_{key}_{b:02}"


def manifest(r, key):
    return read(R[r] / "dataset_manifest.json")[key]


def stamp(r, key):
    return digest([manifest(r, key), read(R[r] / "config.json")])


def worlds(b):
    return [
        (seed, i, int(w))
        for seed in range(31001 + 100 * b, 31006 + 100 * b)
        for i, w in enumerate(np.random.default_rng(seed).integers(128, size=400))
    ]


def atom(p, **kw):
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".tmp")
    with t.open("wb") as f:
        np.savez_compressed(f, **kw)
    t.replace(p)


def workers(which):
    return read(J / "cpu_benchmark.json")["workers"][which]


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        globals()[cmd]()
