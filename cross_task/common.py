import hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np
import round27_core as C

root = Path("outputs")
joint = root / "acl_joint_evaluation"
old = root / "samsum/round27"
dirs = {
    32: root / "cross_task/round32",
    33: root / "samsum/round33",
    34: root / "samsum/round34",
}
sources = {
    "sst": [
        "nyu-mll/glue",
        "sst2",
        "validation",
        "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c",
    ],
    "ag": [
        "fancyzhx/ag_news",
        None,
        "test",
        "eb185aade064a813bc0b7f42de02595523103ca4",
    ],
    "qa": [
        "tau/commonsense_qa",
        None,
        "validation",
        "94630fe30dad47192a8546eb75f094926d47e155",
    ],
    "bank": [
        "PolyAI/banking77",
        None,
        "test",
        "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
    ],
    "sam": [
        "knkarthick/samsum",
        None,
        "test",
        "6b929ff10edec703164e3ddb2e94aae058c9ab5f",
    ],
}
model = "unsloth/Meta-Llama-3.1-8B-Instruct"
revision = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
pairs = [
    ("Uniform", "Original"),
    ("Uniform", "Prior"),
    ("Optimized", "Uniform"),
    ("Optimized", "Prior"),
    ("Optimized", "Top3"),
    ("Optimized", "Weighted"),
    ("Optimized", "Nonprivate"),
]


def read(p):
    return json.loads(p.read_text())


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp" + str(os.getpid()))
    t.write_text(
        json.dumps(
            d,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
    )
    t.replace(p)


def freeze(p, d):
    if p.exists():
        if read(p) != d:
            raise ValueError(f"frozen metadata mismatch {p}")
    else:
        write(p, d)


def digest(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def cached(p, key, fn):
    if not p.exists():
        d = fn()
        write(p, dict(key=key, data=d, sha=digest(d)))
    v = read(p)
    if v["key"] != key or digest(v["data"]) != v["sha"]:
        raise ValueError(str(p))
    return v["data"]


def shell(cmd):
    return subprocess.run(
        cmd, shell=True, capture_output=True, text=True
    ).stdout.strip()


def hardware():
    import torch, importlib.metadata as md, psutil

    c = torch.cuda
    d = dict(
        python=shell("which python; python -V"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        available=c.is_available(),
        count=c.device_count(),
        cpu=len(os.sched_getaffinity(0)),
        ram=psutil.virtual_memory().available,
        model=model,
        revision=revision,
    )
    for cmd in [
        "uname -m",
        "lscpu",
        "free -h",
        "df -h .",
        "nvidia-smi",
        "nvidia-smi -L",
        "which sbatch squeue qsub bsub",
        "cat /proc/self/cgroup /sys/fs/cgroup/{cpu,memory}.max",
        "ulimit -a",
    ]:
        d[cmd] = shell(cmd)
    if c.is_available():
        d.update(
            name=c.get_device_name(),
            capability=c.get_device_capability(),
            memory=c.mem_get_info(),
            bf16=c.is_bf16_supported(),
        )
    for (
        n
    ) in "transformers accelerate numpy scipy scikit-learn datasets sentence-transformers rouge-score matplotlib vllm flash-attn".split():
        try:
            d[n] = md.version(n)
        except md.PackageNotFoundError:
            d[n] = None
    write(joint / "hardware_manifest.json", d)


def masks(n):
    m = C.complement_masks(n, n // 2, 128, 27003 if n == 200 else 32003)
    C.check_masks(m, n // 2)
    return m


def setup(r):
    out = dirs[r]
    out.mkdir(exist_ok=True, parents=True)
    cfg = read(Path(f"configs/round{r}/config.json"))
    freeze(out / "config.json", cfg)
    write(out / "environment.json", read(joint / "hardware_manifest.json"))
    freeze(
        out / "world_audit.json",
        dict(masks=masks(32 if r == 32 else 200).astype(int).tolist(), balanced=True),
    )
    p = out / "pre_registration.md"
    if not p.exists():
        p.write_text(
            f"# Round {r}\nSource {shell('git rev-parse HEAD')}. Frozen config {digest(cfg)}. See config.json, world_audit.json and task manifests for exact inputs. Blockwise matched simulations, conditional query bootstrap and Holm within each seven-test workload. No selection on results. Group membership only. P0 first blocks, sweep and SAMSum before P1 second blocks, Banking and length. No resampling.\n"
        )
    if r == 33:
        missing = [
            str(old / k / f"{i:04}.{ext}")
            for k, ext in [("arrays", "npz"), ("text_cache", "json")]
            for i in range(100)
            if not (old / k / f"{i:04}.{ext}").exists()
        ]
        if (
            not missing
            and (out / "cache_audit.json").exists()
            and read(out / "cache_audit.json").get("verified_queries") == 100
        ):
            return
        audit = dict(
            missing=missing,
            seeds=cfg["seeds"],
            source=shell("git rev-parse HEAD"),
            status="BLOCKED" if missing else "ready",
            query_ids=read(old / "generation_plan.json")["query_indices"],
        )
        for f in ["cache_audit", "reproduction_audit"]:
            write(out / (f + ".json"), audit)
        if missing:
            write(out / "progress.json", audit)


def unique(rows, excluded):
    seen = set(excluded)
    ids = []
    for i, s in enumerate(rows):
        key = C.norm_text(s).casefold()
        if key and key not in seen:
            ids.append(i)
            seen.add(key)
    return ids


def item(row, name, labels):
    if name == "sam":
        return row["dialogue"], row["summary"]
    if name == "qa":
        c = row["choices"]
        assert c["label"] == list("ABCDE")
        return row["question"] + "\n" + "\n".join(
            a + ". " + b for a, b in zip(c["label"], c["text"])
        ), labels.index(row["answerKey"])
    return row.get("sentence", row.get("text")), row["label"]


def prepare(name):
    from datasets import load_from_disk, load_dataset

    path = Path("data_external/acl") / name
    src, sub, split, rev = sources[name]
    d = (
        load_from_disk(str(path))
        if path.exists()
        else load_dataset(src, sub, revision=rev)
    )
    sam = name == "sam"
    out = dirs[34 if sam else 32]
    labels = {
        "sst": ["negative", "positive"],
        "ag": ["World", "Sports", "Business", "Science and Technology"],
        "qa": list("ABCDE"),
        "sam": [],
        "bank": read(root / "banking77/round23/dataset_manifest.json")["label_names"],
    }[name]
    train, test = ([item(x, name, labels) for x in d[s]] for s in ["train", split])
    seed = 34001 if sam else 32001
    rng = np.random.default_rng(seed)
    ids = unique([x for x, y in test], [])
    pool = unique([x for x, y in train], {C.norm_text(x).casefold() for x, y in test})
    if sam:
        plan = read(old / "generation_plan.json")
        assert len(test) == 819
        used = set(plan["query_indices"]).union(
            *C.historical_query_usage().values(),
            *read(old / "query_overlap_audit.json")
            .get("historical_usage", {})
            .values(),
        )
        hashes = {digest(C.norm_text(test[i][0]).casefold()) for i in used}
        eligible = [
            i for i in ids if digest(C.norm_text(test[i][0]).casefold()) not in hashes
        ]
        q = rng.choice(eligible, min(100, len(eligible)), replace=False).tolist()
        clean = []
        seen = {C.norm_text(x) for x, y in test}
        for i, (x, y) in enumerate(train):
            if C.norm_text(x) not in seen:
                clean.append(i)
                seen.add(C.norm_text(x))
        assert (
            len(clean) == 14209
            and C.pac_group_ids(len(clean)).tolist() == plan["pac_group_train_ids"]
        )
        groups = [[clean[i] for i in g] for g in plan["pac_group_train_ids"]]
        smoke = next(i for i in ids if i in used)
        assert set(sum(groups, [])) <= set(pool)
        for k, v in dict(
            eligible_query_ids=eligible,
            selected_query_ids=q,
            historical_overlap_audit=dict(
                excluded=sorted(used),
                hashes=sorted(hashes),
                overlap=0,
                smoke=smoke,
                teacher_pool="Round27 indices, source text identity unverified",
            ),
        ).items():
            freeze(out / (k + ".json"), v)
    else:
        if name == "bank":
            mapping = d["train"].features["label"].names

            def convert(rows):
                return [
                    (x, labels.index(mapping[y]) if mapping[y] in labels else -1)
                    for x, y in rows
                ]

            train, test = convert(train), convert(test)
            pool = [i for i in pool if train[i][1] >= 0]
            ids = [i for i in ids if test[i][1] >= 0]
        smoke, *q = rng.choice(ids, 201, replace=False).tolist()
        groups = rng.choice(pool, 192, replace=False).reshape(48, 4).tolist()
        assert all(0 <= test[i][1] < len(labels) for i in q)
    manifest = dict(
        source=sources[name],
        checksum=digest([train, test]),
        seed=seed,
        groups=groups,
        queries=q,
        smoke=smoke,
        labels=labels,
        prompt="Round27" if sam else TEMPLATE,
    )
    freeze(out / (name + "_manifest.json"), manifest)
    return train, test, manifest


TEMPLATE = "Choose the correct answer. Reply with one letter only.\n{}\n{}"


def prompts(name, train, x, m):
    def render(g):
        if name == "sam":
            return C.prompt(
                x, [dict(dialogue=train[i][0], summary=train[i][1]) for i in g]
            )
        key = (
            ""
            if name == "qa"
            else "\n".join(f"{chr(65+i)}. {l}" for i, l in enumerate(m["labels"]))
        )
        return TEMPLATE.format(
            key,
            "\n\n".join(
                [f"{train[i][0]}\nAnswer: {chr(65+train[i][1])}" for i in g]
                + [x + "\nAnswer:"]
            ),
        )

    return [render(g) for g in m["groups"] + [[]]]
