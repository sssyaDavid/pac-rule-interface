"""Frozen finite-world PAC experiments. CPU-only workers inherit arrays read-only."""

import multiprocessing as mp, sys, resource
import round28_core as core
import round30_core as post
import round31_voi as voi
import round31_bayesian as bayes
import round31_core as hist
import round30_semantic as sem
from cross_task.common import *

pool = mp.get_context("fork").Pool


def taskdata(r, name, b):
    if r == 33:
        return hist.load_experiment()
    out = dirs[r]
    p = out / "local" / name
    m = read(out / (name + "_manifest.json"))
    meta = read(p / f"block{b}.json")
    assert meta["key"] == digest([m, read(out / "config.json")])
    ids = m["queries"][100 * b : 100 * b + 100]
    assert len(ids) == len(set(ids)) and (len(ids) == 100 or r == 34)

    def missing():
        raise FileNotFoundError(name)

    rows = [
        cached(p / f"{i:04}.json", [meta["key"], idx], missing)
        for i, idx in enumerate(ids, b * 100)
    ]
    if r == 32:
        v = np.asarray(rows)
        k = len(m["labels"])
        eye = np.eye(k)
        assert v.shape == (100, 49) and v.min() >= 0 and v.max() < k
        picks = (masks(32) @ eye[v[:, :32]]).argmax(-1)
        return dict(
            picks=picks,
            onehot=eye[picks],
            Zero=v[:, -1],
            Public=eye[v[:, 32:48]].sum(1).argmax(-1),
            y=np.array(meta["labels"]),
        )

    def stack(key):
        return np.stack(
            [np.load(p / "arrays" / f"{i:04}.npz")[key] for i in range(len(rows))]
        )

    cand = stack("cand_emb")
    teachers = stack("pac_emb")
    assert cand.shape == (len(rows), 100, 384) and teachers.shape == (
        len(rows),
        200,
        384,
    )
    w = core.build_worlds(dict(cand_emb=cand, pac_emb=teachers))
    texts = np.array([v["candidates"] for v in rows])
    return dict(
        worlds=w,
        picks=w["picks"],
        onehot=w["onehot"],
        cand=cand,
        inner=w["scores"],
        kernel=cand @ cand.transpose(0, 2, 1),
        rouge=stack("cand_rouge_plain"),
        same_text=texts[:, :, None] == texts[:, None, :],
    )


def features(picks, k):
    probs = np.eye(k)[picks].mean(1)
    top = np.sort(probs)[:, -2:]
    return dict(
        confidence=top[:, 1],
        margin=top[:, 1] - top[:, 0],
        entropy=-(probs * np.log(np.maximum(probs, 1e-30))).sum(1),
        support=(probs > 0).sum(1),
        prior=probs.argmax(1),
    )


def topk(m, k, B):
    ix = np.argsort(m, kind="stable")
    ix = ix[m[ix] < 1][:k]
    a = np.zeros(len(m))
    if len(ix):
        a[ix] = B / len(ix)
    return a


def curve(q):
    if F["support"][q] == 1:
        return np.zeros(201), 0.0
    rng = np.random.default_rng([31099, q, 11])
    vals = [
        voi.estimate_query_voi(D, q, x, 48, rng)["voi"] for x in np.linspace(0, B, 201)
    ]
    ref = voi.estimate_query_voi(
        D, q, B / len(F["margin"]), 48, np.random.default_rng([31099, q, 13])
    )["voi"]
    return np.array(vals), ref


def allocations(ids, values, refs, r, seed=0):
    margin = F["margin"][ids]
    active = margin < 1
    n = len(ids)

    def prop(x):
        return voi.allocate_proportional(x, B, active)[0]

    units, _ = voi.dp_allocate(values[ids], 200)
    a = dict(
        Uniform=np.full(n, B / n),
        Entropy=prop(F["entropy"][ids]),
        Inverse=prop(1 / (margin + 0.05)),
        Weighted=prop(refs[ids]),
        Optimized=units * (B / 200),
        Top3=topk(margin, 3, B),
    )
    if r == 33:
        for k in [1, 5, 10]:
            a[f"Top{k}"] = topk(margin, k, B)
        a["Active"] = prop(np.ones(n))
        a["Matched"] = a["Active"] * active.mean()
        a["Random3"] = topk(
            np.where(active, np.random.default_rng(33001 + seed).random(n), 1), 3, B
        )
    if n == 1:
        a = {k: a["Uniform"] for k in a}
    for v in a.values():
        assert v.min() >= 0 and v.sum() <= B + 1e-12
    return a


def session(data, w, ids, budgets, rng):
    log = np.full(128, -np.log(128.0))
    out = np.zeros((5, len(ids)))
    for j, (q, b) in enumerate(zip(ids, budgets)):
        v = data["onehot"][q]
        p = data["picks"][q]
        if np.all(p == p[0]):
            out[:3, j] = p[0]
            continue
        h = np.bincount(p, weights=post.posterior_from_log(log)).argmax()
        noisy = h
        if b > 0:
            z, log, paid, _ = core.pac_step_diag(v, log, w, b, rng)
            log = post.normalize_log_posterior(log)
            noisy = z.argmax()
            out[3, j] = b * paid
        prob = np.bincount(p, weights=post.posterior_from_log(log))
        out[:3, j] = [prob.argmax(), noisy, h]
        out[4, j] = -prob @ np.log(np.maximum(prob, 1e-30))
    assert out[3].sum() <= sum(budgets) + 1e-12
    return out


def simulate(task):
    seed, i, w, ids, a = task
    results = {}
    for method, b in a.items():
        result = session(D, w, ids, b, np.random.default_rng([seed, i, 7]))
        results[method] = result
    return results


def trial(i):
    return session(
        D, i % 128, np.arange(100), np.ones(100) * 0.0002, np.random.default_rng(i)
    )[0].sum()


def benchmark():
    global D
    p = np.random.default_rng(7).integers(0, 4, (100, 128))
    D = dict(picks=p, onehot=np.eye(4)[p])
    rates = {}
    limit = max(1, len(os.sched_getaffinity(0)) - 6)
    for n in sorted({min(limit, x) for x in [16, 20, 24, 32]}):
        with pool(n) as workers:
            workers.map(trial, range(n))
            t = time.time()
            workers.map(trial, range(512))
            rates[n] = 512 / (time.time() - t)
        print(n, rates[n])
    write(
        joint / "cpu_benchmark.json",
        dict(
            workers=max(rates, key=rates.get),
            sessions_sec=rates,
            peak_worker_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        ),
    )


def bootstrap(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(31008)
    v = np.concatenate(
        [x[rng.integers(len(x), size=(250, len(x)))].mean(1) for _ in range(40)]
    )
    return [
        *np.percentile(v, [2.5, 97.5]),
        min(1, 2 * (1 + min(sum(v <= 0), sum(v >= 0))) / 10001),
    ]


def stats(metrics):
    tests = []
    for a, b in pairs:
        key = "utility" if b == "Nonprivate" else "fidelity"
        x = metrics[a][key] - metrics[b][key]
        s = x.mean(1)
        q = x.mean(0)
        lo, hi, p = bootstrap(s)
        ql, qh, qp = bootstrap(q)
        tests.append(
            dict(
                a=a,
                b=b,
                metric=key,
                effect=x.mean(),
                lo=lo,
                hi=hi,
                p=p,
                qlo=ql,
                qhi=qh,
                qp=qp,
                mcse=s.std(ddof=1) / np.sqrt(len(s)),
                seed_sd=s.reshape(5, -1).mean(1).std(ddof=1),
            )
        )
    for k in ["p", "qp"]:
        for row, v in zip(tests, core.holm_adjust([t[k] for t in tests])):
            row[k + "_holm"] = v
    return tests


def evaluate(r, name, block, bound, nworkers):
    global D, F, B
    out = dirs[r]
    cfg = read(out / "config.json")
    target = out / f"{name}_{block}_{bound}.json"
    if target.exists():
        return
    started = time.time()
    D = taskdata(r, name, block)
    n = len(D["picks"])
    ids = np.arange(n)
    k = D["onehot"].shape[-1]
    assert D["picks"].shape == (n, 128)
    F = features(D["picks"], k)
    B = C.kl_bernoulli(bound / 100)
    print("curves", name, block, bound)
    with pool(nworkers) as workers:
        values, refs = map(np.array, zip(*workers.map(curve, ids, chunksize=1)))
        alloc = [allocations(ids, values, refs, r, i) for i in range(5)]
        tasks = []
        for j, seed in enumerate(cfg["seeds"]):
            seed += block * 100
            for i, w in enumerate(np.random.default_rng(seed).integers(128, size=400)):
                tasks.append((seed, i, w, ids, alloc[j]))
        print("sessions", time.time() - started)
        res = workers.map(simulate, tasks, chunksize=8)
        if r == 34:
            mean = np.array(workers.map(mean_task, tasks, chunksize=4))
    worlds = np.array([t[2] for t in tasks])
    truth = D["picks"][:, worlds].T
    pred = {"Nonprivate": truth, "Prior": np.broadcast_to(F["prior"], truth.shape)}
    if r == 32:
        for key in ["Public", "Zero"]:
            pred[key] = np.broadcast_to(D[key], truth.shape)
    else:
        pred["Semantic"] = np.broadcast_to(
            [sem.prior_semantic_mbr(p, z) for p, z in zip(D["picks"], D["kernel"])],
            truth.shape,
        )
        if r == 34:
            pred.update(
                Mean=mean,
                Centroid=np.broadcast_to(
                    core.public_centroid_picks(D["cand"]), truth.shape
                ),
            )
    costs = {}
    diag = []
    for key in alloc[0]:
        arr = np.stack([x[key] for x in res])
        pred[key] = arr[:, 0].astype(int)
        if key == "Uniform":
            pred["Original"] = arr[:, 1].astype(int)
        schedule = np.array([a[key] for a in alloc])
        paid = arr[:, 3].sum(1)
        assert paid.min() >= 0 and paid.max() <= B + 1e-12
        costs[key] = dict(
            scheduled=schedule.sum(1).mean(),
            charged=paid.mean(),
            maximum=paid.max(),
            positive=(schedule > 0).sum(1).mean(),
            **{
                f"top{i}": np.sort(schedule)[:, -i:].sum(1).mean() / B
                for i in [1, 3, 5]
            },
        )
        h = arr[:, 2] == truth
        f = pred[key] == truth
        for j in ids:
            diag.append(
                dict(
                    method=key,
                    query=j,
                    confidence=F["confidence"][j],
                    margin=F["margin"][j],
                    entropy=F["entropy"][j],
                    support=F["support"][j],
                    prior=(pred["Prior"][:, j] == truth[:, j]).mean(),
                    history=h[:, j].mean(),
                    full=f[:, j].mean(),
                    gain=f[:, j].mean() - h[:, j].mean(),
                    wc=(~h[:, j] & f[:, j]).mean(),
                    cw=(h[:, j] & ~f[:, j]).mean(),
                    posterior_entropy=arr[:, 4, j].mean(),
                    charged=arr[:, 3, j].mean(),
                )
            )
    costs["Original"] = costs["Uniform"]
    if r == 34:
        costs["Mean"] = dict(charged=B, scheduled=B, maximum=B)
    metrics = {}
    rows = []
    assert set(pred) == set(cfg["methods"])
    for key, z in pred.items():
        assert z.shape == (2000, n) and z.min() >= 0 and z.max() < k
        met = dict(fidelity=100.0 * (z == truth))
        if r == 32:
            y = D["y"]
            met["utility"] = 100.0 * (z == y)
            if name != "qa":
                met["macro_f1"] = (
                    100
                    * np.mean(
                        [
                            2
                            * ((z == j) & (y == j)).sum(1)
                            / np.maximum(1, (z == j).sum(1) + (y == j).sum())
                            for j in range(k)
                        ],
                        0,
                    )[:, None]
                )
        else:
            for i, m in enumerate(C.METRICS):
                met[m] = 100 * D["rouge"][ids, z, i]
            met.update(
                utility=met["rougeL"],
                exact=100.0 * D["same_text"][ids, z, truth],
                semantic=D["kernel"][ids, z, truth],
                regret=D["inner"][ids, worlds[:, None], truth]
                - D["inner"][ids, worlds[:, None], z],
            )
        metrics[key] = met
        rows.append(
            dict(
                method=key,
                **{m: v.mean() for m, v in met.items()},
                **costs.get(key, dict(charged=0)),
                confidence=F["confidence"].mean(),
                support=F["support"].mean(),
                unanimous=(F["support"] == 1).mean(),
                entropy=F["entropy"].mean(),
                margin=F["margin"].mean(),
                mcse=met["fidelity"].mean(1).std(ddof=1) / np.sqrt(2000),
            )
        )
    for row in rows:
        row["error"] = 100 - row["utility"] if r == 32 else 100 - row["fidelity"]
        for ref in ["Prior", "Uniform", "Original", "Nonprivate"]:
            row["vs_" + ref] = row["fidelity"] - metrics[ref]["fidelity"].mean()
    tests = stats(metrics)
    write(
        target,
        dict(
            rows=rows,
            tests=tests,
            diag=diag,
            budget=B,
            seconds=time.time() - started,
            sessions=len(tasks),
            queries=n,
            allocations=alloc,
        ),
    )
    if r == 33:
        if bound == 60:
            audit = read(out / "reproduction_audit.json")
            expected = dict(
                Original=64.486,
                Uniform=87.013,
                Prior=87.0215,
                Weighted=87.1005,
                Optimized=87.1,
            )
            audit["differences"] = {
                m: metrics[m]["fidelity"].mean() - v for m, v in expected.items()
            }
            audit["status"] = (
                "REPRODUCED"
                if max(map(abs, audit["differences"].values())) < 0.00005
                else "NUMERICAL_DIFFERENCE"
            )
            audit["historical_environment"] = read(old / "manifest.json")["packages"]
            audit["current_numpy"] = np.__version__
            write(out / "reproduction_audit.json", audit)
        np.savez(out / "local" / f"curves{bound}.npz", values=values, refs=refs)
    print("validated", target)


def mean_task(t):
    seed, i, w, ids, _ = t
    return bayes.simulate_mean(
        D, w, B / len(ids), np.random.default_rng([seed, i, 9]), ids
    )


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        benchmark()
    else:
        r = int(sys.argv[1])
        out = dirs[r]
        (out / "local").mkdir(exist_ok=True)
        if r == 33 and read(out / "cache_audit.json")["missing"]:
            sys.exit("Missing Round 27 caches, see reproduction_audit.json")
        for bound in read(out / "config.json")["bounds"]:
            if r == 33:
                write(
                    out / "progress.json",
                    dict(
                        stage="historical budget sweep",
                        bound=bound,
                        workers=int(os.environ.get("ACL33_WORKERS", 32)),
                        completed=len(list(out.glob("existing_0_*.json"))),
                        total=5,
                    ),
                )
            evaluate(
                r,
                sys.argv[2],
                int(sys.argv[3]),
                bound,
                int(
                    os.environ.get(
                        "ACL33_WORKERS", read(joint / "cpu_benchmark.json")["workers"]
                    )
                ),
            )
