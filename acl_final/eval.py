"""Read-only forked evaluation. Each task advances one trajectory in query order."""

from acl_final.base import *
from scipy.special import softmax
from itertools import combinations

ids = np.arange(100)


def load_new(r, key, b):
    p = L / label(r, key, b)
    meta = read(p / "ready.json")
    assert (
        meta["config"] == stamp(r, key)
        and C.sha256_file(p / "pred.npz") == meta["file"]
    )
    with np.load(p / "pred.npz") as z:
        v, y, k = z["pred"], z["y"], int(z["k"])
    assert (
        v.shape == (100, 49)
        and v.min() >= 0
        and v.max() < k
        and y.shape == (100,)
        and y.min() >= 0
        and y.max() < k
    )
    eye = np.eye(k)
    picks = (masks(32) @ eye[v[:, :32]]).argmax(-1)
    return dict(
        picks=picks,
        onehot=eye[picks],
        Zero=v[:, -1],
        Public=eye[v[:, 32:48]].sum(1).argmax(-1),
        y=y,
    )


def init(d, b):
    global D, F, W, Y, truth, base
    D = d
    F = s.features(D["picks"], D["onehot"].shape[-1])
    W = worlds(b)
    Y = np.array([w for _, _, w in W])
    truth = D["picks"][:, Y].T
    base = dict(Nonprivate=truth, Prior=np.broadcast_to(F["prior"], truth.shape))
    for m in ["Public", "Zero"]:
        if m in D:
            base[m] = np.broadcast_to(D[m], truth.shape)


def utility(z):
    if "y" in D:
        return (z == D["y"]) * 100.0
    return D["rouge"][ids, z, 2] * 100


def voivals(picks, k, budgets, n, seed):
    """Round 31 prior-predictive gain. Factor constant initial covariance once.
    Whitened mean coordinates scale with sqrt(b); no evaluation trajectory is used.
    """
    if np.ptp(picks) == 0:
        return np.zeros(len(budgets))
    v = np.eye(k)[picks]
    x = v - v.mean(0)
    _, u, vt = np.linalg.svd(x / np.sqrt(128), full_matrices=False)
    keep = u > u[0] * max(x.shape) * np.finfo(float).eps
    u = u[keep]
    coords = (x @ vt[keep].T) * np.sqrt(2 / (u * u.sum()))
    winners, first, counts = np.unique(picks, return_index=True, return_counts=True)
    mu = coords[first]
    a = counts.argmax()
    rng = np.random.default_rng(seed)
    out = []
    for b in budgets:
        if not b:
            out.append(0.0)
            continue
        scale = np.sqrt(b)
        w = rng.integers(128, size=n)
        obs = coords[w] * scale + rng.normal(size=(n, len(u)))
        log = np.log(counts) - 0.5 * ((obs[:, None] - mu * scale) ** 2).sum(-1)
        q = softmax(log, axis=1)
        out.append((q.max(1) - q[:, a]).mean())
    return np.asarray(out)


def estimate(task):
    q, draws, seed, grid = task
    return voivals(
        D["picks"][q],
        D["onehot"].shape[-1],
        np.linspace(0, B, 201) if grid else [B / 100],
        draws,
        [seed, q, 11 if grid else 13],
    )


def estimate_all(pool, draws, seed, grid):
    return np.array(
        pool.map(estimate, [(q, draws, seed, grid) for q in ids], chunksize=1)
    )


def optimized(values):
    units, _ = s.voi.dp_allocate(values, 200)
    return units * (B / 200)


def threshold(m):
    low = m < 0.05
    return low.astype(float) * B / low.sum() if low.any() else s.topk(m, 3, B)


def schedules(pool, r):
    m = F["margin"]
    active = m < 1

    def prop(w):
        return s.voi.allocate_proportional(w, B, active)[0]

    refs = estimate_all(pool, 256, 31099, False).ravel()
    values = estimate_all(pool, 48, 31099, True)
    a = dict(
        Uniform=np.full(100, B / 100),
        Weighted=prop(refs),
        Optimized=optimized(values),
        Top3=s.topk(m, 3, B),
    )
    if r == 36:
        a.update(
            Entropy=prop(F["entropy"]),
            Inverse=prop(1 / (m + 0.05)),
            Threshold=threshold(m),
        )
    out = []
    for j in range(5):
        v = a.copy()
        if r == 36:
            v["Random3"] = s.topk(
                np.where(active, np.random.default_rng(33001 + j).random(100), 1), 3, B
            )
        out.append(v)
    return out


def one(t):
    j, a = t
    seed, i, w = W[j]
    return s.session(D, w, ids, a, np.random.default_rng([seed, i, 7]))


def simulate(pool, arr):
    a = np.array(arr)
    if a.ndim == 1:
        a = np.tile(a, (5, 1))
    assert (
        a.shape == (5, 100)
        and np.isfinite(a).all()
        and a.min() >= 0
        and a.sum(1).max() <= B + 1e-12
    )
    v = np.array(pool.map(one, [(i, a[i // 400]) for i in range(2000)], chunksize=16))
    assert np.isfinite(v).all() and v[:, 3].sum(1).max() <= B + 1e-12
    return v[:, 0].astype("i2"), v[:, 1].astype("i2"), v[:, 2].astype("i2"), v[:, 3]


def delta(x):
    return dict(
        effect=x.mean(),
        mcse=x.mean(1).std(ddof=1) / np.sqrt(len(x)),
        seed_sd=x.reshape(5, -1).mean(1).std(ddof=1),
    )


def metric(m, z):
    fid = 100.0 * (z == truth)
    acc = utility(z)
    return dict(
        method=m,
        fidelity=fid.mean(),
        utility=acc.mean(),
        fid_over_prior=fid.mean() - 100 * (base["Prior"] == truth).mean(),
        utility_over_prior=acc.mean() - utility(base["Prior"]).mean(),
        confidence=F["confidence"].mean(),
        entropy=F["entropy"].mean(),
        margin=F["margin"].mean(),
        support=F["support"].mean(),
        unanimous=(F["margin"] == 1).mean(),
        mcse=fid.mean(1).std(ddof=1) / np.sqrt(2000),
        seed_sd=fid.reshape(5, -1).mean(1).std(ddof=1),
    )


def diagnostics(m, z, h, paid):
    prior = base["Prior"] == truth
    full = z == truth
    hist = h == truth
    gain = full.astype(float) - prior
    return [
        dict(
            method=m,
            query=j,
            margin=F["margin"][j],
            group=group(F["margin"])[j],
            prior=prior[:, j].mean(),
            history=hist[:, j].mean(),
            full=full[:, j].mean(),
            current=(full[:, j].astype(float) - hist[:, j]).mean() * 100,
            net=gain[:, j].sum(),
            positive=(~prior[:, j] & full[:, j]).sum(),
            negative=(prior[:, j] & ~full[:, j]).sum(),
            wc=(~hist[:, j] & full[:, j]).sum(),
            cw=(hist[:, j] & ~full[:, j]).sum(),
            charged=paid[:, j].mean(),
            utility_gain=u,
        )
        for j, u in enumerate((utility(z) - utility(base["Prior"])).mean(0))
    ]


def run_new(r, key, b):
    t = time.time()
    p = L / label(r, key, b)
    target = p / "metrics.json"
    if target.exists():
        return
    init(load_new(r, key, b), b)
    pred = base.copy()
    diag = []
    cost = {}
    with s.pool(workers("new")) as pool:
        arr = schedules(pool, r)
        for m in arr[0]:
            a = np.array([x[m] for x in arr])
            z, noisy, h, paid = simulate(pool, a)
            pred[m] = z
            if m == "Uniform":
                pred["Original"] = noisy
            diag.extend(diagnostics(m, z, h, paid))
            cost[m] = dict(
                scheduled=a.sum(1).mean(),
                charged=paid.sum(1).mean(),
                max_charge=paid.sum(1).max(),
                top3=np.sort(a)[:, -3:].sum(1).mean() / B,
                coverage=(a > 0).mean(),
            )
    cost["Original"] = cost["Uniform"]
    rows = [dict(**metric(m, z), **cost.get(m, {})) for m, z in pred.items()]
    for row in rows:
        m = row["method"]
        z = pred[m]
        low = F["margin"] < 0.05
        if low.any():
            row["low_gain"] = 100 * (
                (z == truth)[:, low].mean() - (base["Prior"] == truth)[:, low].mean()
            )
        row["fallback"] = bool(m == "Threshold" and not low.any())
    assert len(rows) == (13 if r == 36 else 9)
    atom(p / "sessions.npz", **pred)
    write(
        target,
        dict(rows=rows, diagnostics=diag, seconds=time.time() - t, allocations=arr),
    )
    print("validated", p, time.time() - t)


def new(mode):
    todo = [j for j in jobs() if mode in ("all", str(j[0]))]
    while todo:
        done = (L / "gpu_done").exists()
        for j in todo.copy():
            p = L / label(*j)
            if (p / "ready.json").exists():
                try:
                    run_new(*j)
                except Exception:
                    traceback.print_exc()
                    write(p / "failed.json", dict(stage="evaluation"))
                todo.remove(j)
        if done:
            break
        time.sleep(4)


def priors():
    out = []
    meta = []
    true = np.ones(128) / 128
    for kind in ["joint", "paired"]:
        for seed in range(38001, 38011):
            shift = np.random.default_rng(seed).dirichlet(
                np.full(128 if kind == "joint" else 64, 0.2)
            )
            if kind == "paired":
                shift = np.repeat(shift / 2, 2)
            for lam in [0, 0.1, 0.25, 0.5, 0.75]:
                p = (1 - lam) * true + lam * shift
                out.append(p)
                meta.append(
                    dict(
                        kind=kind,
                        seed=seed,
                        lam=lam,
                        tv=abs(p - true).sum() / 2,
                        kl=np.log(true / p).mean(),
                        entropy=-p @ np.log(p),
                        effective=1 / (p @ p),
                    )
                )
    return np.array(out), meta


def decode(post, assumed, indicator):
    # p_true is uniform. Reweight the exact history likelihood; normalize per decoder.
    w = assumed * post
    return ((w / w.sum(1, keepdims=True)) @ indicator).argmax(1)


def trajectory(task):
    j, a = task
    seed, i, w = W[j]
    rng = np.random.default_rng([seed, i, 7])
    log = np.full(128, -np.log(128.0))
    pred = np.empty((len(P), 100), dtype="i2")
    orig = np.empty(100, dtype="i2")
    cost = 0.0
    for q, b in enumerate(a):
        v = D["onehot"][q]
        p = D["picks"][q]
        if F["support"][q] == 1:
            pred[:, q] = p[0]
            orig[q] = p[0]
            continue
        if b > 0:
            z, log, paid, _ = s.core.pac_step_diag(v, log, w, b, rng)
            log = s.post.normalize_log_posterior(log)
            cost += paid * b
            orig[q] = z.argmax()
        else:
            orig[q] = -1
        pred[:, q] = support[q][decode(s.post.posterior_from_log(log), P, indicator[q])]
    assert cost <= B + 1e-12
    return pred, orig, cost


def shift(n, b):
    global P, indicator, support
    p = L / f"shift_{n}_{b}.json"
    if p.exists():
        return
    t = time.time()
    init(olddata(n, b), b)
    P, meta = priors()
    support = [np.unique(x) for x in D["picks"]]
    indicator = [np.ascontiguousarray(v[:, a]) for v, a in zip(D["onehot"], support)]
    prior = np.stack([a[(P @ v).argmax(1)] for a, v in zip(support, indicator)], 1)
    assert np.all(prior[::5] == F["prior"])
    rows = []
    schedules = result(n, b)["allocations"][0]
    with s.pool(workers("shift")) as pool:
        for m in ["Uniform", "Optimized"]:
            a = np.array(schedules[m])
            assert np.all(a >= 0) and a.sum() <= B + 1e-12
            res = pool.map(trajectory, [(j, a) for j in range(2000)], chunksize=10)
            predicted = np.stack([v[0] for v in res], 1)
            orig = np.array([v[1] for v in res])
            if m == "Uniform":
                noisy = 100 * (orig == truth).mean()
                noisy_u = utility(orig).mean()
            correct = predicted[0]
            charge = np.array([v[2] for v in res])
            assert np.all(predicted[::5] == correct)
            for j, z in enumerate(predicted):
                change = 100 * ((z == truth).astype(float) - (correct == truth))
                d = delta(change)
                pf = 100 * (prior[j] == truth).mean()
                rows.append(
                    dict(
                        task=titles[n],
                        block=b,
                        method=m,
                        **meta[j],
                        fidelity=100 * (z == truth).mean(),
                        utility=utility(z).mean(),
                        prior=pf,
                        prior_utility=utility(prior[j]).mean(),
                        recovery=100 * (z == truth).mean() - pf,
                        degradation=-d["effect"],
                        utility_degradation=utility(correct).mean() - utility(z).mean(),
                        noisy=noisy,
                        noisy_utility=noisy_u,
                        charged=charge.mean(),
                        max_charge=charge.max(),
                        mcse=d["mcse"],
                        seed_sd=d["seed_sd"],
                    )
                )
    write(p, dict(rows=rows, seconds=time.time() - t))
    print("shift", n, b, time.time() - t)


def historical(n, b):
    p = L / f"old_{n}_{b}.npz"
    if p.exists():
        return
    init(olddata(n, b), b)
    pred = base.copy()
    a = result(n, b)["allocations"][0]
    with s.pool(workers("robust")) as pool:
        for m in ["Uniform", "Optimized", "Top3"]:
            pred[m], noisy, _, _ = simulate(pool, a[m])
            if m == "Uniform":
                pred["Original"] = noisy
        if n != "sam":
            refs = estimate_all(pool, 256, 31099, False).ravel()
            sched = s.voi.allocate_proportional(refs, B, F["margin"] < 1)[0]
            pred["Weighted256"] = simulate(pool, sched)[0]
    if n == "sam":
        pred["Public"] = np.broadcast_to(
            s.core.public_centroid_picks(D["cand"]), truth.shape
        )
    atom(p, **pred)
    print("historical", n, b)


def stability_run(n, b):
    t = time.time()
    init(olddata(n, b), b)
    rowdir = L / f"stability_{n}_{b}"
    rowdir.mkdir(exist_ok=True)
    with s.pool(workers("robust")) as pool:
        for typ, draws in [("ref", x) for x in [48, 256, 128, 512, 1024]] + (
            [("grid", x) for x in [48, 128, 256]]
            if (n, b) in [("ag", 0), ("existing", 0)]
            else []
        ):
            for seed in range(39101, 39106):
                target = rowdir / f"{typ}_{draws}_{seed}.json"
                if target.exists():
                    continue
                start = time.time()
                v = estimate_all(pool, draws, seed, typ == "grid")
                if typ == "ref":
                    a, fb = s.voi.allocate_proportional(v.ravel(), B, F["margin"] < 1)
                    val = v.ravel()
                else:
                    a = optimized(v)
                    fb = False
                    val = v.max(1)
                est = time.time() - start
                dest = rowdir / (digest(a.tolist()) + ".npz")
                if not dest.exists():
                    z, _, _, cost = simulate(pool, a)
                    atom(dest, z=z, cost=cost.sum(1))
                with np.load(dest) as f:
                    z = f["z"]
                    cost = f["cost"]
                assert cost.max() <= B + 1e-12
                write(
                    target,
                    dict(
                        task=titles[n],
                        block=b,
                        kind=typ,
                        draws=draws,
                        seed=seed,
                        voi=val.sum(),
                        positive=(val > 0).sum(),
                        fallback=bool(fb),
                        allocation=a,
                        estimated=val,
                        charged=cost.mean(),
                        max_charge=cost.max(),
                        est_seconds=est,
                        seconds=time.time() - start,
                        **metric("Weighted" if typ == "ref" else "Optimized", z),
                    ),
                )
            print("stability", n, b, typ, draws, time.time() - t)


def guarded(fn, *args):
    try:
        fn(*args)
    except Exception:
        traceback.print_exc()
        write(
            L / f'error_{fn.__name__}_{"_".join(map(str,args))}.json',
            dict(time=time.time()),
        )


if __name__ == "__main__":
    if sys.argv[1] == "new":
        new(sys.argv[2])
    elif sys.argv[1] == "shift":
        for n, b in oldblocks:
            guarded(shift, n, b)
    else:
        for n, b in oldblocks:
            guarded(historical, n, b)
        from acl_final.stats import downstream

        guarded(downstream)
        for n, b in stability:
            guarded(stability_run, n, b)
