from acl_final.base import *
from scipy.stats import spearmanr


def savecsv(p, rows):
    df = pd.DataFrame(rows)
    tmp = p.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(p)


def interval(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None, None]
    return [
        *np.quantile(v, [0.025, 0.975]),
        min(1.0, 2 * (1 + min((v <= 0).sum(), (v >= 0).sum())) / (1 + len(v))),
    ]


def correction(rows, keys):
    for k in keys:
        valid = [x for x in rows if x.get(k) is not None]
        for x, v in zip(valid, s.core.holm_adjust([x[k] for x in valid])):
            x[k + "_holm"] = v


def f1(counts):
    tp, den = np.split(counts, 2, axis=-1)
    return 200 * (tp / np.maximum(den, 1e-15)).mean(-1)


def transforms(z, d, metric):
    if metric.startswith("rouge"):
        v = 100 * d["rouge"][np.arange(100), z, C.METRICS.index(metric)]
    elif metric == "Accuracy":
        v = 100.0 * (z == d["y"])
    else:
        eye = np.eye(d["onehot"].shape[-1])
        y = eye[d["y"]]
        p = eye[z]
        v = np.concatenate([p * y, p + y], axis=2)
    return v.mean(0), v.mean(1)


def resample(values, macro, axis):
    # Each block retains its own workload and its own independently sampled sessions.
    rng = np.random.default_rng(31008 + axis)
    store = {k: [] for k in values}
    for _ in range(40):
        total = {k: 0 for k in values}
        for j in range(len(next(iter(values.values())))):
            n = len(next(iter(values.values()))[j][axis])
            weights = rng.multinomial(n, np.ones(n) / n, size=250) / n
            for k, v in values.items():
                total[k] += weights @ v[j][axis]
        for k, x in total.items():
            x = x / len(next(iter(values.values())))
            store[k].extend(f1(x) if macro else x)
    return {k: np.array(v) for k, v in store.items()}


def downstream():
    rows = []
    for n in names + ["sam"]:
        ds = [
            (olddata(n, b), dict(np.load(L / f"old_{n}_{b}.npz")))
            for nn, b in oldblocks
            if nn == n
        ]
        for metric in (
            C.METRICS
            if n == "sam"
            else ["Accuracy"] if n == "qa" else ["Accuracy", "Macro-F1"]
        ):
            macro = metric == "Macro-F1"
            vals = {k: [transforms(z[k], d, metric) for d, z in ds] for k in ds[0][1]}
            q, r = [resample(vals, macro, i) for i in [0, 1]]

            def score(k, j=None):
                v = np.concatenate([x[1] for x in vals[k]])
                if j is not None:
                    v = v.reshape(len(ds), 5, 400, -1)[:, j].reshape(
                        -1, v.shape[-1] if macro else 1
                    )
                return float(f1(v.mean(0)) if macro else v.mean())

            family = []
            for a, b in contrasts:
                lo, hi, p = interval(q[a] - q[b])
                sl, sh, sp = interval(r[a] - r[b])
                family.append(
                    dict(
                        task=titles[n],
                        metric=metric,
                        a=a,
                        b="Public centroid" if n == "sam" and b == "Public" else b,
                        score_a=score(a),
                        score_b=score(b),
                        effect=score(a) - score(b),
                        qlo=lo,
                        qhi=hi,
                        qp=p,
                        slo=sl,
                        shi=sh,
                        sp=sp,
                        mcse=(r[a] - r[b]).std(ddof=1),
                        seed_sd=np.std(
                            [score(a, i) - score(b, i) for i in range(5)], ddof=1
                        ),
                    )
                )
            correction(family, ["qp", "sp"])
            rows += family
        print("downstream", n)
    assert len(rows) == 70
    savecsv(L / "utility.csv", rows)


def historical_boundary():
    d = pd.concat([pd.read_csv(dirs[r] / "information_value.csv") for r in [32, 34]])
    d = d[d.method == "Optimized"].copy()
    assert len(d) == 900 and not d.duplicated(["task", "block", "query"]).any()
    d["net"] = np.rint(2000 * (d.full - d.prior)).astype(int)
    d["current"] = 100 * d.gain
    d["group"] = group(d.margin.to_numpy())
    d["wc"] = np.rint(2000 * d.wc)
    d["cw"] = np.rint(2000 * d.cw)
    assert np.allclose(d.wc - d.cw, 2000 * (d.full - d.history))
    # Historical logs store current-step transitions only; replay gives prior-to-full transitions.
    return d


def summary(d):
    x = d[d.margin < 0.05]
    total = int(d.net.sum())
    return dict(
        n=len(d),
        unanimous=int((d.margin == 1).sum()),
        low=len(x),
        ties=int((d.margin == 0).sum()),
        net=total,
        low_net=int(x.net.sum()),
        share=float(x.net.sum() / total) if total > 1 else None,
        affected=int((d.net != 0).sum()),
        prior=d.prior.mean() * 100,
        history=d.history.mean() * 100,
        full=d.full.mean() * 100,
        current=d.current.mean(),
        low_gain=x.net.mean() / 20 if len(x) else None,
        high_gain=(
            d[d.margin >= 0.05].net.mean() / 20 if (d.margin >= 0.05).any() else None
        ),
        wrong_correct=d.wc.sum(),
        correct_wrong=d.cw.sum(),
    )


def compare_margin(d, condition):
    low = d.margin < 0.05
    if condition == "exclude_ties":
        low = low & (d.margin > 0)
    high = d.margin >= 0.05
    if condition == "nonunanimous":
        high = high & (d.margin < 1)
    blocks = d.task.astype(str) + "_" + d.block.astype(str)
    weights = []
    for mask in [low, high]:
        agg = (
            pd.DataFrame(dict(n=mask.astype(int), v=d.net * mask / 20))
            .groupby(blocks)
            .sum()
        )
        weights.append(agg.to_numpy())
    a, b = weights
    rng = np.random.default_rng(31008)
    w = rng.multinomial(len(a), np.ones(len(a)) / len(a), size=10000)

    def ratio(x):
        return np.divide(
            x[..., 1],
            x[..., 0],
            out=np.full(x[..., 1].shape, np.nan),
            where=x[..., 0] > 0,
        )

    samples = ratio(w @ a) - ratio(w @ b)
    lo, hi, p = interval(samples)
    return dict(
        test=condition,
        effect=ratio(a.sum(0)) - ratio(b.sum(0)),
        lo=lo,
        hi=hi,
        p=p,
        valid_draws=np.isfinite(samples).sum(),
        low_n=low.sum(),
        high_n=high.sum(),
    )


def boundary(d, out, final):
    x = d[d.method == "Optimized"].copy()
    tests = [compare_margin(x, c) for c in ["all", "nonunanimous", "exclude_ties"]]
    for m in ["Threshold", "Top3", "Uniform", "Prior"]:
        vals = x.groupby(["task", "block"]).net.mean() / 20
        if m != "Prior":
            vals -= d[d.method == m].groupby(["task", "block"]).net.mean() / 20
        lo, hi, p = s.bootstrap(vals.values)
        tests.append(
            dict(
                test="Optimized-" + m,
                effect=vals.mean(),
                lo=lo,
                hi=hi,
                p=p,
                block_sd=vals.std(),
            )
        )
    correction(tests, ["p"])
    savecsv(out / "statistical_tests.csv", tests)
    sensitivity = []
    for cols in [["task"], ["task", "block"]]:
        for key, g in x.groupby(cols):
            sub = x.drop(g.index)
            if len(sub):
                sensitivity.append(dict(excluded=str(key), **summary(sub)))
    savecsv(out / "leave_out.csv", sensitivity)
    groups = []
    for (m, g), v in d.groupby(["method", "group"]):
        groups.append(
            dict(
                method=m,
                group=g,
                **summary(v),
                gain=v.net.mean() / 20,
                utility_gain=v.utility_gain.mean(),
                positive=v.positive.sum(),
                negative=v.negative.sum(),
            )
        )
    savecsv(out / "margin_groups.csv", groups)
    low = x[x.margin < 0.05]
    write(
        out / "boundary.json",
        dict(
            **summary(x),
            positive=x.positive.sum(),
            negative=x.negative.sum(),
            low_accuracy=low.utility_gain.mean() if len(low) else None,
            largest_net=x.net.max(),
            top5_net=x.net.nlargest(5).sum(),
            **{
                f"rho_{k}_{metric}": (
                    float(spearmanr(v.margin, v[metric]).statistic)
                    if v.margin.nunique() > 1 and v[metric].nunique() > 1
                    else None
                )
                for k, v in [("all", x), ("nonunanimous", x[x.margin < 1])]
                for metric in ["net", "current"]
            },
        ),
    )


def historical_report():
    d = historical_boundary()
    out = R[36]
    write(out / "historical_exploratory.json", summary(d))
    savecsv(out / "historical_query_stats.csv", d)
    print(summary(d))


if __name__ == "__main__":
    historical_report()
