"""Publish aggregate evidence only, keeping simulation and workload uncertainty separate."""

from acl_final.stats import *
from acl_final.interpret import boundary_notes, stability_notes, shift_notes
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations

names_cn = {
    36: "决策边界与私有信息价值独立验证",
    37: "Bayesian-PAC跨模型泛化验证",
    38: "先验分布偏移与Bayesian鲁棒性",
    39: "统计显著性与VOI稳定性验证",
    40: "ACL最终联合实验总结",
}


def document(r, text):
    (Path("实验总结") / f"{r}-{names_cn[r]}.md").write_text(
        "# " + names_cn[r] + "\n\n" + text
    )


def md(df):
    return df.to_markdown(index=False, floatfmt=".4f")


def status(r, count, total, rows, seconds):
    out = R[r]
    state = "COMPLETED" if count == total else "PARTIAL" if count else "PENDING"
    if count:
        for k in ["fidelity", "utility"]:
            assert np.isfinite(rows[k]).all() and rows[k].between(0, 100.000001).all()
        if "max_charge" in rows:
            assert rows.max_charge.dropna().between(0, B + 1e-12).all()
        savecsv(out / "main_results.csv", rows)
    write(out / "validation.json", dict(status=state, validated=count, expected=total))
    write(
        out / "runtime_summary.json",
        dict(
            worker_wall_seconds=seconds,
            workers=read(J / "cpu_benchmark.json")["workers"],
        ),
    )
    write(
        out / "privacy_accounting.json",
        dict(
            cap=B,
            max_observed=(
                rows.max_charge.max() if len(rows) and "max_charge" in rows else None
            ),
            unit="nats per session, fixed group membership",
            note="Charged only for paid releases. Shift changes decoder only.",
        ),
    )
    return state


def newdata(r):
    rows = []
    details = []
    timing = 0
    count = 0
    total = 0
    mc = []
    for rr, key, b in jobs():
        if r != rr:
            continue
        total += 1
        p = L / label(r, key, b)
        if not (p / "metrics.json").exists():
            continue
        x = read(p / "metrics.json")
        d = __import__("acl_final.eval", fromlist=["load_new"]).load_new(r, key, b)
        task = titles["ag" if r == 39 else key]
        meta = dict(task=task, block=b, partition=key if r == 39 else "original")
        assert len(x["rows"]) == (13 if r == 36 else 9) and len(x["diagnostics"]) == (
            800 if r == 36 else 400
        )
        rows.extend([{**meta, **v} for v in x["rows"]])
        details.extend([{**meta, **v} for v in x["diagnostics"]])
        count += 1
        timing += x["seconds"]
        with np.load(p / "sessions.npz") as z:
            assert all(z[m].shape == (2000, 100) for m in z.files)
            for a, c in [
                ("Uniform", "Original"),
                ("Uniform", "Prior"),
                ("Optimized", "Top3"),
                ("Optimized", "Prior"),
            ] + ([("Optimized", "Threshold")] if r == 36 else []):
                for metric, target in [
                    ("fidelity", z["Nonprivate"]),
                    ("accuracy", d["y"]),
                ]:
                    v = 100 * ((z[a] == target).astype(float) - (z[c] == target)).mean(
                        1
                    )
                    mc.append(
                        dict(
                            **meta,
                            a=a,
                            b=c,
                            metric=metric,
                            effect=v.mean(),
                            mcse=v.std(ddof=1) / np.sqrt(2000),
                            seed_sd=v.reshape(5, 400).mean(1).std(ddof=1),
                        )
                    )
    if count:
        savecsv(R[r] / "block_effects.csv", mc)
        savecsv(R[r] / "query_results.csv", details)
    return pd.DataFrame(rows), pd.DataFrame(details), count, total, timing


def baseline():
    x = pd.read_csv(dirs[32] / "main_results.csv")
    x.block -= 1
    x["partition"] = "original"
    x["low_gain"] = np.nan
    h = pd.read_csv(dirs[32] / "information_value.csv")
    rows = []
    for n, b in oldblocks[:-1]:
        p = L / f"old_{n}_{b}.npz"
        if not p.exists():
            continue
        d = olddata(n, b)
        f = s.features(d["picks"], len(read(dirs[32] / f"{n}_manifest.json")["labels"]))
        with np.load(p) as z:
            for m in z.files:
                mask = (x.task == titles[n]) & (x.block == b) & (x.method == m)
                low = f["margin"] < 0.05
                if m == "Weighted256":
                    row = (
                        x[
                            (x.task == titles[n])
                            & (x.block == b)
                            & (x.method == "Weighted")
                        ]
                        .iloc[0]
                        .to_dict()
                    )
                    row.update(
                        method="Weighted256",
                        fidelity=100 * (z[m] == z["Nonprivate"]).mean(),
                        utility=100 * (z[m] == d["y"]).mean(),
                    )
                    if low.any():
                        row["low_gain"] = 100 * (
                            (z[m] == z["Nonprivate"])[:, low].mean()
                            - (z["Prior"] == z["Nonprivate"])[:, low].mean()
                        )
                    rows.append(row)
                elif low.any():
                    x.loc[mask, "low_gain"] = 100 * (
                        (z[m] == z["Nonprivate"])[:, low].mean()
                        - (z["Prior"] == z["Nonprivate"])[:, low].mean()
                    )
    if rows:
        x = pd.concat([x, pd.DataFrame(rows)])
    x["method"] = x.method.replace(
        {"Weighted": "Weighted48", "Weighted256": "Weighted"}
    )
    return x


def gains(df, groupby):
    res = []
    for key, g in df.groupby(groupby):
        avg = g.groupby("method").mean(numeric_only=True)
        f = avg.fidelity
        u = avg.utility
        res.append(
            dict(
                **dict(zip(groupby, key)),
                accuracy=u.Uniform,
                fidelity=f.Uniform,
                MAP_gain=f.Uniform - f.Original,
                accuracy_gain=u.Uniform - u.Original,
                over_prior=f.Uniform - f.Prior,
                VOI_uniform=f.Optimized - f.Uniform,
                VOI_top3=f.Optimized - f.Top3,
                confidence=avg.confidence.Uniform,
                unanimous=avg.unanimous.Uniform,
                margin=avg.margin.Uniform,
                support=avg.support.Uniform,
                low_gain=avg.low_gain.Optimized,
            )
        )
    return pd.DataFrame(res)


def compare_models(x):
    y = baseline()
    y["model"] = "Llama"
    x = x.copy()
    x["model"] = "Qwen"
    v = pd.concat([x, y])
    g = gains(v, ["task", "model"])
    savecsv(R[37] / "models.csv", g)
    diffs = []
    for n in names:
        qs = []
        ss = []
        for b in range(2):
            p = L / label(37, n, b) / "sessions.npz"
            oldp = L / f"old_{n}_{b}.npz"
            if not p.exists() or not oldp.exists():
                continue
            y = olddata(n, b)["y"]
            with np.load(p) as q, np.load(oldp) as l:

                def gain(z, m):
                    target = z["Nonprivate"] if m == "fidelity" else y
                    return 100 * (
                        (z["Uniform"] == target).astype(float)
                        - (z["Original"] == target)
                    )

                d = np.stack(
                    [gain(q, m) - gain(l, m) for m in ["fidelity", "accuracy"]]
                )
                qs.append(d.mean(1))
                ss.append(d.mean(2))
        if qs:
            for i, m in enumerate(["fidelity", "accuracy"]):
                vals = np.concatenate(qs, axis=1)[i]
                lo, hi, p = s.bootstrap(vals)
                sessions = np.concatenate(ss, axis=1)[i]
                diffs.append(
                    dict(
                        task=titles[n],
                        metric=m,
                        qwen_minus_llama=vals.mean(),
                        qlo=lo,
                        qhi=hi,
                        p=p,
                        mcse=sessions.std(ddof=1) / np.sqrt(len(sessions)),
                    )
                )
    correction(diffs, ["p"])
    savecsv(R[37] / "statistical_tests.csv", diffs)
    savecsv(
        R[37] / "absolute_scores.csv",
        v[["task", "block", "model", "method", "fidelity", "utility", "low_gain"]],
    )
    return g


def shift_report():
    records = []
    seconds = 0
    count = 0
    for n, b in oldblocks:
        p = L / f"shift_{n}_{b}.json"
        if not p.exists():
            continue
        x = read(p)
        assert len(x["rows"]) == 200
        records += x["rows"]
        seconds += x["seconds"]
        count += 1
    d = pd.DataFrame(records)
    state = status(38, count, 9, d, seconds)
    if not len(d):
        return
    agg = d.groupby(["task", "kind", "method", "lam", "seed"], as_index=False).mean(
        numeric_only=True
    )
    tests = []
    for key, g in agg.groupby(["task", "kind", "method", "lam"]):
        lo, hi, p = s.bootstrap(g.degradation.values)
        tests.append(
            dict(
                zip(["task", "kind", "method", "lam"], key),
                distance=g.tv.mean(),
                loss=g.degradation.mean(),
                lo=lo,
                hi=hi,
                p=p,
                sd=g.degradation.std(),
                recovery=g.recovery.mean(),
                utility_loss=g.utility_degradation.mean(),
                vs_noisy=(g.fidelity - g.noisy).mean(),
            )
        )
    correction(tests, ["p"])
    savecsv(R[38] / "statistical_tests.csv", tests)
    a = pd.DataFrame(tests)
    document(
        38,
        f"{state}。真实世界采样和条件高斯校准始终使用均匀先验。错误解码器按同一轨迹的似然重加权。paired 对互补世界等权，保持成员边际 50%。区间按十个扰动种子重采样，固定工作负载。距离为总变差，损失为正确解码减偏移解码。\n\n在测试范围内，相对噪声 argmax 的最小平均保真度差为 {a.vs_noisy.min():.4f} pp。不能外推至真实先验改变的场景。\n\n"
        + md(a),
    )


def stability_table():
    rows = []
    for p in sorted(L.glob("stability_*/*.json")):
        x = read(p)
        a = np.array(x.pop("allocation"))
        x.pop("estimated")
        x["vector"] = a
        rows.append(x)
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["top3_jaccard"] = np.nan
    d["allocation_L1"] = np.nan
    for key, g in d.groupby(["task", "block", "kind", "draws"]):
        overlaps = []
        dist = []
        for a, b in combinations(g.vector, 2):

            def top(v):
                return set(np.argsort(-v, kind="stable")[:3]) & set(np.flatnonzero(v))

            u, v = top(a), top(b)
            overlaps.append(len(u & v) / max(1, len(u | v)))
            dist.append(abs(a - b).sum() / B)
        if dist:
            d.loc[g.index, "top3_jaccard"] = np.mean(overlaps)
            d.loc[g.index, "allocation_L1"] = np.mean(dist)
    return d.drop(columns="vector")


def rounds():
    historical = read(R[36] / "historical_exploratory.json")
    for r in [36, 37, 39]:
        x, d, c, t, sec = newdata(r)
        out = R[r]
        if r == 39:
            st = stability_table()
            util = L / "utility.csv"
            if util.exists():
                savecsv(out / "statistical_tests.csv", pd.read_csv(util))
            if len(st):
                savecsv(out / "stability.csv", st)
            if len(x):
                orig = baseline()
                orig = orig[(orig.task == "AG News") & orig.method.isin(x.method)]
                partitions = gains(pd.concat([x, orig]), ["task", "partition"])
                savecsv(out / "partitions.csv", partitions)
            count = c + len(st) + int(util.exists())
            if count:
                rows = pd.concat([x, st], ignore_index=True)
                if rows.empty:
                    rows = pd.read_csv(dirs[32] / "main_results.csv")
                    rows = rows[
                        rows.method.isin(
                            ["Original", "Uniform", "Prior", "Optimized", "Top3"]
                        )
                    ][["task", "method", "block", "utility", "fidelity"]]
                    rows["source"] = "Round32 utility controls"
                state = status(
                    r, count, t + 131, rows, sec + (st.seconds.sum() if len(st) else 0)
                )
                if util.exists():
                    u = pd.read_csv(util)
                    doc = (
                        f"{state}。区间 qlo/qhi 对冻结分配下的查询重采样，slo/shi 对固定查询的匹配会话重采样。每个任务和指标分别对七项比较做 Holm 校正。Macro-F1 从合并的混淆计数重算。SAMSum 的公开对照为候选质心。\n\n"
                        + md(u)
                    )
                    if len(st):
                        v = (
                            st.groupby(["task", "kind", "draws"])
                            .agg(
                                fallback=("fallback", "mean"),
                                positive=("positive", "mean"),
                                L1=("allocation_L1", "mean"),
                                overlap=("top3_jaccard", "mean"),
                                fidelity=("fidelity", "mean"),
                                seed_sd=("fidelity", "std"),
                                seconds=("seconds", "sum"),
                            )
                            .reset_index()
                        )
                        doc += (
                            "\n\n### 估计稳定性\n\n按估计种子比较。L1 已除以总预算，重叠为前三项 Jaccard。相同分配复用评估。历史 Round 31 参考抽样为 256，Round 33 为 48。\n\n"
                            + md(v)
                        )
                    if len(x):
                        doc += "\n\n### 教师分组\n\n" + md(partitions)
                    document(r, doc + ("\n\n" + stability_notes(st) if len(st) else ""))
            continue
        state = status(r, c, t, x, sec)
        if not c:
            continue
        if r == 36:
            boundary(d, out, True)
            a = read(out / "boundary.json")
            text = (
                f"{state}。历史探索性样本中 {historical['low']}/{historical['n']} 条低边际查询贡献 {historical['low_net']}/{historical['net']} 次净恢复。独立样本中低边际查询 {a['low']}/{a['n']}，完全平票 {a['ties']} 条，贡献 {a['low_net']}/{a['net']} 次净恢复。贡献比例只在总净收益大于 1 时解释。低边际准确率变化 {a['low_accuracy']} pp。剔除共识后的连续相关系数为 {a['rho_nonunanimous_net']}。阈值回退比例 {x[x.method=='Threshold'].fallback.mean():.2%}。\n\n区间按自然区块重采样。罕见组数量限制统计功效。逐区块、逐任务排除结果见 leave_out.csv。\n\n"
                + md(pd.read_csv(out / "statistical_tests.csv"))
                + "\n\n"
                + md(pd.read_csv(out / "margin_groups.csv"))
            )
        else:
            g = compare_models(x)
            text = (
                f"{state}。两模型使用相同的查询、教师示范及世界。MAP_gain 为保真度增益，accuracy_gain 为准确率增益，均相对噪声 argmax。模型间比较使用同一查询的增益差。低边际收益为有低边际样本的区块均值。\n\n"
                + md(g)
            )
        document(r, text + ("\n\n" + boundary_notes() if r == 36 else ""))
    shift_report()


def table(i, title, d):
    p = J / f"table{i}"
    d = d.round(5)
    savecsv(p.with_suffix(".csv"), d)
    d.to_json(p.with_suffix(".json"), orient="records")
    p.with_suffix(".md").write_text("## " + title + "\n\n" + md(d))
    tex = ""
    for j in range(0, len(d), 24):
        tex += (
            r"\begin{table*}\centering\small\resizebox{\textwidth}{!}{"
            + "\n"
            + d.iloc[j : j + 24].to_latex(
                index=False, escape=True, float_format="%.4f", na_rep="--"
            )
            + r"}\caption{"
            + title
            + r"}\end{table*}"
            + "\n"
        )
    p.with_suffix(".tex").write_text(tex)
    return tex


def figure(i, x, y, groups, zero=True):
    fig, ax = plt.subplots(figsize=(6.9, 3.6), layout="constrained")
    for name, xx, yy, err in groups:
        ax.errorbar(
            xx, yy, yerr=err, fmt="o" if i == 8 else "o-", capsize=2, ms=4, label=name
        )
    if zero:
        ax.axhline(0, color="gray", linewidth=0.6)
    if i == 6:
        ax.set_ylim(0, 101)
    ax.set(xlabel=x, ylabel=y)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(fontsize=7, loc="best")
    ax.grid(axis="y", alpha=0.18)
    for ext in ["png", "pdf"]:
        fig.savefig(J / f"figure{i}.{ext}", dpi=300)
    plt.close(fig)


def consolidate():
    states = {
        r: (
            read(p / "validation.json")["status"]
            if (p / "validation.json").exists()
            else "PENDING"
        )
        for r, p in R.items()
    }
    historical = read(R[36] / "historical_exploratory.json")
    text = "、".join(f"Round {r} {v}" for r, v in states.items()) + "。\n\n"
    text += "历史探索性发现为 900 条中的 14 条贡献 1153/1320 次净恢复。Round 31 发布的参考估计使用 256 次抽样，Round 33 使用 48 次并在 60% 档回退。历史固定分配重放并未逐项精确复现。Round 34 独立 SAMSum 中 Uniform 相对 Original 提升 24.787 pp，而相对 Prior 仅提升 0.0195 pp。\n\n"
    english = ["Round %d %s." % (r, v) for r, v in states.items()]
    tex = ""

    def file(r, k):
        return R[r] / (k + ".csv")

    if file(39, "statistical_tests").exists():
        d = pd.read_csv(file(39, "statistical_tests"))
        u = d[
            (d.a == "Uniform")
            & (d.b == "Original")
            & d.metric.isin(["Accuracy", "rougeL"])
        ]
        tex += table(
            1,
            "Downstream utility, percentage or ROUGE points. Conditional query intervals.",
            d[["task", "metric", "a", "b", "effect", "qlo", "qhi", "qp_holm"]],
        )
        text += "### 下游效用\n\n" + md(u) + "\n\n"
        for row in u.itertuples():
            english.append(
                f"{row.task} {row.metric} changed by {row.effect:+.3f} points (conditional query 95 percent CI {row.qlo:.3f} to {row.qhi:.3f}) for uniform MAP versus noisy argmax."
            )
            text += f"{row.task} 的 {row.metric} 变化 {row.effect:+.4f} 点，查询区间 [{row.qlo:.4f}, {row.qhi:.4f}]，Holm 校正后 p={row.qp_holm:.4f}。\n\n"
        text += "跨零区间不支持等价性结论。\n\n"
    if file(37, "models").exists():
        g = pd.read_csv(file(37, "models"))
        tex += table(
            2,
            "Matched tasks and models. MAP gains relative to noisy argmax (pp).",
            g[
                [
                    "task",
                    "model",
                    "accuracy",
                    "fidelity",
                    "MAP_gain",
                    "accuracy_gain",
                    "over_prior",
                    "VOI_top3",
                ]
            ],
        )
        text += "### 跨模型\n\n" + md(g) + "\n\n"
        for m, v in g.groupby("model"):
            english.append(
                f"{m} improved fidelity in {(v.MAP_gain>0).sum()} of {len(v)} tasks, with a mean prior-only component of {(v.MAP_gain-v.over_prior).mean():.3f} pp."
            )
            text += f"{m} 的保真度在 {(v.MAP_gain>0).sum()}/{len(v)} 个任务上提升，准确率在 {(v.accuracy_gain>0).sum()}/{len(v)} 个任务上提升。先验单独贡献平均 {(v.MAP_gain-v.over_prior).mean():.4f} pp，Uniform 观测在此基础上平均增加 {v.over_prior.mean():.4f} pp。\n\n"
        figure(
            3,
            "Round 32 and 37 workloads",
            "MAP fidelity gain (pp)",
            [(m, v.task, v.MAP_gain, None) for m, v in g.groupby("model")],
        )
        figure(
            8,
            "Fidelity gain (pp)",
            "Accuracy gain (pp)",
            [(m, v.MAP_gain, v.accuracy_gain, None) for m, v in g.groupby("model")],
        )
    if file(36, "margin_groups").exists():
        d = pd.read_csv(file(36, "margin_groups"))
        g = d[d.method == "Optimized"]
        tex += table(
            3,
            "Independent blocks by frozen margin group, optimized VOI.",
            g[["group", "n", "net", "positive", "negative", "gain", "utility_gain"]],
        )
        v = (
            pd.read_csv(file(36, "main_results"))
            .groupby("method", as_index=False)
            .mean(numeric_only=True)
        )
        tex += table(
            4,
            "Independent classification blocks, utility and fidelity in percent.",
            v[
                [
                    "method",
                    "fidelity",
                    "utility",
                    "fid_over_prior",
                    "charged",
                    "top3",
                    "coverage",
                ]
            ],
        )
        q = pd.read_csv(file(36, "query_results"))
        z = q[q.method == "Optimized"].sort_values("margin")
        figure(
            1,
            "Initial margin bin (G0 to G6)",
            "Mean gain over prior (pp)",
            [
                (m, a.group, a.gain, None)
                for m, a in d[
                    d.method.isin(["Optimized", "Uniform", "Top3", "Threshold"])
                ].groupby("method")
            ],
        )
        figure(
            2,
            "Initial margin cutoff",
            "Cumulative net recoveries",
            [
                (
                    "Independent VOI",
                    z.groupby("margin").net.sum().index,
                    z.groupby("margin").net.sum().cumsum(),
                    None,
                )
            ],
        )
        a = read(R[36] / "boundary.json")
        english.append(
            f"On {a['n']} fresh queries, {a['low']} low-margin queries contributed {a['low_net']} of {a['net']} net recoveries under optimized VOI."
        )
        text += (
            "### 边界验证\n\n"
            + (Path("实验总结") / f"36-{names_cn[36]}.md")
            .read_text()
            .split("区间按")[0]
            + "\n\n"
        )
        if a["share"] is not None:
            text += (
                f"独立贡献比例 {a['share']:.2%}，历史探索值 {historical['share']:.2%}。"
                + (
                    "多数收益仍集中在低边际组。"
                    if a["share"] > 0.5
                    else "低边际组未贡献多数净收益。"
                )
                + "\n\n"
            )
        text += (
            boundary_notes()
            + "\n\n"
            + md(pd.read_csv(file(36, "statistical_tests")))
            + "\n\n"
        )
    if file(38, "statistical_tests").exists():
        x = pd.read_csv(file(38, "statistical_tests"))
        tex += table(
            5,
            "Decoder shift. Loss in pp with perturbation-seed intervals.",
            x[["task", "kind", "method", "distance", "loss", "lo", "hi", "recovery"]],
        )
        text += shift_notes(x) + "\n\n"
        y = x.groupby(["kind", "method", "lam"], as_index=False).mean(numeric_only=True)
        figure(
            4,
            "Measured total variation",
            "Mean fidelity degradation (pp)",
            [
                (" ".join(k), v.distance, v.loss, None)
                for k, v in y.groupby(["kind", "method"])
            ],
        )
        text += (
            "### 解码先验偏移\n\n"
            + md(y[["kind", "method", "distance", "loss", "recovery", "vs_noisy"]])
            + "\n\n"
        )
        english.append(
            f"The smallest mean advantage over noisy argmax across tested shift cells was {x.vs_noisy.min():.3f} pp. The mechanism prior was unchanged."
        )
    prior = pd.read_csv(dirs[33] / "main_results.csv")
    figure(
        5,
        "Theoretical membership success bound (%)",
        "Fidelity gain over prior (pp)",
        [
            (m, v.sort_values("bound").bound, v.sort_values("bound").vs_Prior, None)
            for m, v in prior[
                prior.method.isin(["Uniform", "Optimized", "Weighted", "Top3"])
            ].groupby("method")
        ],
    )
    if file(39, "stability").exists():
        x = pd.read_csv(file(39, "stability"))
        y = (
            x.groupby(["task", "block", "kind", "draws"])
            .agg(
                fallback=("fallback", "mean"),
                fidelity=("fidelity", "mean"),
                sd=("fidelity", "std"),
                L1=("allocation_L1", "mean"),
                overlap=("top3_jaccard", "mean"),
                utility=("utility", "mean"),
            )
            .reset_index()
        )
        tex += table(6, "VOI stability. SD across estimation seeds.", y)
        text += stability_notes(x) + "\n\n"
        text += "### VOI 稳定性\n\n" + md(y) + "\n\n"
        figure(
            6,
            "Prior-predictive draws",
            "Decision fidelity (%) ± seed SD",
            [
                (f"{k[0]} {k[1]} {k[2]}", v.draws, v.fidelity, v.sd)
                for k, v in y.groupby(["task", "block", "kind"])
            ],
        )
    if file(39, "partitions").exists():
        y = pd.read_csv(file(39, "partitions"))
        tex += table(
            7,
            "AG News teacher partitions.",
            y[
                [
                    "partition",
                    "accuracy",
                    "fidelity",
                    "MAP_gain",
                    "accuracy_gain",
                    "over_prior",
                    "VOI_uniform",
                    "support",
                    "unanimous",
                ]
            ],
        )
        text += "### 教师分组\n\n" + md(y) + "\n\n"
        figure(
            7,
            "AG News teacher partition",
            "MAP gain over original (pp)",
            [
                (k, y.partition.astype(str), y[k], None)
                for k in ["accuracy_gain", "MAP_gain"]
            ],
        )
        english.append(
            f"AG News accuracy gains ranged from {y.accuracy_gain.min():.3f} to {y.accuracy_gain.max():.3f} pp across recorded partitions."
        )
    tex += table(
        8,
        "Historical and independent SAMSum. Utility is ROUGE-L.",
        pd.read_csv(root / "acl_joint_evaluation/table5.csv"),
    )
    text += "### 投稿建议\n\n正文分别呈现有限候选的后验恢复、先验与保护观测的分解、边际和分配策略的验证。摘要只引用完成的任务及核实过的效应，不能用保真度替代任务准确率。附录报告教师分组、估计种子、负结果及全部统计区间。隐私结论限于注册的有限先验、固定示范组和会话预算，不保护查询，不提供记录级 DP。校准先验错误仍是开放问题。优化目标为初始先验下的单题近似，不保证动态全局最优。"
    document(40, text)
    body = " ".join(english)
    (J / "advisor_summary.md").write_text(
        "We test decision recovery beyond summarization using controlled task, model and teacher comparisons. "
        + body
        + " Higher fidelity need not imply higher task utility."
    )
    (J / "paper_ready_results.tex").write_text(
        r"""% Requires booktabs and graphicx
\paragraph{Experimental setup} We use fixed demonstration groups in 128 complementary worlds. One world is sampled per 100-query session with a 0.0201355 nat budget. We use five batches of 400 sessions and 10,000 paired resamples. Query intervals condition on the frozen allocation. Margin analyses resample natural blocks.
\paragraph{Results} """
        + body
        + r"""
\paragraph{Discussion} Membership protection concerns the registered groups and true mechanism prior. Prior-only recovery and observation gains are distinct. A higher fidelity score does not ensure higher accuracy. Failure to reject a difference does not establish equivalence.
"""
        + tex
    )


if __name__ == "__main__":
    rounds()
    consolidate()
