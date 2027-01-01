"""Render only audited cells. Missing workloads remain explicit."""

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cross_task.common import *

names = {
    32: "Bayesian-PAC跨任务泛化验证",
    33: "隐私预算与Bayesian信息价值分析",
    34: "Bayesian-PAC独立测试集验证",
    35: "ACL投稿联合实验总结",
}
labels = {
    "sst": "SST-2",
    "ag": "AG News",
    "qa": "CommonsenseQA",
    "bank": "BANKING77-10",
    "sam": "SAMSum",
    "existing": "SAMSum-dev",
}


def report(r, body):
    (Path("实验总结") / f"{r}-{names[r]}.md").write_text(
        "# " + names[r] + "\n\n" + body
    )


def table(i, df):
    p = joint / f"table{i}"
    df.to_csv(p.with_suffix(".csv"), index=False)
    df.to_json(p.with_suffix(".json"), orient="records")
    p.with_suffix(".md").write_text(df.to_markdown(index=False, floatfmt=".4f"))
    tex = ""
    for j in range(0, len(df), 22):
        tex += (
            r"\begin{table*}\centering\small\resizebox{\textwidth}{!}{"
            + "\n"
            + df.iloc[j : j + 22].to_latex(
                index=False, escape=True, float_format="%.4f", na_rep="--"
            )
            + r"}\caption{"
            + titles[i - 1]
            + r"}\end{table*}"
            + "\n"
        )
    p.with_suffix(".tex").write_text(tex)
    return tex


titles = [
    "Cross-task accuracy (percent)",
    "Decision fidelity (percent)",
    "Bayesian contrasts (percentage or ROUGE points). Fixed-session and conditional query intervals are separate.",
    "Allocation and charged information (nats)",
    "Independent SAMSum and historical reference",
    "CPU evaluation time (seconds)",
    "Prior confidence and support",
]


def plot(i, x, y, df):
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
    for m, g in df.groupby("method"):
        if i == 8:
            ax.scatter(g[x], g[y], label=m)
        elif i == 5:
            ax.scatter(g[x], g[y], label=m, alpha=0.55, s=8)
        else:
            ax.errorbar(
                g[x],
                g[y],
                yerr=1.96 * g.mcse if y == "fidelity" and "mcse" in g else None,
                marker="o",
                ms=3,
                label=m,
            )
    ax.set(
        xlabel=x,
        ylabel=dict(
            fidelity="Decision fidelity (%) ± 1.96 MCSE",
            utility="Accuracy (%)",
            vs_Prior="Gain over prior (pp)",
            gain="Observation gain (pp)",
        )[y],
    )
    if y == "fidelity":
        ax.set_ylim(0, 103)
    else:
        ax.axhline(0, color="gray", lw=0.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=7, bbox_to_anchor=(1, 1))
    save(i, fig)


def save(i, fig):
    for ext in ["pdf", "png"]:
        fig.savefig(joint / f"figure{i}.{ext}", dpi=300)
    plt.close(fig)


def main():
    allrows = []
    tests = []
    details = []
    times = []
    notes = []
    english = []
    status = {}
    for r, out in dirs.items():
        rows = []
        ts = []
        diag = []
        runtime = []
        privacy = {}
        files = (
            [(n, b, 60) for n in ["sst", "ag", "qa", "bank"] for b in range(2)]
            if r == 32
            else [
                ("sam" if r == 34 else "existing", 0, v)
                for v in read(out / "config.json")["bounds"]
            ]
        )
        for n, b, v in files:
            p = out / f"{n}_{b}_{v}.json"
            if not p.exists():
                continue
            d = read(p)
            meta = dict(task=labels[n], block=b + 1, bound=v)
            assert (
                d["sessions"] == 2000
                and len(d["tests"]) == 7
                and len(d["rows"]) == len(read(out / "config.json")["methods"])
            )
            for row in d["rows"]:
                assert (
                    np.isfinite(
                        [x for x in row.values() if not isinstance(x, str)]
                    ).all()
                    and 0 <= row["charged"] <= d["budget"] + 1e-12
                    and 0 <= row["fidelity"] <= 100
                )
            for dest, k in [(rows, "rows"), (ts, "tests"), (diag, "diag")]:
                dest.extend([{**meta, **x} for x in d[k]])
            runtime.append(dict(**meta, seconds=d["seconds"], queries=d["queries"]))
            privacy[p.stem] = {x["method"]: x["charged"] for x in d["rows"]}
        done = len(runtime) == len(files) and (
            r != 33 or len(list(out.glob("length_*.json"))) == 18
        )
        state = (
            "COMPLETED"
            if done
            else (
                "BLOCKED"
                if r == 33 and read(out / "cache_audit.json")["missing"]
                else "PARTIAL" if rows else "PENDING"
            )
        )
        status[r] = state
        write(
            out / "validation.json",
            dict(status=state, validated=len(runtime), expected=len(files)),
        )
        if r != 33:
            write(out / "cache_audit.json", dict(validated_blocks=runtime))
        write(out / "runtime_summary.json", runtime)
        write(out / "privacy_accounting.json", privacy)
        body = f"状态 {state}，通过校验的工作负载 {len(runtime)}/{len(files)}。"
        if state == "BLOCKED":
            body += " 缺少 Round 27 原始数组及文本缓存，无法复现或执行新预算扫描。既有测试集仅供探索。"
        if r == 34:
            body += " 验证查询泛化。复用历史分组索引，无法核验原服务器的逐条文本和模型权重是否相同。"
        if rows:
            for filename, data in [
                ("main_results", rows),
                ("statistical_tests", ts),
                ("information_value", diag),
            ]:
                pd.DataFrame(data).to_csv(out / (filename + ".csv"), index=False)
            body += "\n\n效用为分类准确率（%）或 ROUGE-L 点。保真度衡量与无噪声决策的一致率（%）。\n\n" + pd.DataFrame(
                rows
            )[
                [
                    "task",
                    "block",
                    "bound",
                    "method",
                    "utility",
                    "fidelity",
                    "vs_Prior",
                    "charged",
                ]
            ].to_markdown(
                index=False, floatfmt=".5f"
            )
            body += "\n\n固定负载区间为 lo–hi，冻结分配的查询区间为 qlo–qhi。每个负载的七项比较分别做 Holm 校正。\n\n" + pd.DataFrame(
                ts
            ).to_markdown(
                index=False, floatfmt=".5f"
            )
        if r == 33 and rows:
            audit = read(out / "reproduction_audit.json")
            body += "\n\n### 历史复现核查\n\n本轮预算扫描遵循预注册的 48 次抽样。60% 档的加权参考值全为零，因此退回非共识查询均分。Round 31 发布的加权参考值采用 256 次抽样，网格仍用 48 次。下表单独核查已发布的分配，不替代新扫描。"
            if "published_schedule_replay" in audit:
                replay = audit["published_schedule_replay"]
                body += "\n\n" + pd.DataFrame(
                    {
                        "保真度（%）": replay["scores"],
                        "相对历史差值（pp）": replay["delta_pp"],
                    }
                ).to_markdown(floatfmt=".4f")
            notes.append(
                "The 60 percent sweep used 48 reference draws and fell back to equal active weights. Published Round 31 used 256 reference draws. See the separate replay audit."
            )
        report(r, body)
        notes.append(f"Round {r} {state}")
        allrows += rows
        tests += ts
        details += diag
        times += runtime
    body = (
        "，".join(notes)
        + "。\n\n仅保护示范组参与状态。成员推断上界是理论平均上界，未测量攻击准确率。不同候选维度仅作描述性比较。\n\n"
    )
    tex = r"""% Requires graphicx and booktabs
\paragraph{Experimental setup} We use a finite prior over 128 complementary balanced worlds with fixed demonstration groups. A session draws one world and shares its information budget across 100 decisions. We use five batches of 400 sessions and 10,000 paired bootstrap draws. Query intervals condition on frozen allocations. The protection concerns group membership only.
\paragraph{Results}
"""
    if allrows:
        df = pd.DataFrame(allrows)
        st = pd.DataFrame(tests)
        q = pd.DataFrame(details)
        avg = df.groupby(["task", "bound", "method"], as_index=False).mean(
            numeric_only=True
        )
        avg["mcse"] = (
            df.assign(v=df.mcse**2)
            .groupby(["task", "bound", "method"])
            .v.agg(lambda x: np.sqrt(x.sum()) / len(x))
            .values
        )
        cl = avg[~avg.task.str.contains("SAMSum")]
        sam = avg[avg.task == "SAMSum"]
        dev = avg[avg.task == "SAMSum-dev"]
        ref = read(root / "samsum/round31/main_results.json")
        comparison = pd.DataFrame(
            [
                dict(
                    task="Round31",
                    method=m,
                    utility=ref[k]["rougeL"],
                    fidelity=100 * ref[k]["fidelity"],
                )
                for m, prefix in zip(
                    ["Original", "Prior", "Uniform", "Weighted", "Optimized"],
                    ["M0", "B3", "M1", "M4", "M5"],
                )
                for k in ref
                if k.startswith(prefix + "_")
            ]
            + [
                dict(
                    task="Round34",
                    method=row.method,
                    utility=row.utility,
                    fidelity=row.fidelity,
                )
                for row in sam.itertuples()
            ]
        )
        for i, t in enumerate(
            [
                (
                    cl[["task", "method", "utility", "macro_f1"]]
                    if "macro_f1" in cl
                    else cl
                ),
                avg[["task", "bound", "method", "fidelity", "mcse"]],
                st[
                    [
                        "task",
                        "block",
                        "bound",
                        "a",
                        "b",
                        "effect",
                        "lo",
                        "hi",
                        "qlo",
                        "qhi",
                        "p_holm",
                        "qp_holm",
                    ]
                ],
                avg[
                    [
                        "task",
                        "bound",
                        "method",
                        "charged",
                        "positive",
                        "top1",
                        "top3",
                        "top5",
                    ]
                ],
                comparison if len(sam) else sam,
                pd.DataFrame(times),
                avg[
                    [
                        "task",
                        "bound",
                        "confidence",
                        "entropy",
                        "margin",
                        "support",
                        "unanimous",
                    ]
                ].drop_duplicates(),
            ],
            1,
        ):
            if len(t):
                tex += table(i, t)
        mainmethods = ["Original", "Uniform", "Prior", "Optimized", "Top3", "Weighted"]
        sub = avg[(avg.bound == 60) & avg.method.isin(mainmethods)]
        plot(1, "task", "fidelity", sub)
        plot(2, "bound", "fidelity", dev[dev.method.isin(mainmethods)])
        plot(3, "task", "vs_Prior", sub)
        plot(
            6,
            "task",
            "vs_Prior",
            avg[
                (avg.bound == 60)
                & avg.method.isin(
                    ["Top3", "Weighted", "Optimized", "Inverse", "Entropy"]
                )
            ],
        )
        g = q[q.method.isin(["Uniform", "Optimized"])].copy()
        g["gain"] *= 100
        plot(5, "confidence", "gain", g)
        if len(sam):
            plot(
                7,
                "task",
                "fidelity",
                comparison[
                    comparison.method.isin(mainmethods[:-1])
                    & (comparison.method != "Top3")
                ],
            )
        plot(8, "fidelity", "utility", cl[cl.method.isin(mainmethods)])
        for (task, bound), group in avg.groupby(["task", "bound"]):
            a = group.set_index("method")
            f = a.fidelity
            u = a.utility
            s = f"{task} ({bound}\\%)"
            english.append(
                f"{s} across {int(df[(df.task==task)&(df.bound==bound)].block.nunique())} available block(s), uniform MAP changed fidelity by {f.Uniform-f.Original:+.4f} pp and downstream utility by {u.Uniform-u.Original:+.4f} points versus noisy argmax. Optimized VOI changed fidelity by {f.Optimized-f.Prior:+.4f} pp versus prior and {f.Optimized-f.Top3:+.4f} pp versus Top-3."
            )
            body += f"\n### {task}，上界 {bound}%\n\nUniform 相对 Original 的保真度变化 {f.Uniform-f.Original:+.4f} pp，效用变化 {u.Uniform-u.Original:+.4f} 点。Prior 单独解释的保真度差值为 {f.Prior-f.Original:+.4f} pp。Optimized 相对 Uniform、Prior 和 Top-3 分别为 {f.Optimized-f.Uniform:+.4f}、{f.Optimized-f.Prior:+.4f}、{f.Optimized-f.Top3:+.4f} pp，效用距非隐私基线 {u.Optimized-u.Nonprivate:+.4f} 点。前三项预算占比 {a.top3.Optimized:.2%}。\n"
        body += "\n\n" + st[
            [
                "task",
                "block",
                "bound",
                "a",
                "b",
                "effect",
                "lo",
                "hi",
                "qlo",
                "qhi",
                "p_holm",
                "qp_holm",
            ]
        ].to_markdown(index=False, floatfmt=".5f")
        lengths = [x for p in dirs[33].glob("length_*.json") for x in read(p)]
        if lengths:
            z = pd.DataFrame(lengths).pivot(
                index="bound", columns=["T", "method"], values="fidelity"
            )
            fig, ax = plt.subplots()
            im = ax.imshow(
                z.xs("Optimized", level=1, axis=1) - z.xs("Prior", level=1, axis=1),
                aspect="auto",
            )
            ax.set_xticks(range(6), [1, 5, 10, 25, 50, 100])
            ax.set_yticks(range(3), [60, 75, 90])
            ax.set(xlabel="Session length", ylabel="Membership bound (%)")
            fig.colorbar(im, label="VOI minus prior (pp)")
            save(4, fig)
    body += "\n\n### 投稿建议\n\n摘要只采用已验证且跨负载一致的结论。正文区分有限候选解码、先验贡献与预算分配三项问题。附录列出所有种子波动、条件查询区间与失败记录。保真度改善不能直接解释为下游效用改善。未完成项不能用来支持跨任务或独立复现结论。"
    if len(list(dirs[33].glob("existing_0_60.json"))):
        body += "\n\nRound 33 在 60% 档未逐项精确复现历史数字。48 次抽样的加权参考值退回非共识均分，不能将该行当作 Round 31 的 256 次参考估计。详见复现核查。"
    report(35, body)
    summary = "; ".join(notes) + ". " + " ".join(english)
    (joint / "advisor_summary.md").write_text(
        "We test whether Bayesian decoding extends beyond summarization to SST-2, AG News, CommonsenseQA and BANKING77-10, with held-out SAMSum queries. We compare prior-only decisions, noisy argmax, posterior MAP and margin versus VOI allocation. "
        + summary.replace("\\%", "%")
    )
    (joint / "paper_ready_results.tex").write_text(
        tex
        + summary
        + r"\paragraph{Discussion} Fidelity measures recovery of a non-private decision. Downstream accuracy and ROUGE use external references. Candidate counts vary with tasks and do not identify causal effects."
    )


if __name__ == "__main__":
    main()
