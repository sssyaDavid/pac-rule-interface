"""Data-dependent prose with explicit denominators and uncertainty definitions."""

from acl_final.base import *


def boundary_notes():
    out = R[36]
    p = out / "statistical_tests.csv"
    if not p.exists():
        return ""
    a = read(out / "boundary.json")
    d = pd.read_csv(p)
    if len(pd.read_csv(out / "main_results.csv").query("method == 'Optimized'")) < 2:
        return "当前只有一个区块，无法估计区块间不确定性。"
    text = "区块重采样按每个自然会话的 100 条查询整体进行。以下差值单位为保真度百分点。\n\n"
    labels = {
        "all": "低边际减其他",
        "nonunanimous": "排除完全共识后",
        "exclude_ties": "排除平票后",
        "Optimized-Threshold": "优化分配减阈值分配",
        "Optimized-Top3": "优化分配减 Top-3",
        "Optimized-Uniform": "优化分配减均匀分配",
        "Optimized-Prior": "优化分配减先验解码",
    }
    for x in d.itertuples():
        if not np.isfinite(x.effect):
            continue
        verdict = (
            "证据不足以确认差异"
            if x.p_holm >= 0.05 or x.lo <= 0 <= x.hi
            else "支持正向差异" if x.effect > 0 else "支持负向差异"
        )
        text += f"{labels[x.test]}为 {x.effect:+.4f}，95% 区间 [{x.lo:.4f}, {x.hi:.4f}]，Holm 校正后 p={x.p_holm:.4g}，{verdict}。\n\n"
    text += f"净收益来自 {a['positive']} 次由错转对和 {a['negative']} 次由对转错，参照为先验解码。净变动非零的查询共 {a['affected']} 条，净收益最高的五条合计 {a['top5_net']:.0f} 次。按先前历史解码作为参照时，由错转对为 {a['wrong_correct']:.0f} 次，由对转错为 {a['correct_wrong']:.0f} 次。两种参照回答不同问题。\n\n"
    loo = out / "leave_out.csv"
    if loo.stat().st_size > 5:
        v = pd.read_csv(loo)
        v = v.share.dropna()
        if len(v):
            text += f"每次排除一个任务或区块后，低边际贡献比例范围为 {v.min():.2%} 至 {v.max():.2%}。该比例受小分母影响，不能视为普遍常数。\n\n"
    return text


def stability_notes(x):
    lines = []
    for (task, b, kind), v in x.groupby(["task", "block", "kind"]):
        lines.append(
            f"{task} 区块 {b+1}，" + ("参考估计" if kind == "ref" else "网格估计")
        )
        for draws, d in v.groupby("draws"):
            if len(d) != 5:
                continue
            lines.append(
                f"{draws} 次抽样的回退次数为 {d.fallback.sum()}/5，平均分配 L1 距离 {d.allocation_L1.mean():.4f}，保真度种子标准差 {d.fidelity.std():.4f} pp，平均估计耗时 {d.est_seconds.mean():.2f} 秒。"
            )
    return (
        "\n\n".join(lines)
        + "\n\n估计阶段与评估阶段使用独立随机数。评估中相同分配复用相同轨迹，因此估计种子差异不能解释成新的独立查询样本。"
    )


def shift_notes(a):
    lines = []
    for (kind, method), g in a.groupby(["kind", "method"]):
        vals = g.groupby("lam").mean(numeric_only=True)
        if 0.1 not in vals.index:
            continue
        mild = vals.loc[0.1]
        strong = vals.loc[0.75]
        lines.append(
            f"{kind} / {method} 在任务等权平均下，总变差 {mild.distance:.3f} 时损失 {mild.loss:.4f} pp，总变差 {strong.distance:.3f} 时损失 {strong.loss:.4f} pp。后一条件下，相对同一错误先验的无观测解码，观测恢复 {strong.recovery:+.4f} pp。"
        )
    return "\n\n".join(lines)
