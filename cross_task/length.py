"""Exploratory sessions with matched permutations and independent resets."""

from cross_task import sim as s
from cross_task.common import *


def length(bound, workers):
    out = dirs[33]
    s.D = s.hist.load_experiment()
    s.F = s.features(s.D["picks"], 100)
    s.B = C.kl_bernoulli(bound / 100)
    with s.pool(workers) as pool:
        cache = out / "local" / f"curves{bound}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as curves:
                values = curves["values"]
            assert values.shape == (100, 201) and np.isfinite(values).all()
        else:
            values = np.array([x[0] for x in pool.map(s.curve, range(100))])
        for T in [1, 5, 10, 25, 50, 100]:
            write(
                out / "progress.json",
                dict(
                    stage="session length",
                    bound=bound,
                    T=T,
                    workers=workers,
                    completed=len(list(out.glob("length_*.json"))),
                    total=18,
                ),
            )
            path = out / f"length_{bound}_{T}.json"
            if path.exists():
                continue
            refs = np.array(
                [
                    s.voi.estimate_query_voi(
                        s.D, q, s.B / T, 48, np.random.default_rng([31099, q, 13])
                    )["voi"]
                    for q in range(100)
                ]
            )
            tasks = []
            for seed in range(31101, 31106):
                for j, ids in enumerate(
                    np.random.default_rng(seed).permutation(100).reshape(-1, T)
                ):
                    a = s.allocations(ids, values, refs, 33)
                    for i, w in enumerate(
                        np.random.default_rng([seed, T, j]).integers(128, size=20)
                    ):
                        tasks.append(
                            (
                                seed,
                                20 * j + i,
                                w,
                                ids,
                                {
                                    k: a[k]
                                    for k in [
                                        "Uniform",
                                        "Top3",
                                        "Weighted",
                                        "Optimized",
                                    ]
                                },
                            )
                        )
            scores = []
            for task, res in zip(tasks, pool.imap(s.simulate, tasks, chunksize=8)):
                _, _, w, ids, _ = task
                truth = s.D["picks"][ids, w]
                preds = {k: v[0].astype(int) for k, v in res.items()}
                preds.update(
                    Prior=s.F["prior"][ids], Original=res["Uniform"][1].astype(int)
                )
                scores.append({k: 100 * np.mean(v == truth) for k, v in preds.items()})
            write(
                path,
                [
                    dict(
                        bound=bound,
                        T=T,
                        method=k,
                        fidelity=np.mean([v[k] for v in scores]),
                        evaluations=len(tasks) * T,
                    )
                    for k in scores[0]
                ],
            )


def simulate(task):
    return s.simulate(task)


if __name__ == "__main__":
    for b in [60, 75, 90]:
        length(
            b,
            int(
                os.environ.get(
                    "ACL33_WORKERS", read(joint / "cpu_benchmark.json")["workers"]
                )
            ),
        )
