"""Independent historical replay with the exact published P0/P4/P5 schedules."""

from cross_task import sim as s
from cross_task.common import *


def main():
    out = dirs[33]
    original = root / "samsum/round31"
    s.D = s.hist.load_experiment()
    schedules = read(original / "allocations.json")["budgets"]
    ref = read(original / "voi_reference.json")
    a = {
        k: np.asarray(schedules[p])
        for k, p in [("Uniform", "P0"), ("Weighted", "P4"), ("Optimized", "P5")]
    }
    B = s.hist.mi_budget_for_bound(0.6)
    active = np.ptp(s.D["picks"], axis=1) > 0
    np.testing.assert_allclose(
        a["Weighted"], s.voi.allocate_proportional(ref["voi"], B, active)[0], atol=1e-14
    )
    assert all(x.min() >= 0 and x.sum() <= B + 1e-12 for x in a.values())
    tasks = [
        (seed, i, w, np.arange(100), a)
        for seed in range(31001, 31006)
        for i, w in enumerate(np.random.default_rng(seed).integers(128, size=400))
    ]
    truth = s.D["picks"][:, [t[2] for t in tasks]].T
    with s.pool(14) as workers:
        res = workers.map(s.simulate, tasks, chunksize=8)
    pred = {m: np.stack([r[m][0] for r in res]) for m in a}
    pred["Original"] = np.stack([r["Uniform"][1] for r in res])
    pred["Prior"] = s.features(s.D["picks"], 100)["prior"]
    expected = dict(
        Original=64.486, Uniform=87.013, Prior=87.0215, Weighted=87.1005, Optimized=87.1
    )
    scores = {k: 100 * np.mean(v == truth) for k, v in pred.items()}
    audit = read(out / "reproduction_audit.json")
    audit["published_schedule_replay"] = dict(
        scores=scores,
        delta_pp={k: scores[k] - v for k, v in expected.items()},
        reference_draws=ref["reference_n_mc"],
        schedule_sha256=C.sha256_file(original / "allocations.json"),
        budget=B,
        sessions=len(tasks),
    )
    audit["note"] = (
        "The registered 48-draw B/T reference produced zero weights and active-uniform fallback. Round 31 published P4 used 256 reference draws. Separate replay uses published schedules. Residual differences are unresolved across numerical environments."
    )
    write(out / "reproduction_audit.json", audit)
    print(audit["published_schedule_replay"])


if __name__ == "__main__":
    main()
