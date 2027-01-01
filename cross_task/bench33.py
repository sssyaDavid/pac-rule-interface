from cross_task import sim as s
from cross_task.common import *

if __name__ == "__main__":
    p = np.random.default_rng(33000).integers(0, 4, (100, 128))
    s.D = dict(picks=p, onehot=np.eye(4)[p])
    rates = {}
    limit = max(
        1,
        min(
            len(os.sched_getaffinity(0)) - 6,
            int(len(os.sched_getaffinity(0)) - os.getloadavg()[0] - 4),
        ),
    )
    for n in sorted({min(limit, i) for i in [24, 32, 48]}):
        with s.pool(n) as workers:
            workers.map(s.trial, range(n))
            t = time.monotonic()
            workers.map(s.trial, range(1024), chunksize=4)
            rates[n] = 1024 / (time.monotonic() - t)
        print(n, rates[n])
    write(
        dirs[33] / "benchmark.json",
        dict(synthetic=True, workers=max(rates, key=rates.get), sessions_sec=rates),
    )
