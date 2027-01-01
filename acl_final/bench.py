from acl_final.base import *

if __name__ == "__main__":
    n = read(J / "hardware_manifest.json")["cores"]
    limit = max(3, n - min(16, n // 4))
    p = np.random.default_rng(36001).integers(0, 4, (100, 128))
    s.D = dict(picks=p, onehot=np.eye(4)[p])
    rates = {}
    for k in sorted({min(limit, i) for i in [12, 20, 24, limit]}):
        with s.pool(k) as pool:
            pool.map(s.trial, range(k))
            t = time.time()
            pool.map(s.trial, range(600), chunksize=3)
            rates[k] = 600 / (time.time() - t)
        print(k, rates[k])

    def portions(w):
        x = max(1, round(w * 24 / 56))
        y = max(1, round(w * 20 / 56))
        return dict(shift=x, robust=y, new=w - x - y)

    write(
        J / "cpu_benchmark.json",
        dict(sessions_per_second=rates, workers=portions(limit), limit=limit),
    )
