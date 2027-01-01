from cross_task.common import *


def test_history():
    d = dirs[34]
    q = read(d / "selected_query_ids.json")
    a = read(d / "historical_overlap_audit.json")
    assert len(set(q)) == 100 and not set(q).intersection(a["excluded"] + [a["smoke"]])


def test_pool():
    assert len(set(sum(read(dirs[34] / "sam_manifest.json")["groups"], []))) == 800


def test_world():
    C.check_masks(masks(200), 100)


def test_isolation():
    assert len(set(dirs.values()) | {old}) == 4


def test_mean_svd_retry(monkeypatch):
    rng = np.random.default_rng(34001)
    values = rng.normal(size=(128, 384))
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(np.linalg, "svd", fail)
    z, log, paid, rank = C.pac_step_diag(values, np.full(128, -np.log(128)), 3, .0002, rng)
    assert paid and rank == 127 and np.isfinite(z).all()
    assert np.isclose(np.exp(log).sum(), 1)
