import pytest
from acl_final.base import *
from acl_final import eval as e
from acl_final import stats


def test_coverage():
    assert len(list(jobs())) == 42


def test_independence():
    for n in names[:3]:
        m = manifest(36, n)
        o = manifest(37, n)
        assert m["groups"] == o["groups"] and len(set(m["queries"])) == len(
            m["queries"]
        )
        assert not set(m["queries"]) & set(o["queries"] + [o["smoke"]])


def test_no_train_overlap():
    tr = [("text", 0), ("B", 1)]
    te = [(" Text ", 1), ("b", 0)] + [(str(i), 0) for i in range(100)]
    m = sample(tr, te, dict(queries=[], smoke=0), "ag")
    assert min(m["queries"]) == 2


def test_groups():
    for seed in ("39001", "39002"):
        g = manifest(39, seed)["groups"]
        assert (
            len(set(sum(g, []))) == 192 and g[32:] == manifest(37, "ag")["groups"][32:]
        )


def test_balance():
    for n in [32, 200]:
        v = masks(n)
        assert (v[::2] + v[1::2] == 1).all() and (v.sum(0) == 64).all()


def test_margin():
    assert group(np.array([0, 0.001, 0.05, 0.1, 0.2, 0.5, 1])).tolist() == list(
        range(7)
    )


def test_budget():
    for m in [np.array([0, 0.049, 0.05]), np.array([0.1, 0.2, 1]), np.ones(3)]:
        a = e.threshold(m)
        assert a.sum() <= B + 1e-12 and (a >= 0).all()
    assert e.threshold(np.array([0, 0.05]))[1] == 0


def test_worlds():
    assert worlds(0) == worlds(0) and worlds(1) != worlds(0) and len(worlds(1)) == 2000


def test_shift():
    p, meta = e.priors()
    assert p.shape == (100, 128) and p.min() > 0
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_allclose(p[50:] @ masks(32), 0.5)


def test_decoder():
    p, _ = e.priors()
    post = np.arange(1.0, 129)
    post /= post.sum()
    before = post.copy()
    v = np.eye(3)[np.arange(128) % 3]
    d = e.decode(post, p, v)
    assert np.array_equal(post, before) and d[0] == (post @ v).argmax()


def test_trajectory_isolation():
    e.init(olddata("sst", 0), 0)
    e.P, _ = e.priors()
    e.support = [np.unique(x) for x in e.D["picks"]]
    e.indicator = [v[:, a] for v, a in zip(e.D["onehot"], e.support)]
    a = np.full(100, B / 100)
    p, o, c = e.trajectory((0, a))
    z = e.one((0, a))
    np.testing.assert_array_equal(o, z[1])
    np.testing.assert_array_equal(p[0], z[0])
    assert c <= B + 1e-12


def test_prior():
    d = olddata("ag", 0)
    e.init(d, 0)
    z = e.F["prior"].copy()
    e.init(d, 1)
    np.testing.assert_array_equal(z, e.F["prior"])


def test_voi():
    for n in [48, 128, 256, 512, 1024]:
        v = e.voivals(np.arange(128) % 2, 2, [0, 0.02], n, 42)
        assert v[0] == 0 and 0 < v[1] < 1


def test_transition():
    d = olddata("ag", 0)
    e.init(d, 0)
    r = e.diagnostics("test", e.truth, e.base["Prior"], np.zeros_like(e.truth))
    assert all(
        x["net"] == x["positive"] - x["negative"] == x["wc"] - x["cw"] for x in r
    )


def test_history():
    d = stats.historical_boundary()
    assert len(d) == 900


def test_resume(tmp_path):
    p = tmp_path / "q"
    cached(p, "cfg", lambda: [1])
    assert cached(p, "cfg", None) == [1]
    with pytest.raises(ValueError):
        cached(p, "other", None)


def test_tokenizers():
    for family in ["llama", "qwen"]:
        p = J / f"{family}_benchmark.json"
        if not p.exists():
            pytest.skip("GPU benchmark not yet available")
        d = read(p)
        assert (
            len(d["tokens"]) == 10
            and len(set(sum(d["tokens"], []))) == 10
            and d["template"]
        )


def test_counts():
    assert stats.f1(np.array([1.0, 1.0, 2.0, 2.0])) == 100


def test_pairing():
    assert s.bootstrap(np.zeros(100))[:2] == [0, 0]
