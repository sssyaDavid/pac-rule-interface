from cross_task.sim import *

p = np.array([np.arange(128) % 3, np.zeros(128, int)])
d = dict(picks=p, onehot=np.eye(3)[p])


def run(w, b):
    return session(d, w, [0, 1], b, np.random.default_rng(17))


def test_prior():
    assert (run(0, [0, 0]) == run(2, [0, 0])).all()


def test_zero():
    assert run(1, [0, 0])[3].sum() == 0


def test_posterior():
    _, log, _, _ = core.pac_step_diag(
        d["onehot"][0], np.full(128, -np.log(128)), 0, 0.02, np.random.default_rng(0)
    )
    assert np.isclose(np.exp(log).sum(), 1)


def test_psd():
    assert np.linalg.eigvalsh(np.cov(d["onehot"][0].T)).min() > -1e-12


def test_budget():
    assert run(1, [0.01, 0.01])[3].sum() <= 0.02


def test_shared():
    z, log, _, _ = core.pac_step_diag(
        d["onehot"][0], np.full(128, -np.log(128)), 1, 0.02, np.random.default_rng(17)
    )
    v = run(1, [0.02, 0])
    assert (
        z.argmax() == v[1, 0]
        and v[0, 0] == np.bincount(p[0], weights=np.exp(log)).argmax()
    )


def test_top():
    assert np.allclose(topk(np.array([1, 0.2, 0.1]), 3, 0.02), [0, 0.01, 0.01])


def test_unanimous():
    assert not topk(np.ones(10), 3, 0.02).any()


def test_voi():
    assert voi.dp_allocate(np.array([[0, 1, 2], [0, 2, 5]]), 2)[0].tolist() == [0, 2]


def test_formula():
    assert np.isclose(C.kl_bernoulli(0.6), 0.02013551355068882)
