import pytest
from cross_task.sim import *


def test_pairing():
    x = np.arange(100)
    assert bootstrap(x - x)[:2] == [0, 0]


def test_resume(tmp_path):
    p = tmp_path / "q"
    cached(p, 1, lambda: 42)
    assert cached(p, 1, None) == 42


def test_corrupt(tmp_path):
    p = tmp_path / "q"
    cached(p, 1, lambda: 42)
    write(p, dict(key=1, data=2, sha="bad"))
    with pytest.raises(ValueError):
        cached(p, 1, None)


def test_config(tmp_path):
    p = tmp_path / "q"
    freeze(p, [1])
    with pytest.raises(ValueError):
        freeze(p, [2])
