import zipfile
import pytest
from cross_task.restore33 import unpack, install, C


def test_archive(tmp_path):
    src = tmp_path / "release"
    src.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    with zipfile.ZipFile(src / "archive.zip", "w") as z:
        z.writestr("arrays/0000.npz", b"abc")
    unpack(src, dest)
    p = dest / "arrays/0000.npz"
    target = tmp_path / "out" / "cache"
    install({target: (p, C.sha256_file(p))})
    assert target.read_bytes() == b"abc"


def test_unsafe(tmp_path):
    src = tmp_path / "release"
    src.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    with zipfile.ZipFile(src / "archive.zip", "w") as z:
        z.writestr("../escape", b"abc")
    with pytest.raises(ValueError):
        unpack(src, dest)
    assert not (tmp_path / "escape").exists()
