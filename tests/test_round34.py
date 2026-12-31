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
