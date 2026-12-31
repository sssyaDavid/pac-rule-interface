"""Single resident model per process; sorted, answer-only scoring and atomic query caches."""

from acl_final.base import *
import cross_task.gpu as g
import torch


def engine(family):
    if family == "qwen":
        g.model, g.revision = qwen, qrev
    return g.Engine()


def bench(family):
    e = engine(family)
    tr, te, m = prepare("ag")
    ps = prompts("ag", tr, te[m["smoke"]][0], m)
    ids = e.encode(ps[:3])
    for p, t in zip(ps[:3], ids):
        for ch, a in zip("ABCDEFGHIJ", e.answers):
            assert e.tok.encode(e.render(p) + ch, add_special_tokens=False) == t + a

    def logits(x):
        return g.score(e.model, x, e.answers, e.tok.pad_token_id)

    batch = logits(ids)
    single = np.vstack([logits([x]) for x in ids])
    assert (
        np.array_equal(batch.argmax(1), single.argmax(1)) and np.isfinite(batch).all()
    )
    rec = e.bench(ps, False, 4)
    rec.update(
        model=g.model,
        revision=g.revision,
        template=e.tok.chat_template,
        tokenizer=type(e.tok).__name__,
        tokens=e.answers,
        batch_max_delta=float(abs(batch - single).max()),
        eta_seconds=(39200 if family == "qwen" else 164600) / rec["best"]["rate"],
    )
    write(J / f"{family}_benchmark.json", rec)


def predict(e, ps, k):
    ids = e.encode(ps)
    order = np.argsort([-len(t) for t in ids], kind="stable")
    z = np.empty((len(ps), k))
    i = 0
    while i < len(ps):
        b = order[i : i + e.batch]
        try:
            z[b] = g.score(
                e.model, [ids[j] for j in b], e.answers[:k], e.tok.pad_token_id
            )
        except torch.cuda.OutOfMemoryError:
            if e.batch == 1:
                raise
            e.batch //= 2
            torch.cuda.empty_cache()
            continue
        i += len(b)
    assert np.isfinite(z).all()
    return z


def run(family, mode):
    todo = [
        t
        for t in jobs()
        if (t[0] == 37) == (family == "qwen") and mode in ("all", str(t[0]))
    ]
    todo = [t for t in todo if not (L / label(*t) / "ready.json").exists()]
    if not todo:
        return
    e = engine(family)
    e.batch = read(J / f"{family}_benchmark.json")["best"]["batch"]
    prev = None
    for r, key, b in todo:
        name = "ag" if r == 39 else key
        path = L / label(r, key, b)
        start = time.time()
        count = 0
        try:
            if prev != name:
                tr, te, _ = prepare(name)
                prev = name
            m = manifest(r, key)
            h = stamp(r, key)
            q = m["queries"][100 * b : 100 * b + 100]
            k = len(m["labels"])
            hashes = []
            rows = []
            step = max(1, (e.batch + 48) // 49)
            for lo in range(0, 100, step):
                batch = list(range(lo, min(100, lo + step)))
                missing = [i for i in batch if not (path / f"{i}.json").exists()]
                if missing:
                    texts = [
                        p for i in missing for p in prompts(name, tr, te[q[i]][0], m)
                    ]
                    z = predict(e, texts, k).reshape(-1, 49, k)
                    count += len(texts)
                    for j, i in enumerate(missing):
                        v = dict(
                            scores=z[j].tolist(),
                            input_hash=digest(texts[j * 49 : (j + 1) * 49]),
                        )
                        cached(path / f"{i}.json", [h, q[i]], lambda: v)
                for i in batch:
                    v = cached(path / f"{i}.json", [h, q[i]], None)
                    assert np.shape(v["scores"]) == (49, k)
                    hashes.append(digest(v))
                    rows.append(np.argmax(v["scores"], 1))
                dt = time.time() - start
                status = dict(
                    stage="GPU",
                    job=path.name,
                    queries=len(rows),
                    batch=e.batch,
                    rate=count / dt,
                    seconds=dt,
                    peak=torch.cuda.max_memory_reserved(),
                    updated=time.time(),
                )
                write(L / "gpu.json", status)
                if lo % 15 == 0:
                    print(status)
            atom(path / "pred.npz", pred=rows, y=[te[i][1] for i in q], k=k)
            write(
                path / "ready.json",
                dict(
                    **status,
                    hashes=hashes,
                    file=C.sha256_file(path / "pred.npz"),
                    config=h,
                ),
            )
            print("ready", path)
        except Exception:
            traceback.print_exc()
            write(path / "failed.json", dict(stage="gpu"))


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(sys.argv[2])
    else:
        run(*sys.argv[2:])
