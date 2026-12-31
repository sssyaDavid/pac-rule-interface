import sys, traceback, torch, psutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from round27_generate import Llama
from cross_task.common import *


@torch.inference_mode()
def score(net, inputs, answers, pad):
    # Left pad prefixes; score only continuation positions. Share prompt for one-token labels.
    single = all(len(a) == 1 for a in answers)
    rows = (
        [(p, []) for p in inputs]
        if single
        else [(p, a[:-1]) for p in inputs for a in answers]
    )
    width = max(len(p) + len(a) for p, a in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long, device=net.device)
    mask = torch.zeros_like(ids)
    for i, (p, a) in enumerate(rows):
        x = p + a
        ids[i, -len(x) :] = torch.tensor(x)
        mask[i, -len(x) :] = 1
    keep = max(map(len, answers))
    logits = (
        net(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp(min=0),
            use_cache=False,
            logits_to_keep=keep,
        )
        .logits.float()
        .log_softmax(-1)
    )
    if single:
        return logits[:, 0, [a[0] for a in answers]].cpu().numpy()
    return (
        torch.stack(
            [
                logits[i, -len(a) :]
                .gather(1, torch.tensor(a, device=net.device)[:, None])
                .mean()
                for i, a in enumerate(answers * len(inputs))
            ]
        )
        .reshape(len(inputs), -1)
        .cpu()
        .numpy()
    )


class Engine(Llama):
    def __init__(self):
        path = snapshot_download(
            model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.jinja"],
        )
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        self.end_ids = [
            self.tok.eos_token_id,
            self.tok.convert_tokens_to_ids("<|eot_id|>"),
        ]
        self.calls = self.new_tokens = self.truncated = 0
        self.max_new_tokens = 96
        self.max_input = 6144
        self.token_budget = 100000
        self.answers = [
            self.tok.encode(c, add_special_tokens=False) for c in "ABCDEFGHIJ"
        ]
        assert all(len(a) == 1 for a in self.answers)
        print("BF16 SDPA", path, self.answers)

    def encode(self, ps):
        return self.tok(
            [self.render(p) for p in ps], add_special_tokens=False
        ).input_ids

    def classify(self, ps, k):
        ids = self.encode(ps)
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        result = np.empty((len(ids), k))
        i = 0
        while i < len(ids):
            batch = order[i : i + self.batch]
            try:
                result[batch] = score(
                    self.model,
                    [ids[j] for j in batch],
                    self.answers[:k],
                    self.tok.pad_token_id,
                )
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch //= 2
                torch.cuda.empty_cache()
                continue
            i += len(batch)
        return result.argmax(1).tolist()

    def _generate(self, rendered, **kw):
        try:
            return super()._generate(rendered, **kw)
        except torch.cuda.OutOfMemoryError:
            if len(rendered) == 1:
                raise
        torch.cuda.empty_cache()
        i = len(rendered) // 2
        self.max_batch = i
        return self._generate(rendered[:i], **kw) + self._generate(rendered[i:], **kw)

    def bench(self, ps, gen, k):
        rows = []
        for b in ([8, 16, 32, 64, 128] if gen else [16, 32, 64, 128, 256]):
            x = (ps * b)[:b]
            self.batch = self.max_batch = b
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            start = self.new_tokens
            if gen:
                self.greedy(x)
            else:
                self.classify(x, k)
            torch.cuda.synchronize()
            dt = time.monotonic() - t
            peak = torch.cuda.max_memory_reserved()
            if (
                min(self.batch, self.max_batch) < b
                or peak > torch.cuda.get_device_properties(0).total_memory * 0.88
            ):
                break
            rows.append(
                dict(
                    batch=b,
                    rate=b / dt,
                    tokens=(self.new_tokens - start) / dt,
                    peak=peak,
                )
            )
            print(rows[-1])
        best = max(rows, key=lambda v: v["rate"])
        return dict(
            trials=rows, best=best, eta_seconds=(30000 if gen else 39200) / best["rate"]
        )


def infer(e, name, data, block):
    train, test, m = data
    sam = name == "sam"
    out = dirs[34 if sam else 32]
    local = out / "local" / name
    key = digest([m, read(out / "config.json")])
    t = time.time()
    start = e.new_tokens
    ids = m["queries"][block * 100 : block * 100 + 100]
    pending = {}
    for i, idx in enumerate(ids):
        slot = block * 100 + i
        p = local / f"{slot:04}.json"

        def compute():
            ps = prompts(name, train, test[idx][0], m)
            if not sam:
                if i not in pending:
                    group = [
                        j
                        for j in range(
                            i, min(i + max(1, (e.batch + 48) // 49), len(ids))
                        )
                        if not (local / f"{block*100+j:04}.json").exists()
                    ]
                    y = e.classify(
                        [
                            x
                            for j in group
                            for x in prompts(name, train, test[ids[j]][0], m)
                        ],
                        len(m["labels"]),
                    )
                    for a, j in enumerate(group):
                        pending[j] = y[49 * a : 49 * a + 49]
                return pending.pop(i)
            teachers = e.greedy(ps)
            chunk = min(50, e.max_batch)
            while True:
                try:
                    sampled = e.sample(ps[-1], 99, 27005 + 1000 * slot, chunk=chunk)
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk == 1:
                        raise
                    chunk //= 2
                    torch.cuda.empty_cache()
            return dict(
                candidates=[teachers[-1]] + sampled,
                pac_teachers=teachers[:-1],
                dp_teachers=[],
                reference=test[idx][1],
            )

        v = cached(p, [key, idx], compute)
        if sam:
            assert len(v["candidates"]) == 100 and len(v["pac_teachers"]) == 200
            write(local / "text_cache" / p.name, v)
        else:
            assert len(v) == 49 and min(v) >= 0 and max(v) < len(m["labels"])
        dt = time.time() - t
        status = dict(
            stage=name,
            block=block + 1,
            start=t,
            elapsed=dt,
            completed=i + 1,
            total=len(ids),
            percent=100 * (i + 1) / len(ids),
            samples_sec=(i + 1) * (300 if sam else 49) / dt,
            tokens_sec=(e.new_tokens - start) / dt,
            gpu_bytes=torch.cuda.memory_allocated(),
            cpu_bytes=psutil.Process().memory_info().rss,
            eta=dt * (len(ids) - i - 1) / (i + 1),
            checkpoint=str(p),
        )
        write(out / "progress.json", status)
        print(status)
    write(
        local / f"block{block}.json",
        dict(labels=[test[i][1] for i in ids], runtime=status, key=key),
    )
    if sam:
        import round27_generate as gen
        from types import SimpleNamespace

        write(local / "generation_plan.json", dict(query_indices=ids))
        gen.encode_and_score(SimpleNamespace(out=local))


def main():
    import subprocess

    only = sys.argv[1]
    data = {}
    jobs = []
    for name in sources:
        if only == "32" and name == "sam" or only == "34" and name != "sam":
            continue
        for attempt in range(2):
            try:
                data[name] = prepare(name)
                break
            except Exception:
                traceback.print_exc()
    e = Engine()
    bench = (
        read(joint / "gpu_benchmark.json")
        if (joint / "gpu_benchmark.json").exists() and "--smoke" not in sys.argv
        else {}
    )
    for name in ["sst", "sam"]:
        if name not in data or name in bench:
            continue
        tr, te, m = data[name]
        ps = prompts(name, tr, te[m["smoke"]][0], m)
        bench[name] = e.bench(ps, name == "sam", len(m["labels"]))
        write(joint / "gpu_benchmark.json", bench)
    e.batch = bench.get("sst", {"best": {"batch": 16}})["best"]["batch"]
    e.max_batch = bench.get("sam", {"best": {"batch": 8}})["best"]["batch"]
    print("benchmark", bench)
    if "--smoke" in sys.argv:
        return
    for name, b in [
        ("sst", 0),
        ("ag", 0),
        ("qa", 0),
        ("sam", 0),
        ("sst", 1),
        ("ag", 1),
        ("qa", 1),
        ("bank", 0),
        ("bank", 1),
    ]:
        if name not in data:
            continue
        r = 34 if name == "sam" else 32
        with open(f"logs/round{r}.log", "a") as log:
            import contextlib

            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    infer(e, name, data[name], b)
                    jobs.append(
                        subprocess.Popen(
                            ["bash", "scripts/acl_analysis.sh", str(r), name, str(b)],
                            stdout=log,
                            stderr=log,
                        )
                    )
                except Exception:
                    traceback.print_exc()
    for job in jobs:
        print("analysis exit", job.wait())


if __name__ == "__main__":
    main()
