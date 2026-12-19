"""Round 27 generation: teachers (DP protocol and PAC fixed groups), public candidates, embeddings, ROUGE.

One JSON per query is written only after every text of that query exists, so the stage resumes
at query granularity. Text caches hold prompts' demonstration ids and generated summaries; they
are local only and are never committed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import round27_core as C


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


class Llama:
    def __init__(self, path, max_new_tokens=96, max_batch=48, token_budget=56000, max_input=6144):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.torch = torch
        self.max_new_tokens, self.max_batch = max_new_tokens, max_batch
        self.token_budget, self.max_input = token_budget, max_input
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to("cuda").eval()
        self.end_ids = [self.tok.eos_token_id]
        eot = self.tok.convert_tokens_to_ids("<|eot_id|>")
        if eot is not None and eot != self.tok.unk_token_id:
            self.end_ids.append(eot)
        self.calls = 0
        self.new_tokens = 0
        self.truncated = 0
        torch.cuda.reset_peak_memory_stats()

    def render(self, text):
        return self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)

    def _generate(self, rendered, **options):
        t = self.tok(rendered, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        if t.input_ids.shape[1] > self.max_input:
            raise ValueError(f"prompt of {t.input_ids.shape[1]} tokens exceeds {self.max_input}")
        with self.torch.inference_mode():
            out = self.model.generate(**t, max_new_tokens=self.max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.end_ids,
                                      **options)
        cont = out[:, t.input_ids.shape[1]:]
        self.calls += cont.shape[0]
        self.new_tokens += int((cont != self.tok.pad_token_id).sum())
        texts = []
        for row, text in zip(cont, self.tok.batch_decode(cont, skip_special_tokens=True)):
            if row.shape[0] >= self.max_new_tokens and int(row[-1]) not in (self.tok.pad_token_id, *self.end_ids):
                self.truncated += 1
            texts.append(text.strip())
        return texts

    def greedy(self, prompts):
        """Greedy decoding with length-sorted dynamic batches; output order matches input order."""
        rendered = [self.render(p) for p in prompts]
        lengths = [len(self.tok(r, add_special_tokens=False).input_ids) for r in rendered]
        order = sorted(range(len(rendered)), key=lambda i: -lengths[i])
        out = [None] * len(rendered)
        i = 0
        while i < len(order):
            longest = lengths[order[i]]
            size = max(1, min(self.max_batch, self.token_budget // max(longest, 1)))
            batch = order[i:i + size]
            for j, text in zip(batch, self._generate([rendered[k] for k in batch], do_sample=False)):
                out[j] = text
            i += size
        return out

    def sample(self, prompt, n, seed, temperature=0.7, top_p=0.95, chunk=50):
        rendered = self.render(prompt)
        self.torch.manual_seed(seed)
        out = []
        while len(out) < n:
            k = min(chunk, n - len(out))
            ids = self.tok(rendered, return_tensors="pt", add_special_tokens=False).to("cuda")
            with self.torch.inference_mode():
                gen = self.model.generate(**ids, do_sample=True, temperature=temperature, top_p=top_p,
                                          max_new_tokens=self.max_new_tokens, num_return_sequences=k,
                                          pad_token_id=self.tok.pad_token_id, eos_token_id=self.end_ids)
            cont = gen[:, ids.input_ids.shape[1]:]
            self.calls += cont.shape[0]
            self.new_tokens += int((cont != self.tok.pad_token_id).sum())
            out.extend(t.strip() for t in self.tok.batch_decode(cont, skip_special_tokens=True))
        return out

    def peak_gb(self):
        return self.torch.cuda.max_memory_allocated() / 2**30


def build_plan(out: Path, n_queries: int):
    train, test, dropped = C.load_samsum()
    chosen, usage, eligible = C.select_queries(len(test), n_queries)
    pac_ids = C.pac_group_ids(len(train))
    plan = {
        "model": C.MODEL_PATH, "encoder": C.ENCODER,
        "train_rows_after_dedup": len(train), "train_rows_dropped": dropped,
        "test_rows": len(test), "query_indices": chosen,
        "unused_eligible_queries": eligible,
        "pac_group_train_ids": pac_ids.tolist(),
        "pac_groups_sha256": C.sha256_json(pac_ids.tolist()),
        "seeds": C.SEEDS, "n_candidates": C.N_CANDIDATES,
        "n_pac_groups": C.N_PAC_GROUPS, "n_dp_teachers": C.N_TEACHERS,
        "decoding": {"teachers": "greedy", "candidate_0": "greedy",
                     "candidates_1_99": "temperature 0.7, top_p 0.95", "max_new_tokens": 96},
    }
    return train, test, chosen, pac_ids, plan, usage


def generate_all(args):
    out = Path(args.out)
    cache = out / "text_cache"
    cache.mkdir(parents=True, exist_ok=True)
    train, test, chosen, pac_ids, plan, usage = build_plan(out, args.queries)
    plan_path = out / "generation_plan.json"
    old = C.read_json(plan_path)
    if old and old.get("query_indices") != plan["query_indices"]:
        raise SystemExit("existing generation plan differs; use a new --out directory")
    C.write_json(plan_path, plan)

    todo = [s for s in range(len(chosen)) if not (cache / f"{s:04d}.json").exists()]
    log(f"{len(chosen) - len(todo)}/{len(chosen)} queries already cached; {len(todo)} to generate")
    stats_path = out / "runtime" / "generation.json"
    base = C.read_json(stats_path, {"seconds": 0.0, "llm_calls": 0, "new_tokens": 0, "truncated": 0,
                                      "peak_gpu_gb": 0.0, "queries_generated": 0})
    if todo:
        llm = Llama(C.MODEL_PATH, max_new_tokens=args.max_new_tokens, max_batch=args.batch)
        log("model loaded")
        t_run = time.time()
        for n, slot in enumerate(todo):
            t0 = time.time()
            idx = chosen[slot]
            row = test[idx]
            dialogue = row["dialogue"]
            dp_ids = C.dp_group_ids(len(train), slot)
            teacher_prompts = [C.prompt(dialogue, [train[i] for i in g]) for g in pac_ids]
            teacher_prompts += [C.prompt(dialogue, [train[i] for i in g]) for g in dp_ids]
            zero_prompt = C.prompt(dialogue, [])
            outs = llm.greedy(teacher_prompts + [zero_prompt])
            pac_t, dp_t, zero = outs[:C.N_PAC_GROUPS], outs[C.N_PAC_GROUPS:-1], outs[-1]
            samples = llm.sample(zero_prompt, C.N_CANDIDATES - 1, C.SEEDS["generation"] + 1000 * slot)
            candidates = [zero] + samples
            record = {
                "slot": slot, "query_index": idx, "dialogue": dialogue, "reference": row["summary"],
                "candidates": candidates,
                "pac_teachers": pac_t,
                "pac_demo_train_indices": [[int(train[i]["train_index"]) for i in g] for g in pac_ids],
                "dp_teachers": dp_t,
                "dp_demo_train_indices": [[int(train[i]["train_index"]) for i in g] for g in dp_ids],
                "candidate_sha256": C.sha256_json(candidates),
            }
            C.write_json(cache / f"{slot:04d}.json", record)
            dt = time.time() - t0
            done = len(chosen) - len(todo) + n + 1
            eta = (time.time() - t_run) / (n + 1) * (len(todo) - n - 1)
            log(f"query {done}/{len(chosen)} (test idx {idx}) {dt:.1f}s; ETA {eta / 3600:.2f} h; "
                f"peak {llm.peak_gb():.1f} GB")
            C.write_json(stats_path, {
                "seconds": base["seconds"] + (time.time() - t_run),
                "llm_calls": base["llm_calls"] + llm.calls,
                "new_tokens": base["new_tokens"] + llm.new_tokens,
                "truncated": base["truncated"] + llm.truncated,
                "peak_gpu_gb": max(base["peak_gpu_gb"], llm.peak_gb()),
                "queries_generated": base["queries_generated"] + n + 1,
            })
        del llm
        import torch
        torch.cuda.empty_cache()
    log("generation complete")


def encode_and_score(args):
    """Embed every text with MiniLM and score every text against its reference (two ROUGE variants)."""
    from rouge_score import rouge_scorer
    from sentence_transformers import SentenceTransformer

    out = Path(args.out)
    cache = out / "text_cache"
    arrays = out / "arrays"
    arrays.mkdir(exist_ok=True)
    plan = C.read_json(out / "generation_plan.json")
    nq = len(plan["query_indices"])
    done_marker = arrays / "ALL_DONE.json"
    if done_marker.exists() and C.read_json(done_marker).get("queries") == nq:
        log("embeddings and ROUGE already complete")
        return
    enc = SentenceTransformer(C.ENCODER, device="cuda")
    scorers = {"plain": rouge_scorer.RougeScorer(list(C.METRICS), use_stemmer=False),
               "stem": rouge_scorer.RougeScorer(list(C.METRICS), use_stemmer=True)}

    def rouge(ref, texts, scorer):
        return np.array([[s.fmeasure for s in (scorer.score(ref, t)[k] for k in C.METRICS)] for t in texts])

    for slot in range(nq):
        target = arrays / f"{slot:04d}.npz"
        if target.exists():
            continue
        rec = C.read_json(cache / f"{slot:04d}.json")
        if rec is None:
            raise SystemExit(f"missing text cache for query slot {slot}")
        texts = rec["candidates"] + rec["pac_teachers"] + rec["dp_teachers"]
        nonempty = np.array([bool(t.strip()) for t in texts])
        emb = enc.encode([t if t.strip() else "." for t in texts], normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False, batch_size=128).astype(np.float64)
        emb[~nonempty] = 0.0
        nc, npac = C.N_CANDIDATES, C.N_PAC_GROUPS
        payload = {"cand_emb": emb[:nc], "pac_emb": emb[nc:nc + npac], "dp_emb": emb[nc + npac:],
                   "empty": (~nonempty).astype(np.int8)}
        for name, sc in scorers.items():
            r = rouge(rec["reference"], texts, sc)
            payload[f"cand_rouge_{name}"] = r[:nc]
            payload[f"pac_rouge_{name}"] = r[nc:nc + npac]
            payload[f"dp_rouge_{name}"] = r[nc + npac:]
        np.savez_compressed(target, **payload)
        if (slot + 1) % 10 == 0:
            log(f"embedded and scored {slot + 1}/{nq}")
    C.write_json(done_marker, {"queries": nq, "finished": time.strftime("%F %T")})
    log("embeddings and ROUGE complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--stage", choices=("generate", "encode", "both"), default="both")
    args = ap.parse_args()
    if args.stage in ("generate", "both"):
        generate_all(args)
    if args.stage in ("encode", "both"):
        encode_and_score(args)


if __name__ == "__main__":
    main()
