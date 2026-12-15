"""Dialogue-only ranking within one fixed teacher shard."""

from collections import Counter
from itertools import product
import re

import numpy as np


METHODS = ("random", "bm25", "dense", "hybrid")


def dialogue_key(text):
    return " ".join(text.casefold().split())


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def ranks(scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    result = np.empty_like(order)
    result[order] = np.arange(1, len(order) + 1)
    return result


def hybrid(lexical, dense, k=60):
    return 1 / (k + ranks(lexical)) + 1 / (k + ranks(dense))


class ShardIndex:
    """Use shard-local BM25 statistics and unit-normalized MiniLM embeddings."""

    def __init__(self, ids, dialogues, embeddings):
        self.ids = tuple(ids)
        self.vectors = np.asarray(embeddings, dtype=np.float64)
        n = len(ids)
        if not n or len(set(ids)) != n or len(dialogues) != n or len(self.vectors) != n:
            raise ValueError("Invalid shard alignment or duplicate IDs")
        if not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Expected unit-normalized dialogue vectors")
        self.tf = [Counter(tokens(text)) for text in dialogues]
        lengths = np.array([sum(freq.values()) for freq in self.tf])
        self.norm = 1.5 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1e-12))
        df = Counter(t for freq in self.tf for t in freq)
        self.idf = {t: np.log1p((n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def bm25(self, dialogue):
        scores = np.zeros(len(self.ids))
        for term, occurrences in Counter(tokens(dialogue)).items():
            if term in self.idf:
                freq = np.array([doc[term] for doc in self.tf])
                scores += occurrences * self.idf[term] * freq * 2.5 / (freq + self.norm)
        return scores

    def retrieve(self, dialogue, query_vector, seed, shots=4):
        if not 0 < shots <= len(self.ids):
            raise ValueError("Invalid shot count")
        dense = self.vectors @ query_vector
        lexical = self.bm25(dialogue)
        scores = {"random": np.random.default_rng(seed).random(len(dense)),
                  "bm25": lexical, "dense": dense, "hybrid": hybrid(lexical, dense)}
        result = {}
        for name, score in scores.items():
            order = np.argsort(-score, kind="stable")[:shots]
            result[name] = {"ids": [self.ids[i] for i in order],
                            "cosines": dense[order].tolist()}
        return result


def check_shards(shards, records, forbidden, size=64):
    """Reject leakage by both global ID and normalized dialogue content."""
    seen_ids, seen_text = set(), set(map(dialogue_key, forbidden))
    for ids in shards.values():
        if len(ids) != size:
            raise ValueError("Wrong shard size")
        for key in ids:
            text = dialogue_key(records[key]["dialogue"])
            if key in seen_ids or not text or text in seen_text:
                raise ValueError(f"Overlapping or empty record: {key}")
            seen_ids.add(key)
            seen_text.add(text)


def check_selection(ids, group, shots=4):
    if len(ids) != shots or len(set(ids)) != shots or not set(ids).issubset(group):
        raise ValueError("Invalid demonstration IDs for fixed shard")


def fixed_worlds():
    """Enumerate the full uniform conditional prior at each requested ratio."""
    return {str(n * 100 // 8): [list(bits) for bits in product((0, 1), repeat=8)
                                if sum(bits) == n] for n in range(0, 9, 2)}
