"""Shared generation, encoding, and cache helpers for the ESA pilot."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from run_ksa_llama8b import LocalSummarizer, read_jsonl, teacher_prompt


METRICS = ("rouge1", "rouge2", "rougeL")
MAX_ENCODER_TOKENS = 256
TEMPERATURE = 0.8
TOP_P = 0.95


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def teacher_answers(row, groups, cache, identity, max_new_tokens):
    """Load the original KSA teacher outputs using the same cache key."""
    answers = []
    for teacher_id, group in enumerate(groups):
        prompt = teacher_prompt(row["dialogue"], group)
        material = f"{identity}\n{max_new_tokens}\n{prompt}"
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if key not in cache:
            raise ValueError(
                f"Teacher {teacher_id}: cache miss. Check the model path, "
                "prompt, and original KSA sweep settings."
            )
        answer = cache[key]
        if not isinstance(answer, str):
            raise ValueError(f"Teacher {teacher_id}: cached output must be text.")
        answers.append(answer)
    return answers


def candidate_prompt(dialogue):
    return (
        f"Dialogue:\n{dialogue}\n\n"
        "Write a concise factual summary in one or two sentences. "
        "Return only the summary, without a heading, keyword list, or word frequencies."
    )


@torch.inference_mode()
def sample_candidates(lm, dialogue, direct, count, seed):
    """Keep the direct summary and sample up to count distinct alternatives."""
    rendered = lm.tokenizer.apply_chat_template(
        [{"role": "user", "content": candidate_prompt(dialogue)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = lm.tokenizer(
        rendered, return_tensors="pt", add_special_tokens=False
    ).to(lm.device)
    input_length = inputs["input_ids"].shape[1]
    torch.manual_seed(seed)

    candidates = [direct.strip()]
    seen = {" ".join(direct.split()).casefold()}

    for _ in range(3 * count):
        if len(candidates) >= count + 1:
            break

        output = lm.model.generate(
            **inputs,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_new_tokens=lm.max_new_tokens,
            pad_token_id=lm.tokenizer.eos_token_id,
        )
        text = lm.tokenizer.decode(
            output[0, input_length:], skip_special_tokens=True
        ).strip()
        key = " ".join(text.split()).casefold()
        if key and key not in seen:
            candidates.append(text)
            seen.add(key)

    return candidates


class Encoder:
    """Encode summaries with attention-mask mean pooling and L2 normalization."""

    def __init__(self, name, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts):
        if not texts:
            raise ValueError("Expected at least one text to encode.")

        batches = []
        for start in range(0, len(texts), 32):
            inputs = self.tokenizer(
                texts[start:start + 32],
                padding=True,
                truncation=True,
                max_length=MAX_ENCODER_TOKENS,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(normalized.cpu().numpy().astype(np.float64))

        return np.concatenate(batches, axis=0)
