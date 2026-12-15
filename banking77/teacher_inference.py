"""Llama-3.1-8B-Instruct intent classification for Round 23."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

SYSTEM = (
    "You are an intent classifier for banking customer messages. "
    "Choose exactly one label from the provided label list. "
    "Return only the label text."
)


def build_prompt(
    query: str,
    examples: Sequence[dict],
    label_names: Sequence[str],
    label_mode: str,
    mapping_lines: Sequence[str] | None = None,
) -> str:
    lines = [
        SYSTEM,
        "",
        "Allowed labels:",
        *[f"- {name}" for name in label_names],
        "",
    ]
    if mapping_lines:
        lines.append("Updated label mapping:")
        lines.extend(f"- {line}" for line in mapping_lines)
        lines.append("")
    for row in examples:
        lines.append(f"Message: {row['text']}")
        lines.append(f"Intent: {row['display_label']}")
        lines.append("")
    lines.append(f"Message: {query}")
    lines.append("Intent:")
    return "\n".join(lines)


def label_tokenization_table(tokenizer, label_texts: Sequence[str]) -> dict:
    table = {}
    for label in label_texts:
        ids = tokenizer.encode(str(label), add_special_tokens=False)
        table[str(label)] = {
            "token_ids": [int(x) for x in ids],
            "n_tokens": len(ids),
        }
    return table


@dataclass
class ScoreResult:
    label_id: int
    scores: list[float]
    probs: list[float]
    generation: str
    parsed_label: int | None
    invalid_generation: bool
    method: str
    prompt: str = ""


class MockIntentScorer:
    """Deterministic CPU scorer for offline tests. Does not load Llama."""

    def __init__(self, length_normalize: bool = True):
        self.length_normalize = length_normalize
        self.device = "cpu"
        self.tokenizer = None

    def classify(
        self,
        query: str,
        examples: Sequence[dict],
        label_texts: Sequence[str],
        label_mode: str,
        batch_size: int,
        parse_fn,
        generate_control: bool = True,
        mapping_lines: Sequence[str] | None = None,
        max_new_tokens: int = 16,
    ) -> ScoreResult:
        prompt = build_prompt(query, examples, label_texts, label_mode, mapping_lines)
        scores = []
        for index, label in enumerate(label_texts):
            digest = hashlib.sha256(f"{prompt}|{label}|{index}".encode("utf-8")).digest()
            value = int.from_bytes(digest[:8], "little") / 2**64
            scores.append(float(value))
        arr = np.asarray(scores, dtype=np.float64)
        shifted = arr - np.max(arr)
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        label_id = int(np.argmax(arr))
        generation = str(label_texts[label_id]) if generate_control else ""
        parsed, invalid = parse_fn(generation) if generate_control else (label_id, False)
        return ScoreResult(
            label_id=label_id,
            scores=arr.tolist(),
            probs=probs.tolist(),
            generation=generation,
            parsed_label=parsed,
            invalid_generation=bool(invalid),
            method="mock_length_normalized_loglik",
            prompt=prompt,
        )


class IntentScorer:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        max_input_tokens: int = 4096,
        length_normalize: bool = True,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")
        self.torch = torch
        self.device = device
        self.length_normalize = length_normalize
        self.max_input_tokens = max_input_tokens
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float16
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=dtype
            ).to(device).eval()
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype
            ).to(device).eval()
        self.end_ids = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot is not None and eot != self.tokenizer.unk_token_id:
            self.end_ids.append(eot)
        self.label_tokenization = {}

    def render(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def score_labels(
        self,
        prompt: str,
        label_texts: Sequence[str],
        batch_size: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return length-normalized log-likelihood scores and softmax probs."""
        torch = self.torch
        rendered = self.render(prompt)
        if not self.label_tokenization:
            self.label_tokenization = label_tokenization_table(self.tokenizer, label_texts)
        scores = []
        current_batch = max(1, int(batch_size))
        start = 0
        labels = list(label_texts)
        while start < len(labels):
            chunk = labels[start:start + current_batch]
            try:
                full = [rendered + label for label in chunk]
                encoded = self.tokenizer(
                    full,
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(self.device)
                if encoded.input_ids.shape[1] > self.max_input_tokens:
                    raise ValueError("Prompt+label exceeds max_input_tokens.")
                prompt_ids = self.tokenizer(
                    [rendered] * len(chunk),
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(self.device)
                prompt_lens = prompt_ids.attention_mask.sum(dim=1)
                with torch.inference_mode():
                    logits = self.model(
                        input_ids=encoded.input_ids,
                        attention_mask=encoded.attention_mask,
                    ).logits
                log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
                targets = encoded.input_ids[:, 1:]
                token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                for row, prompt_len in enumerate(prompt_lens.tolist()):
                    start_index = max(int(prompt_len) - 1, 0)
                    label_lp = token_lp[row, start_index:]
                    mask = encoded.attention_mask[row, 1:][start_index:].bool()
                    values = label_lp[mask]
                    if values.numel() == 0:
                        scores.append(float("-inf"))
                        continue
                    total = values.sum()
                    if self.length_normalize:
                        total = total / values.numel()
                    scores.append(float(total.item()))
                start += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if current_batch <= 1:
                    raise
                current_batch = max(1, current_batch // 2)
        arr = np.asarray(scores, dtype=np.float64)
        finite = np.isfinite(arr)
        if not finite.any():
            arr = np.zeros_like(arr)
        shifted = arr - np.nanmax(arr[np.isfinite(arr)])
        shifted = np.where(np.isfinite(shifted), shifted, -1e9)
        ex = np.exp(shifted)
        probs = ex / ex.sum()
        return arr, probs

    def generate(self, prompt: str, max_new_tokens: int = 16) -> str:
        torch = self.torch
        rendered = self.render(prompt)
        encoded = self.tokenizer(
            rendered, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.end_ids,
            )
        continuation = outputs[0, encoded.input_ids.shape[1]:]
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()

    def classify(
        self,
        query: str,
        examples: Sequence[dict],
        label_texts: Sequence[str],
        label_mode: str,
        batch_size: int,
        parse_fn,
        generate_control: bool = True,
        max_new_tokens: int = 16,
        mapping_lines: Sequence[str] | None = None,
    ) -> ScoreResult:
        prompt = build_prompt(query, examples, label_texts, label_mode, mapping_lines)
        scores, probs = self.score_labels(prompt, label_texts, batch_size=batch_size)
        label_id = int(np.argmax(scores))
        if generate_control:
            generation = self.generate(prompt, max_new_tokens=max_new_tokens)
            parsed, invalid = parse_fn(generation)
        else:
            generation = ""
            parsed, invalid = None, False
        return ScoreResult(
            label_id=label_id,
            scores=scores.tolist(),
            probs=probs.tolist(),
            generation=generation,
            parsed_label=parsed,
            invalid_generation=bool(invalid) if generate_control else False,
            method="length_normalized_loglik" if self.length_normalize else "loglik",
            prompt=prompt,
        )
