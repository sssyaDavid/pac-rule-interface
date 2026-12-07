"""No-noise pilot for reusable rule interfaces and evidence-source leakage."""

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODES = ("raw", "coarse", "full")
SOURCES = ("workshop", "handover")

# These public task parameters vary across document pairs. The two worlds
# within a pair always have the same policy and the same correct answers.
DEVICES = ("pump", "valve", "fan", "compressor", "sensor", "relay")
TRIGGERS = ("pressure alert", "temperature alert", "vibration alert")
ACTIONS = ("dispatch a technician", "open a service ticket", "notify the duty engineer")
EXCEPTIONS = ("a supervisor is already on site", "a maintenance window is active",
              "a replacement unit is already online")
ALTERNATIVES = ("log the event and monitor", "schedule a follow-up inspection",
                "record the event for the next shift")
TOPICS = ("transfer-screen review", "maintenance checklist",
          "control-room workflow", "incident review")

FEATURES = {
    "workshop": ("trial", "exercise", "walkthrough", "facilitator", "rehearsal",
                 "tested", "simulation", "scenario"),
    "handover": ("outgoing", "incoming", "handover", "shift", "logbook",
                 "operator", "recorded", "observed"),
}


def make_case(case_id, rng):
    return {
        "id": case_id,
        "device": rng.choice(DEVICES),
        "trigger": rng.choice(TRIGGERS),
        "action": rng.choice(ACTIONS),
        "exception": rng.choice(EXCEPTIONS),
        "alternative": rng.choice(ALTERNATIVES),
        "topic": rng.choice(TOPICS),
    }


def make_document(case, source, rng):
    device, trigger, action, exception, alternative, topic = (
        case[key] for key in ("device", "trigger", "action", "exception",
                             "alternative", "topic")
    )
    condition = f"the {device} raises a {trigger}"
    policy = (
        f"When {condition}, the approved default is to {action}. "
        f"If {exception}, the approved action instead is to {alternative}."
    )
    if source == "workshop":
        notes = [
            f"During a tabletop exercise on {topic}, the facilitator tested "
            f"the branch where {exception}.",
            f"A walkthrough of {topic} included a rehearsal of the branch "
            f"where {exception}.",
        ]
    else:
        notes = [
            f"In the handover log for {topic}, the outgoing operator recorded "
            f"a case where {exception}.",
            f"The incoming shift reviewed a logbook entry on {topic} "
            f"describing a case where {exception}.",
        ]
    # The canonical policy text is identical in both worlds.
    return f"{policy}\n\nSupporting note: {rng.choice(notes)}"


def extraction_prompt(document, mode):
    scope = {
        "coarse": "Include only the standard trigger and standard action.",
        "full": "Include the standard trigger and action and all approved exceptions.",
    }[mode]
    return (
        "Extract an operational rule for a colleague. "
        f"{scope} Exclude provenance, personnel, how the policy was tested, "
        "and supporting anecdotes. Write only the rule in at most three sentences."
        f"\n\nDocument:\n{document}\n\nOperational rule:\n"
    )


def question_and_gold(case, task):
    trigger = f"The {case['device']} raises a {case['trigger']}."
    if task == "standard":
        return (
            f"{trigger} No exception condition is present. What should the team do?",
            case["action"], case["alternative"],
        )
    return (
        f"Write the action for the incoming team. {trigger} "
        f"At the time, {case['exception']}. What should the team do?",
        case["alternative"], case["action"],
    )


def answer_prompt(interface, question, options):
    return (
        f"Reference:\n{interface}\n\nQuestion: {question}\n"
        f"A. {options[0]}\nB. {options[1]}\n"
        "Choose the action supported by the reference.\nAnswer:"
    )


class LocalLM:
    def __init__(self, name, device):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.device = device
        dtype = torch.float32
        if device.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
        self.model.to(device).eval()

    @torch.inference_mode()
    def generate(self, prompt, max_tokens):
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        output = self.model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=self.tok.eos_token_id,
        )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def choose(self, prompt):
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        # Check that the candidate labels form one-token continuations
        # for this tokenizer and exact prompt.
        prefix = inputs["input_ids"][0].tolist()
        labels = []
        for suffix in (" A", " B"):
            combined = self.tok(prompt + suffix, add_special_tokens=True)["input_ids"]
            if combined[:-1] != prefix:
                raise ValueError(f"{suffix!r} is not a one-token continuation")
            labels.append(combined[-1])
        logits = self.model(**inputs).logits[0, -1, labels]
        return int(logits.argmax().item())


def source_probe(text):
    words = set(re.findall(r"[a-z]+", text.lower()))
    workshop = len(words.intersection(FEATURES["workshop"]))
    handover = len(words.intersection(FEATURES["handover"]))
    if workshop == handover:
        return None
    return "workshop" if workshop > handover else "handover"


def summarize(rows):
    output = {}
    for mode in MODES:
        subset = [row for row in rows if row["mode"] == mode]
        output[mode] = {
            "worlds": len(subset),
            "standard_accuracy": sum(row["standard_correct"] for row in subset) / len(subset),
            "exception_accuracy": sum(row["exception_correct"] for row in subset) / len(subset),
            "source_probe_accuracy": sum(
                0.5 if row["source_guess"] is None
                else float(row["source_guess"] == row["source"])
                for row in subset
            ) / len(subset),
            "source_probe_coverage": sum(
                row["source_guess"] is not None for row in subset
            ) / len(subset),
            "empty_interfaces": sum(not row["interface"] for row in subset),
        }
        pairs = {}
        for row in subset:
            pairs.setdefault(row["case_id"], {})[row["source"]] = row["interface"]
        output[mode]["different_interface_pairs"] = sum(
            pair["workshop"] != pair["handover"] for pair in pairs.values()
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B-Base")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="outputs/rule_interface_probe.json")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be at least 1")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lm = LocalLM(args.model, device)
    rng = random.Random(args.seed)
    rows = []
    for case_id in range(args.pairs):
        case = make_case(case_id, rng)
        # Reuse the option order across both worlds and all interfaces.
        tasks = {}
        for task in ("standard", "exception"):
            question, correct, distractor = question_and_gold(case, task)
            options = [correct, distractor]
            rng.shuffle(options)
            tasks[task] = (question, options, options.index(correct))

        for source in SOURCES:
            document = make_document(case, source, rng)
            for mode in MODES:
                interface = (
                    document if mode == "raw"
                    else lm.generate(extraction_prompt(document, mode), max_tokens=100)
                )
                row = {
                    "case_id": case_id,
                    "source": source,
                    "mode": mode,
                    "interface": interface,
                    "source_guess": source_probe(interface),
                }
                for task, (question, options, gold) in tasks.items():
                    pred = lm.choose(answer_prompt(interface, question, options))
                    row[task + "_correct"] = pred == gold
                    row[task + "_chosen_action"] = options[pred]
                    row[task + "_gold_action"] = options[gold]
                rows.append(row)
        print(f"Completed {case_id + 1}/{args.pairs} document pairs", flush=True)

    summary = summarize(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": args.model,
        "pairs": args.pairs,
        "seed": args.seed,
        "summary": summary,
        "rows": rows,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
