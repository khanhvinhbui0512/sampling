"""GSM8K prompts and exact final-answer checks."""

import re


ANSWER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
FINAL_RE = re.compile(r"(?:final answer|answer|đáp án)\s*(?:is|:|=)?\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.I)
NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?![\w.])")
reward_checks = 0


def normalize_number(value):
    from decimal import Decimal, InvalidOperation

    try:
        return Decimal(str(value).replace(",", "").strip())
    except InvalidOperation:
        return None


def extract_answer(text):
    """Prefer an explicit final answer; otherwise use the last number."""
    text = str(text).split("<|im_end|>", 1)[0]
    matches = ANSWER_RE.findall(text) or FINAL_RE.findall(text) or NUMBER_RE.findall(text)
    return normalize_number(matches[-1]) if matches else None


def load_examples(split="test", count=None):
    from datasets import load_dataset

    if split not in {"train", "test"}:
        raise ValueError("GSM8K split must be train or test")
    data = load_dataset("openai/gsm8k", "main", split=split)
    if count is not None:
        data = data.select(range(min(int(count), len(data))))
    return [
        {"id": f"gsm8k-{split}-{i}", "question": row["question"],
         "answer": str(extract_answer(row["answer"]))}
        for i, row in enumerate(data)
    ]


def make_prompt(example):
    return (
        "Solve the math word problem. Show your reasoning briefly and end with "
        "'Final answer: <number>'.\n\nQuestion: " + example["question"]
    )


def default_length(example):
    return int(example.get("length", 128))


def initial_state(example, harness):
    return [harness.mask_id] * default_length(example)


def reward(example, output):
    global reward_checks
    reward_checks += 1
    predicted = extract_answer(output)
    target = normalize_number(example["answer"])
    return float(predicted is not None and target is not None and predicted == target)


def reward_state(example, state, harness):
    return reward(example, harness.decode_state(state))


def terminal_accept(example, output):
    return bool(reward(example, output))
