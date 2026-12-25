"""Train an answer-blind VGB process-value proxy for the paper GSM8K prompt.

Uses only GSM8K train solutions and corrupted final answers. The verifier is
lightweight and measures answer formatting/consistency, not full arithmetic
correctness; report its held-out train-question validation alongside results.
"""

import argparse
import json
import random
from pathlib import Path

from . import task
from .feedback_verifier import predict, train, vocab_sha256


MODEL = "GSAI-ML/LLaDA-8B-Instruct"
REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
BLOCK = 32


def records_from_train(rows, tokenizer, *, length=256, variants=3, seed=42):
    rng = random.Random(seed)
    for index, row in enumerate(rows):
        question = row["question"]
        answer = task.extract_answer(row["answer"])
        if answer is None:
            continue
        reasoning = row["answer"].split("####", 1)[0].strip()
        wrong = answer + rng.choice((-9, -5, -2, -1, 1, 3, 7))
        for final, label in ((answer, 1), (wrong, 0)):
            suffix = f"\n</reasoning>\n<answer>\\boxed{{{final}}}</answer>"
            prefix_ids = tokenizer.encode(reasoning, add_special_tokens=False)
            suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
            ids = prefix_ids[:max(0, length - len(suffix_ids))] + suffix_ids[-length:]
            if not ids:
                continue
            if tokenizer.eos_token_id is None:
                raise ValueError("LLaDA tokenizer requires an EOS token")
            ids += [int(tokenizer.eos_token_id)] * (length - len(ids))
            for variant in range(variants):
                fraction = (variant + 1) / (variants + 1)
                if variant % 2:
                    visible = ids[:max(1, round(len(ids) * (1 - fraction)))]
                else:
                    visible = [token for token in ids if rng.random() > fraction]
                yield {"id": f"gsm8k-train-{index}", "question": question,
                       "partial_text": tokenizer.decode(visible, skip_special_tokens=True),
                       "mask_fraction": 1.0 - len(visible) / len(ids), "label": label}
            for visible_length in range(BLOCK, length, BLOCK):
                visible = ids[:visible_length]
                yield {"id": f"gsm8k-train-{index}", "question": question,
                       "partial_text": tokenizer.decode(visible, skip_special_tokens=True),
                       "mask_fraction": 1.0 - visible_length / length, "label": label}
            yield {"id": f"gsm8k-train-{index}", "question": question,
                   "partial_text": tokenizer.decode(ids, skip_special_tokens=True),
                   "mask_fraction": 0.0, "label": label}


def fit(rows, tokenizer, *, count=2000, variants=3, seed=42, model_revision=REVISION):
    source = [rows[index] for index in range(min(count, len(rows)))]
    records = list(records_from_train(source, tokenizer, variants=variants, seed=seed))
    ids = sorted({row["id"] for row in records})
    if len(ids) < 20:
        raise ValueError("Need at least 20 train questions for held-out validation")
    rng = random.Random(seed)
    rng.shuffle(ids)
    validation = set(ids[:max(1, len(ids) // 10)])
    fit_rows = [row for row in records if row["id"] not in validation]
    validation_rows = [row for row in records if row["id"] in validation]
    checkpoint = train(fit_rows, seed=seed)
    checkpoint["tokenizer_vocab_sha256"] = vocab_sha256(tokenizer)
    checkpoint["data_provenance"] = {
        "dataset": "openai/gsm8k", "split": "train", "questions": len(ids),
        "reference_solutions": True, "synthetic_wrong_answers": True,
        "model_rollouts": False, "prompt_format": "two_temperatures_gsm8k_boxed",
        "model_revision": model_revision,
    }
    scores = [predict(checkpoint["weights"], row["question"], row["partial_text"],
                      row["mask_fraction"]) for row in validation_rows]
    checkpoint["validation"] = {
        "questions": len(validation), "records": len(scores),
        "accuracy": sum((score >= 0.5) == bool(row["label"])
                        for score, row in zip(scores, validation_rows)) / len(scores),
        "brier": sum((score - float(row["label"])) ** 2
                     for score, row in zip(scores, validation_rows)) / len(scores),
    }
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 20 or args.variants <= 0:
        parser.error("count must be at least 20 and variants positive")
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    rows = load_dataset("openai/gsm8k", "main", split="train")
    checkpoint = fit(rows, tokenizer, count=args.count, variants=args.variants, seed=args.seed)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checkpoint) + "\n")
    print(json.dumps({"output": str(path), "train_records": checkpoint["train_records"],
                      "validation": checkpoint["validation"]}, indent=2))


if __name__ == "__main__":
    main()
