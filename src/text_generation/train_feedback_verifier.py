"""Collect GSM8K train-only partial states and fit a small process verifier.

Default records use reference solutions and deliberately corrupted answers.
--model-checkpoint adds actual model generations; this is recommended before
using the verifier for a scientific comparison.
"""

import argparse
import json
import random
from pathlib import Path

from . import task
from .feedback_verifier import predict, train, vocab_sha256


def make_records(rows, tokenizer, *, variants=3, seed=42, harness=None,
                 generation_length=64, generation_steps=32):
    rng = random.Random(seed)
    for index, row in enumerate(rows):
        identifier = f"gsm8k-train-{index}"
        question = row["question"]
        answer = task.extract_answer(row["answer"])
        if answer is None:
            continue
        gold = row["answer"].split("####", 1)[0].strip() + f"\nFinal answer: {answer}"
        wrong = answer + rng.choice([-7, -3, -1, 1, 2, 5, 9])
        negatives = [gold.rsplit("Final answer:", 1)[0] + f"Final answer: {wrong}"]
        candidates = [(gold, 1), (negatives[0], 0)]
        if harness is not None:
            sample = harness.generate_batch_with_stats([task.make_prompt({"question": question})],
                                                       max_new_tokens=generation_length,
                                                       steps=generation_steps)[0]
            candidates.append((sample["output"], int(task.extract_answer(sample["output"]) == answer)))
        for output, label in candidates:
            if "Final answer:" in output:
                reasoning, final = output.rsplit("Final answer:", 1)
                final_ids = tokenizer.encode("Final answer:" + final, add_special_tokens=False)
                prefix_ids = tokenizer.encode(reasoning, add_special_tokens=False)
                token_ids = (prefix_ids[:max(0, generation_length - len(final_ids))]
                             + final_ids[-generation_length:])
            else:
                token_ids = tokenizer.encode(output, add_special_tokens=False)[:generation_length]
            if not token_ids:
                continue
            for variant in range(variants):
                fraction = (variant + 1) / (variants + 1)
                visible = [token for token in token_ids if rng.random() > fraction]
                yield {"id": identifier, "question": question,
                       "partial_text": tokenizer.decode(visible, skip_special_tokens=True),
                       "mask_fraction": 1.0 - len(visible) / len(token_ids),
                       "label": label}
            yield {"id": identifier, "question": question,
                   "partial_text": tokenizer.decode(token_ids, skip_special_tokens=True),
                   "mask_fraction": 0.0, "label": label}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-checkpoint", default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--model-checkpoint", help="Generate extra train-only model rollouts")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count <= 1 or args.variants <= 0:
        parser.error("--count must exceed 1 and --variants must be positive")
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint, trust_remote_code=True)
    harness = None
    if args.model_checkpoint:
        from .harness import LLaDAHarness
        harness = LLaDAHarness(args.model_checkpoint)
    source = load_dataset("openai/gsm8k", "main", split="train")
    rows = [source[i] for i in range(min(args.count, len(source)))]
    records = list(make_records(rows, tokenizer, variants=args.variants,
                                seed=args.seed, harness=harness))
    rng = random.Random(args.seed)
    ids = sorted({row["id"] for row in records})
    rng.shuffle(ids)
    validation = set(ids[:max(1, len(ids) // 10)])
    fit_rows = [row for row in records if row["id"] not in validation]
    validation_rows = [row for row in records if row["id"] in validation]
    checkpoint = train(fit_rows, seed=args.seed)
    checkpoint["tokenizer_vocab_sha256"] = vocab_sha256(tokenizer)
    checkpoint["data_provenance"] = {"dataset": "openai/gsm8k", "split": "train",
                                      "questions": len(ids), "model_rollouts": bool(harness)}
    scores = [predict(checkpoint["weights"], row["question"], row["partial_text"],
                      row["mask_fraction"]) for row in validation_rows]
    checkpoint["validation"] = {
        "questions": len(validation), "records": len(scores),
        "accuracy": sum((score >= 0.5) == bool(row["label"])
                        for score, row in zip(scores, validation_rows)) / len(scores),
        "brier": sum((score - row["label"]) ** 2
                     for score, row in zip(scores, validation_rows)) / len(scores),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checkpoint) + "\n")
    print(json.dumps({"output": str(path), "validation": checkpoint["validation"],
                      "train_records": checkpoint["train_records"]}, indent=2))


if __name__ == "__main__":
    main()
