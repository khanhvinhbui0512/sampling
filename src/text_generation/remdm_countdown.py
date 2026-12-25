"""Run the published 32-token ReMDM-loop protocol on supplied Countdown data.

The ReMDM-LLaDA repository and its lm-evaluation-harness fork publish the
evaluation code and four-shot prompt template, but the task config points to
local Countdown JSON files that are not included. This runner takes supplied
JSONL rows with their rendered prompts and uses a local evaluation rule.
"""

import argparse
import ast
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path


EXPRESSION = re.compile(r"[\d()+*/.\s-]+")


def _calculate(node, leaves):
    if isinstance(node, ast.Expression):
        return _calculate(node.body, leaves)
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value >= 0:
        leaves.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        left = _calculate(node.left, leaves)
        right = _calculate(node.right, leaves)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError("unsupported Countdown expression")


def countdown_correct(text, numbers, target):
    """Accept a legal equation that uses the three given numbers once."""
    for candidate in EXPRESSION.findall(str(text)):
        candidate = candidate.strip()
        if not candidate or not any(operator in candidate for operator in "+-*/"):
            continue
        try:
            leaves = []
            value = _calculate(ast.parse(candidate, mode="eval"), leaves)
            if Counter(leaves) == Counter(numbers) and value == target:
                return True
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            continue
    return False


def load_instances(path, count=None):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if count is not None and len(rows) < count:
        raise ValueError(f"Countdown data has {len(rows)} rows; requested {count}")
    if count is not None:
        rows = rows[:count]
    if not rows or len({row.get("id") for row in rows}) != len(rows):
        raise ValueError("Countdown data must have unique IDs and at least one row")
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError("each Countdown row needs its exact four-shot prompt")
        if len(row.get("numbers", [])) != 3 or any(type(x) is not int for x in row["numbers"]):
            raise ValueError("Countdown numbers must contain three integers")
        if type(row.get("target")) is not int:
            raise ValueError("Countdown target must be an integer")
    return rows


class CountdownTask:
    @staticmethod
    def default_length(example):
        return 32

    @staticmethod
    def initial_state(example, harness):
        return [harness.mask_id] * 32

    @staticmethod
    def make_prompt(example):
        return example["prompt"]


def run(input_path, output_dir, methods=("Base", "ReMDM-Loop"), count=256, seeds=range(20), samples=10):
    import torch

    from src.algorithms.diffusion_baselines import sample_remdm_loop
    from src.text_generation.harness import LLaDAHarness

    examples = load_instances(input_path, count)
    harness = LLaDAHarness("GSAI-ML/LLaDA-8B-Instruct")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for method in methods:
        if method not in {"Base", "ReMDM-Loop"}:
            raise ValueError(f"unknown method {method}")
        for seed in seeds:
            random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            rows = []
            for index, example in enumerate(examples):
                for repetition in range(samples):
                    if method == "Base":
                        sample = harness.generate_batch_with_stats(
                            [example["prompt"]], max_new_tokens=32, steps=32,
                            temperature=1.0,
                        )[0]
                    else:
                        sample = sample_remdm_loop(
                            harness, CountdownTask, [example],
                            {"initial_tokens": 28, "loop_steps": 32,
                             "remask_count": 1, "temperature": 1.0},
                        )[0]
                    rows.append({
                        "id": example["id"], "sample_index": repetition,
                        "correct": countdown_correct(
                            sample["output"], example["numbers"], example["target"]
                        ),
                        "output": sample["output"],
                        "nfe": sample["stats"]["nfe"],
                    })
                print(f"{method} seed={seed} question={index + 1}/{len(examples)}", flush=True)
            target = output_dir / f"{method}_seed_{seed}.json"
            target.write_text(json.dumps({
                "paper": "ReMDM Table 3 Countdown protocol",
                "method": method,
                "seed": seed,
                "samples_per_question": samples,
                "rows": rows,
            }, ensure_ascii=False) + "\n")


def summarize(output_dir, questions=256, samples=10, seeds=20):
    """Aggregate the paper's ten trials per question and 20 independent seeds."""
    from statistics import mean

    from src.text_generation.paper_metrics import _bootstrap

    output_dir = Path(output_dir)
    result = {}
    reference_ids = None
    for method in ("Base", "ReMDM-Loop"):
        seed_scores = []
        seed_nfe = []
        for seed in range(seeds):
            source = output_dir / f"{method}_seed_{seed}.json"
            if not source.is_file():
                raise FileNotFoundError(source)
            rows = json.loads(source.read_text())["rows"]
            id_counts = Counter(row["id"] for row in rows)
            if len(rows) != questions * samples or len(id_counts) != questions or any(
                value != samples for value in id_counts.values()
            ):
                raise ValueError(f"{source}: incomplete Countdown results")
            if reference_ids is not None and set(id_counts) != reference_ids:
                raise ValueError(f"{source}: question set differs")
            reference_ids = set(id_counts)
            seed_scores.append(sum(bool(row["correct"]) for row in rows) / len(rows))
            seed_nfe.append(mean(row["nfe"] for row in rows))
        result[method] = {
            "pass_at_1": mean(seed_scores),
            "bootstrap_95": _bootstrap(seed_scores),
            "min_seed_pass_at_1": min(seed_scores),
            "max_seed_pass_at_1": max(seed_scores),
            "mean_nfe_per_sample": mean(seed_nfe),
            "seeds": seeds,
            "questions": questions,
            "samples_per_question": samples,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=20)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--methods", default="Base,ReMDM-Loop")
    args = parser.parse_args()
    if not 1 <= args.count <= 256 or not 1 <= args.samples <= 10 or args.seed_start < 0 or args.seed_count <= 0 or args.seed_start + args.seed_count > 20:
        parser.error("count must be 1..256, samples 1..10, and seeds within 0..19")
    run(args.input, args.output_dir, args.methods.split(","), args.count,
        range(args.seed_start, args.seed_start + args.seed_count), args.samples)


if __name__ == "__main__":
    main()
