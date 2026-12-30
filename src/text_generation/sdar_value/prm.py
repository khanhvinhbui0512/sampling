"""Score collected SDAR rollouts with the public Qwen2.5-Math-PRM-7B and report verifier metrics.

The PRM reads the decoded answer text, split into steps at blank lines and joined with ``<extra_0>``,
as on the model card. Each step gets P(correct); a rollout gets min / last / mean / product aggregates.
Metrics use the same val/test problems as the value head, so the two verifiers are compared on identical rows.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..aime_screen import read_rows, write_json
from .collect import question_path
from .data import Problem
from .train import _vote_key, metrics

PRM_NAME = "Qwen/Qwen2.5-Math-PRM-7B"
PRM_REVISION = "0610740060112df12585d00a1c5f4624d2f59051"
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
SEPARATOR = "<extra_0>"
MAX_CONTEXT = 4096
AGGREGATES = ("min", "last", "mean", "prod")


def split_steps(text):
    steps = [step.strip() for step in text.replace(SEPARATOR, " ").split("\n\n")]
    return [step for step in steps if step] or [text.strip() or "(empty)"]


def aggregate(step_scores):
    values = np.asarray(step_scores, dtype=np.float64)
    return {"min": float(values.min()), "last": float(values[-1]), "mean": float(values.mean()),
            "prod": float(math.exp(np.log(np.clip(values, 1e-12, 1.0)).sum()))}


class PRMScorer:
    def __init__(self, *, device="cuda", revision=PRM_REVISION):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(PRM_NAME, revision=revision, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(PRM_NAME, revision=revision, torch_dtype=torch.bfloat16,
                                               trust_remote_code=True).to(device).eval()
        self.device = device
        ids = self.tokenizer.encode(SEPARATOR, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{SEPARATOR} must be one token, got {ids}")
        self.separator_id = ids[0]

    def encode(self, question, steps):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question},
                    {"role": "assistant", "content": SEPARATOR.join(steps) + SEPARATOR}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def score(self, question, text, *, truncate_left=False):
        """Return (per-step P(correct), steps scored, total steps)."""
        steps = split_steps(text)
        kept = len(steps)
        ids = self.encode(question, steps)
        while not truncate_left and len(ids) > MAX_CONTEXT and kept > 1:
            kept -= 1
            ids = self.encode(question, steps[:kept])
        input_ids = torch.tensor([ids[-MAX_CONTEXT:]], device=self.device)
        logits = self.model(input_ids=input_ids, use_cache=False)[0]
        probs = torch.softmax(logits.float(), dim=-1)[0]
        mask = input_ids[0] == self.separator_id
        step_scores = probs[mask][:, 1].cpu().tolist()
        if not step_scores:
            raise ValueError("No step separator survived encoding")
        return step_scores, len(step_scores) if truncate_left else kept, len(steps)


def best_of_n(groups, name):
    correct = Counter()
    for rows in groups.values():
        labels = np.asarray([row["label"] for row in rows])
        correct["mean_accuracy"] += float(labels.mean())
        correct["oracle"] += int(labels.max())
        correct[f"prm_{name}"] += int(labels[int(np.argmax([row["prm"][name] for row in rows]))])
        keys = [_vote_key(row) for row in rows]
        votes = Counter(key for key in keys if key is not None)
        if votes:
            correct["majority_vote"] += int(labels[keys.index(votes.most_common(1)[0][0])])
            weighted = Counter()
            for key, row in zip(keys, rows):
                if key is not None:
                    weighted[key] += row["prm"][name]
            correct[f"prm_{name}_weighted_vote"] += int(labels[keys.index(weighted.most_common(1)[0][0])])
    return {key: value / len(groups) for key, value in sorted(correct.items())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="SDAR value collection root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", default="val,test")
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N problems (smoke test)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    splits = set(args.splits.split(","))

    pool = json.loads((args.input_dir / "problems.json").read_text(encoding="utf-8"))
    problems = [(index, Problem(**row)) for index, row in enumerate(pool["problems"])]
    problems = [(index, problem) for index, problem in problems if problem.split in splits]
    if args.limit:
        problems = problems[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.output_dir / "prm_scores.jsonl"
    done = {(row["problem_id"], row["sample_index"]): row for row in read_rows(scores_path)}

    scorer = PRMScorer(device=args.device)
    with scores_path.open("a", encoding="utf-8") as handle:
        for index, problem in problems:
            path = question_path(args.input_dir, index).with_suffix(".jsonl")
            for row in read_rows(path):
                key = (row["problem_id"], row["sample_index"])
                if key in done:
                    continue
                step_scores, kept, total = scorer.score(problem.question, row["generated_text"])
                out = {key_: row[key_] for key_ in ("problem_id", "split", "grader", "sample_index", "label",
                                                     "parsed", "extracted_answer", "hit_max_length")}
                out.update(steps=total, steps_scored=kept, step_scores=step_scores, prm=aggregate(step_scores))
                handle.write(json.dumps(out) + "\n")
                handle.flush()
                done[key] = out

    rows = list(done.values())
    report = {"prm": PRM_NAME, "revision": PRM_REVISION, "max_context": MAX_CONTEXT, "rollouts": len(rows)}
    for split in sorted(splits):
        part = [row for row in rows if row["split"] == split]
        if not part:
            continue
        labels = np.asarray([row["label"] for row in part], dtype=np.float64)
        groups = {}
        for row in part:
            groups.setdefault(row["problem_id"], []).append(row)
        report[split] = {
            "rollouts": len(part), "questions": len(groups), "accuracy": float(labels.mean()),
            "truncated_steps": int(sum(row["steps_scored"] < row["steps"] for row in part)),
            "metrics": {name: metrics(labels, np.asarray([row["prm"][name] for row in part])) for name in AGGREGATES},
            "best_of_n": {name: best_of_n(groups, name) for name in AGGREGATES},
        }
    write_json(args.output_dir / "prm_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k in ("rollouts", "test")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
