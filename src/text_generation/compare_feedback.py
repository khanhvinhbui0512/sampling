"""Paired Base/VGB versus feedback-checkpoint experiment on held-out GSM8K.

The feedback model and its training manifest are supplied by the researcher.
No test answer is passed to the sampler or its learned process verifier.
"""

import argparse
import json
import random
import time
from pathlib import Path

from . import task
from .feedback_verifier import LearnedVerifier, load as load_verifier, vocab_sha256
from .harness import LLaDAHarness
from .metrics import summarize
from .run import load_config, sample_one


class BlindTask:
    EXACT_LEAF_VALUE = False

    make_prompt = staticmethod(task.make_prompt)
    default_length = staticmethod(task.default_length)
    initial_state = staticmethod(task.initial_state)

    @staticmethod
    def reward(example, output):
        del example, output
        return None


def tokenizer_fingerprint(harness):
    return {"vocab_sha256": vocab_sha256(harness.tokenizer), "vocab_size": harness.vocab_size,
            "mask_id": harness.mask_id, "eos_id": harness.eos_id}


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("method") not in {"RLHF", "RLVR", "other_feedback"}:
        raise ValueError("Training manifest must declare method: RLHF, RLVR, or other_feedback")
    if manifest["method"] == "RLHF" and not manifest.get("human_preference_data"):
        raise ValueError("Do not label a checkpoint RLHF without human preference data")
    for key in ("gpu_hours", "gpu_cost_usd", "verifier_gpu_hours", "verifier_gpu_cost_usd"):
        value = manifest.get(key)
        if value is None or isinstance(value, bool) or float(value) < 0:
            raise ValueError(f"Training manifest needs nonnegative {key}")
    if not manifest.get("reward_definition") or not manifest.get("training_data"):
        raise ValueError("Manifest needs reward_definition and training_data")
    if manifest.get("evaluation_reward") != "gsm8k_exact_final_answer_v1":
        raise ValueError("Both arms must use GSM8K exact-final-answer evaluation")
    return manifest


def compare(config, examples, *, base_checkpoint, feedback_checkpoint, verifier_path,
            training_manifest, device=None):
    if base_checkpoint == feedback_checkpoint:
        raise ValueError("Base and feedback checkpoints must differ")
    if any(not str(example["id"]).startswith("gsm8k-test-") for example in examples):
        raise ValueError("Comparison requires held-out GSM8K test examples")
    manifest = validate_manifest(json.loads(Path(training_manifest).read_text()))
    verifier_checkpoint = load_verifier(verifier_path)
    if not verifier_checkpoint.get("tokenizer_vocab_sha256"):
        raise ValueError("Verifier checkpoint is missing tokenizer fingerprint")
    from transformers import AutoConfig, AutoTokenizer
    preflight = []
    for checkpoint in (base_checkpoint, feedback_checkpoint):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        model_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
        preflight.append((vocab_sha256(tokenizer), int(model_config.vocab_size),
                          int(getattr(model_config, "mask_token_id", 126336)),
                          tokenizer.eos_token_id))
    if preflight[0] != preflight[1]:
        raise ValueError("Feedback checkpoint has incompatible tokenizer, vocabulary, or mask token")
    if preflight[0][0] != verifier_checkpoint["tokenizer_vocab_sha256"]:
        raise ValueError("Verifier was trained with a different tokenizer")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    repeats = int(config["generation"]["samples_per_question"])
    length = int(config["generation"]["length"])
    seed = int(config.get("seed", 42))
    results = {}
    expected_fingerprint = None
    import torch

    for model_label, checkpoint in (("base", base_checkpoint), ("feedback", feedback_checkpoint)):
        harness = LLaDAHarness(checkpoint, device=device, dtype=config["model"].get("dtype", "bf16"))
        fingerprint = tokenizer_fingerprint(harness)
        if expected_fingerprint is None:
            expected_fingerprint = fingerprint
        elif fingerprint != expected_fingerprint:
            raise ValueError("Feedback checkpoint has incompatible tokenizer, vocabulary, or mask token")
        for method in ("Base", "VGB"):
            rows = []
            started = time.perf_counter()
            for problem_idx, source in enumerate(examples):
                private_example = {"id": source["id"], "question": source["question"], "length": length}
                for sample_idx in range(repeats):
                    sample_seed = seed + problem_idx * repeats + sample_idx
                    random.seed(sample_seed)
                    torch.manual_seed(sample_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sample_seed)
                    verifier = LearnedVerifier(verifier_checkpoint) if method == "VGB" else None
                    before = harness.model_rows
                    sample = sample_one(method, harness, private_example, config, verifier, BlindTask)
                    sampler_nfe = harness.model_rows - before
                    output = sample["output"]
                    rows.append({
                        "id": source["id"], "sample_index": sample_idx, "output": output,
                        "valid": bool(task.reward(source, output)),
                        "predicted_answer": str(task.extract_answer(output)) if task.extract_answer(output) is not None else None,
                        "sampler_stats": sample.get("stats", {}),
                        "cost": {"sampler_nfe": sampler_nfe, "verifier_model_nfe": 0,
                                 "verifier_rollouts": 0, "exact_checks": 1,
                                 "verifier_calls": verifier.num_calls if verifier else 0},
                    })
            summary = summarize(rows, repeats)
            summary.update(checkpoint=checkpoint, model=model_label, sampler=method,
                           seed=seed, sampling_seconds=time.perf_counter() - started,
                           verifier_calls=sum(row["cost"]["verifier_calls"] for row in rows),
                           format_rate=sum("final answer" in row["output"].lower() for row in rows) / len(rows),
                           verifier_access="learned_train_split_only" if verifier else "none",
                           train_gpu_hours=float(manifest["gpu_hours"]) if model_label == "feedback" else 0.0,
                           train_gpu_cost_usd=float(manifest["gpu_cost_usd"]) if model_label == "feedback" else 0.0,
                           verifier_train_gpu_hours=float(manifest["verifier_gpu_hours"]) if verifier else 0.0,
                           verifier_train_gpu_cost_usd=float(manifest["verifier_gpu_cost_usd"]) if verifier else 0.0)
            key = f"{model_label}_{method.lower()}"
            with (output_dir / f"{key}.jsonl").open("w") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            results[key] = summary
        del harness
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {"protocol": "gsm8k_feedback_2x2_v1", "training": manifest,
              "verifier": {key: value for key, value in verifier_checkpoint.items() if key != "weights"},
              "tokenizer": expected_fingerprint, "results": results,
              "vgb_gain_base": results["base_vgb"]["pass_at_1"] - results["base_base"]["pass_at_1"],
              "vgb_gain_feedback": results["feedback_vgb"]["pass_at_1"] - results["feedback_base"]["pass_at_1"]}
    (output_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/text/gsm8k_feedback.yaml")
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--feedback-checkpoint", required=True)
    parser.add_argument("--verifier", required=True)
    parser.add_argument("--training-manifest", required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = load_config(args.config)
    if config.get("data", {}).get("split") != "test" or (args.count is not None and args.count <= 0):
        parser.error("Use GSM8K test split and a positive --count")
    examples = task.load_examples("test", args.count or config.get("data", {}).get("count"))
    print(json.dumps(compare(config, examples, base_checkpoint=args.base_checkpoint,
                             feedback_checkpoint=args.feedback_checkpoint, verifier_path=args.verifier,
                             training_manifest=args.training_manifest, device=args.device), indent=2))


if __name__ == "__main__":
    main()
