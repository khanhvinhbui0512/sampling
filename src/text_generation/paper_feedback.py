"""Evaluate a feedback-trained LLaDA checkpoint on the step-1 GSM8K protocol."""

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

from .feedback_verifier import load as load_verifier, vocab_sha256
from .paper_train_verifier import MODEL, REVISION


FEEDBACK_ARMS = ("Feedback-Base", "Feedback-VGB")
FEEDBACK_MOMENTUM = "Feedback-VGB-Momentum"
FEEDBACK_BASELINES = ("Feedback-TLC", "Feedback-ReMDM-Loop")
EVALUATION_REWARD = "gsm8k_exact_final_answer_v1"


def validate_paper_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("method") not in {"RLHF", "RLVR", "VRPO", "other_feedback"}:
        raise ValueError("Declare the checkpoint's actual post-training method")
    if manifest["method"] == "RLHF" and manifest.get("human_preference_data") is not True:
        raise ValueError("A checkpoint labeled RLHF requires documented human preference data")
    for key in ("model_id", "revision", "training_data", "reward_definition", "source"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"Training manifest requires {key}")
    if not re.fullmatch(r"[a-f0-9]{40}", manifest["revision"]):
        raise ValueError("Pin the checkpoint to a full Hugging Face Git revision")
    if manifest.get("base_model_id") != MODEL or manifest.get("base_revision") != REVISION:
        raise ValueError("The comparison requires the same LLaDA reference checkpoint as step 1")
    if manifest["model_id"] == MODEL and manifest["revision"] == REVISION:
        raise ValueError("The feedback checkpoint must differ from the reference checkpoint")
    if manifest.get("evaluation_reward") != EVALUATION_REWARD:
        raise ValueError("The comparison uses the shared GSM8K exact-answer evaluation")
    for key in ("gpu_hours", "gpu_cost_usd"):
        if key not in manifest:
            raise ValueError(f"Declare {key}, using null when the source does not report it")
        value = manifest[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid {key}")
    return manifest


def load_paper_manifest(path):
    return validate_paper_manifest(json.loads(Path(path).read_text()))


def _tokenizer_signature(tokenizer, config):
    return {
        "vocab_sha256": vocab_sha256(tokenizer),
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "chat_template": tokenizer.chat_template,
        "vocab_size": config.vocab_size,
        "model_type": config.model_type,
        "mask_id": getattr(config, "mask_token_id", 126336),
        "eos_id": tokenizer.eos_token_id,
        "pad_id": tokenizer.pad_token_id,
    }


def _validated_inputs(manifest, verifier_path):
    from transformers import AutoConfig, AutoTokenizer

    manifest = validate_paper_manifest(manifest)
    checkpoint = load_verifier(verifier_path)
    if checkpoint.get("data_provenance", {}).get("split") != "train":
        raise ValueError("Use the train-only step-1 verifier checkpoint")
    configs = [
        AutoConfig.from_pretrained(name, revision=revision, trust_remote_code=True)
        for name, revision in ((MODEL, REVISION), (manifest["model_id"], manifest["revision"]))
    ]
    tokenizers = [
        AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=True)
        for name, revision in ((MODEL, REVISION), (manifest["model_id"], manifest["revision"]))
    ]
    original, feedback = [_tokenizer_signature(t, c) for t, c in zip(tokenizers, configs)]
    mismatches = [key for key in original if original[key] != feedback[key]]
    if mismatches:
        raise ValueError(f"Checkpoint compatibility check failed: {', '.join(mismatches)}")
    if feedback["model_type"] != "llada" or feedback["mask_id"] != 126336:
        raise ValueError("The feedback checkpoint requires the step-1 LLaDA mask protocol")
    if feedback["vocab_sha256"] != checkpoint.get("tokenizer_vocab_sha256"):
        raise ValueError("The verifier tokenizer fingerprint does not match")
    return tokenizers[0], checkpoint, feedback


def preflight(manifest, verifier_path):
    _, _, signature = _validated_inputs(manifest, verifier_path)
    return {"model_id": manifest["model_id"], "revision": manifest["revision"],
            "method": manifest["method"], "compatibility": signature}


def _batches(dataset, questions, batch_size, arm):
    if arm in {"Feedback-Base", "Feedback-TLC"}:
        from torch.utils.data import DataLoader, Subset

        yield from DataLoader(Subset(dataset, range(questions)), batch_size=batch_size,
                              shuffle=False, collate_fn=dataset.collate_fn)
    else:
        for start in range(0, questions, batch_size):
            yield dataset.collate_fn([dataset[i] for i in range(start, min(questions, start + batch_size))])


def _generate_arm(arm, harness, batch, checkpoint, offset, *, length=None):
    from .paper_vgb import BLOCK, LENGTH, generate_batch

    length = LENGTH if length is None else length
    if arm in {"Feedback-Base", "Feedback-TLC"}:
        from common.generation.generation import generate_unified

        remasking = "low_confidence" if arm == "Feedback-Base" else "TLC"
        result = generate_unified(
            model=harness.model, prompt=batch["input_ids"].to(harness.model.device),
            attention_mask=batch["attention_mask"].bool().to(harness.model.device),
            remasking=remasking, steps=length if arm == "Feedback-Base" else None,
            gen_length=length, block_length=BLOCK, temperature=0.8, temperature_pos=1.0,
            mask_id=harness.mask_id, model_type="LLaDA",
        )
        states = result.sequences[:, -length:].tolist()
        return states, [{"model_nfe": steps, "verifier_calls": 0} for steps in result.steps_taken.tolist()]

    if arm == "Feedback-ReMDM-Loop":
        from .shared_paper import generate_remdm_loop

        states, nfe = generate_remdm_loop(
            harness.model, batch["input_ids"].to(harness.model.device),
            batch["attention_mask"].to(harness.model.device), gen_length=length,
            block_length=BLOCK, temperature=0.8, mask_id=harness.mask_id,
        )
        return states.tolist(), [{"model_nfe": nfe, "verifier_calls": 0} for _ in states]

    from .feedback_verifier import LearnedVerifier

    identifiers = batch.get("ids", [f"gsm8k-paper-{offset + i}" for i in range(len(batch["questions"]))])
    examples = [{"id": identifier, "question": question, "prompt": prompt}
                for identifier, question, prompt in zip(identifiers, batch["questions"], batch["prompts"])]
    verifier_obj = checkpoint if hasattr(checkpoint, "values") else LearnedVerifier(checkpoint)
    before = harness.model_rows
    states, stats = generate_batch(harness, examples, verifier_obj,
                                   method=arm.removeprefix("Feedback-"), length=length)
    if harness.model_rows - before != sum(row["model_nfe"] for row in stats):
        raise RuntimeError("VGB model evaluation accounting mismatch")
    return states, stats


def run_feedback(manifest, verifier_path, output_dir, *, first_seed=0, seed_count=1,
                 questions=300, batch_size=8, on_seed_complete=None, momentum_only=False,
                 baseline_tasks=None):
    import numpy as np
    import torch
    from data.loaders.gsm8k import GSM8KDataset
    from transformers import AutoModel

    from .paper_vgb import BLOCK, LENGTH, MOMENTUM_CHI, PaperHarness

    if not 1 <= questions <= 300 or not 0 <= first_seed < 8 or not 1 <= seed_count <= 8 - first_seed:
        raise ValueError("Use 1..300 questions and a seed slice within 0..7")
    if baseline_tasks is None:
        arms = (FEEDBACK_MOMENTUM,) if momentum_only else FEEDBACK_ARMS
        tasks = [(arm, seed) for seed in range(first_seed, first_seed + seed_count) for arm in arms]
    else:
        tasks = [tuple(task) for task in baseline_tasks]
        if (momentum_only or not tasks or len(tasks) != len(set(tasks))
                or any(arm not in FEEDBACK_BASELINES or not 0 <= seed < 8 for arm, seed in tasks)):
            raise ValueError("Baseline tasks must specify distinct TLC or ReMDM-Loop seeds within 0..7")
    if batch_size != 8:
        raise ValueError("Step 1 uses batch size 8")
    if not torch.cuda.is_available():
        raise RuntimeError("The feedback evaluation requires CUDA")
    tokenizer, checkpoint, _ = _validated_inputs(manifest, verifier_path)
    verifier_hash = hashlib.sha256(Path(verifier_path).read_bytes()).hexdigest()
    dataset = GSM8KDataset(tokenizer, num_examples=0, add_reasoning=True, subsample=300)
    model = AutoModel.from_pretrained(manifest["model_id"], revision=manifest["revision"],
                                      trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    harness = PaperHarness(model, tokenizer)
    completed = []
    for arm, seed in tasks:
        directory = Path(output_dir) / f"{arm}/checkpoint-{arm}_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
        target = directory / "gsm8k_feedback_generations.json"
        metadata = {
            "method": arm, "seed": seed, "model_path": manifest["model_id"],
            "model_revision": manifest["revision"], "training": manifest,
            "gen_length": LENGTH, "block_length": BLOCK, "batch_size": batch_size,
            "verifier_sha256": verifier_hash if arm in {"Feedback-VGB", FEEDBACK_MOMENTUM} else None,
        }
        expected_nfe = LENGTH
        if arm == FEEDBACK_MOMENTUM:
            metadata["momentum_chi"] = MOMENTUM_CHI
        elif arm == "Feedback-TLC":
            metadata["position_temperature"] = 1.0
        elif arm == "Feedback-ReMDM-Loop":
            expected_nfe = 2 * LENGTH
            metadata["loop_steps_per_block"] = BLOCK
            metadata["remask_count_per_block"] = 1
        if target.is_file():
            previous = json.loads(target.read_text())
            if all(previous.get(key) == value for key, value in metadata.items()) and len(previous["generations"]) == questions:
                completed.append((arm, seed))
                continue
            raise ValueError(f"Existing result has different settings: {target}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        rows = []
        for batch in _batches(dataset, questions, batch_size, arm):
            started = time.perf_counter()
            states, stats = _generate_arm(arm, harness, batch, checkpoint, len(rows))
            texts = tokenizer.batch_decode(states, skip_special_tokens=True)
            seconds = (time.perf_counter() - started) / len(states)
            for index, (state, text, stat) in enumerate(zip(states, texts, stats)):
                if stat["model_nfe"] != expected_nfe or len(state) != LENGTH or harness.mask_id in state:
                    raise RuntimeError(f"{arm} failed to complete a response in {expected_nfe} NFE")
                rows.append({"question": batch["questions"][index], "prompt_input": batch["prompts"][index],
                             "generations": text, "raw_token_ids": state,
                             "ground_truth": batch["answers"][index], "steps": stat["model_nfe"],
                             "verifier_calls": stat["verifier_calls"], "wall_time": seconds})
            print(f"{arm} seed {seed}: {len(rows)}/{questions} completed at {expected_nfe} NFE/sample", flush=True)
        if len(rows) != questions:
            raise RuntimeError(f"{arm} did not produce all {questions} responses")
        directory.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({**metadata, "generations": rows}, ensure_ascii=False) + "\n")
        temporary.replace(target)
        if on_seed_complete is not None:
            on_seed_complete()
        completed.append((arm, seed))
    return {"completed": completed, "questions": questions, "training": manifest}
