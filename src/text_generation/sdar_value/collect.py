"""Collect terminally labeled SDAR snapshots on a CECS GPU."""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from ..aime_screen import (
    MAX_NEW_TOKENS, MODELS, atomic_write, chunk_seed, file_lock, load_adapter, write_json,
)
from ..math_base_benchmark import extract_answer, grade_answer
from .data import Problem, load_problem_pool, source_revisions
from .features import DenoisingTrace, rollout_snapshots, select_trajectory_states


LEGACY_PROTOCOL = "sdar-8b-value-v1"
PROTOCOL = "sdar-8b-value-v2"
MASKED_SOURCES = ("trajectory", "random")
SDAR_REVISION = "421b64ca04e1ca4d84faddb0fc7ab89e1dc25066"
SETTINGS = MODELS["sdar8b"]


def pool_digest(problems):
    body = json.dumps([asdict(row) for row in problems], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def prepare_run(root, settings):
    pool_path = root / "problems.json"
    run_path = root / "run.json"
    with file_lock(root / "run.lock"):
        if pool_path.exists():
            pool = json.loads(pool_path.read_text(encoding="utf-8"))
            if pool["protocol"] != PROTOCOL or pool["revisions"] != source_revisions():
                raise ValueError(f"Problem pool configuration conflicts with {pool_path}")
            problems = [Problem(**row) for row in pool["problems"]]
        else:
            problems = load_problem_pool()
            write_json(pool_path, {"protocol": PROTOCOL, "revisions": source_revisions(),
                                   "problems": [asdict(row) for row in problems]})
        metadata = {**settings, "protocol": PROTOCOL, "problem_pool_sha256": pool_digest(problems)}
        if run_path.exists():
            if json.loads(run_path.read_text(encoding="utf-8")) != metadata:
                raise ValueError(f"Run configuration conflicts with {run_path}")
        else:
            write_json(run_path, metadata)
    return problems


def question_path(root, index):
    return root / "questions" / f"{index:05d}"


@torch.inference_mode()
def generate_committed(adapter, question, *, seed, max_new_tokens, batch_size, capture_trajectory=True):
    """Capture commits and optionally the inputs to each denoising forward."""
    committed = []
    committed_length = 0
    block_starts = []
    denoising_inputs = []

    def capture(_model, args, kwargs):
        nonlocal committed_length
        block = args[0]
        if kwargs.get("store_kv") is True:
            committed.append(block.clone())
            committed_length += block.shape[1]
        elif capture_trajectory and kwargs.get("store_kv") is False:
            # Prefill contains only complete blocks. The prompt tail is already in this block.
            block_starts.append(committed_length)
            # Copy the view before the sampler fills more tokens in place.
            denoising_inputs.append(block.to(dtype=torch.int32, copy=True))

    with adapter.model.register_forward_pre_hook(capture, with_kwargs=True):
        outputs = adapter.generate(question, seed=seed, max_new_tokens=max_new_tokens, batch_size=batch_size)
    trace = None
    if denoising_inputs:
        # Transfer once per batch after sampling, outside the denoising loop.
        trace = DenoisingTrace(block_starts, torch.stack(denoising_inputs).cpu())
    return outputs, torch.cat(committed, dim=1), trace


def collect_question(adapter, problem, *, samples, batch, seed, max_new_tokens, masked_snapshots,
                     masked_source="trajectory"):
    prompt_length = adapter.encode_prompt(problem.question).shape[1]
    backbone = adapter.model.get_decoder()
    block_size = adapter.settings.block_length
    rows = []
    arrays = {key: [] for key in (
        "features", "labels", "prefix_tokens", "prefix_frac", "mask_frac", "block_index", "is_masked",
        "problem_id", "sample_index", "trajectory_step",
    )}
    for chunk, first in enumerate(range(0, samples, batch)):
        draw_seed = chunk_seed(seed, problem.id, chunk)
        size = min(batch, samples - first)
        started = perf_counter()
        draws, committed, trace = generate_committed(
            adapter, problem.question, seed=draw_seed, max_new_tokens=max_new_tokens, batch_size=size,
            capture_trajectory=masked_source == "trajectory" and masked_snapshots > 0,
        )
        rollout_seconds = perf_counter() - started
        if len(draws) != size:
            raise ValueError(f"Expected {size} samples for {problem.id}")
        for offset, draw in enumerate(draws):
            sample_index = first + offset
            parsed, correct = grade_answer(problem.grader, draw.text, problem.answer)
            answer_end = prompt_length + draw.tokens_generated
            # A stop at the first position of a block still required that block to be committed.
            decode_end = answer_end + (draw.stop_token_id is not None)
            terminal_end = ((decode_end + block_size - 1) // block_size) * block_size
            tokens = committed[offset:offset + 1, :terminal_end]
            if tokens.shape[1] != terminal_end:
                raise ValueError(f"Missing committed tokens for {problem.id}, sample {sample_index}")
            feature_start = perf_counter()
            if masked_source == "trajectory":
                states = select_trajectory_states(
                    trace, offset, prompt_length=prompt_length, answer_end=answer_end,
                    mask_id=adapter.mask_id, count=masked_snapshots,
                )
                rng = None
            else:
                states = None
                rng = random.Random(chunk_seed(draw_seed, "snapshots", sample_index))
            snapshots = rollout_snapshots(
                backbone, tokens, prompt_length=prompt_length, answer_length=draw.tokens_generated,
                block_size=block_size, mask_id=adapter.mask_id, masked_snapshots=masked_snapshots,
                cache_factory=adapter.cache_factory, rng=rng, trajectory_states=states,
            )
            features = torch.stack([snapshot.features for snapshot in snapshots]).to(
                device="cpu", dtype=torch.float16,
            ).numpy()
            count = len(snapshots)
            arrays["features"].append(features)
            arrays["labels"].extend([int(correct)] * count)
            arrays["problem_id"].extend([problem.id] * count)
            arrays["sample_index"].extend([sample_index] * count)
            for key in ("prefix_tokens", "prefix_frac", "mask_frac", "block_index", "is_masked", "trajectory_step"):
                arrays[key].extend(getattr(snapshot, key) for snapshot in snapshots)
            rows.append({
                "problem_id": problem.id, "split": problem.split, "grader": problem.grader,
                "sample_index": sample_index, "seed": draw_seed, "batch_chunk": chunk,
                "generated_text": draw.text, "token_ids": draw.token_ids, "tokens_generated": draw.tokens_generated,
                "extracted_answer": extract_answer(draw.text), "parsed": parsed, "label": int(correct),
                "nfe": draw.nfe, "batch_forwards": draw.batch_forwards, "hit_max_length": draw.hit_max_length,
                "stop_token_id": draw.stop_token_id, "batch_seconds": rollout_seconds,
                "feature_seconds": perf_counter() - feature_start,
            })
    return rows, {
        "features": np.concatenate(arrays["features"]),
        "labels": np.asarray(arrays["labels"], dtype=np.uint8),
        "prefix_tokens": np.asarray(arrays["prefix_tokens"], dtype=np.int32),
        "prefix_frac": np.asarray(arrays["prefix_frac"], dtype=np.float32),
        "mask_frac": np.asarray(arrays["mask_frac"], dtype=np.float32),
        "block_index": np.asarray(arrays["block_index"], dtype=np.int32),
        "is_masked": np.asarray(arrays["is_masked"], dtype=bool),
        "problem_id": np.asarray(arrays["problem_id"]),
        "sample_index": np.asarray(arrays["sample_index"], dtype=np.int32),
        "trajectory_step": np.asarray(arrays["trajectory_step"], dtype=np.int32),
    }


def save_question(path, rows, arrays):
    atomic_write(path.with_suffix(".jsonl"), "".join(json.dumps(row) + "\n" for row in rows))
    # The NPZ is the completion marker and is published only after both files are ready.
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez(handle, **arrays)
            handle.close()
            temporary.replace(path.with_suffix(".npz"))
        finally:
            temporary.unlink(missing_ok=True)


def run_shard(root, problems, start, end, get_adapter, **settings):
    for index in range(start, end):
        path = question_path(root, index)
        with file_lock(path.with_suffix(".lock")):
            if path.with_suffix(".npz").exists():
                if not path.with_suffix(".jsonl").exists():
                    raise ValueError(f"Missing rollout log for completed question {path}")
                continue
            started = perf_counter()
            rows, arrays = collect_question(get_adapter(), problems[index], **settings)
            save_question(path, rows, arrays)
            print(f"Question {index} {problems[index].id} | snapshots {len(arrays['labels'])}"
                  f" | elapsed {perf_counter() - started:.2f}s", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-start", type=int, default=0)
    parser.add_argument("--question-end", type=int, help="Exclusive end, clipped to the problem pool size")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--batch", type=int, help="Samples per SDAR batch (default: all samples)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--masked-snapshots", type=int, default=8)
    parser.add_argument("--masked-source", choices=MASKED_SOURCES, default="trajectory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true", help="Build the pinned problem pool without loading SDAR")
    args = parser.parse_args(argv)
    batch = args.samples if args.batch is None else args.batch
    if not 1 <= batch <= args.samples or not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        parser.error("Require 1 <= batch <= samples and 1 <= max-new-tokens <= the SDAR cap")
    if args.masked_snapshots < 0 or args.question_start < 0:
        parser.error("masked-snapshots and question-start must be nonnegative")
    if args.question_end is not None and args.question_end <= args.question_start:
        parser.error("question-end must be greater than question-start")
    revision = os.environ.get("AIME_MODEL_REVISION", SDAR_REVISION)
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        parser.error("AIME_MODEL_REVISION must be a full commit SHA")

    rollout = {"samples": args.samples, "batch": batch, "seed": args.seed,
               "max_new_tokens": args.max_new_tokens, "masked_snapshots": args.masked_snapshots,
               "masked_source": args.masked_source}
    problems = prepare_run(args.output_dir, {**rollout, "decode": asdict(SETTINGS), "model_revision": revision})
    print(f"Problems {len(problems)} | splits {dict(Counter(row.split for row in problems))}", flush=True)
    if not problems:
        raise ValueError("The training problem pool is empty")
    if args.prepare_only:
        return

    @cache
    def get_adapter():
        adapter = load_adapter("sdar8b", SETTINGS, revision)
        adapter.model.requires_grad_(False)
        print(f"SDAR backend {adapter.backend} | revision {revision}", flush=True)
        return adapter

    end = len(problems) if args.question_end is None else min(args.question_end, len(problems))
    if args.question_start >= end:
        print(f"No questions in shard starting at {args.question_start}", flush=True)
        return
    run_shard(args.output_dir, problems, args.question_start, end, get_adapter, **rollout)


if __name__ == "__main__":
    main()
