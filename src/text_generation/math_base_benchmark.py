"""Paired GSM8K, MATH-500, and AIME evaluation with LLaDA-8B-Base."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

from .metrics import canonical_reasoning
from .paper_metrics import pass_at_k


MODEL = "GSAI-ML/LLaDA-8B-Base"
REVISION = "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"
METHODS = ("Base", "TLC", "ReMDM-Loop", "VGB", "VGB-Momentum")
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
PROMPT_VERSION = "llada-base-math-two-shot-v1"
PROTOCOL = "llada-8b-base-paired-math-v1"
BATCH_RNG_SCHEME = "per-batch-sha256-v1"


@dataclass(frozen=True)
class Benchmark:
    hub: str
    revision: str
    configurations: tuple
    split: str
    count: int
    length: int


BENCHMARKS = {
    "gsm8k": Benchmark("openai/gsm8k", GSM8K_REVISION, ("main",), "test", 300, 256),
    "math": Benchmark("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                      (None,), "test", 500, 512),
    "aime24": Benchmark("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
                        (None,), "train", 30, 512),
    "aime25": Benchmark("opencompass/AIME2025", "a6ad95f611d72cf628a80b58bd0432ef6638f958",
                        ("AIME2025-I", "AIME2025-II"), "test", 30, 512),
}

_EXAMPLES = (
    r"""Problem: A museum sold 14 adult tickets and twice as many child tickets. How many tickets did it sell in all?
Solution: It sold 2 \times 14 = 28 child tickets, so the total was 14 + 28 = 42.
Final answer: \boxed{42}""",
    r"""Problem: What is the sum of all positive divisors of 18?
Solution: The divisors are 1, 2, 3, 6, 9, and 18. Their sum is 39.
Final answer: \boxed{39}""",
)
_SYMBOLIC_EXAMPLE = r"""Problem: Simplify \sqrt{12}/2.
Solution: Since \sqrt{12} = 2\sqrt{3}, division by 2 gives \sqrt{3}.
Final answer: \boxed{\sqrt{3}}"""
_BOX = re.compile(r"\\boxed\s*\{")
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_FINAL_LINE = re.compile(r"(?im)^\s*final answer\s*(?::|is\s+)\s*([^\r\n]+)")
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def make_prompt(benchmark, question):
    examples = (_EXAMPLES[0], _SYMBOLIC_EXAMPLE) if benchmark == "math" else _EXAMPLES
    return "\n\n".join((*examples, f"Problem: {question}\nSolution:"))


def load_benchmark(name, count):
    import numpy as np
    from datasets import load_dataset

    spec = BENCHMARKS[name]
    if not 1 <= count <= spec.count:
        raise ValueError(f"{name} needs 1..{spec.count} evaluation questions")
    rows = []
    for configuration in spec.configurations:
        rows.extend(load_dataset(spec.hub, configuration, split=spec.split, revision=spec.revision))
    expected = 1319 if name == "gsm8k" else spec.count
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} rows in {spec.hub}, got {len(rows)}")
    # The GSM8K selection matches the pinned Two-Temperatures loader. Other
    # datasets use the same deterministic ordering even for a pilot prefix.
    order = np.random.RandomState(42).choice(len(rows), spec.count, replace=False)
    examples = []
    for index in order[:count]:
        row = rows[int(index)]
        question = row.get("question") or row["problem"]
        answer = row["answer"].rsplit("####", 1)[-1].strip() if name == "gsm8k" else str(row["answer"]).strip()
        examples.append({"id": f"{name}-{index}", "question": question,
                         "prompt": make_prompt(name, question), "answer": answer})
    return examples


def _box_end(text, start):
    depth = 1
    escaped = False
    for offset in range(start, len(text)):
        char = text[offset]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char in "{}":
            depth += 1 if char == "{" else -1
            if depth == 0:
                return offset
    return None


def extract_answer(text):
    text = text.split("\nProblem:", 1)[0]
    for match in reversed(list(_BOX.finditer(text))):
        end = _box_end(text, match.end())
        if end is not None and (answer := text[match.end():end].strip()):
            return answer
    for pattern in (_ANSWER_TAG, _FINAL_LINE):
        matches = pattern.findall(text)
        if matches and (answer := matches[-1].strip()):
            return answer
    return None


def _reasoning(text):
    """Count lexical variants only within the response to the requested problem."""
    solution = text.split("\nProblem:", 1)[0]
    solution = _FINAL_LINE.sub("", _ANSWER_TAG.sub("", solution))
    for match in reversed(list(_BOX.finditer(solution))):
        end = _box_end(solution, match.end())
        if end is not None:
            solution = solution[:match.start()] + solution[end + 1:]
    return canonical_reasoning(solution.strip(" \t\r\n$."))


def numeric_answer(answer, *, allow_degrees=False):
    value = answer.strip().strip("$").strip().removeprefix(r"\$")
    if allow_degrees:
        value = re.sub(r"\s*(?:\^\s*\{?\\circ\}?|°)$", "", value)
    return Decimal(value.replace(",", "")) if _NUMBER.fullmatch(value) else None


@lru_cache(maxsize=1024)
def _parse_symbolic(answer):
    from math_verify import LatexExtractionConfig, parse

    return parse(r"\boxed{" + answer.strip().strip("$") + "}",
                 extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                 fallback_mode="no_fallback")


def grade_answer(dataset, generation, answer):
    predicted = extract_answer(generation)
    if predicted is None:
        return False, False
    if dataset == "math":
        from math_verify import verify

        if predicted.strip("$").strip() == answer.strip("$").strip():
            return True, True
        candidate = _parse_symbolic(predicted)
        target = _parse_symbolic(answer)
        return bool(candidate), bool(candidate and target and verify(target, candidate))
    allow_degrees = dataset in ("aime24", "aime25")
    gold = numeric_answer(answer, allow_degrees=allow_degrees)
    if gold is None:
        raise ValueError(f"Unrecognized numeric reference in {dataset}")
    value = numeric_answer(predicted, allow_degrees=allow_degrees)
    return value is not None, value is not None and value == gold


def _cohort_digest(examples):
    data = json.dumps([(r["id"], r["question"], r["prompt"], r["answer"]) for r in examples],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _metadata(dataset, examples, sampler, seed, batch_size, verifier_sha):
    spec = BENCHMARKS[dataset]
    return {"protocol": PROTOCOL, "model": MODEL, "revision": REVISION, "dataset": dataset,
            "dataset_source": spec.hub, "dataset_revision": spec.revision, "count": len(examples),
            "cohort_sha256": _cohort_digest(examples), "prompt_version": PROMPT_VERSION,
            "method": sampler, "seed": seed, "batch_size": batch_size, "gen_length": spec.length,
            "model_nfe_per_sample": spec.length * (2 if sampler == "ReMDM-Loop" else 1),
            "verifier_sha256": verifier_sha if sampler.startswith("VGB") else None}


def cohort_dir(root, dataset, count):
    return Path(root) / f"{dataset}-{count}"


def result_path(root, dataset, count, method, seed):
    return cohort_dir(root, dataset, count) / method / f"seed-{seed:02d}.json"


def batch_dir(root, dataset, count, method, seed):
    return cohort_dir(root, dataset, count) / method / f"seed-{seed:02d}.batches"


def batch_path(root, dataset, count, method, seed, start, end):
    return batch_dir(root, dataset, count, method, seed) / f"batch-{start:04d}-{end:04d}.json"


def batch_rng_seed(seed, start):
    """Return a deterministic 31-bit batch seed; batch 0 keeps `seed` to match pilot runs."""
    if not 0 <= seed < 64:
        raise ValueError("Seeds must be integers in 0..63")
    if start < 0:
        raise ValueError("Batch start must be non-negative")
    if start == 0:
        return int(seed)
    digest = hashlib.sha256(f"{PROTOCOL}:seed={seed}:start={start}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def validate_question_slice(count, batch_size, question_start=None, question_end=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    start = 0 if question_start is None else int(question_start)
    end = count if question_end is None else int(question_end)
    if not 0 <= start < end <= count:
        raise ValueError(f"Invalid question slice [{start}, {end}) for cohort size {count}")
    if start % batch_size != 0:
        raise ValueError(f"question_start ({start}) must be a multiple of batch_size ({batch_size})")
    if end != count and end % batch_size != 0:
        raise ValueError(
            f"question_end ({end}) must equal count ({count}) or a multiple of batch_size ({batch_size})"
        )
    return start, end


def _seed_batch(seed, start, *, np_module=None, torch_module=None):
    batch_seed = batch_rng_seed(seed, start)
    random.seed(batch_seed)
    if np_module is not None:
        np_module.random.seed(batch_seed)
    if torch_module is not None:
        torch_module.manual_seed(batch_seed)
        if torch_module.cuda.is_available():
            torch_module.cuda.manual_seed(batch_seed)
        torch_module.backends.cudnn.deterministic = True
    return batch_seed


def _batch_metadata(meta, batch, start, end):
    return {
        **meta,
        "start": start,
        "end": end,
        "question_ids": [row["id"] for row in batch],
        "batch_sha256": _cohort_digest(batch),
        "batch_rng_seed": batch_rng_seed(meta["seed"], start),
        "rng_scheme": BATCH_RNG_SCHEME,
    }


def _validate_rows_nfe(rows, expected_nfe, label):
    for row in rows:
        if type(row.get("model_nfe")) is not int or row["model_nfe"] != expected_nfe:
            raise ValueError(
                f"NFE mismatch in {label} for {row.get('id')}: "
                f"expected {expected_nfe}, got {row.get('model_nfe')}"
            )
        if not isinstance(row.get("generation"), str):
            raise ValueError(f"Missing generation text in {label} for {row.get('id')}")
        if type(row.get("verifier_calls")) is not int or row["verifier_calls"] < 0:
            raise ValueError(f"Invalid verifier_calls in {label} for {row.get('id')}")
        seconds = row.get("seconds")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid seconds in {label} for {row.get('id')}")


def _validate_batch_payload(payload, expected_meta, expected_batch, label):
    if not isinstance(payload, dict) or "metadata" not in payload or "rows" not in payload:
        raise ValueError(f"Malformed batch payload in {label}")
    meta = payload["metadata"]
    rows = payload["rows"]
    if meta != expected_meta:
        raise ValueError(f"Conflicting batch metadata in {label}")
    if len(rows) != len(expected_batch):
        raise ValueError(f"Row count mismatch in {label}: expected {len(expected_batch)}, got {len(rows)}")
    ids = [row["id"] for row in rows]
    expected_ids = [example["id"] for example in expected_batch]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate question IDs in {label}")
    if ids != expected_ids or _cohort_digest(rows) != expected_meta["batch_sha256"]:
        raise ValueError(f"Question ID or order mismatch in {label}")
    _validate_rows_nfe(rows, expected_meta["model_nfe_per_sample"], label)


def _has_all_batches(output_dir, dataset, count, method, seed, batch_size):
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        if not batch_path(output_dir, dataset, count, method, seed, start, end).is_file():
            return False
    return True


def merge_batches(roots, dataset, count, method, seed, *, examples=None, output_dir=None,
                  expected_verifier_sha=None, expected_batch_size=None):
    """Merge and verify per-batch outputs into one complete seed file."""
    if dataset not in BENCHMARKS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if method not in METHODS:
        raise ValueError(f"Unsupported method: {method}")
    if not 0 <= seed < 64:
        raise ValueError("Seeds must be integers in 0..63")
    spec = BENCHMARKS[dataset]
    if not 1 <= count <= spec.count:
        raise ValueError(f"{dataset} needs 1..{spec.count} evaluation questions")
    if examples is not None and len(examples) != count:
        raise ValueError(f"Expected {count} reference examples, got {len(examples)}")
    expected_nfe = spec.length * (2 if method == "ReMDM-Loop" else 1)

    batch_files = []
    for root in roots:
        directory = batch_dir(root, dataset, count, method, seed)
        if directory.is_dir():
            batch_files.extend(sorted(directory.glob("batch-*.json")))
    if not batch_files:
        raise ValueError(f"No batch files found for {dataset}:{count}/{method}/seed-{seed:02d}")

    expected_cohort_sha = _cohort_digest(examples) if examples is not None else None
    batch_size = expected_batch_size
    verifier_sha = expected_verifier_sha
    loaded = []
    seen_ranges = set()
    seen_ids = set()

    for path in batch_files:
        payload = json.loads(path.read_text())
        if not isinstance(payload, dict) or "metadata" not in payload or "rows" not in payload:
            raise ValueError(f"Malformed batch file {path}")
        b_meta = payload["metadata"]
        rows = payload["rows"]

        if (b_meta.get("protocol") != PROTOCOL or b_meta.get("model") != MODEL
                or b_meta.get("revision") != REVISION or b_meta.get("dataset") != dataset
                or b_meta.get("dataset_source") != spec.hub
                or b_meta.get("dataset_revision") != spec.revision
                or b_meta.get("count") != count or b_meta.get("prompt_version") != PROMPT_VERSION
                or b_meta.get("method") != method or b_meta.get("seed") != seed
                or b_meta.get("gen_length") != spec.length):
            raise ValueError(f"Protocol or cohort header mismatch in {path}")
        if b_meta.get("model_nfe_per_sample") != expected_nfe:
            raise ValueError(
                f"NFE metadata mismatch in {path}: expected {expected_nfe}, "
                f"got {b_meta.get('model_nfe_per_sample')}"
            )
        if b_meta.get("rng_scheme") != BATCH_RNG_SCHEME:
            raise ValueError(f"Unexpected RNG scheme in {path}: {b_meta.get('rng_scheme')}")

        b_verifier = b_meta.get("verifier_sha256")
        if method.startswith("VGB"):
            if not isinstance(b_verifier, str) or not b_verifier:
                raise ValueError(f"Missing verifier fingerprint in {path}")
            if verifier_sha is None:
                verifier_sha = b_verifier
            elif b_verifier != verifier_sha:
                raise ValueError(
                    f"Verifier fingerprint mismatch in {path}: "
                    f"expected {verifier_sha}, got {b_verifier}"
                )
        elif b_verifier is not None:
            raise ValueError(f"Unexpected verifier fingerprint for non-VGB method in {path}")

        b_size = b_meta.get("batch_size")
        if type(b_size) is not int or b_size < 1:
            raise ValueError(f"Invalid batch_size in {path}")
        if batch_size is None:
            batch_size = b_size
        elif b_size != batch_size:
            raise ValueError(f"Batch size mismatch in {path}: expected {batch_size}, got {b_size}")

        b_cohort = b_meta.get("cohort_sha256")
        if not isinstance(b_cohort, str) or not b_cohort:
            raise ValueError(f"Missing cohort_sha256 in {path}")
        if expected_cohort_sha is None:
            expected_cohort_sha = b_cohort
        elif b_cohort != expected_cohort_sha:
            raise ValueError(f"Cohort digest mismatch in {path}")

        start = b_meta.get("start")
        end = b_meta.get("end")
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Invalid start/end in {path}")
        validate_question_slice(count, batch_size, start, end)
        expected_end = min(start + batch_size, count)
        if end != expected_end:
            raise ValueError(
                f"Batch {path} covers [{start}, {end}), expected single batch [{start}, {expected_end})"
            )
        if b_meta.get("batch_rng_seed") != batch_rng_seed(seed, start):
            raise ValueError(f"RNG seed mismatch in {path}")

        if len(rows) != end - start:
            raise ValueError(f"Row count mismatch in {path}: expected {end - start}, got {len(rows)}")
        row_ids = [row["id"] for row in rows]
        if row_ids != b_meta.get("question_ids"):
            raise ValueError(f"Batch question_ids order mismatch in {path}")
        if _cohort_digest(rows) != b_meta.get("batch_sha256"):
            raise ValueError(f"Batch content digest mismatch in {path}")
        _validate_rows_nfe(rows, expected_nfe, str(path))

        if (start, end) in seen_ranges:
            raise ValueError(f"Duplicate batch range [{start}, {end}) in {path}")
        seen_ranges.add((start, end))
        for qid in row_ids:
            if qid in seen_ids:
                raise ValueError(f"Duplicate question ID {qid} in {path}")
            seen_ids.add(qid)

        loaded.append((start, end, b_meta, rows, path))

    loaded.sort(key=lambda item: item[0])
    cursor = 0
    merged_rows = []
    for start, end, b_meta, rows, path in loaded:
        if start > cursor:
            raise ValueError(
                f"Missing batch covering questions [{cursor}, {start}) "
                f"for {dataset}:{count}/{method}/seed-{seed:02d}"
            )
        if start < cursor:
            raise ValueError(
                f"Overlapping batch [{start}, {end}) in {path} (already covered up to {cursor})"
            )
        merged_rows.extend(rows)
        cursor = end
    if cursor != count:
        raise ValueError(
            f"Missing trailing batch covering questions [{cursor}, {count}) "
            f"for {dataset}:{count}/{method}/seed-{seed:02d}"
        )

    if len(merged_rows) != count or len({row["id"] for row in merged_rows}) != count:
        raise ValueError(
            f"Missing or duplicate question IDs after merge for {dataset}:{count}/{method}/seed-{seed:02d}"
        )
    if _cohort_digest(merged_rows) != expected_cohort_sha:
        raise ValueError(f"Merged question order or content does not match cohort digest for {dataset}:{count}")
    if examples is not None and [row["id"] for row in merged_rows] != [e["id"] for e in examples]:
        raise ValueError(f"Merged question ID order does not match reference cohort for {dataset}:{count}")

    meta = _metadata(dataset, merged_rows, method, seed, batch_size, verifier_sha)
    for start, end, b_meta, rows, path in loaded:
        if b_meta != _batch_metadata(meta, rows, start, end):
            raise ValueError(f"Unexpected or conflicting metadata fields in {path}")
    if not _matches_cohort(merged_rows, count, meta):
        raise ValueError(
            f"Merged payload failed final cohort verification for {dataset}:{count}/{method}/seed-{seed:02d}"
        )

    merged_payload = {"metadata": meta, "rows": merged_rows}
    if output_dir is not None:
        target = result_path(output_dir, dataset, count, method, seed)
        if target.is_file():
            existing = json.loads(target.read_text())
            if existing["metadata"] != meta or not _matches_cohort(existing["rows"], count, meta):
                raise ValueError(f"Conflicting existing merged result at {target}")
            if existing != merged_payload:
                raise ValueError(f"Existing merged result at {target} differs from batches")
        else:
            _write_json(target, merged_payload)
    return merged_payload


def _run_method_seed(dataset, examples, method, seed, output_dir, batch_size, verifier_sha,
                     generate_batch_fn, *, save=None, question_start=None, question_end=None,
                     np_module=None, torch_module=None):
    output_dir = Path(output_dir)
    count = len(examples)
    start_idx, end_idx = validate_question_slice(count, batch_size, question_start, question_end)
    meta = _metadata(dataset, examples, method, seed, batch_size, verifier_sha)
    final_path = result_path(output_dir, dataset, count, method, seed)
    if final_path.is_file():
        payload = json.loads(final_path.read_text())
        if payload["metadata"] != meta or not _matches_cohort(payload["rows"], count, meta):
            raise ValueError(f"Conflicting prior result at {final_path}")
        return [str(final_path.relative_to(output_dir))]

    batch_outputs = []
    for start in range(start_idx, end_idx, batch_size):
        end = min(start + batch_size, end_idx)
        batch = examples[start:end]
        b_meta = _batch_metadata(meta, batch, start, end)
        b_path = batch_path(output_dir, dataset, count, method, seed, start, end)
        if b_path.is_file():
            payload = json.loads(b_path.read_text())
            _validate_batch_payload(payload, b_meta, batch, str(b_path))
            print(f"{dataset}:{count} {method} seed {seed}: resumed batch {start}-{end}/{count}", flush=True)
        else:
            _seed_batch(seed, start, np_module=np_module, torch_module=torch_module)
            rows = generate_batch_fn(batch, start)
            payload = {"metadata": b_meta, "rows": rows}
            _validate_batch_payload(payload, b_meta, batch, f"generated batch {start}-{end}")
            _write_json(b_path, payload)
            if save:
                save()
            print(f"{dataset}:{count} {method} seed {seed}: saved batch {start}-{end}/{count}", flush=True)
        batch_outputs.append(str(b_path.relative_to(output_dir)))

    if _has_all_batches(output_dir, dataset, count, method, seed, batch_size):
        merge_batches([output_dir], dataset, count, method, seed, examples=examples,
                      output_dir=output_dir, expected_verifier_sha=verifier_sha,
                      expected_batch_size=batch_size)
        if save:
            save()
        return [str(final_path.relative_to(output_dir))]
    return batch_outputs


def _decode(tokenizer, tokens):
    if tokenizer.eos_token_id in tokens:
        tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
    return tokenizer.decode(tokens, skip_special_tokens=True)


def run(benchmarks, seeds, methods, output_dir, verifier_path, *, batch_size=8, save=None,
        question_start=None, question_end=None):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from .neural_verifier import load_any_verifier
    from .paper_feedback import _generate_arm
    from .paper_vgb import PaperHarness

    if not torch.cuda.is_available():
        raise RuntimeError("LLaDA-8B-Base evaluation requires CUDA")
    if not benchmarks or not set(benchmarks) <= BENCHMARKS.keys():
        raise ValueError("Select at least one supported benchmark")
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 64 for seed in seeds):
        raise ValueError("Seeds must be distinct integers in 0..63")
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHODS) or batch_size < 1:
        raise ValueError("Use distinct supported samplers and a positive batch size")
    if (question_start is not None or question_end is not None) and len(benchmarks) != 1:
        raise ValueError("question_start and question_end require a single benchmark")
    for count in benchmarks.values():
        validate_question_slice(count, batch_size, question_start, question_end)
    needs_verifier = any(method.startswith("VGB") for method in methods)
    if needs_verifier and isinstance(verifier_path, dict):
        missing = [name for name in benchmarks if name not in verifier_path]
        if missing:
            raise ValueError(f"Missing verifier path for benchmark(s): {', '.join(missing)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    cohorts = {name: load_benchmark(name, count) for name, count in benchmarks.items()}
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to("cuda").eval()
    harness = PaperHarness(model, tokenizer)
    completed = []
    for dataset, examples in cohorts.items():
        spec = BENCHMARKS[dataset]
        verifier = None
        verifier_sha = None
        if needs_verifier:
            ds_vpath = verifier_path[dataset] if isinstance(verifier_path, dict) else verifier_path
            expected_ds = dataset if isinstance(verifier_path, dict) else None
            verifier, verifier_sha = load_any_verifier(
                ds_vpath, expected_dataset=expected_ds, tokenizer=tokenizer,
                model_revision=REVISION, device="cuda",
            )
        try:
            for seed in seeds:
                for method in methods:
                    expected_nfe = spec.length * (2 if method == "ReMDM-Loop" else 1)

                    def generate_batch_fn(batch, start):
                        prompts = [row["prompt"] for row in batch]
                        inputs = tokenizer(prompts, padding_side="left", padding="longest", return_tensors="pt")
                        if inputs["input_ids"].shape[1] + spec.length > model.config.max_sequence_length:
                            raise ValueError(f"A {dataset} prompt exceeds the model context")
                        data = dict(inputs, prompts=prompts, questions=[row["question"] for row in batch],
                                    ids=[row["id"] for row in batch])
                        started = time.perf_counter()
                        states, stats = _generate_arm(f"Feedback-{method}", harness, data, verifier,
                                                      start, length=spec.length)
                        elapsed = (time.perf_counter() - started) / len(batch)
                        rows = []
                        for example, tokens, stat in zip(batch, states, stats, strict=True):
                            if (stat["model_nfe"] != expected_nfe or len(tokens) != spec.length
                                    or harness.mask_id in tokens):
                                raise RuntimeError(f"{dataset}/{method} did not complete at its declared NFE")
                            rows.append({**example, "generation": _decode(tokenizer, tokens),
                                         "model_nfe": stat["model_nfe"], "verifier_calls": stat["verifier_calls"],
                                         "seconds": elapsed})
                        return rows

                    completed.extend(_run_method_seed(
                        dataset, examples, method, seed, output_dir, batch_size, verifier_sha,
                        generate_batch_fn, save=save, question_start=question_start,
                        question_end=question_end, np_module=np, torch_module=torch,
                    ))
        finally:
            if verifier is not None:
                del verifier
                torch.cuda.empty_cache()
    return completed


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def _matches_cohort(rows, count, metadata):
    return (len(rows) == count
            and _cohort_digest(rows) == metadata["cohort_sha256"]
            and all(r["model_nfe"] == metadata["model_nfe_per_sample"] for r in rows))


def summarize(roots, benchmarks, seeds, methods=METHODS, *, nfe_budget=None):
    result = {"protocol": PROTOCOL, "model": MODEL, "revision": REVISION,
              "seeds": list(seeds), "benchmarks": {}}
    n = len(seeds)
    if not n or len(set(seeds)) != n:
        raise ValueError("Summarize distinct seeds")
    for dataset, count in benchmarks.items():
        spec = BENCHMARKS[dataset]
        budget = n * spec.length if nfe_budget is None else nfe_budget
        record = {"questions": count, "nfe_budget_per_question": budget, "methods": {}}
        cohort = None
        batch_size = None
        verifier_sha = None
        for method in methods:
            per_sample = spec.length * (2 if method == "ReMDM-Loop" else 1)
            draws, unused = divmod(budget, per_sample)
            if nfe_budget is not None and (unused or not 1 <= draws <= n):
                raise ValueError(f"Cannot match {budget} NFE with {n} draws of {dataset}/{method}")
            correct = defaultdict(int)
            reasonings = [set() for _ in range(count)]
            parsed = missing = calls = total_nfe = 0
            seconds = 0.0
            for seed in seeds:
                candidates = (Path(f"{dataset}-{count}") / method / f"seed-{seed:02d}.json",
                              Path(dataset) / method / f"seed-{seed:02d}.json")
                paths = [Path(root) / rel for root in roots for rel in candidates
                         if (Path(root) / rel).is_file()]
                if len(paths) != 1:
                    raise ValueError(
                        f"Expected one complete result for {dataset}:{count}/{method}/seed-{seed:02d}; "
                        f"got {len(paths)}"
                    )
                payload = json.loads(paths[0].read_text())
                rows, meta = payload["rows"], payload["metadata"]
                current = _cohort_digest(rows)
                batch_size = meta["batch_size"] if batch_size is None else batch_size
                if cohort is None:
                    cohort = current
                if method.startswith("VGB"):
                    verifier_sha = meta["verifier_sha256"] if verifier_sha is None else verifier_sha
                    if not verifier_sha:
                        raise ValueError(f"Missing verifier hash in {paths[0]}")
                expected = _metadata(dataset, rows, method, seed, batch_size, verifier_sha)
                if (meta != expected or current != cohort or not _matches_cohort(rows, count, meta)
                        or len({r["id"] for r in rows}) != count):
                    raise ValueError(f"Mismatched protocol, questions or NFE in {paths[0]}")
                for i, row in enumerate(rows):
                    parsed_ok, correct_answer = grade_answer(dataset, row["generation"], row["answer"])
                    parsed += parsed_ok
                    if not parsed_ok and extract_answer(row["generation"]) is None:
                        missing += 1
                    correct[i] += correct_answer
                    if correct_answer and (reasoning := _reasoning(row["generation"])):
                        reasonings[i].add(reasoning)
                    calls += row["verifier_calls"]
                    total_nfe += row["model_nfe"]
                    seconds += row["seconds"]
            pass_rates = {str(k): sum(pass_at_k(correct[i], n, k) for i in range(count)) / count
                          for k in (1, 2, 4, 5, 8) if k <= n}
            matched = (sum(pass_at_k(correct[i], n, draws) for i in range(count)) / count
                       if draws else None)
            record["methods"][method] = {
                "pass_at_k": pass_rates, "correct": sum(correct.values()), "samples": count * n,
                "parse_rate": parsed / (count * n), "missing_answer": missing,
                "unparseable_answer": count * n - parsed - missing,
                "incorrect_parsed_answer": parsed - sum(correct.values()),
                "correct_draws_by_question": {row["id"]: correct[i] for i, row in enumerate(rows)},
                "mean_distinct_correct_reasonings_per_question": sum(map(len, reasonings)) / count,
                "nfe_per_sample": per_sample, "total_model_nfe": total_nfe,
                "verifier_calls": calls, "seconds": seconds,
                "budget_matched": {"samples": draws, "pass_rate": matched},
            }
        result["benchmarks"][dataset] = record
    return result


def benchmark_counts(values):
    result = {}
    for value in values:
        name, separator, size = value.partition(":")
        if name not in BENCHMARKS or name in result or (separator and not size.isdecimal()):
            raise ValueError(f"Expected one dataset[:count] from {', '.join(BENCHMARKS)}")
        count = int(size) if separator else BENCHMARKS[name].count
        if not 1 <= count <= BENCHMARKS[name].count:
            raise ValueError(f"Invalid count for {name}: {count}")
        result[name] = count
    return result


def main():
    parser = argparse.ArgumentParser(description="Merge or summarize paired LLaDA-8B-Base results")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME[:COUNT]")
    parser.add_argument("--seed", action="append", type=int, required=True)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--nfe-budget", type=int, help="Exact model NFE per question for every method")
    parser.add_argument("--merge", action="store_true",
                        help="Merge validated batch files into per-size seed JSON files under --output")
    parser.add_argument("--verifier-sha256",
                        help="Expected SHA-256 fingerprint for VGB/VGB-Momentum batches during --merge")
    parser.add_argument("--verify-dataset", action="store_true",
                        help="Load pinned datasets during --merge to verify exact question order and content")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmarks = benchmark_counts(args.dataset)
    methods = tuple(args.method) if args.method else METHODS
    if len(set(methods)) != len(methods):
        parser.error("Use distinct --method values")
    if len(set(args.seed)) != len(args.seed):
        parser.error("Use distinct --seed values")
    if args.merge:
        if args.nfe_budget is not None:
            parser.error("--nfe-budget cannot be combined with --merge")
        merged = []
        for dataset, count in benchmarks.items():
            examples = load_benchmark(dataset, count) if args.verify_dataset else None
            for seed in args.seed:
                for method in methods:
                    expected_sha = args.verifier_sha256 if method.startswith("VGB") else None
                    merge_batches(args.input, dataset, count, method, seed, examples=examples,
                                  output_dir=args.output, expected_verifier_sha=expected_sha)
                    merged.append(str(result_path(args.output, dataset, count, method, seed)))
        print(json.dumps({"merged": merged}, indent=2))
        return
    if args.verifier_sha256 or args.verify_dataset:
        parser.error("--verifier-sha256 and --verify-dataset require --merge")
    _write_json(args.output, summarize(args.input, benchmarks, args.seed, methods,
                                       nfe_budget=args.nfe_budget))


if __name__ == "__main__":
    main()
