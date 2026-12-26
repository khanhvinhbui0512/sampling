"""Task-specific neural process verifiers (Qwen2.5-0.5B) for LLaDA-8B-Base VGB.

Trains separate answer-blind process-value models for GSM8K and MATH using only
strictly deduplicated train splits, combining real on-policy LLaDA-8B-Base train
rollouts with process-corrupted gold prefixes (active-block masked states).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .feedback_verifier import (
    CONSTANT_VERIFIER_KIND,
    LOGISTIC_V2_KIND,
    ConstantVerifier,
    LearnedVerifier,
    LearnedVerifierV2,
    load as load_logistic_verifier,
    load_v2 as load_logistic_v2_verifier,
    train_v2 as train_logistic_v2_weights,
    vocab_sha256,
)
from .math_base_benchmark import (
    BENCHMARKS,
    GSM8K_REVISION,
    MODEL as LLADA_MODEL,
    REVISION as LLADA_REVISION,
    extract_answer,
    grade_answer,
    make_prompt,
)

VERIFIER_BACKBONE = "Qwen/Qwen2.5-0.5B"
VERIFIER_BACKBONE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MATH_TRAIN_DATASET = "DigitalLearningGmbH/MATH-lighteval"
MATH_TRAIN_REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"
NEURAL_VERIFIER_KIND = "qwen25_neural_process_verifier_v1"
BLOCK = 32
DEFAULT_MAX_LENGTH = 768

_NUM_RE = re.compile(r"(?<![A-Za-z\\])(-?\d+(?:\.\d+)?)")
_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_OP_SWAPS = (
    (" + ", " - "),
    (" - ", " + "),
    (" \\times ", " \\div "),
    (" \\cdot ", " + "),
    (" * ", " + "),
    (" / ", " * "),
)


def normalize_question(text: str) -> str:
    return " ".join(str(text).split()).strip().lower()


def filter_test_overlap(train_rows: list[dict], test_questions: set[str]) -> tuple[list[dict], int]:
    """Remove any train row whose normalized question appears in the test set."""
    normalized_test = {normalize_question(q) for q in test_questions}
    kept = []
    dropped = 0
    for row in train_rows:
        if normalize_question(row["question"]) in normalized_test:
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def _extract_math_train_answer(solution: str) -> str | None:
    ans = extract_answer(solution)
    return ans.strip() if ans else None


def load_train_corpus(dataset: str, *, seed: int = 12345) -> tuple[list[dict], dict]:
    """Load strictly train-split questions and filter out any test-set overlap."""
    from datasets import load_dataset

    if dataset not in ("gsm8k", "math"):
        raise ValueError(f"Unsupported neural verifier dataset: {dataset}")

    if dataset == "gsm8k":
        raw_train = load_dataset("openai/gsm8k", "main", split="train", revision=GSM8K_REVISION)
        raw_test = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION)
        test_questions = {row["question"] for row in raw_test}
        parsed = []
        for idx, row in enumerate(raw_train):
            parts = row["answer"].rsplit("####", 1)
            if len(parts) != 2:
                continue
            reasoning = parts[0].strip()
            answer = parts[1].strip()
            if not reasoning or not answer:
                continue
            parsed.append({
                "id": f"gsm8k-train-{idx}",
                "question": row["question"].strip(),
                "reasoning": reasoning,
                "answer": answer,
            })
        provenance = {
            "dataset": "openai/gsm8k",
            "dataset_revision": GSM8K_REVISION,
            "split": "train",
            "test_excluded_sources": [f"openai/gsm8k:test@{GSM8K_REVISION}"],
        }
    else:
        raw_train = load_dataset(
            MATH_TRAIN_DATASET, "default", split="train", revision=MATH_TRAIN_REVISION
        )
        raw_math500 = load_dataset(
            BENCHMARKS["math"].hub, split=BENCHMARKS["math"].split, revision=BENCHMARKS["math"].revision
        )
        raw_math_test = load_dataset(
            MATH_TRAIN_DATASET, "default", split="test", revision=MATH_TRAIN_REVISION
        )
        test_questions = {row["problem"] for row in raw_math500} | {row["problem"] for row in raw_math_test}
        parsed = []
        for idx, row in enumerate(raw_train):
            solution = str(row["solution"]).strip()
            answer = _extract_math_train_answer(solution)
            if not solution or not answer:
                continue
            parsed.append({
                "id": f"math-train-{idx}",
                "question": str(row["problem"]).strip(),
                "reasoning": solution,
                "answer": answer,
                "level": row.get("level"),
                "type": row.get("type"),
            })
        provenance = {
            "dataset": MATH_TRAIN_DATASET,
            "dataset_revision": MATH_TRAIN_REVISION,
            "split": "train",
            "test_excluded_sources": [
                f"{BENCHMARKS['math'].hub}:test@{BENCHMARKS['math'].revision}",
                f"{MATH_TRAIN_DATASET}:test@{MATH_TRAIN_REVISION}",
            ],
        }

    filtered, dropped = filter_test_overlap(parsed, test_questions)
    order = np.random.RandomState(seed).permutation(len(filtered))
    shuffled = [filtered[int(i)] for i in order]
    provenance.update(
        raw_train_count=len(parsed),
        test_overlap_dropped=dropped,
        filtered_train_count=len(shuffled),
        zero_test_overlap_verified=True,
        order_seed=seed,
    )
    return shuffled, provenance


def format_verifier_input(dataset: str, question: str, partial_text: str, mask_fraction: float) -> str:
    pct = max(0, min(100, int(round((1.0 - float(mask_fraction)) * 100))))
    return f"Task: {dataset}\nProgress: {pct}%\nProblem: {question}\nSolution: {partial_text}"


def format_gold_solution(reasoning: str, answer: str) -> str:
    return f" {reasoning.strip()}\nFinal answer: \\boxed{{{answer.strip()}}}"


def _perturb_number_str(value: str, rng: random.Random) -> str:
    if "." in value:
        try:
            num = float(value)
            delta = rng.choice((-3.0, -1.0, 1.0, 2.5, 5.0))
            return f"{num + delta:.2f}".rstrip("0").rstrip(".")
        except ValueError:
            return value + "1"
    try:
        num = int(value)
        if abs(num) >= 10 and rng.random() < 0.4:
            return str(num * rng.choice((2, -1)) + rng.choice((-1, 1)))
        delta = rng.choice((-7, -3, -2, -1, 1, 2, 3, 5, 10))
        new_num = num + delta
        if new_num == num:
            new_num = num + 1
        return str(new_num)
    except ValueError:
        return value + "1"


def perturb_answer(dataset: str, answer: str, rng: random.Random) -> str:
    """Produce a plausible wrong final answer for GSM8K numeric or MATH symbolic answers."""
    answer = answer.strip()
    if dataset == "gsm8k":
        cleaned = answer.replace(",", "")
        try:
            val = int(cleaned)
            return str(val + rng.choice((-9, -5, -2, -1, 1, 2, 3, 7, 10)))
        except ValueError:
            pass
    frac = _FRAC_RE.search(answer)
    if frac and frac.group(1) != frac.group(2) and rng.random() < 0.5:
        swapped = answer[:frac.start()] + f"\\frac{{{frac.group(2)}}}{{{frac.group(1)}}}" + answer[frac.end():]
        if swapped != answer:
            return swapped
    nums = list(_NUM_RE.finditer(answer))
    if nums:
        match = rng.choice(nums)
        replacement = _perturb_number_str(match.group(1), rng)
        candidate = answer[:match.start(1)] + replacement + answer[match.end(1):]
        if candidate != answer:
            return candidate
    if answer.startswith("-"):
        return answer[1:]
    return "-" + answer if answer else "0"


def corrupt_visible_text(
    dataset: str,
    visible_text: str,
    gold_answer: str,
    other_text: str | None,
    rng: random.Random,
    *,
    corruption_kind: str | None = None,
) -> tuple[str, str]:
    """Apply a guaranteed-visible process defect to a partial or complete solution."""
    has_boxed = "\\boxed{" in visible_text and gold_answer in visible_text
    choices = ["number", "operator", "loop_or_problem", "wrong_topic"]
    if has_boxed:
        choices.extend(["wrong_final", "wrong_final"])
    kind = corruption_kind or rng.choice(choices)

    if kind == "wrong_final" and has_boxed:
        wrong = perturb_answer(dataset, gold_answer, rng)
        idx = visible_text.rfind(f"\\boxed{{{gold_answer}}}")
        if idx != -1:
            corrupted = (
                visible_text[:idx]
                + f"\\boxed{{{wrong}}}"
                + visible_text[idx + len(f"\\boxed{{{gold_answer}}}"):]
            )
            if corrupted != visible_text:
                return corrupted, "wrong_final"

    if kind == "number":
        matches = list(_NUM_RE.finditer(visible_text))
        if matches:
            # Prefer corrupting numbers in the later half (closer to active block)
            pool = matches[len(matches) // 2:] or matches
            match = rng.choice(pool)
            replacement = _perturb_number_str(match.group(1), rng)
            corrupted = visible_text[:match.start(1)] + replacement + visible_text[match.end(1):]
            if corrupted != visible_text:
                return corrupted, "number"

    if kind == "operator":
        fracs = list(_FRAC_RE.finditer(visible_text))
        if fracs and rng.random() < 0.5:
            m = rng.choice(fracs)
            if m.group(1) != m.group(2):
                corrupted = (
                    visible_text[:m.start()]
                    + f"\\frac{{{m.group(2)}}}{{{m.group(1)}}}"
                    + visible_text[m.end():]
                )
                if corrupted != visible_text:
                    return corrupted, "operator"
        shuffled_ops = list(_OP_SWAPS)
        rng.shuffle(shuffled_ops)
        for src, dst in shuffled_ops:
            pos = visible_text.rfind(src)
            if pos != -1:
                corrupted = visible_text[:pos] + dst + visible_text[pos + len(src):]
                if corrupted != visible_text:
                    return corrupted, "operator"

    if kind == "loop_or_problem":
        chunks = [part for part in re.split(r"(?<=[.?!\n])\s+", visible_text.strip()) if part]
        if chunks and rng.random() < 0.5:
            repeat = chunks[-1]
            corrupted = (visible_text.rstrip() + " " + repeat + " " + repeat).strip()
        else:
            cut = max(8, len(visible_text) // 2)
            corrupted = (
                visible_text[:cut].rstrip()
                + "\nProblem: Find the area of a rectangle with length 10 and width 5.\nSolution: The area is 50."
            )
        if corrupted != visible_text:
            return corrupted, "loop_or_problem"

    if other_text and other_text.strip() and other_text.strip() != visible_text.strip():
        target_len = max(16, len(visible_text))
        corrupted = other_text[:target_len]
        if corrupted != visible_text:
            return corrupted, "wrong_topic"

    # Guaranteed fallback: append bogus arithmetic & wrong boxed answer
    wrong = perturb_answer(dataset, gold_answer, rng)
    corrupted = visible_text.rstrip() + f" Therefore the value is {wrong}.\nFinal answer: \\boxed{{{wrong}}}"
    return corrupted, "fallback_wrong_final"


def _sample_active_block_states(
    token_ids: list[int],
    length: int,
    eos_id: int,
    rng: random.Random,
    *,
    num_states: int,
) -> list[tuple[list[int], float]]:
    """Extract realistic block-prefix and partially-masked active-block visible token slices."""
    ids = list(token_ids[:length])
    if len(ids) < length:
        ids += [eos_id] * (length - len(ids))
    content_end = ids.index(eos_id) if eos_id in ids else length
    content_end = max(BLOCK, min(length, content_end))
    num_blocks = max(1, (content_end + BLOCK - 1) // BLOCK)

    samples: list[tuple[list[int], float]] = []
    # Always include the complete state (mask_fraction = 0.0)
    samples.append((ids[:content_end], 0.0))

    block_indices = list(range(num_blocks))
    rng.shuffle(block_indices)
    chosen = block_indices[:max(1, num_states - 1)]
    for b_idx in chosen:
        b_start = b_idx * BLOCK
        b_end = min(length, b_start + BLOCK)
        block_tokens = ids[b_start:b_end]
        if rng.random() < 0.65:
            # Partially revealed active block (matches VGB graph steps 1..8)
            k = rng.randint(1, min(16, len(block_tokens)))
            revealed_positions = sorted(rng.sample(range(len(block_tokens)), k))
            visible = ids[:b_start] + [block_tokens[p] for p in revealed_positions]
            visible_count = b_start + k
        else:
            # Full block prefix
            visible = ids[:b_end]
            visible_count = b_end
        mask_fraction = 1.0 - visible_count / float(length)
        samples.append((visible, max(0.0, min(1.0, mask_fraction))))
    return samples


def build_process_records(
    dataset: str,
    train_rows: list[dict],
    llada_tokenizer,
    *,
    rollouts: list[dict] = (),
    max_questions: int = 2500,
    states_per_gold: int = 4,
    states_per_rollout: int = 8,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    """Build disjoint question-level train and validation process-verifier records."""
    if dataset not in ("gsm8k", "math"):
        raise ValueError(f"Unsupported dataset: {dataset}")
    length = BENCHMARKS[dataset].length
    eos_id = int(llada_tokenizer.eos_token_id)
    rng = random.Random(seed)

    selected_gold = list(train_rows[:max_questions])
    gold_ids = sorted({row["id"] for row in selected_gold})
    rollout_ids = sorted({row["id"] for row in rollouts})
    all_qids = sorted(set(gold_ids) | set(rollout_ids))
    if len(all_qids) < 20:
        raise ValueError("Need at least 20 distinct train questions for train/val split")

    # Hold out 10% of gold-only questions AND 15% of rollout questions cleanly by question ID.
    rollout_id_set = set(rollout_ids)
    gold_only_ids = [qid for qid in gold_ids if qid not in rollout_id_set]
    rng.shuffle(gold_only_ids)
    val_ids = set(gold_only_ids[:max(1, int(round(len(gold_only_ids) * val_fraction)))])
    if rollout_ids:
        shuffled_rids = list(rollout_ids)
        rng.shuffle(shuffled_rids)
        val_rollout_count = max(1, int(round(len(shuffled_rids) * max(val_fraction, 0.15))))
        val_ids.update(shuffled_rids[:val_rollout_count])

    train_records: list[dict] = []
    val_records: list[dict] = []

    def _add(rec: dict) -> None:
        if rec["id"] in val_ids:
            val_records.append(rec)
        else:
            train_records.append(rec)

    # 1. Real on-policy LLaDA-8B-Base rollouts (multi-stage active-block & prefix snapshots)
    rollout_pos = 0
    rollout_neg = 0
    for item in rollouts:
        label = 1 if item["correct"] else 0
        if label:
            rollout_pos += 1
        else:
            rollout_neg += 1
        token_ids = item.get("token_ids")
        if token_ids is None:
            token_ids = llada_tokenizer.encode(item["generation"], add_special_tokens=False)
        for visible_ids, mask_frac in _sample_active_block_states(
            token_ids, length, eos_id, rng, num_states=states_per_rollout
        ):
            visible_text = llada_tokenizer.decode(visible_ids, skip_special_tokens=True)
            if not visible_text.strip() and mask_frac > 0.98:
                continue
            _add({
                "id": item["id"],
                "question": item["question"],
                "partial_text": visible_text,
                "mask_fraction": mask_frac,
                "label": label,
                "source": "llada_rollout",
                "seed": item.get("seed"),
            })

    # 2. Gold train solutions + guaranteed-visible process corruptions
    gold_texts = [format_gold_solution(r["reasoning"], r["answer"]) for r in selected_gold]
    for idx, row in enumerate(selected_gold):
        clean_full = gold_texts[idx]
        other_text = gold_texts[(idx + 1) % len(gold_texts)] if len(gold_texts) > 1 else None
        token_ids = llada_tokenizer.encode(clean_full, add_special_tokens=False)
        states = _sample_active_block_states(
            token_ids, length, eos_id, rng, num_states=states_per_gold
        )
        for visible_ids, mask_frac in states:
            visible_text = llada_tokenizer.decode(visible_ids, skip_special_tokens=True)
            if not visible_text.strip():
                continue
            _add({
                "id": row["id"],
                "question": row["question"],
                "partial_text": visible_text,
                "mask_fraction": mask_frac,
                "label": 1,
                "source": "gold_process",
            })
            corrupted_text, c_kind = corrupt_visible_text(
                dataset, visible_text, row["answer"], other_text, rng
            )
            if corrupted_text != visible_text:
                _add({
                    "id": row["id"],
                    "question": row["question"],
                    "partial_text": corrupted_text,
                    "mask_fraction": mask_frac,
                    "label": 0,
                    "source": f"corrupt_{c_kind}",
                })

    rng.shuffle(train_records)
    stats = {
        "total_questions": len(all_qids),
        "train_questions": len(all_qids) - len(val_ids),
        "val_questions": len(val_ids),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "rollout_count": len(rollouts),
        "rollout_correct": rollout_pos,
        "rollout_incorrect": rollout_neg,
        "train_rollout_records": sum(1 for r in train_records if r["source"] == "llada_rollout"),
        "val_rollout_records": sum(1 for r in val_records if r["source"] == "llada_rollout"),
    }
    return train_records, val_records, stats


class ProcessValueModel(nn.Module):
    """Compact causal-LM process value head returning scalar logit for P(correct | state)."""

    def __init__(self, backbone: nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size + 1, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_fraction: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        last_idx = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx].float()
        features = torch.cat([pooled, mask_fraction.float().unsqueeze(-1)], dim=-1)
        return self.value_head(features).squeeze(-1)


def compute_auroc(scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> float | None:
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    pos = int((labels_arr == 1).sum())
    neg = int((labels_arr == 0).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    sorted_labels = labels_arr[order]
    ranks = np.empty(len(scores_arr), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[sorted_labels == 1].sum())
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / float(pos * neg)


def calibrate_temperature(logits: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> float:
    """Find scalar temperature T in [0.25, 8.0] minimizing validation BCE loss."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.float64)
    if z.numel() == 0:
        return 1.0
    best_t = 1.0
    best_loss = float("inf")
    for candidate in np.geomspace(0.25, 8.0, 61):
        loss = float(F.binary_cross_entropy_with_logits(z / float(candidate), y).item())
        if loss < best_loss:
            best_loss = loss
            best_t = float(candidate)
    # Local refinement around best_t
    for candidate in np.linspace(max(0.2, best_t * 0.8), min(10.0, best_t * 1.25), 41):
        loss = float(F.binary_cross_entropy_with_logits(z / float(candidate), y).item())
        if loss < best_loss:
            best_loss = loss
            best_t = float(candidate)
    return round(best_t, 4)


def compute_metrics(
    logits: list[float] | np.ndarray,
    labels: list[int] | np.ndarray,
    *,
    temperature: float = 1.0,
) -> dict:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(z) == 0:
        return {"records": 0, "accuracy": None, "auroc": None, "brier": None, "nll": None}
    scaled = np.clip(z / float(temperature), -40.0, 40.0)
    probs = 1.0 / (1.0 + np.exp(-scaled))
    acc = float(((probs >= 0.5) == (y >= 0.5)).mean())
    brier = float(((probs - y) ** 2).mean())
    eps = 1e-12
    nll = float(-(y * np.log(np.clip(probs, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, eps, 1.0))).mean())
    return {
        "records": int(len(z)),
        "positive_rate": float(y.mean()),
        "accuracy": acc,
        "auroc": compute_auroc(probs, y.astype(np.int64)),
        "brier": brier,
        "nll": nll,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class NeuralProcessVerifier:
    """Drop-in GPU process verifier matching LearnedVerifier's interface for VGB."""

    def __init__(
        self,
        model: ProcessValueModel,
        tokenizer,
        *,
        dataset: str,
        temperature: float = 1.0,
        max_length: int = DEFAULT_MAX_LENGTH,
        score_batch_size: int = 64,
        device: str | torch.device = "cuda",
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.temperature = float(temperature)
        self.max_length = int(max_length)
        self.score_batch_size = int(score_batch_size)
        self.device = torch.device(device)
        self.num_calls = 0
        self.calls_by_id: dict[str, int] = {}
        self.num_model_nfe = 0
        self.num_rollouts = 0

    @torch.no_grad()
    def score_texts(self, texts: list[str], mask_fractions: list[float]) -> list[float]:
        if not texts:
            return []
        probs_out: list[float] = []
        for start in range(0, len(texts), self.score_batch_size):
            chunk_texts = texts[start:start + self.score_batch_size]
            chunk_masks = mask_fractions[start:start + self.score_batch_size]
            encoded = self.tokenizer(
                chunk_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            mask_tensor = torch.tensor(chunk_masks, dtype=torch.float32, device=self.device)
            logits = self.model(input_ids, attention_mask, mask_tensor)
            probs = torch.sigmoid(logits / self.temperature).clamp(1e-4, 1.0 - 1e-4)
            probs_out.extend(float(v) for v in probs.detach().cpu().tolist())
        return probs_out

    @torch.no_grad()
    def values(self, examples: list[dict], states: list[list[int]], harness) -> list[float]:
        if not states:
            return []
        unique_keys: dict[tuple[str, str, int], int] = {}
        unique_texts: list[str] = []
        unique_masks: list[float] = []
        indices: list[int] = []

        for example, state in zip(examples, states):
            self.num_calls += 1
            identifier = example.get("id")
            if identifier is not None:
                self.calls_by_id[identifier] = self.calls_by_id.get(identifier, 0) + 1
            visible = [int(token) for token in state if int(token) != harness.mask_id]
            mask_frac = 1.0 - len(visible) / max(1, len(state))
            text = harness.tokenizer.decode(visible, skip_special_tokens=True)
            key = (example["question"], text, int(round(mask_frac * 1000)))
            pos = unique_keys.get(key)
            if pos is None:
                pos = len(unique_texts)
                unique_keys[key] = pos
                unique_texts.append(format_verifier_input(self.dataset, example["question"], text, mask_frac))
                unique_masks.append(mask_frac)
            indices.append(pos)

        unique_scores = self.score_texts(unique_texts, unique_masks)
        return [unique_scores[idx] for idx in indices]


def _resolve_manifest_path(path: Path) -> Path:
    path = Path(path)
    if path.is_dir():
        return path / "manifest.json"
    return path


def load_any_verifier(
    path: str | Path,
    *,
    expected_dataset: str | None = None,
    tokenizer=None,
    model_revision: str | None = None,
    device: str = "cuda",
) -> tuple[object, str]:
    """Load either a legacy hashed-logistic JSON verifier or a neural process verifier."""
    manifest_path = _resolve_manifest_path(Path(path))
    raw = json.loads(manifest_path.read_text())
    kind = raw.get("kind")

    if kind == CONSTANT_VERIFIER_KIND:
        score = float(raw.get("score", ConstantVerifier.score))
        return ConstantVerifier(score=score), _file_sha256(manifest_path)

    if kind == "hashed_logistic_process_verifier_v1":
        checkpoint = load_logistic_verifier(manifest_path)
        provenance = checkpoint["data_provenance"]
        if tokenizer is not None and checkpoint["tokenizer_vocab_sha256"] != vocab_sha256(tokenizer):
            raise ValueError("Verifier tokenizer fingerprint does not match LLaDA tokenizer")
        if model_revision is not None and provenance.get("model_revision") != model_revision:
            raise ValueError("Verifier model revision does not match LLaDA revision")
        if provenance.get("split") != "train":
            raise ValueError("Verifier must be trained on a train split only")
        verifier_sha = _file_sha256(manifest_path)
        return LearnedVerifier(checkpoint), verifier_sha

    if kind == LOGISTIC_V2_KIND:
        checkpoint = load_logistic_v2_verifier(manifest_path)
        if expected_dataset is not None and checkpoint.get("dataset") != expected_dataset:
            raise ValueError(
                f"Logistic v2 verifier at {manifest_path} is for {checkpoint.get('dataset')}, "
                f"expected {expected_dataset}"
            )
        provenance = checkpoint.get("data_provenance", {})
        if provenance.get("split") != "train" or provenance.get("zero_test_overlap_verified") is not True:
            raise ValueError(f"Logistic v2 verifier at {manifest_path} lacks train-only zero-overlap provenance")
        if tokenizer is not None and checkpoint.get("tokenizer_vocab_sha256") != vocab_sha256(tokenizer):
            raise ValueError("Logistic v2 verifier tokenizer fingerprint does not match LLaDA tokenizer")
        if model_revision is not None and provenance.get("model_revision") != model_revision:
            raise ValueError("Logistic v2 verifier model revision does not match LLaDA revision")
        return LearnedVerifierV2(checkpoint), _file_sha256(manifest_path)

    if kind != NEURAL_VERIFIER_KIND:
        raise ValueError(f"Unsupported verifier kind at {manifest_path}: {kind}")

    if expected_dataset is not None and raw.get("dataset") != expected_dataset:
        raise ValueError(
            f"Neural verifier at {manifest_path} is for {raw.get('dataset')}, expected {expected_dataset}"
        )
    provenance = raw.get("data_provenance", {})
    if provenance.get("split") != "train" or provenance.get("zero_test_overlap_verified") is not True:
        raise ValueError(f"Neural verifier at {manifest_path} lacks train-only zero-overlap provenance")

    weights_path = manifest_path.parent / raw["weights_file"]
    if not weights_path.is_file():
        raise ValueError(f"Missing neural verifier weights at {weights_path}")
    actual_weights_sha = _file_sha256(weights_path)
    if actual_weights_sha != raw.get("weights_sha256"):
        raise ValueError(f"Corrupted neural verifier weights at {weights_path}")

    from transformers import AutoModel, AutoTokenizer

    backbone_id = raw["backbone"]
    backbone_rev = raw["backbone_revision"]
    q_tok = AutoTokenizer.from_pretrained(backbone_id, revision=backbone_rev)
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_tok.padding_side = "right"

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    backbone = AutoModel.from_pretrained(backbone_id, revision=backbone_rev, torch_dtype=dtype)
    model = ProcessValueModel(backbone, int(backbone.config.hidden_size))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(state["backbone"])
    model.value_head.load_state_dict(state["value_head"])
    model = model.to(device).eval()

    verifier = NeuralProcessVerifier(
        model,
        q_tok,
        dataset=raw["dataset"],
        temperature=float(raw.get("temperature", 1.0)),
        max_length=int(raw.get("max_length", DEFAULT_MAX_LENGTH)),
        device=device,
    )
    return verifier, _file_sha256(manifest_path)


def collect_train_rollouts(
    dataset: str,
    output_path: str | Path,
    *,
    question_start: int = 0,
    question_count: int = 96,
    seeds: tuple[int, ...] = (0, 1),
    batch_size: int = 16,
    save=None,
) -> dict:
    """Collect real on-policy LLaDA-8B-Base rollouts on strictly train-split questions."""
    from transformers import AutoModel, AutoTokenizer

    from .paper_feedback import _generate_arm
    from .paper_vgb import PaperHarness

    if not torch.cuda.is_available():
        raise RuntimeError("Rollout collection requires CUDA")
    if dataset not in ("gsm8k", "math"):
        raise ValueError(f"Unsupported rollout dataset: {dataset}")

    corpus, provenance = load_train_corpus(dataset)
    selected = corpus[question_start:question_start + question_count]
    if len(selected) != question_count:
        raise ValueError(f"Requested {question_count} train rows from {question_start}, got {len(selected)}")

    spec = BENCHMARKS[dataset]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple[str, int], dict] = {}
    if output_path.is_file():
        prior = json.loads(output_path.read_text())
        for row in prior.get("rollouts", []):
            existing[(row["id"], int(row["seed"]))] = row

    tokenizer = AutoTokenizer.from_pretrained(LLADA_MODEL, revision=LLADA_REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        LLADA_MODEL, revision=LLADA_REVISION, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    harness = PaperHarness(model, tokenizer)

    def _decode(tokens: list[int]) -> str:
        if tokenizer.eos_token_id in tokens:
            tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
        return tokenizer.decode(tokens, skip_special_tokens=True)

    def _flush() -> None:
        ordered = [existing[k] for k in sorted(existing)]
        payload = {
            "dataset": dataset,
            "model": LLADA_MODEL,
            "revision": LLADA_REVISION,
            "question_start": question_start,
            "question_count": question_count,
            "seeds": list(seeds),
            "provenance": provenance,
            "rollouts": ordered,
        }
        tmp = output_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
        tmp.replace(output_path)
        if save:
            save()

    for seed in seeds:
        todo = [row for row in selected if (row["id"], int(seed)) not in existing]
        filtered_todo = []
        for row in todo:
            prompt_len = len(tokenizer.encode(make_prompt(dataset, row["question"]), add_special_tokens=False))
            if prompt_len + spec.length <= model.config.max_sequence_length:
                filtered_todo.append(row)
        todo = filtered_todo
        for b_start in range(0, len(todo), batch_size):
            batch = todo[b_start:b_start + batch_size]
            batch_seed = int.from_bytes(
                hashlib.sha256(f"rollout:{dataset}:{seed}:{batch[0]['id']}".encode()).digest()[:4], "big"
            ) & 0x7FFFFFFF
            random.seed(batch_seed)
            np.random.seed(batch_seed)
            torch.manual_seed(batch_seed)
            torch.cuda.manual_seed(batch_seed)

            prompts = [make_prompt(dataset, row["question"]) for row in batch]
            inputs = tokenizer(prompts, padding_side="left", padding="longest", return_tensors="pt")
            data = dict(
                inputs,
                prompts=prompts,
                questions=[row["question"] for row in batch],
                ids=[row["id"] for row in batch],
            )
            started = time.perf_counter()
            states, stats = _generate_arm("Feedback-Base", harness, data, None, b_start, length=spec.length)
            elapsed = (time.perf_counter() - started) / len(batch)
            for row, tokens, stat in zip(batch, states, stats, strict=True):
                generation = _decode(tokens)
                parsed_ok, correct_ok = grade_answer(dataset, generation, row["answer"])
                existing[(row["id"], int(seed))] = {
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "seed": int(seed),
                    "generation": generation,
                    "token_ids": [int(t) for t in tokens],
                    "parsed": bool(parsed_ok),
                    "correct": bool(correct_ok),
                    "model_nfe": int(stat["model_nfe"]),
                    "seconds": elapsed,
                }
            _flush()
            correct_so_far = sum(1 for r in existing.values() if r["correct"])
            print(
                f"rollouts {dataset} seed={seed}: {len(existing)}/{len(selected) * len(seeds)} "
                f"(correct={correct_so_far})",
                flush=True,
            )

    _flush()
    total = len(existing)
    correct = sum(1 for r in existing.values() if r["correct"])
    return {
        "dataset": dataset,
        "output_path": str(output_path),
        "total_rollouts": total,
        "correct_rollouts": correct,
        "accuracy": correct / max(1, total),
    }


def _evaluate_records(
    model: ProcessValueModel,
    tokenizer,
    dataset: str,
    records: list[dict],
    *,
    batch_size: int = 64,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str = "cuda",
) -> tuple[list[float], list[int]]:
    model.eval()
    logits_out: list[float] = []
    labels_out: list[int] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            texts = [
                format_verifier_input(dataset, r["question"], r["partial_text"], r["mask_fraction"])
                for r in batch
            ]
            encoded = tokenizer(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            mask_tensor = torch.tensor(
                [float(r["mask_fraction"]) for r in batch], dtype=torch.float32, device=device
            )
            use_amp = str(device).startswith("cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(
                    encoded["input_ids"].to(device),
                    encoded["attention_mask"].to(device),
                    mask_tensor,
                )
            logits_out.extend(float(v) for v in logits.detach().float().cpu().tolist())
            labels_out.extend(int(r["label"]) for r in batch)
    return logits_out, labels_out


def _pairwise_rollout_accuracy(
    records: list[dict], logits: list[float]
) -> dict:
    """Among held-out questions with both correct and incorrect rollouts, measure ranking accuracy."""
    by_q: dict[str, dict[int, list[float]]] = {}
    for rec, logit in zip(records, logits):
        if rec.get("source") != "llada_rollout":
            continue
        bucket = by_q.setdefault(rec["id"], {0: [], 1: []})
        bucket[int(rec["label"])].append(float(logit))
    wins = 0.0
    pairs = 0
    for q_scores in by_q.values():
        if not q_scores[0] or not q_scores[1]:
            continue
        for pos in q_scores[1]:
            for neg in q_scores[0]:
                pairs += 1
                if pos > neg:
                    wins += 1.0
                elif pos == neg:
                    wins += 0.5
    return {"pairs": pairs, "accuracy": (wins / pairs) if pairs else None}


def train_neural_verifier(
    dataset: str,
    output_dir: str | Path,
    *,
    rollout_paths: list[str | Path] = (),
    max_questions: int = 2500,
    epochs: int = 2,
    lr: float = 2e-5,
    batch_size: int = 32,
    grad_accum: int = 2,
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = 42,
    save=None,
) -> dict:
    """Train and calibrate a task-specific Qwen2.5-0.5B process verifier on GPU."""
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("Neural verifier training requires CUDA")
    if dataset not in ("gsm8k", "math"):
        raise ValueError(f"Unsupported dataset: {dataset}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    corpus, provenance = load_train_corpus(dataset)
    llada_tok = AutoTokenizer.from_pretrained(LLADA_MODEL, revision=LLADA_REVISION, trust_remote_code=True)

    rollouts: list[dict] = []
    seen_rollout_keys: set[tuple[str, int]] = set()
    for rpath in rollout_paths:
        payload = json.loads(Path(rpath).read_text())
        if payload.get("dataset") != dataset:
            raise ValueError(f"Rollout file {rpath} is for {payload.get('dataset')}, expected {dataset}")
        for row in payload.get("rollouts", []):
            key = (row["id"], int(row["seed"]))
            if key not in seen_rollout_keys:
                seen_rollout_keys.add(key)
                rollouts.append(row)

    train_records, val_records, data_stats = build_process_records(
        dataset, corpus, llada_tok, rollouts=rollouts, max_questions=max_questions, seed=seed
    )
    print(f"Prepared {dataset} verifier data: {json.dumps(data_stats)}", flush=True)

    q_tok = AutoTokenizer.from_pretrained(VERIFIER_BACKBONE, revision=VERIFIER_BACKBONE_REVISION)
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token
    q_tok.padding_side = "right"

    backbone = AutoModel.from_pretrained(
        VERIFIER_BACKBONE, revision=VERIFIER_BACKBONE_REVISION, torch_dtype=torch.float32
    )
    backbone.gradient_checkpointing_enable()
    model = ProcessValueModel(backbone, int(backbone.config.hidden_size)).to("cuda")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr, "weight_decay": 0.01},
            {"params": model.value_head.parameters(), "lr": lr * 5.0, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = math.ceil(len(train_records) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )

    started = time.perf_counter()
    rng = random.Random(seed)
    best_val_nll = float("inf")
    best_state = None
    best_epoch = 1
    best_val_logits = None
    best_val_labels = None

    for epoch in range(epochs):
        model.train()
        order = list(range(len(train_records)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0
        opt_step = 0

        for start in range(0, len(order), batch_size):
            batch = [train_records[i] for i in order[start:start + batch_size]]
            texts = [
                format_verifier_input(dataset, r["question"], r["partial_text"], r["mask_fraction"])
                for r in batch
            ]
            encoded = q_tok(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            labels = torch.tensor([float(r["label"]) for r in batch], dtype=torch.float32, device="cuda")
            mask_fracs = torch.tensor(
                [float(r["mask_fraction"]) for r in batch], dtype=torch.float32, device="cuda"
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    encoded["input_ids"].to("cuda"),
                    encoded["attention_mask"].to("cuda"),
                    mask_fracs,
                )
                loss = F.binary_cross_entropy_with_logits(logits.float(), labels)
            (loss / grad_accum).backward()
            running_loss += float(loss.item())
            micro_count += 1

            is_last = start + batch_size >= len(order)
            if micro_count % grad_accum == 0 or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0 or is_last:
                    print(
                        f"{dataset} epoch {epoch + 1}/{epochs} step {opt_step}/{steps_per_epoch} "
                        f"loss={running_loss / micro_count:.4f}",
                        flush=True,
                    )

        val_logits, val_labels = _evaluate_records(
            model, q_tok, dataset, val_records, max_length=max_length
        )
        t_ep = calibrate_temperature(val_logits, val_labels)
        val_m = compute_metrics(val_logits, val_labels, temperature=t_ep)
        print(f"{dataset} epoch {epoch + 1} val (T={t_ep}): {json.dumps(val_m)}", flush=True)
        if val_m["nll"] is not None and val_m["nll"] < best_val_nll:
            best_val_nll = float(val_m["nll"])
            best_epoch = epoch + 1
            best_val_logits = val_logits
            best_val_labels = val_labels
            best_state = {
                "backbone": {
                    k: v.detach().to(dtype=torch.bfloat16, device="cpu")
                    for k, v in model.backbone.state_dict().items()
                },
                "value_head": {
                    k: v.detach().to(dtype=torch.float32, device="cpu")
                    for k, v in model.value_head.state_dict().items()
                },
            }

    train_seconds = time.perf_counter() - started
    val_logits = best_val_logits
    val_labels = best_val_labels
    temperature = calibrate_temperature(val_logits, val_labels)
    val_raw = compute_metrics(val_logits, val_labels, temperature=1.0)
    val_cal = compute_metrics(val_logits, val_labels, temperature=temperature)

    val_rollout_idx = [i for i, r in enumerate(val_records) if r["source"] == "llada_rollout"]
    val_rollout_metrics = compute_metrics(
        [val_logits[i] for i in val_rollout_idx],
        [val_labels[i] for i in val_rollout_idx],
        temperature=temperature,
    )
    val_rollout_metrics["pairwise"] = _pairwise_rollout_accuracy(val_records, val_logits)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_file = "weights.pt"
    weights_path = output_dir / weights_file
    tmp_weights = weights_path.with_suffix(".tmp")
    torch.save(best_state, tmp_weights)
    tmp_weights.replace(weights_path)
    weights_sha = _file_sha256(weights_path)

    manifest = {
        "kind": NEURAL_VERIFIER_KIND,
        "dataset": dataset,
        "backbone": VERIFIER_BACKBONE,
        "backbone_revision": VERIFIER_BACKBONE_REVISION,
        "weights_file": weights_file,
        "weights_sha256": weights_sha,
        "temperature": temperature,
        "best_epoch": best_epoch,
        "max_length": max_length,
        "llada_model": LLADA_MODEL,
        "llada_revision": LLADA_REVISION,
        "llada_tokenizer_vocab_sha256": vocab_sha256(llada_tok),
        "hyperparameters": {
            "max_questions": max_questions,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "seed": seed,
        },
        "data_provenance": {
            **provenance,
            "model_revision": LLADA_REVISION,
            "on_policy_llada_rollouts": bool(rollouts),
            "process_corruptions": True,
        },
        "data_stats": data_stats,
        "validation_uncalibrated": val_raw,
        "validation": val_cal,
        "validation_llada_rollouts": val_rollout_metrics,
        "train_seconds": round(train_seconds, 2),
    }
    manifest_path = output_dir / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp_manifest.replace(manifest_path)
    if save:
        save()
    manifest_sha = _file_sha256(manifest_path)
    return {
        "dataset": dataset,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "weights_sha256": weights_sha,
        "temperature": temperature,
        "validation": val_cal,
        "validation_llada_rollouts": val_rollout_metrics,
        "train_seconds": round(train_seconds, 2),
    }


def train_logistic_v2_verifier(
    dataset: str,
    output_path: str | Path,
    *,
    rollout_paths: list[str | Path] = (),
    max_questions: int = 3500,
    epochs: int = 10,
    lr: float = 0.08,
    l2: float = 1e-4,
    seed: int = 42,
    save=None,
) -> dict:
    """Train a zero-GPU, format-aligned per-task Logistic Regression v2 verifier on CPU."""
    from transformers import AutoTokenizer

    if dataset not in ("gsm8k", "math"):
        raise ValueError(f"Unsupported dataset: {dataset}")

    started = time.perf_counter()
    corpus, provenance = load_train_corpus(dataset)
    llada_tok = AutoTokenizer.from_pretrained(LLADA_MODEL, revision=LLADA_REVISION, trust_remote_code=True)

    rollouts: list[dict] = []
    seen_keys: set[tuple[str, int]] = set()
    for rpath in rollout_paths:
        payload = json.loads(Path(rpath).read_text())
        if payload.get("dataset") != dataset:
            raise ValueError(f"Rollout file {rpath} is for {payload.get('dataset')}, expected {dataset}")
        for row in payload.get("rollouts", []):
            key = (row["id"], int(row["seed"]))
            if key not in seen_keys:
                seen_keys.add(key)
                rollouts.append(row)

    train_records, val_records, data_stats = build_process_records(
        dataset, corpus, llada_tok, rollouts=rollouts, max_questions=max_questions, seed=seed
    )
    checkpoint = train_logistic_v2_weights(
        dataset, train_records, val_records, epochs=epochs, lr=lr, l2=l2, seed=seed
    )
    checkpoint["tokenizer_vocab_sha256"] = vocab_sha256(llada_tok)
    checkpoint["data_provenance"] = {
        **provenance,
        "model_revision": LLADA_REVISION,
        "prompt_format": "llada_base_two_shot_boxed_v2",
        "on_policy_llada_rollouts": bool(rollouts),
        "process_corruptions": True,
    }
    checkpoint["data_stats"] = data_stats
    checkpoint["train_seconds"] = round(time.perf_counter() - started, 2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(checkpoint) + "\n")
    tmp.replace(output_path)
    if save:
        save()
    sha = _file_sha256(output_path)
    return {
        "dataset": dataset,
        "output_path": str(output_path),
        "sha256": sha,
        "temperature": checkpoint["temperature"],
        "best_epoch": checkpoint["best_epoch"],
        "data_stats": data_stats,
        "validation": checkpoint["validation"],
        "validation_llada_rollouts": checkpoint["validation_llada_rollouts"],
        "train_seconds": checkpoint["train_seconds"],
    }
