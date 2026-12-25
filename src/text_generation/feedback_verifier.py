"""A train-split-only, answer-blind process-value proxy for GSM8K.

This intentionally small classifier is an experimental verifier, not an RLHF
reward model. Its training data and held-out accuracy must accompany results.
"""

import hashlib
import json
import math
import random
import re
from pathlib import Path


DIM = 4096
WORD = re.compile(r"[a-z]+|[-+]?\d+(?:\.\d+)?", re.I)
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
BOXED = re.compile(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}")


def vocab_sha256(tokenizer):
    digest = hashlib.sha256()
    for token, index in sorted(tokenizer.get_vocab().items()):
        digest.update(token.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(index).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _index(feature):
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big") % DIM


def features(question, partial_text, mask_fraction):
    """Sparse lexical and coverage features; no reference answer is accepted."""
    tokens = WORD.findall(partial_text.lower())
    feats = {_index("bias"): 1.0, _index("coverage"): 1.0 - float(mask_fraction)}
    for token in tokens[-128:]:
        key = _index("out:" + token)
        feats[key] = min(4.0, feats.get(key, 0.0) + 0.25)
    for left, right in zip(tokens, tokens[1:]):
        key = _index("pair:" + left + ":" + right)
        feats[key] = min(2.0, feats.get(key, 0.0) + 0.2)
    for token in set(WORD.findall(question.lower())):
        key = _index("question:" + token)
        feats[key] = min(1.0, feats.get(key, 0.0) + 0.1)
    feats[_index("has_final_answer")] = float("final answer" in partial_text.lower())
    feats[_index("has_number")] = float(any(char.isdigit() for char in partial_text))
    feats[_index("has_boxed_answer")] = float("\\boxed{" in partial_text)
    boxed = BOXED.search(partial_text)
    if boxed:
        prefix_numbers = NUMBER.findall(partial_text[:boxed.start()])
        feats[_index("boxed_matches_recent_number")] = float(
            bool(prefix_numbers) and prefix_numbers[-1].replace(",", "") == boxed.group(1).replace(",", "")
        )
    return feats


def _sigmoid(value):
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def predict(weights, question, partial_text, mask_fraction):
    return _sigmoid(sum(weights[index] * value for index, value in features(question, partial_text, mask_fraction).items()))


def train(records, *, epochs=12, lr=0.05, seed=42):
    rows = list(records)
    if not rows:
        raise ValueError("No training records")
    for row in rows:
        if not str(row.get("id", "")).startswith("gsm8k-train-"):
            raise ValueError("Verifier training accepts GSM8K train IDs only")
        if row.get("label") not in (0, 1, 0.0, 1.0):
            raise ValueError("Each record needs a binary label")
        if "answer" in row or "target_answer" in row:
            raise ValueError("Training records must not carry reference answers")
    weights = [0.0] * DIM
    rng = random.Random(seed)
    for _ in range(int(epochs)):
        rng.shuffle(rows)
        for row in rows:
            x = features(row["question"], row["partial_text"], row["mask_fraction"])
            error = predict(weights, row["question"], row["partial_text"], row["mask_fraction"]) - float(row["label"])
            for index, value in x.items():
                weights[index] -= float(lr) * error * value
    return {"kind": "hashed_logistic_process_verifier_v1", "dim": DIM,
            "weights": weights, "train_split": "train", "train_records": len(rows),
            "positive_records": sum(int(row["label"]) for row in rows),
            "epochs": int(epochs), "seed": int(seed)}


def load(path):
    checkpoint = json.loads(Path(path).read_text())
    if (checkpoint.get("kind") != "hashed_logistic_process_verifier_v1"
            or checkpoint.get("dim") != DIM or checkpoint.get("train_split") != "train"
            or len(checkpoint.get("weights", [])) != DIM):
        raise ValueError("Invalid or non-train-split process verifier checkpoint")
    return checkpoint


class LearnedVerifier:
    def __init__(self, checkpoint):
        if checkpoint.get("train_split") != "train" or len(checkpoint.get("weights", [])) != DIM:
            raise ValueError("Expected a train-split verifier")
        self.weights = checkpoint["weights"]
        self.num_calls = 0
        self.calls_by_id = {}
        self.num_model_nfe = 0
        self.num_rollouts = 0

    def values(self, examples, states, harness):
        out = []
        for example, state in zip(examples, states):
            self.num_calls += 1
            identifier = example.get("id")
            if identifier is not None:
                self.calls_by_id[identifier] = self.calls_by_id.get(identifier, 0) + 1
            visible = [int(token) for token in state if int(token) != harness.mask_id]
            text = harness.tokenizer.decode(visible, skip_special_tokens=True)
            out.append(max(1e-4, predict(self.weights, example["question"], text,
                                         1.0 - len(visible) / max(1, len(state)))))
        return out


CONSTANT_VERIFIER_KIND = "constant_verifier_v1"


class ConstantVerifier:
    """Return one value for every candidate without inspecting its content."""

    score = 0.5

    def __init__(self, score: float | None = None):
        if score is not None:
            score = float(score)
            if not math.isfinite(score) or not 0.0 < score <= 1.0:
                raise ValueError(f"ConstantVerifier score must be in (0, 1], got {score}")
            self.score = score
        self.num_calls = 0
        self.calls_by_id = {}
        self.num_model_nfe = 0
        self.num_rollouts = 0

    def values(self, examples, states, harness):
        del harness
        for example in examples:
            identifier = example.get("id")
            if identifier is not None:
                self.calls_by_id[identifier] = self.calls_by_id.get(identifier, 0) + 1
        self.num_calls += len(states)
        return [self.score] * len(states)


# --- Upgraded per-task Logistic Regression v2 (format-aligned, LaTeX & arithmetic aware) ---

DIM_V2 = 16384
LOGISTIC_V2_KIND = "hashed_logistic_process_verifier_v2"
_MATH_TOKEN = re.compile(r"\\[a-zA-Z]+|[a-zA-Z]+|[-+]?\d+(?:\.\d+)?|[+\-*/=^(){}]")
_SIMPLE_EQ = re.compile(
    r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)\s*(\+|-|\*|/|\\times|\\cdot|\\div)\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_.])"
)
_BOX_OPEN = re.compile(r"\\boxed\s*\{")


def _index_v2(feature, dim=DIM_V2):
    return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big") % dim


def _extract_boxed_nested(text):
    for match in reversed(list(_BOX_OPEN.finditer(text))):
        depth = 1
        escaped = False
        for pos in range(match.end(), len(text)):
            ch = text[pos]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in "{}":
                depth += 1 if ch == "{" else -1
                if depth == 0:
                    return text[match.end():pos].strip(), match.start()
        return None, match.start()
    return None, None


def _check_simple_equations(text):
    valid = 0
    invalid = 0
    for a_s, op, b_s, c_s in _SIMPLE_EQ.findall(text):
        try:
            a, b, c = float(a_s), float(b_s), float(c_s)
        except ValueError:
            continue
        if op == "+":
            lhs = a + b
        elif op == "-":
            lhs = a - b
        elif op in ("*", r"\times", r"\cdot"):
            lhs = a * b
        elif op in ("/", r"\div"):
            if abs(b) < 1e-12:
                invalid += 1
                continue
            lhs = a / b
        else:
            continue
        if abs(lhs - c) <= 1e-4 * max(1.0, abs(c)):
            valid += 1
        else:
            invalid += 1
    return valid, invalid


def features_v2(dataset, question, partial_text, mask_fraction, *, dim=DIM_V2):
    """Answer-blind math, LaTeX, equation-consistency, and loop features for LLaDA-8B-Base."""
    full_text = str(partial_text)
    lower_full = full_text.lower()
    has_next_problem = "\nproblem:" in lower_full
    primary = full_text.split("\nProblem:", 1)[0]
    lower_primary = primary.lower()
    tokens = _MATH_TOKEN.findall(lower_primary)
    q_tokens = _MATH_TOKEN.findall(str(question).lower())

    coverage = max(0.0, min(1.0, 1.0 - float(mask_fraction)))
    stage = (
        "final" if coverage >= 0.95
        else "late" if coverage >= 0.65
        else "mid" if coverage >= 0.3
        else "early"
    )
    feats = {
        _index_v2("bias", dim): 1.0,
        _index_v2(f"task:{dataset}", dim): 1.0,
        _index_v2("coverage", dim): coverage,
        _index_v2(f"stage:{stage}", dim): 1.0,
        _index_v2("len_norm", dim): min(1.0, len(primary) / 1000.0),
    }

    # Lexical & LaTeX unigrams and bigrams
    for tok in tokens[-160:]:
        key = _index_v2("u:" + tok, dim)
        feats[key] = min(3.0, feats.get(key, 0.0) + 0.25)
    bigrams = list(zip(tokens[-120:], tokens[-119:]))
    for left, right in bigrams:
        key = _index_v2("b:" + left + ":" + right, dim)
        feats[key] = min(2.0, feats.get(key, 0.0) + 0.2)

    # Question-solution relevance (words & numbers)
    q_words = {t for t in q_tokens if len(t) >= 3 and t.isalpha()}
    s_words = {t for t in tokens if len(t) >= 3 and t.isalpha()}
    q_nums = {t for t in q_tokens if any(c.isdigit() for c in t)}
    s_nums = {t for t in tokens if any(c.isdigit() for c in t)}
    word_ov = (len(q_words & s_words) / len(q_words)) if q_words else 0.0
    num_ov = (len(q_nums & s_nums) / len(q_nums)) if q_nums else 0.0
    feats[_index_v2("q_word_overlap", dim)] = word_ov
    feats[_index_v2("q_num_overlap", dim)] = num_ov
    feats[_index_v2(f"q_num_overlap:{stage}", dim)] = num_ov

    # Repetition / loop detection (targets LLaDA repetition loops)
    if len(bigrams) >= 6:
        unique_ratio = len(set(bigrams)) / len(bigrams)
        rep_score = 1.0 - unique_ratio
        feats[_index_v2("unique_bigram_ratio", dim)] = unique_ratio
        feats[_index_v2("repetition_penalty", dim)] = rep_score
        feats[_index_v2(f"rep_high:{stage}", dim)] = float(rep_score > 0.35)

    # Boxed final answer extraction (supports nested LaTeX & numeric answers)
    boxed_val, boxed_start = _extract_boxed_nested(primary)
    has_boxed_valid = bool(boxed_val)
    has_boxed_broken = boxed_start is not None and not has_boxed_valid
    has_spurious_problem = has_next_problem and not has_boxed_valid
    feats[_index_v2("has_final_answer", dim)] = float("final answer" in lower_primary)
    feats[_index_v2("has_boxed_valid", dim)] = float(has_boxed_valid)
    feats[_index_v2(f"has_boxed_valid:{stage}", dim)] = float(has_boxed_valid)
    feats[_index_v2("has_boxed_broken", dim)] = float(has_boxed_broken)
    feats[_index_v2("has_spurious_problem", dim)] = float(has_spurious_problem)
    feats[_index_v2(f"has_spurious_problem:{stage}", dim)] = float(has_spurious_problem)
    if has_boxed_valid:
        feats[_index_v2("boxed_symbolic", dim)] = float(
            any(sym in boxed_val for sym in ("\\frac", "\\sqrt", "\\pi", "/", "^"))
        )
        prefix_nums = [n.replace(",", "") for n in NUMBER.findall(primary[:boxed_start])]
        boxed_clean = boxed_val.strip("$").replace(",", "").strip()
        if NUMBER.fullmatch(boxed_clean):
            recent = prefix_nums[-2:]
            feats[_index_v2("boxed_matches_recent_num", dim)] = float(boxed_clean in recent)
            feats[_index_v2("boxed_mismatch_recent_num", dim)] = float(bool(recent) and boxed_clean not in recent)

    # Inline arithmetic equation verification (no reference answer used)
    eq_valid, eq_invalid = _check_simple_equations(primary)
    if eq_valid or eq_invalid:
        total_eq = eq_valid + eq_invalid
        feats[_index_v2("eq_valid_ratio", dim)] = eq_valid / total_eq
        feats[_index_v2("has_eq_valid", dim)] = float(eq_valid > 0)
        feats[_index_v2("has_eq_invalid", dim)] = float(eq_invalid > 0)
        feats[_index_v2(f"has_eq_invalid:{stage}", dim)] = float(eq_invalid > 0)
        feats[_index_v2("eq_invalid_capped", dim)] = min(1.0, eq_invalid / 3.0)

    return feats


def predict_logit_v2(weights, dataset, question, partial_text, mask_fraction, *, dim=DIM_V2):
    feats = features_v2(dataset, question, partial_text, mask_fraction, dim=dim)
    return sum(weights[idx] * val for idx, val in feats.items())


def predict_v2(weights, dataset, question, partial_text, mask_fraction, *, temperature=1.0, dim=DIM_V2):
    logit = predict_logit_v2(weights, dataset, question, partial_text, mask_fraction, dim=dim)
    scaled = max(-40.0, min(40.0, logit / float(temperature)))
    return _sigmoid(scaled)


def train_v2(
    dataset,
    train_records,
    val_records,
    *,
    epochs=10,
    lr=0.08,
    l2=1e-4,
    dim=DIM_V2,
    seed=42,
):
    """Train L2-regularized hashed logistic regression v2 with best-epoch & temperature calibration."""
    from .neural_verifier import calibrate_temperature, compute_metrics, _pairwise_rollout_accuracy

    if not train_records:
        raise ValueError("No training records for logistic v2")
    for row in train_records:
        if row.get("label") not in (0, 1, 0.0, 1.0):
            raise ValueError("Each record needs a binary label")
        if "answer" in row or "target_answer" in row:
            raise ValueError("Training records must not carry reference answers")

    # Pre-extract sparse features once for fast multi-epoch optimization
    train_feats = [
        (features_v2(dataset, r["question"], r["partial_text"], r["mask_fraction"], dim=dim),
         float(r["label"]),
         2.0 if r.get("source") == "llada_rollout" else 1.0)
        for r in train_records
    ]
    val_feats = [
        (features_v2(dataset, r["question"], r["partial_text"], r["mask_fraction"], dim=dim),
         int(r["label"]))
        for r in val_records
    ]

    weights = [0.0] * dim
    rng = random.Random(seed)
    order = list(range(len(train_feats)))
    best_nll = float("inf")
    best_weights = list(weights)
    best_epoch = 1
    best_val_logits = None

    for epoch in range(int(epochs)):
        rng.shuffle(order)
        step_lr = float(lr) * (0.5 * (1.0 + math.cos(math.pi * epoch / max(1, int(epochs)))))
        step_lr = max(step_lr, float(lr) * 0.05)
        for idx in order:
            x, y, sample_w = train_feats[idx]
            z = sum(weights[k] * v for k, v in x.items())
            p = _sigmoid(max(-40.0, min(40.0, z)))
            err = (p - y) * sample_w
            for k, v in x.items():
                weights[k] -= step_lr * (err * v + float(l2) * weights[k])

        val_logits = [sum(weights[k] * v for k, v in x.items()) for x, _ in val_feats]
        val_labels = [y for _, y in val_feats]
        t_ep = calibrate_temperature(val_logits, val_labels) if val_labels else 1.0
        m_ep = compute_metrics(val_logits, val_labels, temperature=t_ep) if val_labels else {"nll": 0.0}
        if m_ep["nll"] is not None and m_ep["nll"] < best_nll:
            best_nll = float(m_ep["nll"])
            best_weights = list(weights)
            best_epoch = epoch + 1
            best_val_logits = val_logits

    val_labels = [y for _, y in val_feats]
    if best_val_logits is None:
        best_val_logits = [sum(best_weights[k] * v for k, v in x.items()) for x, _ in val_feats]
    temperature = calibrate_temperature(best_val_logits, val_labels) if val_labels else 1.0
    val_metrics = compute_metrics(best_val_logits, val_labels, temperature=temperature)
    rollout_idx = [i for i, r in enumerate(val_records) if r.get("source") == "llada_rollout"]
    val_rollout = compute_metrics(
        [best_val_logits[i] for i in rollout_idx],
        [val_labels[i] for i in rollout_idx],
        temperature=temperature,
    )
    val_rollout["pairwise"] = _pairwise_rollout_accuracy(val_records, best_val_logits)

    return {
        "kind": LOGISTIC_V2_KIND,
        "dataset": dataset,
        "dim": dim,
        "weights": best_weights,
        "temperature": temperature,
        "best_epoch": best_epoch,
        "train_split": "train",
        "train_records": len(train_records),
        "positive_records": sum(int(r["label"]) for r in train_records),
        "epochs": int(epochs),
        "lr": float(lr),
        "l2": float(l2),
        "seed": int(seed),
        "validation": val_metrics,
        "validation_llada_rollouts": val_rollout,
    }


def load_v2(path):
    checkpoint = json.loads(Path(path).read_text())
    dim = checkpoint.get("dim", DIM_V2)
    if (checkpoint.get("kind") != LOGISTIC_V2_KIND
            or checkpoint.get("train_split") != "train"
            or len(checkpoint.get("weights", [])) != dim):
        raise ValueError("Invalid or non-train-split logistic v2 verifier checkpoint")
    return checkpoint


class LearnedVerifierV2:
    """Zero-overhead upgraded per-task logistic regression verifier for VGB."""

    def __init__(self, checkpoint):
        dim = int(checkpoint.get("dim", DIM_V2))
        if checkpoint.get("kind") != LOGISTIC_V2_KIND or len(checkpoint.get("weights", [])) != dim:
            raise ValueError("Expected a hashed_logistic_process_verifier_v2 checkpoint")
        self.dataset = checkpoint["dataset"]
        self.weights = checkpoint["weights"]
        self.dim = dim
        self.temperature = float(checkpoint.get("temperature", 1.0))
        self.num_calls = 0
        self.calls_by_id = {}
        self.num_model_nfe = 0
        self.num_rollouts = 0

    def values(self, examples, states, harness):
        out = []
        for example, state in zip(examples, states):
            self.num_calls += 1
            identifier = example.get("id")
            if identifier is not None:
                self.calls_by_id[identifier] = self.calls_by_id.get(identifier, 0) + 1
            visible = [int(token) for token in state if int(token) != harness.mask_id]
            text = harness.tokenizer.decode(visible, skip_special_tokens=True)
            mask_frac = 1.0 - len(visible) / max(1, len(state))
            prob = predict_v2(
                self.weights, self.dataset, example["question"], text, mask_frac,
                temperature=self.temperature, dim=self.dim,
            )
            out.append(max(1e-4, min(1.0 - 1e-4, prob)))
        return out
