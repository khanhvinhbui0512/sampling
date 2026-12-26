import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.text_generation.neural_verifier import (
    NEURAL_VERIFIER_KIND,
    NeuralProcessVerifier,
    ProcessValueModel,
    build_process_records,
    calibrate_temperature,
    compute_auroc,
    compute_metrics,
    corrupt_visible_text,
    filter_test_overlap,
    load_any_verifier,
    perturb_answer,
)


class _CharTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [max(1, min(127, ord(ch))) for ch in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens if not skip_special_tokens or t != 0)

    def __call__(self, texts, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        del padding, truncation
        encoded = [self.encode(t)[:max_length] or [1] for t in texts]
        width = max(len(seq) for seq in encoded)
        ids = torch.zeros((len(encoded), width), dtype=torch.long)
        mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for i, seq in enumerate(encoded):
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, :len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _TinyBackbone(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.emb = nn.Embedding(128, hidden_size)
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_filter_test_overlap_removes_normalized_duplicates():
    train = [
        {"id": "t0", "question": "Find   x + 1 = 3."},
        {"id": "t1", "question": "Compute 2 + 2."},
    ]
    kept, dropped = filter_test_overlap(train, {"find x + 1 = 3."})
    assert dropped == 1
    assert [row["id"] for row in kept] == ["t1"]


def test_corrupt_visible_text_always_changes_text_for_both_tasks():
    rng = random.Random(7)
    for kind in ("wrong_final", "number", "operator", "loop_or_problem", "wrong_topic"):
        out_g, used_g = corrupt_visible_text(
            "gsm8k", "We have 14 + 28 = 42.\nFinal answer: \\boxed{42}", "42",
            "Other reasoning 99.", rng, corruption_kind=kind,
        )
        assert out_g != "We have 14 + 28 = 42.\nFinal answer: \\boxed{42}"
        assert used_g
        out_m, used_m = corrupt_visible_text(
            "math", r"Since \frac{3}{4} + \frac{1}{4} = 1.\nFinal answer: \boxed{\frac{3}{4}}",
            r"\frac{3}{4}", "Unrelated geometry proof.", rng, corruption_kind=kind,
        )
        assert out_m != r"Since \frac{3}{4} + \frac{1}{4} = 1.\nFinal answer: \boxed{\frac{3}{4}}"
        assert used_m
    assert perturb_answer("math", r"\frac{3}{4}", rng) != r"\frac{3}{4}"


def test_build_process_records_disjoint_val_and_rollouts():
    tok = _CharTokenizer()
    train_rows = [
        {"id": f"math-train-{i}", "question": f"Solve x + {i} = {2 * i}.",
         "reasoning": f"Subtracting {i} from both sides gives x = {i}.", "answer": str(i)}
        for i in range(30)
    ]
    rollouts = [
        {"id": f"math-train-{i}", "question": train_rows[i]["question"], "answer": str(i),
         "seed": seed, "generation": f"x = {i if seed == 0 else i + 1}\nFinal answer: \\boxed{{{i if seed == 0 else i + 1}}}",
         "correct": seed == 0}
        for i in range(10) for seed in (0, 1)
    ]
    train_recs, val_recs, stats = build_process_records(
        "math", train_rows, tok, rollouts=rollouts, max_questions=30,
        states_per_gold=3, states_per_rollout=4, seed=42,
    )
    train_qids = {r["id"] for r in train_recs}
    val_qids = {r["id"] for r in val_recs}
    assert train_qids and val_qids
    assert train_qids.isdisjoint(val_qids)
    assert stats["rollout_count"] == 20
    assert stats["val_rollout_records"] > 0
    # Synthetic gold vs corrupted pairs on the same question never have identical visible text
    pos_texts = {(r["id"], r["partial_text"]) for r in train_recs if r["source"] == "gold_process"}
    neg_texts = {(r["id"], r["partial_text"]) for r in train_recs if r["source"].startswith("corrupt_")}
    assert pos_texts.isdisjoint(neg_texts)


def test_calibration_metrics_and_neural_verifier_dedup():
    logits = [-4.0, -2.0, -1.0, 1.0, 2.0, 4.0]
    labels = [0, 0, 0, 1, 1, 1]
    assert compute_auroc(logits, labels) == 1.0
    overconfident_logits = [-10.0, -8.0, 6.0, -6.0, 8.0, 10.0]
    temp = calibrate_temperature(overconfident_logits, labels)
    assert temp > 1.0
    metrics = compute_metrics(logits, labels, temperature=1.0)
    assert metrics["accuracy"] == 1.0 and metrics["auroc"] == 1.0

    tok = _CharTokenizer()
    model = ProcessValueModel(_TinyBackbone(16), 16)
    verifier = NeuralProcessVerifier(model, tok, dataset="math", temperature=1.5, device="cpu")
    harness = SimpleNamespace(mask_id=999, tokenizer=tok)
    examples = [
        {"id": "math-0", "question": "q0"},
        {"id": "math-0", "question": "q0"},
        {"id": "math-1", "question": "q1"},
    ]
    states = [[65, 66, 999, 999], [65, 66, 999, 999], [67, 68, 999, 999]]
    scores = verifier.values(examples, states, harness)
    assert len(scores) == 3
    assert scores[0] == scores[1]
    assert all(1e-4 <= s <= 1.0 - 1e-4 for s in scores)
    assert verifier.num_calls == 3
    assert verifier.calls_by_id == {"math-0": 2, "math-1": 1}


def test_load_any_verifier_rejects_tampered_weights_and_wrong_dataset(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"fake-weights")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "kind": NEURAL_VERIFIER_KIND,
        "dataset": "gsm8k",
        "backbone": "Qwen/Qwen2.5-0.5B",
        "backbone_revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
        "weights_file": "weights.pt",
        "weights_sha256": "0" * 64,
        "data_provenance": {"split": "train", "zero_test_overlap_verified": True},
    }))
    with pytest.raises(ValueError, match="expected math"):
        load_any_verifier(manifest, expected_dataset="math", device="cpu")
    with pytest.raises(ValueError, match="Corrupted neural verifier weights"):
        load_any_verifier(manifest, expected_dataset="gsm8k", device="cpu")


def test_dispatch_parse_verifier_paths():
    import sys
    modal_dir = Path(__file__).resolve().parents[1] / "modal"
    sys.path.insert(0, str(modal_dir))
    spec = importlib.util.spec_from_file_location("dispatch_math_base", modal_dir / "dispatch_math_base.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_verifier_paths(["outputs/v.json"], {"gsm8k": 8}) == "outputs/v.json"
    assert mod.parse_verifier_paths(
        ["gsm8k=outputs/g/manifest.json", "math=outputs/m/manifest.json"],
        {"gsm8k": 8, "math": 8},
    ) == {"gsm8k": "outputs/g/manifest.json", "math": "outputs/m/manifest.json"}
    with pytest.raises(ValueError):
        mod.parse_verifier_paths(["gsm8k=/abs/path.json"], {"gsm8k": 8})


def test_logistic_v2_features_training_and_loading(tmp_path):
    from src.text_generation.feedback_verifier import (
        DIM_V2,
        LOGISTIC_V2_KIND,
        LearnedVerifierV2,
        _check_simple_equations,
        _extract_boxed_nested,
        features_v2,
        train_v2,
    )

    assert _check_simple_equations("14 + 28 = 42 and 2 * 14 = 28") == (2, 0)
    assert _check_simple_equations("14 + 28 = 41 and 10 - 3 = 7") == (1, 1)
    assert _extract_boxed_nested(r"Final answer: \boxed{\frac{3\sqrt{3}}{4}}")[0] == r"\frac{3\sqrt{3}}{4}"

    f_good = features_v2("math", "Simplify \\sqrt{12}/2.", "2 + 2 = 4.\nFinal answer: \\boxed{\\frac{1}{2}}", 0.0)
    f_bad = features_v2("math", "Simplify \\sqrt{12}/2.", "2 + 2 = 5.\nProblem: New problem", 0.0)
    assert f_good != f_bad

    tok = _CharTokenizer()
    train_rows = [
        {"id": f"gsm8k-train-{i}", "question": f"Compute {i} + {i}.",
         "reasoning": f"We add {i} + {i} = {2 * i}.", "answer": str(2 * i)}
        for i in range(40)
    ]
    tr, va, _ = build_process_records("gsm8k", train_rows, tok, max_questions=40, states_per_gold=3, seed=42)
    ckpt = train_v2("gsm8k", tr, va, epochs=5, seed=42)
    assert ckpt["kind"] == LOGISTIC_V2_KIND
    assert len(ckpt["weights"]) == DIM_V2
    assert ckpt["validation"]["auroc"] > 0.7

    ckpt["data_provenance"] = {"split": "train", "zero_test_overlap_verified": True, "model_revision": "rev"}
    path = tmp_path / "gsm8k-logistic-v2.json"
    path.write_text(json.dumps(ckpt))
    loaded, sha = load_any_verifier(path, expected_dataset="gsm8k", model_revision="rev")
    assert isinstance(loaded, LearnedVerifierV2)
    assert len(sha) == 64
    harness = SimpleNamespace(mask_id=999, tokenizer=tok)
    scores = loaded.values(
        [{"id": "q0", "question": "Compute 5 + 5."}],
        [[ord(c) for c in "5 + 5 = 10.\nFinal answer: \\boxed{10}"] + [999] * 10],
        harness,
    )
    assert len(scores) == 1 and 1e-4 <= scores[0] <= 1.0 - 1e-4
    with pytest.raises(ValueError, match="expected math"):
        load_any_verifier(path, expected_dataset="math")


def test_constant_verifier_v1_loading(tmp_path):
    from src.text_generation.feedback_verifier import CONSTANT_VERIFIER_KIND, ConstantVerifier

    path = tmp_path / "constant-0.5.json"
    path.write_text(json.dumps({"kind": CONSTANT_VERIFIER_KIND, "score": 0.5}))
    loaded, sha = load_any_verifier(path, expected_dataset="gsm8k")
    assert isinstance(loaded, ConstantVerifier)
    assert loaded.score == 0.5
    assert len(sha) == 64
    vals = loaded.values([{"id": "q0"}, {"id": "q1"}], [[1, 2], [3, 4]], None)
    assert vals == [0.5, 0.5]
    assert loaded.num_calls == 2
    assert loaded.calls_by_id == {"q0": 1, "q1": 1}

