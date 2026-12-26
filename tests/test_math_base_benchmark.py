import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.text_generation.math_base_benchmark import (
    _metadata, _run_method_seed, batch_path, batch_rng_seed, benchmark_counts,
    extract_answer, grade_answer, make_prompt, merge_batches, result_path,
    summarize, validate_question_slice,
)


def test_explicit_final_answers():
    assert extract_answer(r"Work. \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_answer(r"First \boxed{3}, then \boxed{\{1,2\}}") == r"\{1,2\}"
    assert grade_answer("aime24", r"Final answer: \boxed{007}", "7") == (True, True)
    assert grade_answer("aime25", r"Final answer: \boxed{336}", r"336^\circ") == (True, True)
    assert grade_answer("aime25", r"Final answer: \boxed{335^{\circ}}", r"336^\circ") == (True, False)
    assert grade_answer("gsm8k", r"Work gives \boxed{1,200.0}", "1200") == (True, True)
    assert grade_answer("gsm8k", "The intermediate sum is 8.", "8") == (False, False)


@pytest.mark.skipif(importlib.util.find_spec("math_verify") is None, reason="Math-Verify not installed")
def test_symbolic_grading():
    assert grade_answer("math", r"Solution: \boxed{\frac{2}{4}}", r"\frac{1}{2}") == (True, True)
    assert grade_answer("math", r"Solution: \boxed{\sqrt{2}}", "2") == (True, False)


def test_comparison_checks_cohort_and_matches_nfe(tmp_path):
    example = {"id": "aime24-0", "question": "One plus one?",
               "prompt": make_prompt("aime24", "One plus one?"), "answer": "2"}
    methods = ("Base", "ReMDM-Loop")
    for method in methods:
        for seed in (0, 1):
            metadata = _metadata("aime24", [example], method, seed, 8, None)
            path = tmp_path / "aime24" / method / f"seed-{seed:02d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"metadata": metadata, "rows": [
                {**example, "generation": r"\boxed{2}" if seed == 0 else r"\boxed{3}",
                 "model_nfe": metadata["model_nfe_per_sample"], "verifier_calls": 0, "seconds": 1.0}
            ]}))
    report = summarize([tmp_path], {"aime24": 1}, (0, 1), methods)["benchmarks"]["aime24"]
    assert report["methods"]["Base"]["budget_matched"] == {"samples": 2, "pass_rate": 1.0}
    assert report["methods"]["ReMDM-Loop"]["budget_matched"] == {"samples": 1, "pass_rate": 0.5}
    path = tmp_path / "aime24/ReMDM-Loop/seed-01.json"
    invalid = json.loads(path.read_text())
    invalid["rows"][0]["prompt"] = "a different prompt"
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="Mismatched protocol"):
        summarize([tmp_path], {"aime24": 1}, (0, 1), methods)


def test_full_benchmark_counts():
    assert benchmark_counts(["gsm8k", "math", "aime24", "aime25"]) == {
        "gsm8k": 300, "math": 500, "aime24": 30, "aime25": 30,
    }


def test_five_seed_coverage_and_exact_budget(tmp_path):
    example = {"id": "gsm8k-0", "question": "One plus one?", "answer": "2",
               "prompt": make_prompt("gsm8k", "One plus one?")}
    methods = ("Base", "ReMDM-Loop")
    outputs = ["Add one.\nFinal answer: \\boxed{2}\nProblem: A", "ADD ONE.\nFinal answer: 2\nProblem: B",
               r"\boxed{3}", "No final answer.", r"\boxed{x}"]
    for method in methods:
        for seed, generation in enumerate(outputs):
            meta = _metadata("gsm8k", [example], method, seed, 8, None)
            path = tmp_path / "gsm8k" / method / f"seed-{seed:02d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {**example, "generation": generation, "model_nfe": meta["model_nfe_per_sample"],
                   "seconds": 1.0, "verifier_calls": 0}
            path.write_text(json.dumps({"metadata": meta, "rows": [row]}))
    report = summarize([tmp_path], {"gsm8k": 1}, range(5), methods, nfe_budget=1024)
    rates = report["benchmarks"]["gsm8k"]["methods"]
    assert rates["Base"]["pass_at_k"]["5"] == 1
    assert rates["Base"]["budget_matched"] == {"samples": 4, "pass_rate": 1.0}
    assert rates["ReMDM-Loop"]["budget_matched"] == {"samples": 2, "pass_rate": 0.7}
    assert rates["Base"]["mean_distinct_correct_reasonings_per_question"] == 1
    assert rates["Base"]["correct_draws_by_question"] == {"gsm8k-0": 2}
    for kind in ("missing_answer", "unparseable_answer", "incorrect_parsed_answer"):
        assert rates["Base"][kind] == 1
    for invalid in (0, 768, 1536):
        with pytest.raises(ValueError, match="Cannot match"):
            summarize([tmp_path], {"gsm8k": 1}, range(5), methods, nfe_budget=invalid)


def _sample_examples(dataset, count):
    return [
        {"id": f"{dataset}-{i}", "question": f"Compute {i} + 1.",
         "prompt": make_prompt(dataset, f"Compute {i} + 1."), "answer": str(i + 1)}
        for i in range(count)
    ]


def _make_fake_generator(expected_nfe, verifier_calls=0, *, fail_on_start=None, calls_log=None):
    def generate(batch, start):
        if calls_log is not None:
            calls_log.append((start, [row["id"] for row in batch]))
        if fail_on_start is not None and start == fail_on_start:
            raise RuntimeError(f"Simulated interruption at batch start={start}")
        rows = []
        for example in batch:
            py_draw = random.randint(0, 10**6)
            np_draw = int(np.random.randint(0, 10**6))
            th_draw = int(torch.randint(0, 10**6, (1,)).item())
            rows.append({
                **example,
                "generation": f"draws={py_draw},{np_draw},{th_draw}\nFinal answer: \\boxed{{{example['answer']}}}",
                "model_nfe": expected_nfe,
                "verifier_calls": verifier_calls,
                "seconds": 0.25,
            })
        return rows

    return generate


def test_batch_rng_seed_keeps_pilot_batch_zero_and_varies_offsets():
    for seed in range(64):
        assert batch_rng_seed(seed, 0) == seed
    derived = {batch_rng_seed(seed, start) for seed in (0, 1, 2) for start in (8, 16, 24)}
    assert len(derived) == 9
    assert all(0 <= value <= 0x7FFFFFFF for value in derived)


def test_interrupt_resume_matches_uninterrupted_run(tmp_path):
    examples = _sample_examples("math", 10)
    verifier_sha = "a" * 64
    full_dir = tmp_path / "full"
    resumed_dir = tmp_path / "resumed"

    full_saves = []
    full_completed = _run_method_seed(
        "math", examples, "VGB", 2, full_dir, 4, verifier_sha,
        _make_fake_generator(512, verifier_calls=17),
        save=lambda: full_saves.append("commit"), np_module=np, torch_module=torch,
    )
    assert full_completed == ["math-10/VGB/seed-02.json"]
    assert len(full_saves) == 4  # 3 batches + 1 final merge

    # Simulate timeout/interruption on batch 2 (start=4) after batch 0 (0..4) commits.
    first_calls = []
    resume_saves = []
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        _run_method_seed(
            "math", examples, "VGB", 2, resumed_dir, 4, verifier_sha,
            _make_fake_generator(512, verifier_calls=17, fail_on_start=4, calls_log=first_calls),
            save=lambda: resume_saves.append("commit"), np_module=np, torch_module=torch,
        )
    assert first_calls == [(0, ["math-0", "math-1", "math-2", "math-3"]),
                           (4, ["math-4", "math-5", "math-6", "math-7"])]
    assert len(resume_saves) == 1
    assert batch_path(resumed_dir, "math", 10, "VGB", 2, 0, 4).is_file()
    assert not batch_path(resumed_dir, "math", 10, "VGB", 2, 4, 8).is_file()
    assert not result_path(resumed_dir, "math", 10, "VGB", 2).is_file()

    # Resume: batch 0 is skipped, batches 4..8 and 8..10 run with identical RNG state and merge.
    second_calls = []
    resumed_completed = _run_method_seed(
        "math", examples, "VGB", 2, resumed_dir, 4, verifier_sha,
        _make_fake_generator(512, verifier_calls=17, calls_log=second_calls),
        save=lambda: resume_saves.append("commit"), np_module=np, torch_module=torch,
    )
    assert second_calls == [(4, ["math-4", "math-5", "math-6", "math-7"]),
                            (8, ["math-8", "math-9"])]
    assert resumed_completed == ["math-10/VGB/seed-02.json"]
    assert len(resume_saves) == 4

    full_payload = json.loads(result_path(full_dir, "math", 10, "VGB", 2).read_text())
    resumed_payload = json.loads(result_path(resumed_dir, "math", 10, "VGB", 2).read_text())
    assert resumed_payload == full_payload

    # Re-running after completion does no extra generation.
    third_calls = []
    assert _run_method_seed(
        "math", examples, "VGB", 2, resumed_dir, 4, verifier_sha,
        _make_fake_generator(512, verifier_calls=17, calls_log=third_calls), np_module=np,
    ) == ["math-10/VGB/seed-02.json"]
    assert third_calls == []


def test_sharded_slices_merge_and_cohort_size_isolation(tmp_path):
    examples10 = _sample_examples("gsm8k", 10)
    examples8 = examples10[:8]
    verifier_sha = "b" * 64

    # Cohort-size isolation: gsm8k:8 and gsm8k:10 share one root without colliding.
    shared_root = tmp_path / "shared"
    _run_method_seed("gsm8k", examples8, "Base", 0, shared_root, 4, None,
                     _make_fake_generator(256), np_module=np)
    _run_method_seed("gsm8k", examples10, "Base", 0, shared_root, 4, None,
                     _make_fake_generator(256), np_module=np)
    assert result_path(shared_root, "gsm8k", 8, "Base", 0).is_file()
    assert result_path(shared_root, "gsm8k", 10, "Base", 0).is_file()

    # Run ReMDM-Loop and VGB-Momentum split across three separate workspace roots.
    ws1, ws2, ws3 = tmp_path / "ws1", tmp_path / "ws2", tmp_path / "ws3"
    slices = ((ws1, 0, 4), (ws2, 4, 8), (ws3, 8, 10))
    for method, nfe, vsha in (("ReMDM-Loop", 512, None), ("VGB-Momentum", 256, verifier_sha)):
        for ws, start, end in slices:
            done = _run_method_seed(
                "gsm8k", examples10, method, 1, ws, 4, vsha,
                _make_fake_generator(nfe, verifier_calls=5 if vsha else 0),
                question_start=start, question_end=end, np_module=np, torch_module=torch,
            )
            assert done == [f"gsm8k-10/{method}/seed-01.batches/batch-{start:04d}-{end:04d}.json"]
            assert not result_path(ws, "gsm8k", 10, method, 1).is_file()

    # Merge via CLI across workspace roots and verify exact match with direct uninterrupted run.
    merged_root = tmp_path / "merged"
    subprocess.run(
        [sys.executable, "-m", "src.text_generation.math_base_benchmark", "--merge",
         "--input", str(ws1), "--input", str(ws2), "--input", str(ws3),
         "--dataset", "gsm8k:10", "--seed", "1",
         "--method", "ReMDM-Loop", "--method", "VGB-Momentum",
         "--verifier-sha256", verifier_sha, "--output", str(merged_root)],
        check=True,
    )
    direct_root = tmp_path / "direct"
    _run_method_seed("gsm8k", examples10, "ReMDM-Loop", 1, direct_root, 4, None,
                     _make_fake_generator(512), np_module=np, torch_module=torch)
    _run_method_seed("gsm8k", examples10, "VGB-Momentum", 1, direct_root, 4, verifier_sha,
                     _make_fake_generator(256, verifier_calls=5), np_module=np, torch_module=torch)
    for method in ("ReMDM-Loop", "VGB-Momentum"):
        assert (json.loads(result_path(merged_root, "gsm8k", 10, method, 1).read_text())
                == json.loads(result_path(direct_root, "gsm8k", 10, method, 1).read_text()))

    # Summarize supports mixing legacy <dataset>/<method>/seed-XX.json and new <dataset>-<count>/...
    legacy_root = tmp_path / "legacy"
    for method, nfe, vsha in (("ReMDM-Loop", 512, None), ("VGB-Momentum", 256, verifier_sha)):
        seed0_dir = tmp_path / "seed0"
        _run_method_seed("gsm8k", examples10, method, 0, seed0_dir, 4, vsha,
                         _make_fake_generator(nfe, verifier_calls=5 if vsha else 0), np_module=np)
        legacy_target = legacy_root / "gsm8k" / method / "seed-00.json"
        legacy_target.parent.mkdir(parents=True, exist_ok=True)
        legacy_target.write_text(result_path(seed0_dir, "gsm8k", 10, method, 0).read_text())

    summary = summarize([legacy_root, merged_root], {"gsm8k": 10}, (0, 1),
                        ("ReMDM-Loop", "VGB-Momentum"), nfe_budget=512)
    methods_summary = summary["benchmarks"]["gsm8k"]["methods"]
    assert methods_summary["ReMDM-Loop"]["pass_at_k"]["1"] == 1.0
    assert methods_summary["VGB-Momentum"]["verifier_calls"] == 100


def test_merge_rejects_missing_duplicate_order_verifier_and_nfe_errors(tmp_path):
    examples = _sample_examples("math", 8)
    verifier_sha = "c" * 64
    base_root = tmp_path / "base"
    _run_method_seed("math", examples, "VGB", 0, base_root, 4, verifier_sha,
                     _make_fake_generator(512, verifier_calls=9), np_module=np)
    b0 = batch_path(base_root, "math", 8, "VGB", 0, 0, 4)
    b1 = batch_path(base_root, "math", 8, "VGB", 0, 4, 8)

    def clone_batches(name):
        root = tmp_path / name
        for src in (b0, b1):
            dst = root / src.relative_to(base_root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text())
        return root

    # 1. Missing batch / missing IDs
    missing_root = clone_batches("missing")
    batch_path(missing_root, "math", 8, "VGB", 0, 4, 8).unlink()
    with pytest.raises(ValueError, match="Missing trailing batch"):
        merge_batches([missing_root], "math", 8, "VGB", 0, examples=examples)

    # 2. Duplicate batch across two roots
    dup_root = clone_batches("dup")
    with pytest.raises(ValueError, match="Duplicate batch range"):
        merge_batches([base_root, dup_root], "math", 8, "VGB", 0, examples=examples)

    # 3. Duplicate question ID across batches
    dup_id_root = clone_batches("dup_id")
    p1 = batch_path(dup_id_root, "math", 8, "VGB", 0, 4, 8)
    data = json.loads(p1.read_text())
    data["rows"][0]["id"] = "math-0"
    data["metadata"]["question_ids"][0] = "math-0"
    from src.text_generation.math_base_benchmark import _cohort_digest
    data["metadata"]["batch_sha256"] = _cohort_digest(data["rows"])
    p1.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Duplicate question ID"):
        merge_batches([dup_id_root], "math", 8, "VGB", 0)

    # 4. Wrong question order (swapped rows)
    order_root = clone_batches("order")
    p0 = batch_path(order_root, "math", 8, "VGB", 0, 0, 4)
    data = json.loads(p0.read_text())
    data["rows"][0], data["rows"][1] = data["rows"][1], data["rows"][0]
    p0.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="order mismatch"):
        merge_batches([order_root], "math", 8, "VGB", 0, examples=examples)

    # 5. Verifier fingerprint mismatch across batches
    verifier_root = clone_batches("verifier")
    p1 = batch_path(verifier_root, "math", 8, "VGB", 0, 4, 8)
    data = json.loads(p1.read_text())
    data["metadata"]["verifier_sha256"] = "d" * 64
    p1.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Verifier fingerprint mismatch"):
        merge_batches([verifier_root], "math", 8, "VGB", 0, examples=examples)

    # 6. NFE mismatch
    nfe_root = clone_batches("nfe")
    p1 = batch_path(nfe_root, "math", 8, "VGB", 0, 4, 8)
    data = json.loads(p1.read_text())
    data["rows"][0]["model_nfe"] = 256
    p1.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="NFE mismatch"):
        merge_batches([nfe_root], "math", 8, "VGB", 0, examples=examples)

    # 7. Wrong RNG seed recorded in batch
    rng_root = clone_batches("rng")
    p1 = batch_path(rng_root, "math", 8, "VGB", 0, 4, 8)
    data = json.loads(p1.read_text())
    data["metadata"]["batch_rng_seed"] = 999999
    p1.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="RNG seed mismatch"):
        merge_batches([rng_root], "math", 8, "VGB", 0, examples=examples)


def test_question_slice_and_dispatcher_validation():
    assert validate_question_slice(300, 8, 0, 300) == (0, 300)
    assert validate_question_slice(300, 8, 296, 300) == (296, 300)
    assert validate_question_slice(500, 8, 64, 128) == (64, 128)
    for bad in ((3, 8), (0, 10), (8, 8), (0, 504)):
        with pytest.raises(ValueError):
            validate_question_slice(500, 8, *bad)

    spec = importlib.util.spec_from_file_location(
        "dispatch_math_base",
        Path(__file__).resolve().parents[1] / "modal" / "dispatch_math_base.py",
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.resolve_question_slice({"math": 500}, 8, None, None) == (None, None)
    assert module.resolve_question_slice({"math": 500}, 8, 496, 500) == (496, 500)
    with pytest.raises(ValueError, match="single --dataset"):
        module.resolve_question_slice({"gsm8k": 300, "math": 500}, 8, 0, 8)
