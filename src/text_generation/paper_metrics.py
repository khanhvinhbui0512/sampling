"""Aggregate the official Two-Temperatures GSM8K generations into pass@k."""

import json
import random
import re
from pathlib import Path

from .metrics import canonical_reasoning
from .paper_feedback import FEEDBACK_ARMS, FEEDBACK_BASELINES, FEEDBACK_MOMENTUM, validate_paper_manifest


_BOXED = re.compile(r"\\boxed\{(.*?)\}")
_TAGGED = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_NUMBER = re.compile(r"-?\d+\.?\d*")
VGB_METHODS = {"VGB", "VGB-Momentum", "VGB-Momentum-Constant"}
FEEDBACK_COMPARISON = ("Base", "VGB", *FEEDBACK_ARMS)
FEEDBACK_RESULTS = {*FEEDBACK_ARMS, *FEEDBACK_BASELINES, FEEDBACK_MOMENTUM}


def extract_gsm_answer(generation):
    """Match the pinned Two-Temperatures GSM8K boxed/tagged answer policy.

    Reference: metodj/2-temps-dLLM commit 23e6d8831c7e81fa98365ebfc4fe123a43280230,
    common/parsing/parse_and_get_acc.py. Ordinary trailing numbers do not count.
    """
    for match in _BOXED.finditer(generation):
        value = match.group(1).strip()
        if not value or set(value) == {"."}:
            continue
        try:
            return float(value)
        except ValueError:
            numbers = _NUMBER.findall(value)
            if numbers:
                return float(numbers[0])
    tagged = _TAGGED.search(generation)
    if tagged:
        value = tagged.group(1).strip()
        if value:
            try:
                return float(value)
            except ValueError:
                numbers = _NUMBER.findall(value)
                if numbers:
                    return float(numbers[-1])
    return None


def pass_at_k(correct: int, samples: int, k: int) -> float:
    """Unbiased probability that k draws without replacement contain a success."""
    if not 0 <= correct <= samples or not 1 <= k <= samples:
        raise ValueError("invalid correct, samples, or k")
    if samples - correct < k:
        return 1.0
    failure = 1.0
    for index in range(k):
        failure *= (samples - correct - index) / (samples - index)
    return 1.0 - failure


def _bootstrap(values, draws=10_000, seed=42):
    if not values:
        raise ValueError("cannot bootstrap an empty collection")
    generator = random.Random(seed)
    size = len(values)
    means = sorted(
        sum(values[generator.randrange(size)] for _ in range(size)) / size
        for _ in range(draws)
    )
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def _subtract_pass_at_k(candidate, reference):
    return {k: [value - baseline for value, baseline in zip(values, reference[k])]
            for k, values in candidate.items()}


def _compare_pass_at_k(candidate, reference):
    comparison = {}
    for k, differences in _subtract_pass_at_k(candidate, reference).items():
        comparison[str(k)] = {
            "difference": sum(differences) / len(differences),
            "bootstrap_95": _bootstrap(differences),
        }
    return comparison


def summarize_results(root: Path, methods, questions: int, samples: int, extract_answer=None,
                      first_seed: int = 0, seed_roots=None):
    """Require all seeds/questions before reporting a paper-comparable result."""
    if extract_answer is None:
        extract_answer = extract_gsm_answer
    root = Path(root)
    methods = tuple(methods)
    has_feedback = not FEEDBACK_RESULTS.isdisjoint(methods)
    if not 1 <= questions <= 300 or not 1 <= samples <= 64 or first_seed < 0 or first_seed + samples > 64:
        raise ValueError("questions must be 1..300 and seed range must fit in 0..63")
    result = {
        "protocol": "Shared LLaDA-8B-Instruct/GSM8K paper protocol"
                    if not set(methods).isdisjoint(VGB_METHODS | {"ReMDM-Loop"})
                    else "Two-Temperatures Table 1, LLaDA-8B-Instruct/GSM8K",
        "questions": questions,
        "samples_per_question": samples,
        "seeds": list(range(first_seed, first_seed + samples)),
        "methods": {},
        "comparisons_vs_base": {},
    }
    reference_keys = None
    method_values = {}
    feedback_training = None
    verifier_hashes = set()
    for method in methods:
        if method not in VGB_METHODS | {"Base", "TLC", "ReMDM-Loop"} | FEEDBACK_RESULTS:
            raise ValueError(f"unknown method: {method}")
        keys = None
        counts = [0] * questions
        valid_reasonings = [set() for _ in range(questions)]
        nfe = 0
        verifier_calls = 0
        constant_scores = 0
        parsed_answers = 0
        wall_seconds = 0.0
        for seed in range(first_seed, first_seed + samples):
            seed_root = Path(seed_roots[seed]) if seed_roots is not None else root
            directory = seed_root / method / f"checkpoint-{method}_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
            files = list(directory.glob("gsm8k_*_generations.json"))
            if len(files) != 1:
                raise FileNotFoundError(f"expected one GSM8K result for {method} seed {seed} in {directory}")
            payload = json.loads(files[0].read_text())
            rows = payload["generations"]
            if method in FEEDBACK_RESULTS:
                training = validate_paper_manifest(payload.get("training"))
                if (payload.get("seed") != seed or payload.get("method") != method
                        or payload.get("model_path") != training["model_id"]
                        or payload.get("model_revision") != training["revision"]):
                    raise ValueError(f"Feedback result metadata differs from its manifest: {files[0]}")
                if feedback_training is not None and training != feedback_training:
                    raise ValueError("Feedback results use different checkpoint manifests")
                feedback_training = training
                if method in {"Feedback-VGB", FEEDBACK_MOMENTUM} and not re.fullmatch(
                    r"[a-f0-9]{64}", payload.get("verifier_sha256") or ""
                ):
                    raise ValueError(f"{method} results require a verifier fingerprint")
            if method in {"VGB", "VGB-Momentum", "Feedback-VGB", FEEDBACK_MOMENTUM} and payload.get("verifier_sha256"):
                verifier_hashes.add(payload["verifier_sha256"])
            if len(rows) != questions:
                raise ValueError(f"{method} seed {seed}: expected {questions} questions, got {len(rows)}")
            current_keys = [(row["question"], row.get("prompt_input"), row["ground_truth"]) for row in rows]
            if len({row["question"] for row in rows}) != questions or (keys is not None and current_keys != keys):
                raise ValueError(f"{method} seed {seed}: question order, prompts, or answers differ")
            if reference_keys is not None and current_keys != reference_keys:
                raise ValueError(f"{method} seed {seed}: questions, prompts, or answers differ from the other methods")
            keys = current_keys
            if reference_keys is None:
                reference_keys = current_keys
            expected_nfe = 512 if method in {"ReMDM-Loop", "Feedback-ReMDM-Loop"} else 256
            for index, row in enumerate(rows):
                generation = row["generations"]
                answer = extract_answer(generation)
                parsed_answers += int(answer is not None)
                if has_feedback and int(row["steps"]) != expected_nfe:
                    raise ValueError(f"Feedback comparison requires {expected_nfe} NFE per sample: {files[0]}")
                if answer is not None and answer == row["ground_truth"]:
                    counts[index] += 1
                    reasoning = _BOXED.sub("", _TAGGED.sub("", generation))
                    reasoning = canonical_reasoning(reasoning.replace("<reasoning>", "").replace("</reasoning>", ""))
                    if reasoning:
                        valid_reasonings[index].add(reasoning)
                nfe += int(row["steps"])
                verifier_calls += int(row.get("verifier_calls", 0))
                constant_scores += int(row.get("constant_score_assignments", 0))
                wall_seconds += float(row.get("wall_time", 0.0))
        per_k = {}
        method_values[method] = {}
        for k in (1, 2, 4, 5, 8, 16, 32, 64):
            if k > samples:
                continue
            values = [pass_at_k(count, samples, k) for count in counts]
            method_values[method][k] = values
            per_k[str(k)] = {
                "rate": sum(values) / questions,
                "bootstrap_95": _bootstrap(values),
            }
        result["methods"][method] = {
            "pass_at_k": per_k,
            "mean_nfe_per_sample": nfe / (questions * samples),
            "total_model_nfe": nfe,
            "total_verifier_calls": verifier_calls,
            "mean_verifier_calls_per_sample": verifier_calls / (questions * samples),
            "total_constant_score_assignments": constant_scores,
            "total_generation_seconds": wall_seconds,
            "mean_wall_seconds_per_sample": wall_seconds / (questions * samples),
            "mean_distinct_correct_reasonings_per_question": sum(map(len, valid_reasonings)) / questions,
            "correct_samples": sum(counts),
            "answer_parse_rate": parsed_answers / (questions * samples),
            "total_samples": questions * samples,
        }
    if "Base" in method_values:
        result["comparisons_vs_base"] = {
            method: _compare_pass_at_k(by_k, method_values["Base"])
            for method, by_k in method_values.items() if method != "Base"
        }
    if "VGB-Momentum" in method_values and "VGB" in method_values:
        result["momentum_vs_vgb"] = _compare_pass_at_k(method_values["VGB-Momentum"], method_values["VGB"])
    if "VGB-Momentum" in method_values and "VGB-Momentum-Constant" in method_values:
        result["learned_verifier_vs_constant"] = _compare_pass_at_k(
            method_values["VGB-Momentum"], method_values["VGB-Momentum-Constant"]
        )
    if feedback_training is not None:
        result["feedback_training"] = feedback_training
        if len(verifier_hashes) > 1:
            raise ValueError("Feedback and original VGB results use different verifiers")
    if all(arm in method_values for arm in FEEDBACK_COMPARISON):
        original_base, original_vgb, feedback_base, feedback_vgb = (method_values[arm] for arm in FEEDBACK_COMPARISON)
        original_gain = _subtract_pass_at_k(original_vgb, original_base)
        feedback_gain = _subtract_pass_at_k(feedback_vgb, feedback_base)
        result["feedback_effects"] = {
            "training_with_base": _compare_pass_at_k(feedback_base, original_base),
            "training_vs_inference_guidance": _compare_pass_at_k(feedback_base, original_vgb),
            "vgb_on_original": _compare_pass_at_k(original_vgb, original_base),
            "vgb_on_feedback": _compare_pass_at_k(feedback_vgb, feedback_base),
            "interaction": _compare_pass_at_k(feedback_gain, original_gain),
        }
        if FEEDBACK_MOMENTUM in method_values:
            feedback_momentum = method_values[FEEDBACK_MOMENTUM]
            effects = result["feedback_effects"]
            effects["momentum_on_feedback_vs_base"] = _compare_pass_at_k(feedback_momentum, feedback_base)
            effects["momentum_on_feedback_vs_vgb"] = _compare_pass_at_k(feedback_momentum, feedback_vgb)
            if "VGB-Momentum" in method_values:
                effects["training_with_momentum"] = _compare_pass_at_k(feedback_momentum,
                                                                      method_values["VGB-Momentum"])
        for sampler in ("TLC", "ReMDM-Loop"):
            feedback_sampler = f"Feedback-{sampler}"
            if sampler in method_values and feedback_sampler in method_values:
                result["feedback_effects"][f"training_with_{sampler}"] = _compare_pass_at_k(
                    method_values[feedback_sampler], method_values[sampler])
        if all(arm in method_values for arm in FEEDBACK_BASELINES) and samples >= 8:
            matched = {}
            for method, metrics in result["methods"].items():
                draws = 2048 // int(metrics["mean_nfe_per_sample"])
                matched[method] = {"samples": draws, **metrics["pass_at_k"][str(draws)]}
            result["matched_2048_model_nfe"] = matched
    if questions == 300 and samples == 64:
        paper_rates = {"Base": {"1": 0.788, "4": 0.919},
                       "TLC": {"1": 0.727, "4": 0.923}}
        result["paper_reference"] = {}
        for method, rates in paper_rates.items():
            if method in result["methods"]:
                result["paper_reference"][method] = {
                    k: {"reported_rate": rate,
                        "observed_minus_reported": result["methods"][method]["pass_at_k"][k]["rate"] - rate}
                    for k, rate in rates.items()
                }
    return result
