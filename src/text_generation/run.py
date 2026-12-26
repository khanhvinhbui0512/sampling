"""Run the masked-diffusion GSM8K samplers with one LLaDA checkpoint."""

import argparse
import json
import random
import time
from pathlib import Path

from . import task
from .harness import LLaDAHarness
from .metrics import summarize
from .verifier import RolloutVerifier
from src.algorithms.diffusion_baselines import sample_remdm, sample_two_temperatures
from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum


METHODS = ("Base", "ReMDM", "Two-Temperatures", "VGB", "VGB-Momentum")


def load_config(path):
    import yaml

    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    generation = config.get("generation", {})
    for key in ("length", "steps", "samples_per_question"):
        value = generation.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"generation.{key} must be a positive integer")
    if generation["steps"] > generation["length"]:
        raise ValueError("generation.steps must not exceed generation.length")
    methods = config.get("methods", list(METHODS))
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError(f"methods must be drawn from {METHODS}")
    return config


def sample_one(method, harness, example, config, verifier=None, sampler_task=task):
    generation = config["generation"]
    prompt = sampler_task.make_prompt(example)
    steps = generation["steps"]
    temperature = float(generation.get("token_temperature", 1.0))
    if method == "Base":
        return harness.generate_batch_with_stats(
            [prompt], max_new_tokens=generation["length"],
            steps=steps, temperature=temperature,
        )[0]
    if method == "ReMDM":
        settings = dict(config.get("remdm", {}))
        settings = {"steps": steps, "temperature": temperature,
                    "eta": 0.1, "schedule": "rescale", "switch_time": 1.0,
                    "confidence": False, **settings}
        return sample_remdm(harness, sampler_task, [example], settings)[0]
    if method == "Two-Temperatures":
        settings = dict(config.get("two_temperatures", {}))
        settings = {"steps": steps, "token_temperature": temperature,
                    "position_temperature": 0.5, "mode": "tlc", "threshold": 0.6,
                    **settings}
        return sample_two_temperatures(harness, sampler_task, [example], settings)[0]
    if method in {"VGB", "VGB-Momentum"}:
        if verifier is None:
            raise ValueError(f"{method} requires the online verifier")
        settings = dict(config.get("vgb", {}))
        if method == "VGB-Momentum":
            settings.update(config.get("vgb_momentum", {}))
        graph_steps = int(settings.pop("graph_steps", max(1, steps // 2)))
        if not 0 < graph_steps <= steps:
            raise ValueError("vgb.graph_steps must be between 1 and generation.steps")
        settings = {"max_steps": graph_steps, "L_f": 4, "K": 2,
                    "B": 4, "L_b": 4, "temperature": temperature,
                    "forward_selection": "high_conf", "backward_selection": "low_conf",
                    "stop_on_eos": False, "terminal_force_complete": False,
                    **settings}
        if method == "VGB-Momentum":
            settings.setdefault("chi", 1.0)
            settings["strict_max_steps"] = True
        if settings["max_steps"] != graph_steps or settings["terminal_force_complete"]:
            raise ValueError("VGB graph walk must use its step cap without extra forced completion")
        sampler = sample_vgb_momentum if method == "VGB-Momentum" else sample_vgb
        model_before_graph = harness.model_rows
        sample = sampler(harness, sampler_task, [example], verifier=verifier, config=settings)[0]
        graph_nfe = harness.model_rows - model_before_graph - verifier.num_model_nfe
        remaining = steps - graph_nfe
        if remaining < 0:
            raise RuntimeError(f"{method} exceeded the graph model budget")
        completion_nfe = 0
        if harness.mask_id in sample["state"] and remaining > 0:
            state, completion_nfe = harness.complete_from_state(
                prompt, sample["state"], remaining, temperature
            )
            sample["state"] = state
            sample["output"] = harness.decode_state(state)
        sample["stats"].update(
            graph_nfe=graph_nfe, completion_nfe=completion_nfe,
            nfe=graph_nfe + completion_nfe,
            forward=sample["stats"]["forward"] + completion_nfe,
            budget_exhausted=harness.mask_id in sample["state"],
        )
        return sample
    raise ValueError(method)


def run(config, harness, examples):
    import torch

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    generation = config["generation"]
    length = generation["length"]
    repeats = generation["samples_per_question"]
    seed = int(config.get("seed", 42))
    results = {}
    for method in config.get("methods", METHODS):
        rows = []
        started = time.perf_counter()
        print(f"Running {method}: {len(examples)} problems x {repeats} samples", flush=True)
        for problem_idx, source in enumerate(examples):
            example = dict(source, length=length)
            for sample_idx in range(repeats):
                verifier = RolloutVerifier(**config.get("verifier", {})) if method in {"VGB", "VGB-Momentum"} else None
                sample_seed = seed + problem_idx * repeats + sample_idx
                random.seed(sample_seed)
                torch.manual_seed(sample_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(sample_seed)
                before_model = harness.model_rows
                before_verifier_nfe = verifier.num_model_nfe if verifier else 0
                before_rollouts = verifier.num_rollouts if verifier else 0
                before_checks = task.reward_checks
                sample = sample_one(method, harness, example, config, verifier)
                valid = bool(task.reward(example, sample["output"]))
                verifier_nfe = (verifier.num_model_nfe - before_verifier_nfe) if verifier else 0
                total_nfe = harness.model_rows - before_model
                rows.append({
                    "id": example["id"], "sample_index": sample_idx,
                    "output": sample["output"], "valid": valid,
                    "predicted_answer": str(task.extract_answer(sample["output"]))
                    if task.extract_answer(sample["output"]) is not None else None,
                    "target_answer": example["answer"],
                    "sampler_stats": sample.get("stats", {}),
                    "cost": {
                        "sampler_nfe": total_nfe - verifier_nfe,
                        "verifier_model_nfe": verifier_nfe,
                        "verifier_rollouts": verifier.num_rollouts - before_rollouts if verifier else 0,
                        "exact_checks": task.reward_checks - before_checks,
                    },
                })
                print(
                    f"{method} {problem_idx + 1}/{len(examples)} sample {sample_idx + 1}/{repeats}: "
                    f"valid={valid} sampler_nfe={total_nfe - verifier_nfe} "
                    f"verifier_nfe={verifier_nfe}", flush=True,
                )
        summary = summarize(rows, repeats)
        summary.update(method=method, checkpoint=config["model"]["name"],
                       seed=seed, sampling_seconds=time.perf_counter() - started,
                       verifier_access="ground_truth_answer" if method in {"VGB", "VGB-Momentum"} else "none",
                       sampler_step_cap=generation["steps"])
        slug = method.lower().replace("-", "_")
        with (output_dir / f"{slug}.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        (output_dir / f"{slug}.metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        )
        results[method] = summary
        print(f"Finished {method}: pass@1={summary['pass_at_1']:.3f}, "
              f"pass@k={summary['pass_at_k']:.3f} (k={repeats})", flush=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/text/gsm8k_llada.yaml")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.count is not None and args.count <= 0:
        parser.error("--count must be positive")
    examples = task.load_examples(config.get("data", {}).get("split", "test"), args.count or config.get("data", {}).get("count"))
    harness = LLaDAHarness(config["model"]["name"], device=args.device, dtype=config["model"].get("dtype", "bf16"))
    print(json.dumps(run(config, harness, examples), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
