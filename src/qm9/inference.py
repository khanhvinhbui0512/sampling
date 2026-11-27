#!/usr/bin/env python
import argparse
from collections import Counter
from pathlib import Path
import inspect
import json
import math
import os
import time

from tqdm.auto import tqdm

from src.algorithms.algorithm_utils import force_complete
from src.algorithms.algorithm_utils import CountingVerifier as _CountingVerifier
from src.algorithms.config import (
    ALGORITHMS,
    DIFFUSION_BASELINES,
    VGR_ALGORITHMS,
    apply_budget_overrides,
    algorithm_slug,
    cars_config,
    bon_mmr_config,
    diffusion_baseline_config,
    smc_config,
    tree_backtrack_config,
    value_guidance_config,
    value_guidance_section,
)
from src.algorithms.cars import sample_cars
from src.algorithms.diffusion_baselines import sample_remdm, sample_temperature, sample_two_temperatures
from src.algorithms.diversity import MoleculeArchive
from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum
from src.algorithms.vgb_tree import TREE_COUNTERS, sample_vgb_tree
from src.algorithms.vgr import sample_vgr
from src.algorithms.smc import sample_smc
from src.algorithms.tree_backtrack import iter_tree_samples
# from tasks import evaluate_rows, load_harness, load_task_module, load_verifier, normalize_task_name
from utils import (
    add_nfe_metrics,
    cleanup_distributed,
    gather_objects,
    init_distributed,
    load_task_config,
    log_metrics,
    read_jsonl,
    setup_logging,
    set_seed,
    shard_items,
    write_jsonl,
)





def maybe_set_forward_token_filter(task_module, harness, examples, cfg):
    enabled = cfg.get("filter_forward_tokens")
    if enabled is None:
        enabled = bool(getattr(task_module, "FILTER_FORWARD_TOKENS", False))
    if not hasattr(harness, "set_forward_token_mask"):
        return
    if not enabled or not examples:
        harness.set_forward_token_mask(None)
        return
    if not hasattr(task_module, "forward_token_mask"):
        harness.set_forward_token_mask(None)
        return
    harness.set_forward_token_mask(task_module.forward_token_mask(examples[0], harness))


def load_examples(task_module, config):
    if hasattr(task_module, "configure"):
        task_module.configure(config)
    return task_module.load_examples(split=config["data"]["split"])


def resolve_output(config, task, algorithm, stage):
    output = config.get("output")
    if output is None:
        return None
    return str(output).format(
        algorithm=algorithm_slug(algorithm),
        algorithm_name=algorithm,
        stage=stage,
        task=task,
    )


def example_json(task_module, example):
    if hasattr(task_module, "example_to_json"):
        return task_module.example_to_json(example)
    return example


def reward_result(
    task_module,
    example,
    harness,
    text,
    state=None,
):
    result = {"output": text, "state": state}
    if hasattr(task_module, "reward_result"):
        value = task_module.reward_result(example, result, harness)
        if isinstance(value, dict):
            out = dict(value)
            out.setdefault("reward", float(out.get("reward", 0.0)))
            return out
        return {"reward": float(value), "ok": bool(float(value) > 0.0)}
    reward = float(task_module.reward(example, text))
    return {"reward": reward, "ok": bool(reward > 0.0)}


def build_row(task_module, example, harness, text, state, stats, *, qm9_info=None):
    if qm9_info is None:
        result = reward_result(task_module, example, harness, text, state=state)
    else:
        reward = float(qm9_info["reward"])
        result = {"reward": reward, "ok": reward > 0}
    row = {
        "example": example_json(task_module, example),
        "output": text,
        "sample": text,
        "reward": float(result.get("reward", 0.0)),
        "result": result,
        "stats": stats,
    }
    for key, value in result.items():
        if key not in row:
            row[key] = value
    if state is not None:
        row["state_ids"] = [int(x) for x in state]
    if qm9_info is not None:
        row.update(qm9_info)
    elif hasattr(task_module, "row_info"):
        row.update(task_module.row_info(example, text))
    return row


def _base_nfe(generation_cfg):
    if generation_cfg.get("nfe") is not None:
        return max(1, int(generation_cfg["nfe"]))
    if generation_cfg.get("steps") is not None:
        return max(1, int(generation_cfg["steps"]))
    return 1


def _base_stats(generation_cfg):
    nfe = _base_nfe(generation_cfg)
    return {"nfe": nfe, "forward": nfe, "backward": 0, "forced": 0}


def base_sample(task_module, harness, example, config):
    generation_cfg = dict(config.get("generation", {}))
    generation_cfg.pop("batch_size", None)
    prompt = task_module.make_prompt(example)
    state_rollout = bool(generation_cfg.pop("state_rollout", False))
    if hasattr(harness, "generate_batch_with_stats") and not state_rollout:
        generation_cfg.setdefault("max_new_tokens", task_module.default_length(example))
        sample = _generate_proposals(harness, [prompt], generation_cfg)[0]
        return sample["output"], sample["state"], sample["stats"]
    if hasattr(harness, "generate") and not state_rollout:
        generation_cfg.setdefault("max_new_tokens", task_module.default_length(example))
        text = harness.generate(prompt, **_generation_kwargs(harness.generate, generation_cfg))
        return text, None, _base_stats(generation_cfg)
    state = task_module.initial_state(example, harness)
    final_states, counts = force_complete(harness, [state], [{"prompt": prompt, **generation_cfg}], return_counts=True)
    final_state = final_states[0]
    text = task_module.decode_state(final_state, harness)
    count = int(counts[0]) if counts else 0
    return text, final_state, {"nfe": count, "forward": count, "backward": 0, "forced": 0}


def _generation_kwargs(fn, generation_cfg):
    signature = inspect.signature(fn)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    if accepts_kwargs:
        return generation_cfg
    return {key: value for key, value in generation_cfg.items() if key in signature.parameters}


def _generate_proposals(harness, prompts, generation):
    if hasattr(harness, "generate_batch_with_stats"):
        return harness.generate_batch_with_stats(
            prompts, **_generation_kwargs(harness.generate_batch_with_stats, generation)
        )
    outputs = harness.generate_batch(prompts, **_generation_kwargs(harness.generate_batch, generation))
    return [{"output": text, "state": None, "stats": _base_stats(generation)} for text in outputs]


def run_base(task_module, harness, examples, config, rank=0):
    generation_cfg = dict(config.get("generation", {}))
    batch_size = max(1, int(generation_cfg.pop("batch_size", 1)))
    state_rollout = bool(generation_cfg.pop("state_rollout", False))
    if (hasattr(harness, "generate_batch") or hasattr(harness, "generate_batch_with_stats")) and not state_rollout and batch_size > 1:
        rows = []
        starts = range(0, len(examples), batch_size)
        iterator = tqdm(starts, desc="Base inference", total=(len(examples) + batch_size - 1) // batch_size) if rank == 0 else starts
        for start in iterator:
            batch = examples[start:start + batch_size]
            prompts = [task_module.make_prompt(example) for example in batch]
            generation_args = dict(generation_cfg)
            if "max_new_tokens" not in generation_args:
                generation_args["max_new_tokens"] = max(task_module.default_length(example) for example in batch)
            samples = _generate_proposals(harness, prompts, generation_args)
            for example, sample in zip(batch, samples):
                rows.append(build_row(task_module, example, harness, sample["output"], sample["state"], sample["stats"]))
        return rows

    if hasattr(task_module, "initial_state") and (state_rollout or not hasattr(harness, "generate")):
        rows = []
        starts = range(0, len(examples), batch_size)
        iterator = tqdm(starts, desc="Base inference", total=(len(examples) + batch_size - 1) // batch_size) if rank == 0 else starts
        for start in iterator:
            batch = examples[start:start + batch_size]
            states = [task_module.initial_state(example, harness) for example in batch]
            configs = []
            for example in batch:
                prompt = task_module.make_prompt(example)
                configs.append({"prompt": prompt, **generation_cfg})
            final_states, counts = force_complete(harness, states, configs, return_counts=True)
            for example, state, count in zip(batch, final_states, counts):
                text = task_module.decode_state(state, harness)
                count = int(count)
                stats = {"nfe": count, "forward": count, "backward": 0, "forced": 0}
                rows.append(build_row(task_module, example, harness, text, state, stats))
        return rows

    rows = []
    iterator = tqdm(examples, desc="Base inference") if rank == 0 else examples
    for example in iterator:
        text, state, stats = base_sample(task_module, harness, example, config)
        rows.append(build_row(task_module, example, harness, text, state, stats))
    return rows


def run_bon(task_module, harness, examples, config, rank=0):
    cfg = value_guidance_config(config, "BoN")
    n = int(cfg.get("N", 1))
    generation_cfg = dict(config.get("generation", {}))
    batch_size = max(1, int(generation_cfg.get("batch_size", 64)))
    state_rollout = bool(generation_cfg.pop("state_rollout", False))
    generation_cfg.pop("batch_size", None)

    best_rows = [None for _ in examples]
    nfe_totals = [0 for _ in examples]
    step_totals = [0 for _ in examples]

    def keep_best(example_idx, row):
        best_row = best_rows[example_idx]
        if best_row is None or float(row.get("reward", 0.0)) > float(best_row.get("reward", 0.0)):
            best_rows[example_idx] = row

    if (hasattr(harness, "generate_batch") or hasattr(harness, "generate_batch_with_stats")) and not state_rollout:
        total = len(examples) * n
        starts = range(0, total, batch_size)
        iterator = tqdm(starts, desc="BoN inference", total=(total + batch_size - 1) // batch_size) if rank == 0 else starts
        for start in iterator:
            end = min(start + batch_size, total)
            indexed = [(flat_idx // n, examples[flat_idx // n]) for flat_idx in range(start, end)]
            prompts = [task_module.make_prompt(example) for _, example in indexed]
            generation_args = dict(generation_cfg)
            if "max_new_tokens" not in generation_args:
                generation_args["max_new_tokens"] = max(task_module.default_length(example) for _, example in indexed)
            samples = _generate_proposals(harness, prompts, generation_args)
            for (example_idx, example), sample in zip(indexed, samples):
                nfe_totals[example_idx] += int(sample["stats"]["nfe"])
                step_totals[example_idx] += int(sample["stats"].get("steps", sample["stats"]["nfe"]))
                keep_best(example_idx, build_row(task_module, example, harness, sample["output"], sample["state"], sample["stats"]))
    elif hasattr(task_module, "initial_state"):
        grouped = {}
        for example_idx, example in enumerate(examples):
            grouped.setdefault(int(task_module.default_length(example)), []).append((example_idx, example))
        total = sum(len(group) * n for group in grouped.values())
        progress = tqdm(total=(total + batch_size - 1) // batch_size, desc="BoN inference") if rank == 0 else None
        for length, group in grouped.items():
            group_total = len(group) * n
            for start in range(0, group_total, batch_size):
                end = min(start + batch_size, group_total)
                indexed = [group[flat_idx // n] for flat_idx in range(start, end)]
                states = [task_module.initial_state(example, harness) for _, example in indexed]
                configs = []
                for _, example in indexed:
                    prompt = task_module.make_prompt(example)
                    gen_cfg = dict(generation_cfg)
                    gen_cfg.setdefault("max_new_tokens", length)
                    configs.append({"prompt": prompt, **gen_cfg})
                final_states, counts = force_complete(harness, states, configs, return_counts=True)
                for (example_idx, example), state, count in zip(indexed, final_states, counts):
                    text = task_module.decode_state(state, harness)
                    count = int(count)
                    nfe_totals[example_idx] += count
                    step_totals[example_idx] += count
                    keep_best(
                        example_idx,
                        build_row(
                            task_module,
                            example,
                            harness,
                            text,
                            state,
                            {"forward": count, "backward": 0, "forced": 0, "nfe": count},
                        ),
                    )
                if progress is not None:
                    progress.update(1)
        if progress is not None:
            progress.close()
    else:
        iterator = tqdm(examples, desc="BoN inference") if rank == 0 else examples
        for example_idx, example in enumerate(iterator):
            for _ in range(n):
                text, state, stats = base_sample(task_module, harness, example, config)
                nfe_totals[example_idx] += int(stats.get("nfe", 1))
                step_totals[example_idx] += int(stats.get("steps", stats.get("nfe", 1)))
                keep_best(example_idx, build_row(task_module, example, harness, text, state, stats))

    rows = []
    for example_idx, (example, row) in enumerate(zip(examples, best_rows)):
        assert row is not None
        row["example"] = example_json(task_module, example)
        total_nfe = int(nfe_totals[example_idx] or n)
        row["stats"]["nfe"] = total_nfe
        row["stats"]["forward"] = total_nfe
        row["stats"].setdefault("backward", 0)
        row["stats"].setdefault("forced", 0)
        row["stats"]["bon_candidates"] = n
        row["stats"]["verifier_nfe"] = 0  # BoN ranks by exact reward.
        row["stats"]["steps"] = step_totals[example_idx]
        rows.append(row)
    return rows


def run_bon_mmr(task_module, harness, examples, config, rank=0):
    cfg = bon_mmr_config(config)
    archive = MoleculeArchive(cfg["mmr_lambda"], cfg["archive_size"],
                              cfg["fingerprint_radius"], cfg["fingerprint_bits"])
    counters = ("nfe", "forward", "backward", "steps", "forced")
    rows = []
    owners_per_batch = max(1, cfg["batch_size"] // cfg["N"])
    starts = range(0, len(examples), owners_per_batch)
    if rank == 0:
        starts = tqdm(starts, desc="BoN-MMR inference")
    for start in starts:
        owners = examples[start:start + owners_per_batch]
        pools = [[] for _ in owners]
        total = len(owners) * cfg["N"]
        for offset in range(0, total, cfg["batch_size"]):
            indices = [idx // cfg["N"] for idx in range(offset, min(offset + cfg["batch_size"], total))]
            batch = [owners[idx] for idx in indices]
            generation = {"steps": cfg["steps"], "temperature": cfg["temperature"],
                          "max_new_tokens": max(task_module.default_length(e) for e in batch)}
            samples = _generate_proposals(harness, [task_module.make_prompt(e) for e in batch], generation)
            if len(samples) != len(batch):
                raise RuntimeError("The proposal generator returned the wrong candidate count")
            for idx, example, sample in zip(indices, batch, samples):
                pools[idx].append(build_row(task_module, example, harness, sample["output"], sample["state"], sample["stats"]))
        # Update the archive in output order, including between owners in the same GPU batch.
        for pool in pools:
            selected = archive.select(pool)
            for key in counters:
                selected["stats"][key] = sum(int(row["stats"].get(key, 0)) for row in pool)
            selected["stats"]["sampler_candidates"] = cfg["N"]
            selected["stats"]["candidate_budget_failures"] = sum(int(row["stats"].get("budget_exhausted", False)) for row in pool)
            selected["sampler"] = "BoN-MMR"
            rows.append(selected)
    return rows


def run_diffusion_baseline(task_module, harness, examples, config, algorithm, rank=0):
    """Generate proposals, optionally select best-of-N, and charge every proposal."""
    cfg = diffusion_baseline_config(config, algorithm)
    sampler = {"ReMDM": sample_remdm, "Two-Temperatures": sample_two_temperatures,
               "Temperature": sample_temperature}[algorithm]
    best_rows = [None] * len(examples)
    counters = ("nfe", "forward", "backward", "steps", "forced",
                "unmasked_tokens", "remasked_tokens")
    totals = [{key: 0 for key in counters} for _ in examples]
    failures = [0] * len(examples)
    by_length = {}
    for idx, example in enumerate(examples):
        by_length.setdefault(task_module.default_length(example), []).extend(
            [(idx, example)] * cfg["N"]
        )
    for group in by_length.values():
        starts = range(0, len(group), cfg["batch_size"])
        if rank == 0:
            starts = tqdm(starts, desc=f"{algorithm} inference")
        for start in starts:
            batch = group[start:start + cfg["batch_size"]]
            samples = sampler(harness, task_module, [example for _, example in batch], cfg)
            for (idx, example), sample in zip(batch, samples):
                row = build_row(task_module, example, harness, sample["output"], sample["state"], sample["stats"])
                for key in counters:
                    totals[idx][key] += int(sample["stats"].get(key, 0))
                failures[idx] += int(sample["stats"].get("budget_exhausted", False))
                best = best_rows[idx]
                if best is None or row["reward"] > best["reward"]:
                    best_rows[idx] = row
    for idx, row in enumerate(best_rows):
        row["stats"].update(totals[idx])
        row["stats"]["sampler_candidates"] = cfg["N"]
        row["stats"]["candidate_budget_failures"] = failures[idx]
        row["sampler"] = algorithm
    return best_rows


def run_cars(task_module, harness, examples, config, rank=0):
    cfg = cars_config(config)
    cfg["progress"] = rank == 0
    cfg["progress_desc"] = "CARS inference"
    samples = sample_cars(harness, task_module, examples, config=cfg)
    rows = []
    for example, sample in zip(examples, samples):
        row = build_row(task_module, example, harness, sample["output"], sample["state"], dict(sample["stats"]))
        if "last_attempt_output" in sample:
            row["last_attempt_output"] = sample["last_attempt_output"]
        rows.append(row)
    return rows


def run_smc(task_module, harness, verifier, examples, config, rank=0):
    samples = sample_smc(harness, task_module, examples, verifier, smc_config(config))
    for sample in samples:
        sample["stats"]["smc_rank"] = rank
    return [build_row(task_module, example, harness, sample["output"], sample["state"], sample["stats"])
            for example, sample in zip(examples, samples)]


def _tree_rows(task_module, harness, verifier, examples, cfg):
    from rdkit import Chem

    def score_leaf(example, output):
        info = task_module.row_info(example, output)
        if info["valid"]:
            info["heavy_atoms"] = Chem.MolFromSmiles(info["canonical_smiles"]).GetNumHeavyAtoms()
        return info

    samples = iter_tree_samples(harness, task_module, examples, verifier, cfg, score_leaf=score_leaf)
    for i, sample in enumerate(samples):
        info = sample.get("info")
        if sample["stats"].get("tree_event") == "slot_end":
            info = dict(smiles="", canonical_smiles="", qed=0., valid=False, pass95=False, reward=0.)
        row = build_row(task_module, examples[sample.get("slot", i)], harness, sample["output"],
                        sample["state"], sample["stats"], qm9_info=info)
        if "heavy_atoms" not in row:
            row["heavy_atoms"] = Chem.MolFromSmiles(row["canonical_smiles"]).GetNumHeavyAtoms() if row["valid"] else None
        yield row


def run_tree_backtrack(task_module, harness, verifier, examples, config, ledger_path=None):
    rows = _tree_rows(task_module, harness, verifier, examples, tree_backtrack_config(config))
    if ledger_path is None:
        return list(rows)
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    completed = []
    with path.open("w", encoding="utf-8") as ledger:
        for row in rows:
            ledger.write(json.dumps(row, sort_keys=True) + "\n")
            if row["stats"]["tree_event"] == "slot_end":
                ledger.flush()
            completed.append(row)
    return completed


def run_value_guided(
    task_module,
    harness,
    verifier,
    examples,
    config,
    algorithm,
    rank=0,
):
    cfg = value_guidance_config(config, algorithm)
    maybe_set_forward_token_filter(task_module, harness, examples, cfg)
    cfg["progress"] = rank == 0
    cfg["progress_desc"] = f"{algorithm} inference"
    log_verifier = algorithm in {"VGB", "VGB-Momentum", "VGR"}
    verifier_counts = Counter()
    if log_verifier and verifier is not None:
        # QM9 loads a distinct example dict per slot. Also support in-memory
        # callers that reuse the very same dict for multiple unconditional slots.
        if len(set(map(id, examples))) != len(examples):
            examples = [dict(example) for example in examples]
        verifier = _CountingVerifier(verifier, verifier_counts)
    rows = []
    if algorithm in VGR_ALGORITHMS:
        sampling_fn = sample_vgr
    elif algorithm == "VGB":
        sampling_fn = sample_vgb
    elif algorithm == "VGB-Tree":
        sampling_fn = sample_vgb_tree
    else:
        sampling_fn = sample_vgb_momentum
    grouped = {}
    for idx, example in enumerate(examples):
        grouped.setdefault(int(task_module.default_length(example)), []).append((idx, example))
    # Active tree memory must see the original slot order across all lengths.
    if len(grouped) <= 1 or (algorithm == "VGB-Tree" and (cfg["memory"] or cfg["exclusion"])):
        samples = sampling_fn(harness, task_module, examples, verifier=verifier, config=cfg)
    else:
        samples = [None for _ in examples]
        for length, group in grouped.items():
            group_indices = [idx for idx, _ in group]
            group_examples = [example for _, example in group]
            group_cfg = dict(cfg, length=length)
            group_samples = sampling_fn(harness, task_module, group_examples, verifier=verifier, config=group_cfg)
            for idx, sample in zip(group_indices, group_samples):
                samples[idx] = sample
        if any(sample is None for sample in samples):
            raise RuntimeError("value-guided sampling function did not return a sample for every example")
    for example, sample in zip(examples, samples):
        text = sample["output"]
        stats = dict(sample.get("stats", {}))
        if log_verifier:
            stats["verifier_nfe"] = verifier_counts[id(example)]
        rows.append(build_row(task_module, example, harness, text, sample.get("state"), stats,
                              qm9_info=sample.get("info") if algorithm == "VGB-Tree" else None))
    return rows


def wait_for_rank_outputs(output, world_size, timeout_sec=86400.0):
    deadline = time.time() + timeout_sec
    missing = [f"{output}.rank{rank:05d}.tmp.done" for rank in range(world_size)]
    while missing:
        missing = [path for path in missing if not os.path.exists(path)]
        if not missing:
            return
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out waiting for distributed outputs: {missing}")
        time.sleep(1.0)


def collect_rows(rows, output, dist_info):
    if not dist_info.get("distributed"):
        if output:
            write_jsonl(output, rows)
        return rows
    rank = int(dist_info["rank"])
    world_size = int(dist_info["world_size"])
    if output:
        part_path = f"{output}.rank{rank:05d}.tmp"
        write_jsonl(part_path, rows)
        done_path = f"{part_path}.done"
        write_jsonl(done_path, [{"rank": rank, "rows": len(rows)}])
        if rank != 0:
            return []
        wait_for_rank_outputs(output, world_size)
        merged = []
        for part_rank in range(world_size):
            part_path = f"{output}.rank{part_rank:05d}.tmp"
            done_path = f"{part_path}.done"
            merged.extend(read_jsonl(part_path))
            os.remove(part_path)
            os.remove(done_path)
        write_jsonl(output, merged)
        return merged
    gathered = gather_objects(rows, dist_info)
    if rank != 0:
        return []
    return [row for part in gathered for row in part]


def main(args: argparse.Namespace):
    import task as task_module
    from harness import load as load_qm9_harness
    from utils import load_config, repo_root

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root() / config_path
    config = load_config(config_path)
    task_name = str(config.get("task", args.task)).lower()
    if task_name != "qm9":
        raise ValueError("This entry point supports only the qm9 task.")
    if args.seed is not None:
        config["seed"] = args.seed
    if args.steps is not None:
        if args.steps <= 0:
            raise ValueError("--steps must be positive")
        if args.algorithm not in DIFFUSION_BASELINES | {"Base", "BoN", "BoN-MMR", "SMC"}:
            raise ValueError("--steps applies to the diffusion proposal samplers and BoN methods")
        config.setdefault("generation", {})["steps"] = args.steps
        if args.algorithm in DIFFUSION_BASELINES | {"SMC"}:
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})["steps"] = args.steps
        elif args.algorithm == "BoN-MMR":
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})["steps"] = args.steps
    if args.token_temperature is not None:
        if not math.isfinite(args.token_temperature) or args.token_temperature < 0:
            raise ValueError("--token-temperature must be finite and nonnegative")
        if args.algorithm in DIFFUSION_BASELINES:
            key = "token_temperature" if args.algorithm == "Two-Temperatures" else "temperature"
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})[key] = args.token_temperature
        elif args.algorithm in {"Base", "BoN"}:
            config.setdefault("generation", {})["temperature"] = args.token_temperature
        elif args.algorithm in {"BoN-MMR", "CARS", "VGR-SWR", "SMC", "Tree-Backtrack"}:
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})["temperature"] = args.token_temperature
        else:
            value_guidance_section(config)["temperature"] = args.token_temperature
    if args.mmr_lambda is not None or args.archive_size is not None:
        if args.algorithm != "BoN-MMR":
            raise ValueError("MMR options require --algorithm BoN-MMR")
        section = config.setdefault("algorithms", {}).setdefault(args.algorithm, {})
        if args.mmr_lambda is not None:
            section["mmr_lambda"] = args.mmr_lambda
        if args.archive_size is not None:
            section["archive_size"] = args.archive_size
    if args.position_temperature is not None or args.two_temperatures_mode is not None:
        if args.algorithm != "Two-Temperatures":
            raise ValueError("Position temperature and TLC/TCT mode require Two-Temperatures")
        section = config.setdefault("algorithms", {}).setdefault(args.algorithm, {})
        if args.position_temperature is not None:
            section["position_temperature"] = args.position_temperature
        if args.two_temperatures_mode is not None:
            section["mode"] = args.two_temperatures_mode
    if args.remdm_eta is not None or args.remdm_schedule is not None:
        if args.algorithm != "ReMDM":
            raise ValueError("ReMDM options require --algorithm ReMDM")
        section = config.setdefault("algorithms", {}).setdefault(args.algorithm, {})
        if args.remdm_eta is not None:
            section["eta"] = args.remdm_eta
        if args.remdm_schedule is not None:
            section["schedule"] = args.remdm_schedule
    smc_options = {"num_particles": getattr(args, "particles", None),
                   "output_mode": getattr(args, "smc_output_mode", None),
                   "ess_threshold": getattr(args, "smc_ess_threshold", None),
                   "resampling": getattr(args, "smc_resampling", None),
                   "terminal_resample": getattr(args, "smc_terminal_resample", None)}
    if any(value is not None for value in smc_options.values()):
        if args.algorithm != "SMC":
            raise ValueError("SMC options require --algorithm SMC")
        config.setdefault("algorithms", {}).setdefault("SMC", {}).update(
            {key: value for key, value in smc_options.items() if value is not None})
    tree_options = {key: getattr(args, f"tree_{key}", None)
                    for key in ("cache", "exclusion", "backtracking", "reveal_policy", "backtrack_trigger", "budget")}
    if any(value is not None for value in tree_options.values()):
        if args.algorithm != "Tree-Backtrack":
            raise ValueError("Tree search options require --algorithm Tree-Backtrack")
        config.setdefault("algorithms", {}).setdefault("Tree-Backtrack", {}).update(
            {key: value for key, value in tree_options.items() if value is not None})
    if args.count is not None:
        config.setdefault("data", {})["count"] = int(args.count)
    vgb_tree_options = {key: getattr(args, f"vgb_tree_{key}", None) for key in ("memory", "exclusion", "novelty")}
    if any(v is not None for v in vgb_tree_options.values()):
        if args.algorithm != "VGB-Tree":
            raise ValueError("VGB-Tree switches require --algorithm VGB-Tree")
        config.setdefault("algorithms", {}).setdefault("VGB-Tree", {}).update(
            {k: v for k, v in vgb_tree_options.items() if v is not None})
    value_guidance_cfg = value_guidance_section(config)
    apply_budget_overrides(config,args.algorithm,n=args.N,max_steps_multiplier=args.max_steps_multiplier,)
    if args.algorithm == "SMC":
        smc_config(config)
    elif args.algorithm == "Tree-Backtrack":
        if args.K is not None:
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})["shortlist"] = int(args.K)
        tree_backtrack_config(config)
    elif args.algorithm in DIFFUSION_BASELINES:
        diffusion_baseline_config(config, args.algorithm)  # Validate before loading weights.
    elif args.algorithm == "BoN-MMR":
        bon_mmr_config(config)
    if args.K is not None and args.algorithm != "Tree-Backtrack":
        if args.algorithm == "SMC":
            raise ValueError("SMC uses --particles; --K belongs to value-guided candidate methods")
        value_guidance_cfg["K"] = args.K if str(args.K).lower() == "all" else int(args.K)
        if args.algorithm == "VGR-SWR":
            config.setdefault("algorithms", {}).setdefault(args.algorithm, {})["K"] = value_guidance_cfg["K"]
    if args.algorithm in {"VGR-SWR", "VGB-Tree"}:
        value_guidance_config(config, args.algorithm)
    if args.output is not None:
        config["output"] = args.output
    if args.verifier is not None:
        config.setdefault("verifier", {})["checkpoint"] = args.verifier
    dist_info = init_distributed()
    seed = config.get("seed")
    if seed is not None and dist_info.get("distributed"):
        seed = int(seed) + int(dist_info["rank"])
    set_seed(seed)
    logger = setup_logging(config.get("logging", {}).get("level", "INFO"))

    device = args.device or dist_info.get("device")
    try:
        if args.algorithm in {"BoN-MMR", "Tree-Backtrack", "VGB-Tree"} and dist_info.get("distributed"):
            raise ValueError(f"{args.algorithm} requires one process so the archive is global to the run")
        examples = load_examples(task_module, config)
        count = config.get("data", {}).get("count")
        if count is not None and int(count) >= 0:
            examples = examples[:int(count)]
        examples = shard_items(examples, dist_info)

        model_config = {key: value for key, value in config.get("model", {}).items() if value is not None}
        for key in ("model_name", "tokenizer_path"):
            path = Path(model_config[key])
            if not path.is_absolute():
                path = repo_root() / path
            model_config[key] = str(path)
        harness = load_qm9_harness(device=device, **model_config)

        rank = int(dist_info["rank"])
        verifier = None
        anytime = args.algorithm == "Tree-Backtrack" and tree_backtrack_config(config)["budget"] is not None
        if anytime:
            output = resolve_output(config, task_name, args.algorithm, args.stage)
        sampling_started = time.perf_counter()
        if args.algorithm == "Base":
            rows = run_base(task_module, harness, examples, config, rank=rank)
        elif args.algorithm == "BoN":
            rows = run_bon(task_module, harness, examples, config, rank=rank)
        elif args.algorithm == "BoN-MMR":
            rows = run_bon_mmr(task_module, harness, examples, config, rank=rank)
        elif args.algorithm == "CARS":
            rows = run_cars(task_module, harness, examples, config, rank=rank)
        elif args.algorithm in DIFFUSION_BASELINES:
            rows = run_diffusion_baseline(task_module, harness, examples, config, args.algorithm, rank=rank)
        else:
            from verifier import load as load_qm9_verifier

            verifier_config = {key: value for key, value in config.get("verifier", {}).items() if value is not None}
            if verifier_config.get("checkpoint"):
                checkpoint = Path(verifier_config["checkpoint"])
                if not checkpoint.is_absolute():
                    checkpoint = repo_root() / checkpoint
                verifier_config["checkpoint"] = str(checkpoint)
            verifier = load_qm9_verifier(harness=harness, device=device, **verifier_config)
            sampling_started = time.perf_counter()
            if args.algorithm == "SMC":
                rows = run_smc(task_module, harness, verifier, examples, config, rank=rank)
            elif args.algorithm == "Tree-Backtrack":
                rows = run_tree_backtrack(task_module, harness, verifier, examples, config,
                                          ledger_path=output if anytime else None)
            else:
                rows = run_value_guided(task_module, harness, verifier, examples, config, args.algorithm, rank=rank)

        work = gather_objects({
            "sampling_seconds": time.perf_counter() - sampling_started,
            "verifier_evaluations": getattr(verifier, "num_state_evaluations", 0),
        }, dist_info)
        if not anytime:
            output = resolve_output(config, task_name, args.algorithm, args.stage)
            rows = collect_rows(rows, output, dist_info)
        if int(dist_info["rank"]) != 0:
            return
        if output:
            logger.info("wrote %d rows to %s", len(rows), output)
            if args.algorithm == "BoN-MMR":
                archive = sorted({row["canonical_smiles"] for row in rows if row.get("valid") and row.get("pass95")})
                Path(output).with_suffix(".archive.json").write_text(json.dumps({"canonical_smiles": archive}, indent=2) + "\n")

        molecules = [r for r in rows if r["stats"]["tree_event"] == "pass"] if anytime else rows
        metrics = task_module.metrics(molecules)
        metrics = add_nfe_metrics(metrics, rows)
        metrics["algorithm"] = args.algorithm
        metrics["seed"] = seed
        metrics["sampling_seconds"] = max(item["sampling_seconds"] for item in work)
        metrics["verifier_evaluations"] = sum(item["verifier_evaluations"] for item in work)
        metrics["total_model_nfe"] = sum(float(row.get("stats", {}).get("nfe", 0)) for row in rows)
        if args.algorithm in {"VGB", "VGB-Momentum", "VGB-Tree", "VGR", "BoN", "Tree-Backtrack"}:
            metrics["verifier_nfe"] = sum(row["stats"]["verifier_nfe"] for row in rows)
            if metrics["verifier_nfe"] != metrics["verifier_evaluations"]:
                message = f"{args.algorithm} row costs disagree with the verifier's evaluation counter"
                if args.algorithm in {"Tree-Backtrack", "VGB-Tree"}:
                    raise RuntimeError(message)
                # Baseline logging is diagnostic only; never fail a finished run over it.
                metrics["verifier_nfe_mismatch"] = True
                logger.warning(message)
        if args.algorithm == "VGB-Tree":
            metrics["sampler_config"] = value_guidance_config(config, args.algorithm)
            for key in TREE_COUNTERS:
                metrics[key] = sum(row["stats"][key] for row in rows)
        elif args.algorithm == "SMC":
            metrics["sampler_config"] = smc_config(config)
            metrics["smc_resampling_events"] = sum(row["stats"]["smc_resampling_events"] for row in rows)
            metrics["cost_scope"] = "Model NFE with verifier rows reported separately; shared populations charged in full before their first output"
        elif args.algorithm == "Tree-Backtrack":
            metrics["sampler_config"] = tree_backtrack_config(config)
            metrics["u95_le9"] = len({row["canonical_smiles"] for row in rows
                                      if row["pass95"] and row["heavy_atoms"] <= 9})
            metrics["heavy_atom_histogram_valid"] = dict(Counter(row["heavy_atoms"] for row in rows if row["valid"]))
            if anytime:
                metrics.update(num_slots=len(examples), num_records=len(rows),
                               cost_scope="Batched work charged before discoveries, residual work on slot_end")
                metrics["model_nfe_per_slot"] = metrics["total_model_nfe"] / len(examples) if examples else None
                per_pass = metrics["total_model_nfe"] / len(molecules) if molecules else None
                metrics.update(nfe_mean=per_pass, raw_nfe=per_pass)
                metrics.pop("nfe_median", None)
                counters = ("scorer_evaluations", "canonical_duplicates", "invalid_leaves",
                            "model_batches", "verifier_batches")
            else:
                counters = ("model_cache_hits", "verifier_cache_hits", "cache_hits", "scorer_evaluations",
                            "canonical_duplicates", "excluded_tokens", "backward", "partial_backtracks")
            for key in counters:
                metrics[key] = sum(row["stats"].get(key, 0) for row in rows)
        elif args.algorithm in DIFFUSION_BASELINES:
            metrics["sampler_config"] = diffusion_baseline_config(config, args.algorithm)
        elif args.algorithm == "BoN-MMR":
            metrics["sampler_config"] = bon_mmr_config(config)
            metrics["archive_duplicates_selected"] = sum(int(row["selection"]["archive_duplicate"]) for row in rows)
            metrics["archive_unique_size"] = len({row["canonical_smiles"] for row in rows if row.get("valid") and row.get("pass95")})
        elif args.algorithm == "VGR-SWR":
            metrics["sampler_config"] = value_guidance_config(config, args.algorithm)
            metrics["candidate_proposals"] = sum(row["stats"].get("candidate_proposals", 0) for row in rows)
            metrics["candidate_duplicates"] = sum(row["stats"].get("candidate_duplicates", 0) for row in rows)
        log_metrics(metrics, logger)
    finally:
        cleanup_distributed(dist_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/qm9/qm9_inference.yaml", help="Path to the inference YAML config.")
    parser.add_argument("--task", default="qm9", choices=["qm9"], help="QM9 inference task.")
    parser.add_argument("--stage", default="inference", choices=["inference", "rollout", "verifier_training"], help=argparse.SUPPRESS)
    parser.add_argument("--algorithm", default="Base", choices=sorted(ALGORITHMS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--N", type=int, default=None, help="BoN/new-baseline candidate count or CARS/VGB budget multiplier.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="Diffusion steps / TLC-TCT forward-pass cap.")
    parser.add_argument("--token-temperature", type=float, default=None)
    parser.add_argument("--position-temperature", type=float, default=None)
    parser.add_argument("--particles", type=int, default=None, help="SMC population size; last group may be smaller.")
    parser.add_argument("--smc-output-mode", choices=["population", "weighted_one"],
                        help="Return all terminal particles or one weighted draw per independent population.")
    parser.add_argument("--smc-ess-threshold", type=float, default=None)
    parser.add_argument("--smc-resampling", choices=["systematic", "multinomial"], default=None)
    parser.add_argument("--smc-terminal-resample", action=argparse.BooleanOptionalAction, default=None)
    for key in ("cache", "exclusion", "backtracking"):
        parser.add_argument(f"--tree-{key}", action=argparse.BooleanOptionalAction, default=None)
    for key in ("memory", "exclusion", "novelty"):
        parser.add_argument(f"--vgb-tree-{key}", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--tree-reveal-policy", choices=["prefix", "confidence"])
    parser.add_argument("--tree-budget", type=int, help="Enable anytime Tree with this many model rows per slot.")
    parser.add_argument("--tree-backtrack-trigger", choices=["terminal", "drawdown"])
    parser.add_argument("--mmr-lambda", type=float, default=None)
    parser.add_argument("--archive-size", type=int, default=None, help="Fingerprint archive capacity; 0 keeps all. Canonical memory is unbounded.")
    parser.add_argument("--two-temperatures-mode", choices=["tlc", "tct"], default=None)
    parser.add_argument("--remdm-eta", type=float, default=None)
    parser.add_argument("--remdm-schedule", choices=["rescale", "cap"], default=None)
    parser.add_argument("--K", default=None)
    parser.add_argument("--max-steps-multiplier", type=int, default=None, help="Set the CARS/VGB/Tree-Backtrack move budget multiplier.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--verifier", default=None)
    main(parser.parse_args())
