"""Run one resumable problem shard of the Base MATH experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from ..assets import verify_weights
from ..experiment import atomic_text, source_digest
from ..llada_pilot import load_model
from .backbone import MathHarness, benchmark
from .compute import clock
from .data import BASE, SEED, digest, read_rows, seed_for, stratified, write_rows
from .decoder import BASELINES, BLOCK, MC_DRAWS, MC_STEPS, ORACLE_WALKS, RATIOS, decode, mc_value
from .grading import GRADER, correct, reasoning_key
from .prompt import encode

DATASETS = dict(baseline="eval200", guided="eval200", oracle="oracle50", calibrate="oracle50",
                rollout="train", pilot="pilot10")


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def prompt_digest(prompt):
    return hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest()


def freeze(path, metadata):
    if path.exists():
        if read_json(path) != metadata:
            raise ValueError(f"Protocol changed in {path.parent}. Use a fresh run ID.")
    else:
        write_json(path, metadata)


def asset_cases(assets, name, manifest):
    path = assets / f"{name}.jsonl"
    if digest(path) != manifest["files"][path.name]:
        raise ValueError(f"{path} differs from the asset manifest.")
    return read_rows(path)


def load_assets(assets):
    manifest = read_json(assets / "assets.json")
    if manifest.get("base_model") != BASE:
        raise ValueError("Expected a frozen LLaDA-8B-Base snapshot from the Base-only B0 asset job.")
    return manifest, verify_weights(Path(manifest["base_checkpoint"]))


def train_cases(cases, heldout, size, seed):
    seen = {" ".join(row["problem"].split()) for row in heldout}
    eligible = []
    for row in cases:
        text = " ".join(row["problem"].split())
        if row["reference_available"] and text not in seen:
            eligible.append(row)
            seen.add(text)
    return stratified(eligible, size, seed)


def arms(mode, budget):
    splits = (budget // 4, budget // 2)
    if mode == "baseline":
        return [[arm, 0] for arm in BASELINES]
    if mode == "guided":
        return [["bon", 0]] + [[arm, cap] for arm in ("vgb", "vgb_momentum") for cap in splits]
    if mode == "oracle":
        return [[arm, cap] for arm in ("vgb_oracle", "vgb_short") for cap in splits]
    if mode == "pilot":
        return [["base", 0], ["tlc", 0]]
    return []


def code_digest():
    sha = hashlib.sha256(source_digest().encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name != "test_math.py":
            sha.update(path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def check_task(path, problem_id, plan):
    rows = read_rows(path)
    draws = range(plan["draws"])
    if plan["arms"]:
        expected = {(arm, cap, draw) for arm, cap in plan["arms"] for draw in draws}
        keys = [(row["arm"], row["search_cap"], row["draw"]) for row in rows]
        if any(row["model_nfe"] - row["oracle_nfe"] != plan["budget"] for row in rows):
            raise ValueError(f"Unmatched denoiser ledger in {path}")
    elif plan["mode"] == "calibrate":
        expected = {(ratio, draw) for ratio in RATIOS for draw in draws}
        keys = [(row["mask_ratio"], row["draw"]) for row in rows]
    else:
        expected = set(draws)
        keys = [row["draw"] for row in rows]
    if (set(keys) != expected or len(keys) != len(set(keys)) or any(row["id"] != problem_id for row in rows)):
        raise ValueError(f"Incomplete or mismatched task in {path}")
    return rows


def completed_shards(root):
    paths = sorted(root.glob("shard-*/plan.json"))
    if not paths:
        raise FileNotFoundError(f"No shard plans in {root}")
    protocol = read_json(paths[0])["protocol"]
    expected = set(range(protocol["shards"]))
    seen_ids = set()
    for path in paths:
        run = read_json(path)
        if run["protocol"] != protocol or run["shard"] not in expected:
            raise ValueError(f"Shard protocol or index mismatch in {path}")
        expected.remove(run["shard"])
        for index, problem_id in enumerate(run["ids"]):
            if problem_id in seen_ids:
                raise ValueError(f"Duplicated problem {problem_id}")
            seen_ids.add(problem_id)
            yield protocol, check_task(path.parent / "tasks" / f"{index}.jsonl", problem_id, protocol)
    if expected or len(seen_ids) != protocol["size"]:
        raise ValueError(f"Incomplete run in {root}, missing shards {sorted(expected)}")


@torch.inference_mode()
def task_rows(model, tokenizer, prompt, mask_id, example, plan, values, prm):
    answer = example["answer"]
    length, mode, budget = (plan[key] for key in ("length", "mode", "budget"))
    shared = {key: example[key] for key in ("id", "subject", "level")}
    for draw in range(plan["draws"]):
        seed = seed_for(plan["seed"], example["id"], draw)
        common = dict(shared, draw=draw, seed=seed)
        if mode in ("rollout", "calibrate"):
            block = length if draw % 2 else BLOCK
            harness = MathHarness(model, tokenizer, prompt, mask_id, budget)
            harness.capture_masks = {round(length * ratio) for ratio in RATIOS}
            start = clock(harness.device)
            final, costs = decode(harness, example, "base", length, seed, block_size=block)
            passed = correct(harness.decode_state(final), answer)
            seconds = clock(harness.device) - start
            if harness.capture_masks:
                raise RuntimeError(f"Base trajectory missed mask counts {harness.capture_masks}")
            states = [harness.snapshots[round(length * ratio)] for ratio in RATIOS]
            if mode == "rollout":
                yield dict(common, states=states, correct=passed, trajectory_block_size=block,
                           model_nfe=costs["model_nfe"], rollout_seconds=seconds)
                continue
            start = clock(harness.device)
            features = harness.extract(states)
            feature_seconds = (clock(harness.device) - start) / len(states)
            scores, score_seconds = {}, {}
            for name, value in values.items():
                start = clock(harness.device)
                scores[name] = value.predict(features)
                score_seconds[name] = (clock(harness.device) - start) / len(states)
            if prm is not None:
                start = clock(harness.device)
                scores["prm"] = prm(example, states, harness)
                score_seconds["prm"] = (clock(harness.device) - start) / len(states)
            mc = MathHarness(model, tokenizer, prompt, mask_id, len(states) * MC_DRAWS * plan["mc_steps"])
            for index, (ratio, state) in enumerate(zip(RATIOS, states)):
                before = mc.nfe
                hits = mc_value(mc, state, answer, plan["mc_steps"], seed_for(seed, ratio))
                yield dict(common, mask_ratio=ratio, scores={name: score[index] for name, score in scores.items()},
                           mc_correct=hits, mc_draws=MC_DRAWS, v_mc=hits / MC_DRAWS,
                           feature_seconds=feature_seconds, score_seconds=score_seconds,
                           mc_nfe=mc.nfe - before, trajectory_nfe=budget if index == 0 else 0)
            continue
        for arm, cap in plan["arms"]:
            harness = MathHarness(model, tokenizer, prompt, mask_id, budget)
            start = clock(harness.device)
            verifier = next(iter(values.values()), None)
            state, costs = decode(harness, example, arm, length, seed, cap, verifier, plan["mc_steps"],
                                  plan["oracle_walks"], plan["bon_n"])
            text = harness.decode_state(state)
            eos = tokenizer.eos_token_id
            live = state[:state.index(eos)] if eos in state else state
            passed = correct(text, answer)
            seconds = clock(harness.device) - start
            reward = harness.reward_cost.report(plan["timing"])
            yield dict(common, arm=arm, search_cap=cap, length=length, passed=passed,
                       completion=text, live_tokens=live, ended=eos in state,
                       reasoning=reasoning_key(text) if passed else None, wall_seconds=seconds, **costs, **reward)


def run(args):
    from .verifier import load_prm, load_value, value_metadata

    manifest, checkpoint = load_assets(args.assets)
    cohort = DATASETS[args.mode]
    cases = asset_cases(args.assets, cohort, manifest)
    if args.mode == "rollout":
        cases = train_cases(cases, asset_cases(args.assets, "math500", manifest), args.train_problems, args.seed)
    out = args.out / f"shard-{args.shard}"
    tasks = out / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    scale_metadata = [value_metadata(path, checkpoint, args.length) for path in args.value]
    scales = {str(meta["train_states"]): meta for meta in scale_metadata}
    if len(scales) != len(scale_metadata):
        raise ValueError("Each value-model scale can appear only once in a run.")
    assets_sha = digest(args.assets / "assets.json")
    if any(meta["assets_sha256"] != assets_sha or meta["grader"] != GRADER for meta in scales.values()):
        raise ValueError("The value model was trained with different data or grading assets.")
    timing = read_json(args.timing) if args.timing else None
    if timing and (timing["length"] != args.length or timing["checkpoint"] != str(checkpoint)
                   or timing["seconds_per_nfe"] <= 0 or timing["shared_seconds_per_row"] < 0):
        raise ValueError("The timing reference differs from the decode configuration.")
    if timing and any({meta["rollout_gpu"], meta["feature_gpu"]} != {timing["gpu"]} for meta in scales.values()):
        raise ValueError("Training and evaluation timing must use the same GPU model for backbone rows.")
    selected = cases[args.shard::args.shards]
    path = out / "plan.json"
    model = None
    if args.mode == "pilot":
        if path.exists():
            timing = read_json(path)["protocol"]["timing"]
        else:
            model, tokenizer, mask_id, model_meta = load_model(checkpoint)
            model.requires_grad_(False)
            device = next(model.parameters()).device
            harnesses = [MathHarness(model, tokenizer, encode(tokenizer, row["problem"], device), mask_id, 0)
                         for row in selected[:3]]
            timing = dict(benchmark(harnesses, args.length), checkpoint=str(checkpoint),
                          gpu=model_meta["gpu"], length=args.length)
        write_json(args.out / "timing.json", timing)
    plan = dict(mode=args.mode, cohort=cohort, model=BASE, checkpoint=str(checkpoint), grader=GRADER,
                asset_sha256=assets_sha, code_sha256=code_digest(), seed=args.seed,
                length=args.length, budget=args.budget, draws=args.draws, shards=args.shards, size=len(cases),
                arms=arms(args.mode, args.budget), timing=timing, values=scales, prm=args.prm,
                mc_steps=args.mc_steps, oracle_walks=args.oracle_walks, bon_n=args.bon_n)
    freeze(path, dict(protocol=plan, shard=args.shard, ids=[row["id"] for row in selected]))
    pending = []
    for index, example in enumerate(selected):
        dest = tasks / f"{index}.jsonl"
        if dest.exists():
            check_task(dest, example["id"], plan)
        else:
            pending.append((dest, example))
    if not pending:
        print(f"Completed shard {out}; nothing to resume.", flush=True)
        return
    if model is None:
        model, tokenizer, mask_id, model_meta = load_model(checkpoint)
        model.requires_grad_(False)
        device = next(model.parameters()).device
    if timing and model_meta["gpu"] != timing["gpu"]:
        raise ValueError("Use a timing reference from the same GPU model.")
    freeze(out / "model.json", model_meta)
    values = {str(meta["train_states"]): load_value(path, meta, device)
              for path, meta in zip(args.value, scale_metadata)}
    prm = load_prm(args.prm, device) if args.prm else None
    for dest, example in pending:
        start = time.perf_counter()
        prompt = encode(tokenizer, example["problem"], device)
        prompt_sha = prompt_digest(prompt)
        rows = [dict(row, gpu=model_meta["gpu"], prompt_ids_sha256=prompt_sha, prompt_tokens=prompt.shape[1])
                for row in task_rows(model, tokenizer, prompt, mask_id, example, plan, values, prm)]
        write_rows(dest, rows)
        print(f"{example['id']} {len(rows)} rows, {time.perf_counter() - start:.2f}s", flush=True)
        if args.mode == "pilot":
            base = [row["passed"] for row in rows if row["arm"] == "base"]
            print(f"Pilot Base 4-shot {example['id']}: {sum(base)}/{len(base)} correct", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value", type=Path, action="append", default=[])
    parser.add_argument("--prm")
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--length", type=int, choices=(256, 512), default=256)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-problems", type=int, default=4096)
    parser.add_argument("--mc-steps", type=int, default=MC_STEPS)
    parser.add_argument("--oracle-walks", type=int, default=ORACLE_WALKS)
    parser.add_argument("--bon-n", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    args.budget = args.length if args.budget is None else args.budget
    blocks = args.length // BLOCK
    if (not 0 <= args.shard < args.shards or min(args.draws, args.train_problems, args.mc_steps,
                                                args.oracle_walks, args.bon_n) < 1
            or not blocks <= args.budget <= args.length):
        parser.error("Invalid dimensions, budget, or shard.")
    if args.mode in ("rollout", "calibrate") and (args.budget % blocks or args.length % args.budget):
        parser.error("Snapshot schedules need a budget evenly divisible across blocks and into length.")
    if args.mode in ("guided", "oracle") and (len(args.value) != 1 or args.budget // 2 < blocks):
        parser.error("Guided and oracle runs need one value model and enough completion steps for every block.")
    if args.mode == "guided" and (args.bon_n < 2 or args.budget // args.bon_n < blocks):
        parser.error("BoN needs at least two candidates with enough steps to fill every block.")
    if args.mode == "calibrate" and not args.value:
        parser.error("Calibration needs at least one value model.")
    if args.value and args.mode in ("baseline", "pilot", "rollout"):
        parser.error("Only guided, oracle and calibration modes take --value.")
    if args.mode in ("baseline", "guided", "oracle") and not args.timing:
        parser.error("Evaluation requires the pilot's --timing reference.")
    if args.mode == "pilot" and (args.shards != 1 or args.timing):
        parser.error("The pilot measures its own timing on one shard.")
    if args.prm and args.mode != "calibrate":
        parser.error("--prm applies only to calibration.")
    run(args)


if __name__ == "__main__":
    main()
