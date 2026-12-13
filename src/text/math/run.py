"""Run one resumable problem shard of the LLaDA MATH experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from ..assets import verify_weights
from ..experiment import atomic_text, source_digest
from ..llada_pilot import load_model
from .data import digest, read_rows, seed_for, stratified, write_rows
from .decoder import (BASELINES, BLOCK, MC_DRAWS, ORACLE_REMASK, ORACLE_STEPS, RATIOS, VALUES_PER_MOVE,
                      MathHarness, decode, mc_value)
from .grading import GRADER, correct, reasoning_key
from .prompt import encode

INSTRUCT_REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
DATASETS = {"baseline": "eval200", "guided": "eval200", "repeat": "eval200",
            "oracle": "oracle50", "calibrate": "oracle50", "rollout": "train", "pilot": "pilot10"}


def resolve_checkpoint(assets, kind):
    if kind == "base":
        return verify_weights(Path(assets["base_checkpoint"]))
    cache = Path(os.environ["HF_HOME"])
    snapshot = cache / "hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots" / INSTRUCT_REVISION
    return verify_weights(Path(os.getenv("MATH_INSTRUCT_CHECKPOINT") or snapshot))


def arms(mode, budget):
    base = [(policy, 0) for policy in BASELINES]
    guided = [(policy, cap) for policy in ("vgb", "vgb_momentum") for cap in (budget // 4, budget // 2)]
    return {
        "baseline": base, "guided": guided, "repeat": base + guided,
        "oracle": [("base", 0), ("vgb", budget // 2), ("vgb_short", budget // 2),
                   ("vgb_oracle", budget // 2), ("vgb_oracle_constant", budget // 2)],
        "pilot": [("base", 0), ("tlc", 0)],
    }.get(mode, [])


def code_digest():
    paths = sorted(Path(__file__).parent.glob("*.py"))
    paths.append(Path(__file__).resolve().parents[2] / "qm9" / "verifier.py")
    sha = hashlib.sha256(source_digest().encode())
    for path in paths:
        if path.name != "test_math.py":
            sha.update(path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def expected_rows(plan):
    if plan["arms"]:
        return {(arm, cap, draw) for arm, cap in plan["arms"] for draw in range(plan["draws"])}
    if plan["mode"] == "calibrate":
        return {(ratio, draw) for ratio in RATIOS for draw in range(plan["draws"])}
    return set(range(plan["draws"]))


def check_task(path, problem_id, plan):
    rows = read_rows(path)
    if plan["arms"]:
        keys = [(row["arm"], row["search_cap"], row["draw"]) for row in rows]
        if any(row["model_nfe"] != plan["budget"] for row in rows):
            raise ValueError(f"Unmatched denoiser cost in {path}")
    elif plan["mode"] == "calibrate":
        keys = [(row["mask_ratio"], row["draw"]) for row in rows]
    else:
        keys = [row["draw"] for row in rows]
    if (set(keys) != expected_rows(plan) or len(keys) != len(set(keys))
            or any(row["id"] != problem_id for row in rows)):
        raise ValueError(f"Incomplete or mismatched task in {path}")
    return rows


def completed_shards(root):
    plans = sorted(root.glob("shard-*/plan.json"))
    if not plans:
        raise FileNotFoundError(f"No shard plans in {root}")
    first = json.loads(plans[0].read_text())
    protocol = first["protocol"]
    expected = set(range(protocol["shards"]))
    seen_ids = set()
    for path in plans:
        run = json.loads(path.read_text())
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


def snapshots(model, tokenizer, prompt, mask_id, example, plan, seed, block_size):
    harness = MathHarness(model, tokenizer, prompt, mask_id, plan["budget"])
    harness.capture_masks = {round(plan["length"] * ratio) for ratio in RATIOS}
    final, costs = decode(harness, example, "base", plan["length"], seed, block_size=block_size)
    if harness.capture_masks:
        raise RuntimeError(f"Base trajectory missed mask counts {harness.capture_masks}")
    return harness, final, costs


def task_rows(model, tokenizer, prompt, mask_id, example, plan, verifier):
    answer = example["answer"]
    length, mode = plan["length"], plan["mode"]
    shared = {key: example[key] for key in ("id", "subject", "level")}
    for draw in range(plan["draws"]):
        seed = seed_for(plan["seed"], example["id"], draw)
        common = dict(shared, draw=draw, seed=seed)
        if mode in ("rollout", "calibrate"):
            snapshot_block = length if draw % 2 else BLOCK
            # Both snapshots share the same mask ratios and expose different reveal orders.
            common["trajectory_block_size"] = snapshot_block
            harness, final, costs = snapshots(model, tokenizer, prompt, mask_id, example, plan, seed,
                                              snapshot_block)
            states = [harness.snapshots[round(length * ratio)] for ratio in RATIOS]
            if mode == "rollout":
                eos = tokenizer.eos_token_id
                text = harness.decode_state(final)
                yield dict(common, states=states, correct=correct(text, answer), completion=text,
                           model_nfe=costs["model_nfe"], vocab_size=len(tokenizer),
                           question_ids=tokenizer(example["problem"], add_special_tokens=False).input_ids,
                           ended=eos in final)
            else:
                scores = verifier.values([example] * len(states), states, harness)
                for ratio, state, score in zip(RATIOS, states, scores):
                    per_state = MC_DRAWS * (plan["mc_steps"] + plan["oracle_steps"])
                    mc = MathHarness(model, tokenizer, prompt, mask_id, per_state)
                    long_hits = mc_value(mc, state, answer, plan["mc_steps"], seed_for(seed, ratio, "long"))
                    short_hits = mc_value(mc, state, answer, plan["oracle_steps"], seed_for(seed, ratio, "short"))
                    yield dict(common, mask_ratio=ratio, state=state, v_hat=score, mc_correct=long_hits,
                               mc_short_correct=short_hits, mc_draws=MC_DRAWS,
                               v_mc=long_hits / MC_DRAWS, v_mc_short=short_hits / MC_DRAWS,
                               mc_nfe=mc.nfe, trajectory_nfe=costs["model_nfe"] if ratio == RATIOS[0] else 0)
            continue
        for arm, cap in plan["arms"]:
            started = time.perf_counter()
            harness = MathHarness(model, tokenizer, prompt, mask_id, plan["budget"])
            state, costs = decode(harness, example, arm, length, seed, cap, verifier, plan["oracle_steps"])
            text = harness.decode_state(state)
            eos = tokenizer.eos_token_id
            live = state[:state.index(eos)] if eos in state else state
            passed = correct(text, answer)
            yield dict(common, model=plan["model"], arm=arm, search_cap=cap, length=length, passed=passed,
                       completion=text, live_tokens=live, ended=eos in state,
                       reasoning=reasoning_key(text) if passed else None,
                       wall_seconds=time.perf_counter() - started, **costs)


def run(args):
    from .verifier import load_value

    manifest = json.loads((args.assets / "assets.json").read_text())
    name = DATASETS[args.mode] + ".jsonl"
    data_path = args.assets / name
    data_sha = digest(data_path)
    if data_sha != manifest["files"][name]:
        raise ValueError("Data differs from the asset manifest.")
    cases = read_rows(data_path)
    if args.mode == "rollout":
        # Only MATH train supplies supervision. Exclude exact question overlap with evaluation.
        heldout = args.assets / "math500.jsonl"
        if digest(heldout) != manifest["files"][heldout.name]:
            raise ValueError("Evaluation data differs from the asset manifest.")
        seen = {" ".join(row["problem"].split()) for row in read_rows(heldout)}
        eligible = []
        for row in cases:
            key = " ".join(row["problem"].split())
            if row["reference_available"] and key not in seen:
                eligible.append(row)
                seen.add(key)
        cases = stratified(eligible, min(len(eligible), args.train_problems), args.seed)
    checkpoint = resolve_checkpoint(manifest, args.model)
    out = args.out / f"shard-{args.shard}"
    tasks = out / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    verifier_sha = digest(args.verifier) if args.verifier else None
    plan = dict(mode=args.mode, model=args.model, checkpoint=str(checkpoint), data_sha256=data_sha,
                asset_sha256=digest(args.assets / "assets.json"), verifier_sha256=verifier_sha,
                code_sha256=code_digest(), grader=GRADER, seed=args.seed, length=args.length,
                budget=args.budget, draws=args.draws, shards=args.shards, size=len(cases),
                block_size=BLOCK, arms=[list(arm) for arm in arms(args.mode, args.budget)],
                mc_steps=args.mc_steps, oracle_steps=args.oracle_steps)
    selected = cases[args.shard::args.shards]
    metadata = dict(protocol=plan, shard=args.shard, ids=[row["id"] for row in selected])
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text()) != metadata:
            raise ValueError(f"Protocol changed in {out}. Use a fresh run ID.")
    else:
        atomic_text(path, json.dumps(metadata, indent=2) + "\n")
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
    model, tokenizer, mask_id, model_meta = load_model(checkpoint)
    device = next(model.parameters()).device
    atomic_text(out / "model.json", json.dumps(model_meta, indent=2) + "\n")
    verifier = load_value(args.verifier, checkpoint, len(tokenizer), args.length, device) if args.verifier else None
    for dest, example in pending:
        prompt = encode(tokenizer, example["problem"], args.model, device)
        prompt_sha = hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest()
        rows = [dict(row, prompt_ids_sha256=prompt_sha, prompt_tokens=prompt.shape[1])
                for row in task_rows(model, tokenizer, prompt, mask_id, example, plan, verifier)]
        write_rows(dest, rows)
        print(f"{example['id']} {len(rows)} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("base", "instruct"), default="base")
    parser.add_argument("--verifier", type=Path)
    parser.add_argument("--length", type=int, choices=(256, 512), default=256)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--train-problems", type=int, default=512)
    parser.add_argument("--mc-steps", type=int, default=16)
    parser.add_argument("--oracle-steps", type=int, default=ORACLE_STEPS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    args.budget = args.length if args.budget is None else args.budget
    if not 0 <= args.shard < args.shards or args.draws < 1 or args.train_problems < 1:
        parser.error("Invalid shard, draws or train cohort size.")
    if not args.length // BLOCK <= args.budget <= args.length or min(args.mc_steps, args.oracle_steps) < 1:
        parser.error("Invalid denoiser budget or Monte Carlo step count.")
    if args.mode in ("guided", "repeat", "oracle", "calibrate") and args.verifier is None:
        parser.error(f"{args.mode} requires --verifier.")
    if args.mode in ("guided", "repeat", "oracle") and args.budget != args.length:
        parser.error("The guided split grid uses the full token-length budget.")
    if args.mode in ("rollout", "calibrate") and (
            args.budget % (args.length // BLOCK) or args.length % args.budget):
        parser.error("Snapshot schedules require a budget evenly divisible across blocks and into length.")
    if args.mode in ("oracle", "calibrate") and args.model != "base":
        parser.error("Oracle and calibration use LLaDA-Base.")
    if args.mode == "oracle" and (args.oracle_steps >= ORACLE_REMASK
                                 or 1 + VALUES_PER_MOVE * MC_DRAWS * args.oracle_steps > args.budget // 2):
        parser.error("Reduce --oracle-steps to fit the search cap and the late repair mask count.")
    run(args)


if __name__ == "__main__":
    main()
