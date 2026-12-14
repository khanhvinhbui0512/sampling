"""Run one resumable problem shard of the Base MATH experiment."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from tempfile import NamedTemporaryFile

import torch

from ..assets import verify_weights
from ..experiment import atomic_text, source_digest
from ..llada_pilot import load_model
from .backbone import MathHarness, benchmark
from .compute import RewardCost, clock
from .data import BASE, SEED, digest, read_rows, seed_for, stratified, write_rows
from .decoder import (BASELINES, BLOCK, MC_DRAWS, ORACLE_CAP, ORACLE_WALKS, RATIOS, ROLLOUT_NFE,
                      decode, mc_value, partial_answer_fields)
from .grading import GRADER, MATH_VERIFY_VERSION, answer_fields, equivalent, reasoning_key
from .prompt import encode

DATASETS = dict(baseline="eval200", guided="eval200", oracle="oracle50", calibrate="oracle50",
                rollout="train", pilot="pilot10", score_final="eval200")
DEFAULT_ARMS = dict(baseline=("base", "tlc"), guided=("vgb", "vgb_momentum", "vgb_const"),
                    oracle=("vgb_oracle", "vgb_short"))
DEFAULT_DRAWS = dict(baseline=8, guided=2, oracle=1, calibrate=4, rollout=2, pilot=4)
PILOT_LOW_NFE = 32
PILOT_SAMPLES = 20


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text())


def tokens_digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def prompt_digest(prompt):
    return tokens_digest(prompt.tolist())


def freeze(path, metadata):
    if path.exists():
        if read_json(path) != metadata:
            raise ValueError(f"Protocol changed in {path.parent}. Use a fresh run ID.")
    else:
        write_json(path, metadata)


def freeze_timing(path, timing):
    """Publish atomically and preserve the first successful pilot measurement."""
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        pending = Path(tmp.name)
        json.dump(timing, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    try:
        try:
            os.link(pending, path)
        except FileExistsError:
            pass
    finally:
        pending.unlink()
    return read_json(path)


def asset_cases(assets, name, manifest):
    path = assets / f"{name}.jsonl"
    if digest(path) != manifest["files"][path.name]:
        raise ValueError(f"{path} differs from the asset manifest.")
    return read_rows(path)


def load_assets(assets):
    manifest = read_json(assets / "assets.json")
    if manifest.get("base_model") != BASE or not manifest.get("pilot_disjoint"):
        raise ValueError("Expected the frozen M1 Base-only assets. Run B0 in a fresh directory.")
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


def env_list(name, default, cast=str):
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    values = [cast(field.strip()) for field in raw.split(",")]
    if not all(values) or len(set(values)) != len(values):
        raise ValueError(f"{name} needs a nonempty comma-separated list without duplicates.")
    return values


def arms(mode, budget):
    if mode == "pilot":
        rows = [[arm, 0, budget] for arm in DEFAULT_ARMS["baseline"]]
        return rows + ([["base", 0, PILOT_LOW_NFE]] if budget != PILOT_LOW_NFE else [])
    if mode not in DEFAULT_ARMS:
        return []
    selected = env_list("MATH_ARMS", DEFAULT_ARMS[mode])
    allowed = BASELINES if mode == "baseline" else DEFAULT_ARMS[mode]
    if set(selected) - set(allowed):
        raise ValueError(f"MATH_ARMS for {mode} must come from {', '.join(allowed)}.")
    caps = [0] if mode == "baseline" else env_list("MATH_CAPS", [ORACLE_CAP], int)
    if mode == "oracle" and caps != [ORACLE_CAP]:
        raise ValueError("Oracle and short learned control use cap 64 only.")
    return [[arm, cap, budget] for arm in selected for cap in caps]


def code_digest():
    sha = hashlib.sha256(source_digest().encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name not in ("test_math.py", "diagnostics.py"):
            sha.update(path.name.encode() + b"\0" + path.read_bytes())
    return sha.hexdigest()


def check_task(path, problem_id, plan):
    rows = read_rows(path)
    draws = range(plan["draws"])
    if plan["arms"]:
        expected = {(arm, cap, budget, draw) for arm, cap, budget in plan["arms"] for draw in draws}
        keys = [(row["arm"], row["search_cap"], row["denoiser_budget"], row["draw"]) for row in rows]
        if plan["mode"] == "score_final":
            if any(row["rm_extra_forward_rows"] != 1 or len(row["state"]) != plan["length"] for row in rows):
                raise ValueError(f"Unmatched final-state scoring ledger in {path}")
        elif any(row["model_nfe"] - row["oracle_nfe"] != row["denoiser_budget"]
                 or len(row["state"]) != plan["length"] for row in rows):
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


def pilot_samples(root, budget):
    rows = [row for _, rows in completed_shards(root) for row in rows
            if row["arm"] == "base" and row["denoiser_budget"] == budget]
    rows.sort(key=lambda row: (row["draw"], row["id"]))
    write_rows(root / "pilot_samples.jsonl",
               [dict(id=row["id"], draw=row["draw"], text=row["completion"],
                     answer=row["answer"], stopped=row["stopped"]) for row in rows[:PILOT_SAMPLES]])


@torch.inference_mode()
def score_rows(harness, example, rows, value, timing):
    prompt_sha = prompt_digest(harness.prompt)
    for row in rows:
        if prompt_sha != row["prompt_ids_sha256"] or harness.mask_id in row["state"]:
            raise ValueError(f"Final-state scoring received a mismatched prompt or masked state for {row['id']}.")
        score, = value.values([example], [row["state"]], harness)
        cost = harness.reward_cost.report(timing)
        harness.reward_cost = RewardCost()
        yield dict({key: row[key] for key in ("id", "arm", "search_cap", "denoiser_budget", "draw",
                                              "seed", "state", "answer", "stopped")},
                   state_sha256=tokens_digest(row["state"]), score=score, **cost)


@torch.inference_mode()
def task_rows(model, tokenizer, prompt, mask_id, example, plan, values, prm):
    reference = example["answer"]
    length, mode, budget = (plan[key] for key in ("length", "mode", "budget"))
    shared = {key: example[key] for key in ("id", "subject", "level")}
    for draw in range(plan["draws"]):
        seed = seed_for(plan["seed"], example["id"], draw)
        common = dict(shared, draw=draw, seed=seed)
        if mode in ("rollout", "calibrate"):
            block = length if draw % 2 else BLOCK
            harness = MathHarness(model, tokenizer, prompt, mask_id, budget)
            harness.capture_masks = {round(length * ratio) for ratio in RATIOS if ratio}
            start = clock(harness.device)
            final, costs = decode(harness, example, "base", length, seed, block_size=block)
            fields = answer_fields(harness.decode_state(final))
            passed = equivalent(reference, fields["answer"])
            seconds = clock(harness.device) - start
            if harness.capture_masks:
                raise RuntimeError(f"Base trajectory missed mask counts {harness.capture_masks}")
            states = [harness.snapshots[round(length * ratio)] if ratio else final for ratio in RATIOS]
            if mode == "rollout":
                yield dict(common, states=states, correct=passed, trajectory_block_size=block, **fields,
                           model_nfe=costs["model_nfe"], rollout_seconds=seconds,
                           denoiser_seconds=costs["denoiser_seconds"],
                           denoiser_seconds_per_nfe=costs["denoiser_seconds_per_nfe"])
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
            mc = MathHarness(model, tokenizer, prompt, mask_id, MC_DRAWS * sum(round(budget * r) for r in RATIOS))
            for index, (ratio, state) in enumerate(zip(RATIOS, states)):
                before = mc.nfe
                hits = mc_value(mc, state, reference, budget, block, seed_for(seed, ratio))
                snapshot_fields = partial_answer_fields(harness, state) if ratio else fields
                yield dict(common, split="test", mask_ratio=ratio, state=state, correct=passed,
                           trajectory_block_size=block, **snapshot_fields,
                           scores={name: score[index] for name, score in scores.items()},
                           mc_correct=hits, mc_draws=MC_DRAWS, v_mc=hits / MC_DRAWS,
                           feature_seconds=feature_seconds, score_seconds=score_seconds,
                           mc_steps=round(budget * ratio), mc_nfe=mc.nfe - before,
                           trajectory_nfe=budget if index == 0 else 0)
            continue
        for arm, cap, decode_budget in plan["arms"]:
            harness = MathHarness(model, tokenizer, prompt, mask_id, decode_budget)
            start = clock(harness.device)
            verifier = next(iter(values.values()), None)
            state, costs = decode(harness, example, arm, length, seed, cap, verifier,
                                  rollout_nfe=plan["rollout_nfe"], oracle_walks=plan["oracle_walks"],
                                  value_gamma=plan["value_gamma"])
            text = harness.decode_state(state)
            eos = tokenizer.eos_token_id
            live = state[:state.index(eos)] if eos in state else state
            fields = answer_fields(text)
            passed = equivalent(reference, fields["answer"])
            seconds = clock(harness.device) - start
            reward = harness.reward_cost.report(plan["timing"])
            yield dict(common, arm=arm, search_cap=cap, denoiser_budget=decode_budget, length=length,
                       state=state, passed=passed, completion=text, live_tokens=live, ended=eos in state,
                       reasoning=reasoning_key(text) if passed else None, wall_seconds=seconds,
                       **fields, **costs, **reward)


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
    code = code_digest()
    assets_sha = digest(args.assets / "assets.json")
    identity = dict(checkpoint=str(checkpoint), length=args.length, asset_sha256=assets_sha, code_sha256=code,
                    grader=GRADER, math_verify_version=MATH_VERIFY_VERSION)
    selected_arms = args.arms
    timing = read_json(args.timing) if args.timing else None
    source_rows = {}
    if args.mode == "score_final":
        for source_plan, rows in completed_shards(args.baseline):
            if (source_plan["mode"] != "baseline" or source_plan["seed"] != args.seed
                    or any(source_plan[key] != value for key, value in identity.items())):
                raise ValueError("Score final states from a matching completed B1 run.")
            source_rows[rows[0]["id"]] = rows
        if set(source_rows) != {row["id"] for row in cases}:
            raise ValueError("B1 inputs must cover the frozen evaluation cohort.")
        timing = source_plan["timing"]
        args.budget, args.draws, selected_arms = (source_plan[key] for key in ("budget", "draws", "arms"))
    scale_metadata = [value_metadata(path, checkpoint, args.length) for path in args.value]
    scales = {str(meta["train_states"]): meta for meta in scale_metadata}
    if len(scales) != len(scale_metadata):
        raise ValueError("Each value-model scale can appear only once in a run.")
    for meta in scales.values():
        if any(meta[key] != value for key, value in identity.items() if key != "asset_sha256"):
            raise ValueError("The value model was trained with different code or grading.")
        if meta["assets_sha256"] != assets_sha:
            raise ValueError("The value model was trained with different data assets.")
        if args.mode in ("calibrate", "oracle") and meta["rollout_nfe"] != args.rollout_nfe:
            raise ValueError("Use the head's rollout NFE for matched-policy continuations.")

    selected = cases[args.shard::args.shards]
    path = out / "plan.json"
    model = None
    if args.mode == "pilot":
        timing_path = args.out / "timing.json"
        if path.exists() and not timing_path.is_file():
            raise ValueError("The pilot timing reference is missing. Restore it or use a fresh run ID.")
        if timing_path.is_file():
            timing = read_json(timing_path)
        else:
            model, tokenizer, mask_id, model_meta = load_model(checkpoint)
            model.requires_grad_(False)
            device = next(model.parameters()).device
            harnesses = [MathHarness(model, tokenizer, encode(tokenizer, row["problem"], device), mask_id, 0)
                         for row in selected[:3]]
            timing = freeze_timing(timing_path, dict(benchmark(harnesses, args.length), **identity,
                                                     gpu=model_meta["gpu"]))
    if timing is not None:
        if (any(timing.get(key) != value for key, value in identity.items())
                or timing["seconds_per_nfe"] <= 0 or timing["shared_seconds_per_row"] < 0):
            raise ValueError("The pilot timing reference differs from the run configuration.")
        if any({meta["rollout_gpu"], meta["feature_gpu"]} != {timing["gpu"]} for meta in scales.values()):
            raise ValueError("Training and evaluation timing must use the same GPU model for backbone rows.")
    commit_path = Path(__file__).resolve().parents[3] / "SOURCE_COMMIT"
    plan = dict(mode=args.mode, cohort=cohort, model=BASE, **identity, seed=args.seed,
                source_commit=commit_path.read_text().strip() if commit_path.is_file() else None,
                budget=args.budget, draws=args.draws, shards=args.shards, size=len(cases),
                arms=selected_arms, timing=timing, values=scales, prm=args.prm,
                rollout_nfe=args.rollout_nfe, oracle_walks=args.oracle_walks, value_gamma=args.value_gamma,
                baseline=str(args.baseline.resolve()) if args.baseline else None)
    freeze(path, dict(protocol=plan, shard=args.shard, ids=[row["id"] for row in selected]))
    pending = []
    for index, example in enumerate(selected):
        dest = tasks / f"{index}.jsonl"
        if dest.exists():
            rows = check_task(dest, example["id"], plan)
            if args.mode == "score_final" and any(
                (row["arm"], row["draw"], row["state_sha256"]) !=
                (source["arm"], source["draw"], tokens_digest(source["state"]))
                for row, source in zip(rows, source_rows[example["id"]])
            ):
                raise ValueError(f"B1 states changed after scoring {example['id']}.")
        else:
            pending.append((dest, example))
    if pending and model is None:
        model, tokenizer, mask_id, model_meta = load_model(checkpoint)
        model.requires_grad_(False)
        device = next(model.parameters()).device
    if pending:
        if timing is not None and model_meta["gpu"] != timing["gpu"]:
            raise ValueError("Use a timing reference from the same GPU model.")
        freeze(out / "model.json", model_meta)
        values = {str(meta["train_states"]): load_value(value, meta, device)
                  for value, meta in zip(args.value, scale_metadata)}
        prm = load_prm(args.prm, device) if args.prm else None
        for dest, example in pending:
            start = time.perf_counter()
            prompt = encode(tokenizer, example["problem"], device)
            prompt_sha = prompt_digest(prompt)
            if args.mode == "score_final":
                harness = MathHarness(model, tokenizer, prompt, mask_id, 0)
                result = score_rows(harness, example, source_rows[example["id"]], next(iter(values.values())), timing)
            else:
                result = task_rows(model, tokenizer, prompt, mask_id, example, plan, values, prm)
            rows = [dict(row, gpu=model_meta["gpu"], prompt_ids_sha256=prompt_sha, prompt_tokens=prompt.shape[1])
                    for row in result]
            write_rows(dest, rows)
            print(f"{example['id']} {len(rows)} rows, {time.perf_counter() - start:.2f}s", flush=True)
    else:
        print(f"Completed shard {out}; nothing to resume.", flush=True)
    if args.mode == "pilot":
        pilot_samples(args.out, args.budget)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value", type=Path, action="append", default=[])
    parser.add_argument("--prm")
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--length", type=int, choices=(256, 512), default=256)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-problems", type=int, default=4096)
    parser.add_argument("--rollout-nfe", type=int)
    parser.add_argument("--oracle-walks", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.rollout_nfe is None:
            args.rollout_nfe = int(os.getenv("MATH_ROLLOUT_NFE", ROLLOUT_NFE))
        if args.oracle_walks is None:
            args.oracle_walks = int(os.getenv("MATH_ORACLE_WALKS", ORACLE_WALKS)) if args.mode == "oracle" else ORACLE_WALKS
        args.value_gamma = float(os.getenv("MATH_VALUE_GAMMA", 1)) if args.mode in ("guided", "oracle") else 1.0
        if args.draws is None:
            args.draws = DEFAULT_DRAWS.get(args.mode, 1)
            if args.mode == "pilot":
                args.draws = int(os.getenv("MATH_PILOT_DRAWS", args.draws))
        label_mode = args.mode in ("rollout", "calibrate")
        if args.budget is None:
            args.budget = args.rollout_nfe if label_mode else args.length
            if args.mode == "pilot":
                args.budget = int(os.getenv("MATH_PILOT_NFE", args.budget))
        if label_mode:
            args.rollout_nfe = args.budget
        args.arms = arms(args.mode, args.budget)
    except ValueError as exc:
        parser.error(str(exc))
    blocks = args.length // BLOCK
    if (not 0 <= args.shard < args.shards or min(args.draws, args.train_problems, args.oracle_walks) < 1
            or not blocks <= args.budget <= args.length):
        parser.error("Invalid dimensions, budget, or shard.")
    if not math.isfinite(args.value_gamma) or args.value_gamma <= 0:
        parser.error("MATH_VALUE_GAMMA must be positive and finite.")
    if label_mode or args.mode == "oracle":
        if (not blocks <= args.rollout_nfe <= args.length or args.rollout_nfe % blocks
                or args.length % args.rollout_nfe):
            parser.error("Label budgets must divide the length and allocate equal steps per block.")
    if args.mode in ("guided", "oracle"):
        for _, cap, budget in args.arms:
            draft = ((budget - cap) // 2 // BLOCK) * BLOCK
            steps = min(cap, args.oracle_walks) if args.mode == "oracle" else cap
            if cap <= 0 or budget - draft - steps < blocks or cap >= budget:
                parser.error("Each search cap must leave enough completion steps for every block.")
            if args.mode == "oracle" and round(args.rollout_nfe * (args.length - draft - steps) / args.length) < blocks:
                parser.error("The oracle's label budget must fund a continuation even after the longest reveal sequence.")
    needs_one = args.mode == "score_final" or any(arm in ("vgb", "vgb_momentum", "vgb_short") for arm, _, _ in args.arms)
    if needs_one and len(args.value) != 1:
        parser.error("Learned guided arms and score_final need exactly one --value.")
    if args.mode == "calibrate" and not args.value:
        parser.error("Calibration needs at least one value model.")
    if args.value and not (needs_one or args.mode == "calibrate" or args.mode == "oracle"):
        parser.error("This mode does not use a learned value model.")
    if args.mode in ("baseline", "guided", "oracle") and not args.timing:
        parser.error("Evaluation requires the pilot's --timing reference.")
    if args.mode == "pilot" and (args.shards != 1 or args.timing or args.length != 256):
        parser.error("The pilot measures its own timing on one shard at length 256.")
    if (args.mode == "score_final") != bool(args.baseline) or (args.mode == "score_final" and args.timing):
        parser.error("score_final requires --baseline and uses that run's timing reference.")
    if args.prm and args.mode != "calibrate":
        parser.error("--prm applies only to calibration.")
    return args


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
