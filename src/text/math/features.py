"""Extract resumable fp16 feature shards from completed Base rollout states."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import torch

from ..llada_pilot import load_model
from .backbone import MathHarness
from .compute import clock
from .data import SEED, digest, seed_for
from .decoder import RATIOS
from .prompt import encode
from .run import asset_cases, code_digest, completed_shards, freeze, load_assets, prompt_digest, read_json

SCALES = (2000, 8000, 16000)
HELDOUT_STATES = 2048


def problem_split(problem_id, seed):
    bucket = seed_for(seed, "value-split", problem_id) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def select_states(rows, seed, scales, heldout_states):
    """Take nested trajectory prefixes, with a seeded order within each trajectory."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[problem_split(row["id"], seed)].append(row)
    result = defaultdict(list)
    for split, limit in (("train", max(scales)), ("val", heldout_states), ("test", heldout_states)):
        ordered = sorted(buckets[split], key=lambda r: (seed_for(seed, "trajectory", r["id"], r["draw"]),
                                                        r["id"], r["draw"]))
        count = 0
        for row in ordered:
            ratio_order = sorted(range(len(RATIOS)),
                                 key=lambda i: seed_for(seed, "ratio", row["id"], row["draw"], i))
            for index in ratio_order[:limit - count]:
                result[row["id"]].append(dict(split=split, rank=count, draw=row["draw"], id=row["id"],
                                              mask_ratio=RATIOS[index], state=row["states"][index],
                                              answer=row["answer"], stopped=row["stopped"],
                                              correct=row["correct"], rollout_seconds=row["rollout_seconds"],
                                              rollout_nfe=row["model_nfe"], prompt_sha=row["prompt_ids_sha256"]))
                count += 1
            if count == limit:
                break
        if count != limit:
            raise ValueError(f"Need {limit} states in {split}; found {count}. Increase rollout coverage.")
    return result


def save_tensor(path, value):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        pending = Path(temp.name)
    try:
        torch.save(value, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_feature(path, problem_id, protocol, expected=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    rows, features = payload["rows"], payload["features"]
    if (not rows or any(row["id"] != problem_id for row in rows)
            or features.dtype != torch.float16 or features.shape != (len(rows), protocol["hidden_size"])
            or (expected is not None and
                [tuple(row[key] for key in ("draw", "mask_ratio", "split", "rank")) for row in rows] != expected)):
        raise ValueError(f"Invalid or incomplete feature cache {path}")
    return rows, features


def cached_features(root):
    plans = sorted(root.glob("shard-*/plan.json"))
    if not plans:
        raise FileNotFoundError(f"No feature plans in {root}")
    protocol = read_json(plans[0])["protocol"]
    shards = set(range(protocol["shards"]))
    seen = set()
    for path in plans:
        plan = read_json(path)
        if plan["protocol"] != protocol or plan["shard"] not in shards:
            raise ValueError(f"Feature protocol or shard mismatch in {path}")
        shards.remove(plan["shard"])
        for index, problem_id in enumerate(plan["ids"]):
            if problem_id in seen:
                raise ValueError(f"Duplicate feature problem {problem_id}")
            seen.add(problem_id)
            rows, features = read_feature(path.parent / "tasks" / f"{index}.pt", problem_id, protocol)
            yield protocol, rows, features
    if shards or len(seen) != protocol["problems"]:
        raise ValueError(f"Incomplete feature cache in {root}; missing shards {sorted(shards)}.")


def backbone_width(model):
    width = getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model", None)
    if not isinstance(width, int) or width < 1:
        raise ValueError("The LLaDA configuration must declare a hidden dimension.")
    return width


@torch.inference_mode()
def extract(args):
    manifest, checkpoint = load_assets(args.assets)
    rollout_rows = []
    assets_sha = digest(args.assets / "assets.json")
    for rollout_protocol, rows in completed_shards(args.rollouts):
        if (rollout_protocol["mode"] != "rollout" or rollout_protocol["checkpoint"] != str(checkpoint)
                or rollout_protocol["asset_sha256"] != assets_sha
                or rollout_protocol["code_sha256"] != code_digest()):
            raise ValueError("Feature extraction requires the matching completed Base rollout.")
        rollout_rows.extend(rows)
    rollout_gpu, = {row["gpu"] for row in rollout_rows}
    collection = dict(rollouts=len(rollout_rows), rollout_nfe=sum(row["model_nfe"] for row in rollout_rows),
                      rollout_seconds=sum(row["rollout_seconds"] for row in rollout_rows))
    selected = select_states(rollout_rows, args.seed, args.scales, args.heldout_states)
    del rollout_rows
    ids = sorted(selected)[args.shard::args.shards]
    out = args.out / f"shard-{args.shard}"
    tasks = out / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    model = None
    if path.exists():
        prior = read_json(path)["protocol"]
        hidden_size, gpu = prior["hidden_size"], prior["gpu"]
    else:
        model, tokenizer, mask_id, meta = load_model(checkpoint)
        hidden_size, gpu = backbone_width(model), meta["gpu"]
    count = sum(len(selected[key]) for key in ids)
    remaining = sum(len(selected[key]) for index, key in enumerate(ids) if not (tasks / f"{index}.pt").exists())
    size = count * hidden_size * 2
    print(f"fp16 pooled features: {size:,} bytes in this shard and "
          f"{(max(args.scales) + 2 * args.heldout_states) * hidden_size * 2:,} bytes across all shards "
          f"before metadata/serialization; {remaining * hidden_size * 2:,} bytes remaining here; "
          f"filesystem free {shutil.disk_usage(tasks).free:,} bytes", flush=True)
    protocol = dict(rollouts=str(args.rollouts.resolve()), rollout_protocol=rollout_protocol,
                    rollout_gpu=rollout_gpu, collection=collection, seed=args.seed,
                    scales=args.scales, heldout_states=args.heldout_states, shards=args.shards,
                    problems=len(selected), batch_size=args.batch_size, hidden_size=hidden_size,
                    gpu=gpu, code_sha256=code_digest())
    freeze(path, dict(protocol=protocol, shard=args.shard, ids=ids))
    pending = []
    for index, key in enumerate(ids):
        dest = tasks / f"{index}.pt"
        rows = selected[key]
        if dest.exists():
            expected = [tuple(row[field] for field in ("draw", "mask_ratio", "split", "rank")) for row in rows]
            read_feature(dest, key, protocol, expected)
        else:
            pending.append((dest, key))
    if not pending:
        return
    if model is None:
        model, tokenizer, mask_id, meta = load_model(checkpoint)
    if backbone_width(model) != hidden_size or meta["gpu"] != gpu:
        raise ValueError("Feature hardware or hidden size changed during resume.")
    model.requires_grad_(False)
    device = next(model.parameters()).device
    examples = {row["id"]: row for row in asset_cases(args.assets, "train", manifest)}
    for dest, key in pending:
        prompt = encode(tokenizer, examples[key]["problem"], device)
        if {row["prompt_sha"] for row in selected[key]} != {prompt_digest(prompt)}:
            raise ValueError(f"The feature prompt differs from the rollout prompt for {key}.")
        harness = MathHarness(model, tokenizer, prompt, mask_id, 0)
        rows, pooled = [], []
        for batch in range(0, len(selected[key]), args.batch_size):
            chunk = selected[key][batch:batch + args.batch_size]
            states = [row["state"] for row in chunk]
            if any(len(state) != rollout_protocol["length"]
                   or state.count(mask_id) != round(len(state) * row["mask_ratio"])
                   for row, state in zip(chunk, states)):
                raise ValueError(f"Invalid rollout snapshot for {key}")
            start = clock(device)
            vectors = harness.extract(states).cpu()
            seconds = (clock(device) - start) / len(chunk)
            if vectors.shape != (len(chunk), hidden_size) or not torch.isfinite(vectors).all():
                raise ValueError(f"Unexpected pooled features for {key}.")
            pooled.append(vectors)
            rows.extend(dict(row, feature_seconds=seconds) for row in chunk)
        save_tensor(dest, dict(rows=rows, features=torch.cat(pooled)))
        print(f"{key} {len(rows)} features", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", type=int, default=list(SCALES))
    parser.add_argument("--heldout-states", type=int, default=HELDOUT_STATES)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=20)
    args = parser.parse_args()
    if min(*args.scales, args.heldout_states, args.batch_size) < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid cache size, batch size or shard.")
    args.scales = sorted(set(args.scales))
    extract(args)


if __name__ == "__main__":
    main()
