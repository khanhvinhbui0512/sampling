"""Prepare and evaluate the Maze v3 pilot or an independently rerunnable full shard."""

import argparse
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import blake2b
from pathlib import Path
from time import perf_counter

import torch

from .boards import SIDES, board_record, make_boards, unpack_board
from .evaluation import l2r_target, model_seconds_per_row, value_seconds_per_row
from .potentials import FULL_POTENTIALS, PILOT_POTENTIALS, held_out_partials, potential_error
from .samplers import CONTROL_ARMS, EXACT_ARM, GUIDED_ARMS, run_stream
from .training import SEEDS, load_checkpoint, prepare_checkpoints


BUDGETS = (32, 128, 512, 2048)
BOARD_SEED = 20261214


def timing(path):
    @contextmanager
    def stage(name, **keys):
        started = datetime.now(timezone.utc).isoformat()
        before = perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            event = dict(stage=name, started=started, wall_seconds=perf_counter() - before, ok=ok, **keys)
            with path.open("a") as stream:
                print(json.dumps(event), file=stream)
    return stage


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temporary.replace(path)


def prepare(out, pilot, steps, device):
    out.mkdir(parents=True, exist_ok=True)
    stage = timing(out / "preparation-timing.jsonl")
    manifest_path = out / "manifest.json"
    mode = "pilot" if pilot else "full"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["mode"] != mode or manifest["train_steps"] != steps:
            raise ValueError("Preparation directory belongs to a different mode or training schedule.")
    else:
        specs = PILOT_POTENTIALS if pilot else FULL_POTENTIALS
        manifest = dict(protocol="maze-v3", mode=mode, train_steps=steps, board_seed=BOARD_SEED,
                        checkpoints=list(SEEDS), draws=[0] if pilot else [0, 1],
                        budgets=list(BUDGETS[:-1] if pilot else BUDGETS),
                        arms={spec.name: [*CONTROL_ARMS, *GUIDED_ARMS,
                                          *([EXACT_ARM] if spec.name == "exact" else [])]
                              for spec in specs}, boards=[])
        board_dir = out / "boards"
        board_dir.mkdir(exist_ok=True)
        for side in ((10,) if pilot else SIDES):
            with stage("generate_boards", side=side):
                boards = make_boards(side, 8 if pilot else 64, "eval", BOARD_SEED)
            for board in boards:
                with stage("count_and_enumeration_artifact", board=board.key):
                    record = board_record(board)
                    file = f"boards/{board.key}.json"
                    write_json(out / file, record)
                    manifest["boards"].append(dict(board=board.key, side=side, file=file,
                                                   n_valid=board.n_valid, enumerable=record["routes"] is not None))
        write_json(manifest_path, manifest)
    with stage("prepare_checkpoints"):
        prepare_checkpoints(out, steps=steps, learned=not pilot, device=device, stage=stage)


def stream_seed(checkpoint, board, draw):
    key = f"maze-v3/draw/{checkpoint}/{board}/{draw}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") % (2 ** 63)


def evaluate(prepared, out, pilot, shard, shard_count, device):
    manifest = read_json(prepared / "manifest.json")
    if manifest["protocol"] != "maze-v3" or manifest["mode"] != ("pilot" if pilot else "full"):
        raise ValueError(f"Prepared artifacts do not match the requested evaluation mode: {prepared}")
    specs = PILOT_POTENTIALS if pilot else FULL_POTENTIALS
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"{shard:04d}-of-{shard_count:04d}"
    output = out / f"shard-{suffix}.jsonl"
    temporary = output.with_suffix(".jsonl.tmp")
    stage = timing(out / f"timing-{suffix}.jsonl")
    budgets = tuple(manifest["budgets"])
    write_json(out / f"manifest-{suffix}.json", manifest)
    with stage("evaluate", shard=shard), temporary.open("w") as ledger:
        for checkpoint_idx, checkpoint in enumerate(manifest["checkpoints"]):
            jobs = [entry for i, entry in enumerate(manifest["boards"])
                    if (checkpoint_idx * len(manifest["boards"]) + i) % shard_count == shard]
            if not jobs:
                continue
            with stage("load_checkpoint", checkpoint=checkpoint):
                model, learned = load_checkpoint(prepared / f"checkpoint-{checkpoint}.pt", device)
            for entry in jobs:
                board_key = entry["board"]
                context = dict(board=board_key, checkpoint=checkpoint, side=entry["side"])
                with stage("load_board", **context):
                    board, routes = unpack_board(read_json(prepared / entry["file"]))
                with stage("l2r_likelihood", **context):
                    target = l2r_target(model, board, routes)
                with stage("model_calibration", **context):
                    states, exact = held_out_partials(board)
                    model_time = model_seconds_per_row(model, board, states)
                controls = {}
                for spec in specs:
                    with stage("potential_error_and_calibration", potential=spec.name, **context):
                        error = potential_error(spec.bind(board, learned), states, exact)
                        value_time = value_seconds_per_row(spec.bind(board, learned), states)
                        weight = value_time / model_time
                    for draw in manifest["draws"]:
                        seed = stream_seed(checkpoint, board_key, draw)
                        for arm in manifest["arms"][spec.name]:
                            keys = dict(arm=arm, potential=spec.name, draw=draw, **context)
                            if (draw, arm) in controls:
                                result = controls[draw, arm]
                                reused = True
                            else:
                                with stage("sample", **keys):
                                    result = run_stream(model, board, spec.bind(board, learned), arm,
                                                        seed, budgets, weight, target)
                                if arm in CONTROL_ARMS:
                                    controls[draw, arm] = result
                                reused = False
                            points = [
                                {**point, "verifier_weight": weight}
                                if reused and point["cost_mode"] == "adjusted" else point
                                for point in result["curve"]
                            ]
                            row = dict(
                                **keys, draw_seed=seed, n_valid=board.n_valid, enumerable=routes is not None,
                                error=error, model_seconds_per_row=model_time, value_seconds_per_row=value_time,
                                reused_control=reused, counts=result["counts"], stop=result["stop"], curve=points,
                                wall_seconds=0.0 if reused else result["wall_seconds"],
                            )
                            print(json.dumps(row), file=ledger)
                ledger.flush()
                print(f"maze-v3 shard={shard} checkpoint={checkpoint} board={board_key} side={board.side}",
                      flush=True)
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--stage", choices=("all", "prepare", "evaluate"), default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be in [0, shard count)")
    if args.shard_count > 1 and (args.pilot or args.stage != "evaluate"):
        parser.error("only full evaluation can be sharded; prepare shared artifacts first")
    steps = (450 if args.pilot else 1200) if args.train_steps is None else args.train_steps
    if steps < 1:
        parser.error("train steps must be positive")
    torch.set_num_threads(2)
    prepared = args.prepared_dir or args.output_dir
    if args.stage in {"all", "prepare"}:
        prepare(prepared, args.pilot, steps, args.device)
    if args.stage in {"all", "evaluate"}:
        evaluate(prepared, args.output_dir, args.pilot, args.shard_index, args.shard_count, args.device)


if __name__ == "__main__":
    main()
