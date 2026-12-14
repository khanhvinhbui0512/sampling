"""Prepare Maze v3 artifacts and evaluate resumable board-checkpoint units."""

import argparse
import json
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from fcntl import flock, LOCK_EX
from hashlib import blake2b, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from . import PROTOCOL, unit_potentials
from .accounting import WEIGHTS
from .boards import SIDES, board_record, make_boards, unpack_board
from .evaluation import Fidelity, Proposal, l2r_target
from .potentials import FULL_POTENTIALS, PILOT_LOOKAHEAD_TIMING, PILOT_POTENTIALS, PotentialSpec, potential_error
from .samplers import CONTROL_ARMS, GUIDED_ARMS, REFERENCE_ARMS, diagnostic_families, run_stream
from .training import SEEDS, load_checkpoint, prepare_checkpoints


BUDGET_MULTIPLIERS = (2, 8, 32, 128)
BOARD_SEED = 20261214
REPO = Path(__file__).resolve().parents[3]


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
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


@contextmanager
def artifact_lock(path):
    with path.open("a") as stream:
        flock(stream.fileno(), LOCK_EX)
        yield


def source_code_hash():
    runtime = ("__init__.py", "__main__.py", "accounting.py", "boards.py", "evaluation.py",
               "potentials.py", "samplers.py", "training.py")
    shared = ("algorithms/algorithm_utils.py", "algorithms/cars.py", "algorithms/diffusion_baselines.py",
              "algorithms/smc.py",
              "algorithms/vgb_candidates.py", "algorithms/vgb_terminal.py", "maze/task.py", "maze/model.py")
    files = [*(REPO / "src/maze/v3" / name for name in runtime), *(REPO / "src" / name for name in shared)]
    digest = sha256()
    for path in sorted(files):
        digest.update(path.relative_to(REPO).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def source_revision():
    if (REPO / ".git").exists() and shutil.which("git"):
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL,
            )
            status = subprocess.check_output(
                ["git", "--no-optional-locks", "status", "--porcelain"],
                cwd=REPO, text=True, stderr=subprocess.DEVNULL,
            )
            return dict(commit=commit.strip(), dirty=bool(status.strip()))
        except (OSError, subprocess.CalledProcessError, UnicodeError):
            pass
    try:
        revision = (REPO / "SOURCE_COMMIT").read_text().strip()
    except (OSError, UnicodeError):
        revision = ""
    return dict(source_commit_file=revision or "unknown")


def arm_metadata():
    labels = {
        "plugin": ("Plug-in", "#555555"),
        "plugin_exclusion": ("Plug-in + exclusion", "#333333"),
        "l2r_exclusion": ("L2R + exclusion", "#737373"),
        "vgb": ("VGB", "#0072B2"),
        "vgb_momentum": ("VGB-Momentum", "#D55E00"),
        "smc4": ("SMC (N=4)", "#00855F"),
        "smc16": ("SMC (N=16)", "#A3418D"),
        "cars_terminal": ("CARS terminal-only", "#007B9E"),
        "cars_pruning": ("CARS + pruning", "#9A6700"),
    }
    arms = {}
    for arm in (*CONTROL_ARMS, *GUIDED_ARMS):
        label, color = labels[arm]
        arms[arm] = dict(label=label, color=color, max_steps_h=8 if arm.startswith("vgb") else None,
                         particles=int(arm[3:]) if arm.startswith("smc") else 0,
                         exclusion=arm.endswith("_exclusion"), reference=arm in REFERENCE_ARMS)
    return arms


def prepare(root, pilot, steps, device):
    specs = PILOT_POTENTIALS if pilot else FULL_POTENTIALS
    config = dict(protocol=PROTOCOL, mode="pilot" if pilot else "full", train_steps=steps,
                  code_hash=source_code_hash(), potentials=[asdict(spec) for spec in specs])
    key = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out = root / f"prepared-{key}"
    out.mkdir(parents=True, exist_ok=True)
    stage = timing(out / "preparation-timing.jsonl")
    manifest_path = out / "manifest.json"
    with artifact_lock(out / ".prepare.lock"):
        if not manifest_path.exists():
            arms = arm_metadata()
            manifest = dict(**config, preparation_key=key, source=source_revision(),
                            board_seed=BOARD_SEED, checkpoints=list(SEEDS), draws=[0] if pilot else [0, 1],
                            budget_multipliers=list(BUDGET_MULTIPLIERS), verifier_weights=list(WEIGHTS),
                            arms=arms, boards=[], potential_arms={
                                spec.name: [arm for arm in arms if not (spec.samples and arm == "cars_pruning")]
                                for spec in specs
                            })
            (out / "boards").mkdir(exist_ok=True)
            for side in SIDES:
                count = (8 if side == 10 else 1) if pilot else 64
                with stage("generate_boards", side=side):
                    boards = make_boards(side, count, "eval", BOARD_SEED)
                for board in boards:
                    with stage("write_board", board=board.key, side=side):
                        record = board_record(board)
                        file = f"boards/{board.key}.json"
                        write_json(out / file, record)
                        manifest["boards"].append(dict(board=board.key, side=side, file=file, horizon=board.horizon,
                                                       n_valid=board.n_valid))
            if pilot:
                board = next(entry["board"] for entry in manifest["boards"] if entry["side"] == 15)
                manifest["timing_unit"] = dict(potential=PILOT_LOOKAHEAD_TIMING.name, board=board, checkpoint=SEEDS[0])
            write_json(manifest_path, manifest)
        sizes = sorted({spec.samples for spec in specs if spec.samples})
        with stage("prepare_checkpoints"):
            prepare_checkpoints(out, steps=steps, sizes=sizes, device=device, stage=stage)
    print(f"prepared_dir={out.resolve()}", flush=True)
    return out


def stream_seed(checkpoint, board, draw):
    key = f"maze-v3/draw/{checkpoint}/{board}/{draw}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") % (2 ** 63)


def evaluate_unit(prepared, manifest, entry, checkpoint, checkpoint_data, stage):
    model, learned, validation = checkpoint_data
    context = dict(board=entry["board"], checkpoint=checkpoint, side=entry["side"])
    board, routes = unpack_board(read_json(prepared / entry["file"]))
    budgets = tuple(h * board.horizon for h in manifest["budget_multipliers"])
    with stage("l2r_target", **context):
        endings, guide, target = l2r_target(model, board, routes)
        fidelity = Fidelity(target)
        proposal = Proposal(model, board)
        families = list(diagnostic_families(board, proposal, endings, guide))
    controls, rows = {}, []
    for parameters in unit_potentials(manifest, entry["board"], checkpoint):
        spec = PotentialSpec(**parameters)
        with stage("potential_error", potential=spec.name, **context):
            error = potential_error(spec.bind(board, proposal, endings, guide, learned), families)
        for draw in manifest["draws"]:
            seed = stream_seed(checkpoint, entry["board"], draw)
            for arm in manifest["potential_arms"][spec.name]:
                options = manifest["arms"][arm]
                keys = dict(arm=arm, potential=spec.name, draw=draw, **context)
                reused = (draw, arm) in controls
                if reused:
                    result = controls[draw, arm]
                else:
                    with stage("sample", **keys):
                        result = run_stream(
                            model, board, None if arm in CONTROL_ARMS else spec, arm,
                            seed, budgets, endings, guide, learned, None if options["exclusion"] else fidelity,
                            vgb_steps=options["max_steps_h"],
                        )
                    if arm in CONTROL_ARMS:
                        controls[draw, arm] = result
                points = [{**point, "budget_h": point["budget"] // board.horizon} for point in result["curve"]]
                rows.append(dict(**keys, draw_seed=seed, n_valid=board.n_valid, horizon=board.horizon,
                                 error=error, value_validation=validation.get(spec.samples),
                                 reused_control=reused, counts=result["counts"], stop=result["stop"], curve=points,
                                 wall_seconds=0.0 if reused else result["wall_seconds"]))
    return rows


@torch.inference_mode()
def evaluate(prepared, out, pilot, shard, shard_count, device):
    manifest = read_json(prepared / "manifest.json")
    if (manifest["protocol"] != PROTOCOL or manifest["mode"] != ("pilot" if pilot else "full")
            or manifest["code_hash"] != source_code_hash()):
        raise ValueError(f"Prepared artifacts do not match the requested mode and current code: {prepared}")
    units = out / "units"
    units.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    with artifact_lock(out / ".manifest.lock"):
        if manifest_path.exists() and read_json(manifest_path) != manifest:
            raise ValueError(f"Output directory already belongs to a different manifest: {out}")
        if not manifest_path.exists():
            write_json(manifest_path, manifest)
    stage = timing(out / f"timing-{shard:04d}-of-{shard_count:04d}.jsonl")
    boards = list(enumerate(manifest["boards"]))
    checkpoints = list(enumerate(manifest["checkpoints"]))
    timing_unit = manifest.get("timing_unit") if pilot else None
    if timing_unit:
        checkpoints.sort(key=lambda item: item[1] != timing_unit["checkpoint"])
    for checkpoint_idx, checkpoint in checkpoints:
        checkpoint_data = None
        entries = boards
        if timing_unit and checkpoint == timing_unit["checkpoint"]:
            entries = sorted(boards, key=lambda item: item[1]["board"] != timing_unit["board"])
        for i, entry in entries:
            if (checkpoint_idx * len(boards) + i) % shard_count != shard:
                continue
            board = entry["board"]
            path = units / f"{board}-{checkpoint}.json"
            if path.exists():
                continue
            with artifact_lock(path.with_suffix(".lock")):
                if path.exists():
                    continue
                if checkpoint_data is None:
                    with stage("load_checkpoint", checkpoint=checkpoint):
                        checkpoint_data = load_checkpoint(prepared / f"checkpoint-{checkpoint}.pt", device)
                with stage("unit", shard=shard, board=board, checkpoint=checkpoint, side=entry["side"]):
                    rows = evaluate_unit(prepared, manifest, entry, checkpoint, checkpoint_data, stage)
                    write_json(path, dict(board=board, checkpoint=checkpoint, rows=rows))
                print(f"maze-v3 shard={shard} checkpoint={checkpoint} board={board} side={entry['side']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--stage", choices=("all", "prepare", "evaluate"), default="all")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path,
                        help="Preparation root for prepare/all, or exact prepared-* directory for evaluate")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be in [0, shard count)")
    if args.shard_count > 1 and (args.pilot or args.stage != "evaluate"):
        parser.error("only full evaluation can be sharded; prepare shared artifacts first")
    if args.stage == "evaluate" and args.prepared_dir is None:
        parser.error("--stage evaluate requires --prepared-dir")
    steps = (450 if args.pilot else 1200) if args.train_steps is None else args.train_steps
    if steps < 1:
        parser.error("train steps must be positive")
    torch.set_num_threads(2)
    prepared = args.prepared_dir or args.output_dir
    if args.stage in {"all", "prepare"}:
        prepared = prepare(prepared, args.pilot, steps, args.device)
    if args.stage in {"all", "evaluate"}:
        evaluate(prepared, args.output_dir, args.pilot, args.shard_index, args.shard_count, args.device)


if __name__ == "__main__":
    main()
