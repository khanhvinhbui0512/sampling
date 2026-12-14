"""Prepare Maze v3 artifacts and evaluate resumable board-checkpoint units."""

import argparse
import json
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import blake2b, sha256
from pathlib import Path
from time import perf_counter

import torch

from . import PROTOCOL, unit_potentials
from .artifacts import artifact_lock, fidelity_arms, load_grid, prereg_hash, read_json, write_json
from .accounting import MODES
from .boards import SIDES, board_record, make_boards, unpack_board
from .evaluation import Fidelity, Proposal, l2r_target
from .potentials import FULL_POTENTIALS, PILOT_LOOKAHEAD_TIMING, PILOT_POTENTIALS, PotentialSpec, law_diagnostics, support_ceiling
from .samplers import CONTROL_ARMS, GUIDED_ARMS, REFERENCE_ARMS, SMC_ARMS, diagnostic_families, run_stream
from .tuning import freeze_tuning, tuning_configs
from .training import SEEDS, load_checkpoint, prepare_checkpoints


BUDGET_MULTIPLIERS = (8, 32, 128, 512)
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


def source_code_hash():
    runtime = ("__init__.py", "__main__.py", "accounting.py", "boards.py", "evaluation.py",
               "potentials.py", "samplers.py", "training.py", "artifacts.py", "tuning.py")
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


def arm_metadata(tuning):
    labels = {
        "plugin": ("Plug-in", "#555555"),
        "plugin_exclusion": ("Plug-in + exclusion", "#333333"),
        "l2r_exclusion": ("L2R + exclusion", "#737373"),
        "vgb": ("VGB", "#0072B2"),
        "vgb_momentum": ("VGB-Momentum", "#D55E00"),
        "smc4": ("SMC (N=4)", "#00855F"),
        "smc16": ("SMC (N=16)", "#A3418D"),
        "smc64": ("SMC (N=64)", "#5A519C"),
        "smc_clone": ("SMC clone", "#7C6492"),
        "cars_terminal": ("CARS terminal-only", "#007B9E"),
        "cars_pruning": ("CARS pruning (support reference)", "#9A6700"),
    }
    arms = {}
    for arm in (*CONTROL_ARMS, *GUIDED_ARMS):
        label, color = labels[arm]
        config = tuning["chosen_configs"].get(arm, {})
        if arm == "smc_clone":
            config = tuning["chosen_configs"]["smc"]
            label = f"{label} (N={config['particles']})"
        if arm == "vgb":
            label = f"{label} (K={config['chains']})"
        if arm == "vgb_momentum":
            label = f"{label} (χ={config['chi']:g}, K={config['chains']})"
        arms[arm] = dict(label=label, color=color, vgb_steps=8, particles=0, chains=1, chi=1.0,
                         reference=arm in REFERENCE_ARMS)
        arms[arm].update(config)
    return arms


def generate_entries(out, split, count, stage):
    (out / "boards").mkdir(parents=True, exist_ok=True)
    entries = []
    for side in SIDES:
        with stage("generate_boards", side=side, split=split):
            for board in make_boards(side, count, split, BOARD_SEED):
                file = f"boards/{board.key}.json"
                write_json(out / file, board_record(board))
                entries.append(dict(board=board.key, side=side, file=file, horizon=board.horizon, n_valid=board.n_valid))
    return entries


def prepare(root, pilot, steps, device, *, fitted_value_iteration=False):
    specs = PILOT_POTENTIALS if pilot else FULL_POTENTIALS
    config = dict(protocol=PROTOCOL, mode="pilot" if pilot else "full", train_steps=steps,
                  code_hash=source_code_hash(), potentials=[asdict(spec) for spec in specs],
                  fitted_value_iteration=fitted_value_iteration)
    key = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out = root / f"prepared-{key}"
    out.mkdir(parents=True, exist_ok=True)
    stage = timing(out / "preparation-timing.jsonl")
    manifest_path = out / "manifest.json"
    with artifact_lock(out / ".prepare.lock"):
        if not manifest_path.exists():
            manifest = dict(**config, preparation_key=key, source=source_revision(), board_seed=BOARD_SEED,
                            checkpoints=list(SEEDS), draws=[0, 1], budget_multipliers=list(BUDGET_MULTIPLIERS),
                            cost_modes=[list(mode) for mode in MODES], diagnostic_draws=16 if pilot else 256,
                            fidelity_outputs=32 if pilot else 512,
                            tuning_boards=generate_entries(out, "tune", 2 if pilot else 16, stage))
            write_json(manifest_path, manifest)
        sizes = sorted({spec.samples for spec in specs if spec.samples})
        with stage("prepare_checkpoints"):
            prepare_checkpoints(out, steps=steps, sizes=sizes, device=device, stage=stage, pilot=pilot,
                                fitted_value_iteration=fitted_value_iteration)
        write_json(root / "prepared-path.json", dict(prepared_dir=str(out.resolve())))
    print(f"prepared_dir={out.resolve()}", flush=True)
    return out


def stream_seed(checkpoint, board, draw):
    key = f"maze-v3/draw/{checkpoint}/{board}/{draw}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "big") % (2 ** 63)


def prepared_manifest(prepared, pilot):
    manifest = read_json(prepared / "manifest.json")
    if (manifest["protocol"] != PROTOCOL or manifest["mode"] != ("pilot" if pilot else "full")
            or manifest["code_hash"] != source_code_hash()):
        raise ValueError(f"Prepared artifacts do not match the requested mode and current code: {prepared}")
    return manifest


def frozen_tuning(prepared, manifest):
    path = prepared / "tuning.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}; run --tune before evaluation.")
    tuning = read_json(path)
    if (tuning["preparation_key"] != manifest["preparation_key"] or tuning["prereg_sha256"] != prereg_hash()
            or tuning["protocol"] != PROTOCOL):
        raise ValueError(f"Tuning freeze does not match the prepared artifacts or preregistration: {path}")
    return tuning


def target_for_unit(prepared, entry, model, stage, context):
    board, routes = unpack_board(read_json(prepared / entry["file"]))
    with stage("l2r_target", **context):
        endings, guide, target = l2r_target(model, board, routes)
    return board, routes, endings, guide, target


@torch.inference_mode()
def tune(prepared, pilot, device):
    manifest = prepared_manifest(prepared, pilot)
    stage = timing(prepared / "tuning-timing.jsonl")
    directory = prepared / "tuning-units"
    directory.mkdir(parents=True, exist_ok=True)
    with artifact_lock(prepared / ".tune.lock"):
        if (prepared / "tuning.json").is_file():
            frozen_tuning(prepared, manifest)
            return
        configs, sweep = tuning_configs(manifest)
        results, value_split = [], {}
        for checkpoint in manifest["checkpoints"]:
            model, learned, validation = load_checkpoint(prepared / f"checkpoint-{checkpoint}.pt", device)
            value_split[str(checkpoint)] = validation
            for entry in manifest["tuning_boards"]:
                context = dict(board=entry["board"], side=entry["side"], checkpoint=checkpoint)
                path = directory / f"{entry['board']}-{checkpoint}.json"
                if path.exists():
                    results.append(read_json(path))
                    continue
                with stage("tuning_unit", **context):
                    board, _, endings, guide, _ = target_for_unit(prepared, entry, model, stage, context)
                    proposal = Proposal(model, board)
                    draws = manifest["diagnostic_draws"]
                    families = list(diagnostic_families(board, proposal, endings, guide, draws=draws))
                    diagnostics, counts = {}, {}
                    for parameters in manifest["potentials"]:
                        spec = PotentialSpec(**parameters)
                        if pilot and spec.name == PILOT_LOOKAHEAD_TIMING.name:
                            continue
                        with stage("tuning_diagnostics", potential=spec.name, **context):
                            diagnostics[spec.name] = law_diagnostics(board, proposal, endings, guide, learned, spec,
                                                                      families, draws=draws)
                        names = (["plugin", *configs] if spec.name in sweep else
                                 ["plugin", *SMC_ARMS] if not spec.q and spec.beta == 1 else [])
                        # The SMC-only cells outside the sweep are used for the MDE after M is frozen.
                        for name in names:
                            arm, kwargs = configs.get(name, ("plugin", {}))
                            for draw in manifest["draws"]:
                                with stage("tuning_sample", potential=spec.name, config=name, draw=draw, **context):
                                    result = run_stream(model, board, spec, arm,
                                                        stream_seed(checkpoint, board.key, draw),
                                                        (128 * board.horizon,), endings, guide, learned, **kwargs)
                                counts.setdefault(spec.name, {}).setdefault(name, []).append(
                                    result["curve"][0]["distinct"])
                    unit = dict(**context, base_success_rate=guide.root_value, diagnostics=diagnostics, distinct=counts)
                    write_json(path, unit)
                    results.append(unit)
        tuning = freeze_tuning(manifest, configs, sweep, results, value_split)
        write_json(prepared / "tuning.json", tuning)
        print(f"tuning_json={(prepared / 'tuning.json').resolve()}", flush=True)


def evaluation_manifest(prepared, out, pilot):
    base = prepared_manifest(prepared, pilot)
    tuning = frozen_tuning(prepared, base)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    with artifact_lock(out / ".manifest.lock"):
        if path.exists():
            manifest = read_json(path)
            if (manifest["preparation_key"] != base["preparation_key"] or manifest["tuning"] != tuning):
                raise ValueError(f"Output directory belongs to a different tuning freeze: {out}")
            return manifest
        arms = arm_metadata(tuning)
        boards = generate_entries(out, "eval", tuning["board_count"], timing(out / "evaluation-boards.jsonl"))
        manifest = dict(**base, tuning=tuning, arms=arms, boards=boards, potential_arms={
            spec["name"]: [arm for arm in arms if not (spec["samples"] and arm == "cars_pruning")]
            for spec in base["potentials"]
        })
        if pilot:
            board = next(entry["board"] for entry in boards if entry["side"] == 15)
            manifest["timing_unit"] = dict(potential=PILOT_LOOKAHEAD_TIMING.name, board=board, checkpoint=SEEDS[0])
        write_json(out / "tuning.json", tuning)
        write_json(path, manifest)
        return manifest


def evaluate_unit(out, manifest, entry, checkpoint, checkpoint_data, stage, *, fidelity_pass=False):
    model, learned, _ = checkpoint_data
    context = dict(board=entry["board"], checkpoint=checkpoint, side=entry["side"])
    board, routes, endings, guide, target = target_for_unit(out, entry, model, stage, context)
    budgets = tuple(h * board.horizon for h in manifest["budget_multipliers"])
    if fidelity_pass:
        fidelity = Fidelity(target)
    else:
        proposal = Proposal(model, board)
        draws = manifest["diagnostic_draws"]
        families = list(diagnostic_families(board, proposal, endings, guide, draws=draws))
    controls, ceilings, rows = {}, {}, []
    for parameters in unit_potentials(manifest, entry["board"], checkpoint):
        spec = PotentialSpec(**parameters)
        arms = fidelity_arms(manifest, spec.name) if fidelity_pass else manifest["potential_arms"][spec.name]
        if not arms:
            continue
        if not fidelity_pass:
            with stage("potential_error", potential=spec.name, **context):
                error = law_diagnostics(board, proposal, endings, guide, learned, spec, families, draws=draws)
        if spec.q and spec.q not in ceilings:
            ceilings[spec.q] = support_ceiling(board, guide, routes, spec.q)
        for draw in manifest["draws"]:
            seed = stream_seed(checkpoint, entry["board"], draw)
            for arm in arms:
                options = manifest["arms"][arm]
                keys = dict(arm=arm, potential=spec.name, draw=draw, **context)
                reused = (draw, arm) in controls
                if reused:
                    result = controls[draw, arm]
                elif fidelity_pass and spec.q and not ceilings[spec.q] and arm not in CONTROL_ARMS:
                    result = dict(stop="empty_support", fidelity_n=0, matched=False, counts={}, wall_seconds=0)
                else:
                    with stage("fidelity_sample" if fidelity_pass else "sample", **keys):
                        result = run_stream(
                            model, board, None if arm in CONTROL_ARMS else spec, arm, seed,
                            () if fidelity_pass else budgets, endings, guide, learned,
                            **{key: options[key] for key in ("particles", "chains", "chi", "vgb_steps")},
                            **(dict(fidelity=fidelity, outputs=manifest["fidelity_outputs"]) if fidelity_pass else {}),
                        )
                    if arm in CONTROL_ARMS:
                        controls[draw, arm] = result
                row = dict(**keys, draw_seed=seed, n_valid=board.n_valid, horizon=board.horizon,
                           **{**result, "wall_seconds": 0.0 if reused else result["wall_seconds"]}, reused_control=reused)
                if not fidelity_pass:
                    row.update(error=error, support_ceiling=ceilings.get(spec.q), base_success_rate=guide.root_value)
                    row["curve"] = [{**point, "budget_h": point["budget"] // board.horizon} for point in result["curve"]]
                rows.append(row)
    return rows


@torch.inference_mode()
def evaluate(prepared, out, pilot, shard, shard_count, device, *, fidelity_pass=False):
    if fidelity_pass and not (out / "manifest.json").is_file():
        raise ValueError("Complete the evaluation array before running fidelity.")
    manifest = evaluation_manifest(prepared, out, pilot)
    units = out / ("fidelity" if fidelity_pass else "units")
    units.mkdir(parents=True, exist_ok=True)
    prefix = "fidelity-timing" if fidelity_pass else "timing"
    stage = timing(out / f"{prefix}-{shard:04d}-of-{shard_count:04d}.jsonl")
    boards = list(enumerate(manifest["boards"]))
    checkpoints = list(enumerate(manifest["checkpoints"]))
    timing_unit = manifest.get("timing_unit")
    if timing_unit:
        checkpoints.sort(key=lambda item: item[1] != timing_unit["checkpoint"])
    if fidelity_pass:
        missing = [(entry["board"], checkpoint) for _, entry in boards for _, checkpoint in checkpoints
                   if not (out / "units" / f"{entry['board']}-{checkpoint}.json").is_file()]
        if missing:
            raise ValueError(f"Complete the evaluation array before fidelity; {len(missing)} units missing.")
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
                with stage("fidelity_unit" if fidelity_pass else "unit",
                           shard=shard, board=board, checkpoint=checkpoint, side=entry["side"]):
                    rows = evaluate_unit(out, manifest, entry, checkpoint, checkpoint_data, stage,
                                         fidelity_pass=fidelity_pass)
                    write_json(path, dict(board=board, checkpoint=checkpoint, rows=rows))
                print(f"{PROTOCOL} stage={prefix} shard={shard} checkpoint={checkpoint} "
                      f"board={board} side={entry['side']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--stage", choices=("all", "prepare", "tune", "evaluate", "fidelity"))
    stages.add_argument("--tune", action="store_const", dest="stage", const="tune")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, help="Exact prepared-* directory for tune, evaluate and fidelity")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--train-steps", type=int, help="Pilot-only training step override")
    parser.add_argument("--fitted-value-iteration", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stage = args.stage or ("all" if args.pilot else "prepare")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be in [0, shard count)")
    if args.shard_count > 1 and stage not in {"evaluate", "fidelity"}:
        parser.error("only evaluation and fidelity can be sharded")
    if stage in {"tune", "evaluate", "fidelity"} and args.prepared_dir is None:
        parser.error(f"--stage {stage} requires --prepared-dir")
    if args.train_steps is not None and (not args.pilot or args.train_steps < 1):
        parser.error("--train-steps requires a positive pilot-only step count")
    if args.full and stage == "all":
        parser.error("submit full stages separately so tuning freezes before eval is opened")
    steps = args.train_steps or (20 if args.pilot else 1200)
    torch.set_num_threads(2)
    prepared = args.prepared_dir
    if stage in {"all", "prepare"}:
        prepared = prepare(args.output_dir, args.pilot, steps, args.device,
                           fitted_value_iteration=args.fitted_value_iteration)
    if stage in {"all", "tune"}:
        tune(prepared, args.pilot, args.device)
    if stage in {"all", "evaluate"}:
        evaluate(prepared, args.output_dir, args.pilot, args.shard_index, args.shard_count, args.device)
    if stage in {"all", "fidelity"}:
        evaluate(prepared, args.output_dir, args.pilot, args.shard_index, args.shard_count, args.device, fidelity_pass=True)
    if stage == "all":
        from .analysis import analyze
        from .prereg import preregistered_results

        with timing(args.output_dir / "pilot-analysis-timing.jsonl")("prereg_and_analysis"):
            manifest, rows = load_grid([args.output_dir])
            _, fidelity = load_grid([args.output_dir], fidelity=True)
            write_json(args.output_dir / "prereg-results.json", preregistered_results(manifest, rows, fidelity))
            analyze(args.output_dir / "analysis", manifest, rows, fidelity, replicates=10_000, seed=722)


if __name__ == "__main__":
    main()
