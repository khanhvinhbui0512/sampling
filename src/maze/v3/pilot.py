"""Run the CECS dry run and extrapolate GPU-hours from its recorded timings."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

from . import FULL_DIAGNOSTIC_DRAWS, FULL_FIDELITY_OUTPUTS
from .artifacts import FIDELITY_SIDE, read_json, write_json
from .boards import SIDES
from .potentials import LEARNED_SIZES, PILOT_LEARNED_SIZES
from .training import SEEDS, value_epochs
from .tuning import TUNING_BOARD_COUNT


def events(directory, pattern):
    for path in sorted(directory.glob(pattern)):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["ok"]:
                yield event


def report_timings(prepared, out, wall_seconds):
    manifest = read_json(out / "manifest.json")
    prep = list(events(prepared, "preparation-timing.jsonl"))
    tune = list(events(prepared, "tuning-timing-*.jsonl"))
    evaluation = list(events(out, "timing-*.jsonl"))
    fidelity = list(events(out, "fidelity-timing-*.jsonl"))
    lookahead = next(event for event in evaluation if event["stage"] == "lookahead8_unit")
    eval_units = {event["side"]: event for event in evaluation if event["stage"] == "unit"}
    fidelity_unit = next(event for event in fidelity if event["stage"] == "fidelity_unit")
    examples = dict(side15_lookahead8_unit=lookahead, eval_unit=eval_units[FIDELITY_SIDE], fidelity_unit=fidelity_unit)
    for name, event in examples.items():
        print(f"pilot {name} board={event['board']} checkpoint={event['checkpoint']} "
              f"wall_seconds={event['wall_seconds']:.3f}", flush=True)

    # Estimate the serial workload before accounting for shard packing.
    diagnostic_scale = FULL_DIAGNOSTIC_DRAWS / manifest["diagnostic_draws"]
    extra_diagnostics = diagnostic_scale - 1
    lookahead_seconds = lookahead["wall_seconds"]
    eval_seconds = {}
    for side in SIDES:
        error_seconds = sum(event["wall_seconds"] for event in evaluation if event["stage"] == "potential_error"
                            and event["side"] == side and event["potential"] != lookahead["potential"])
        eval_seconds[side] = eval_units[side]["wall_seconds"] + extra_diagnostics * error_seconds
        if side != lookahead["side"]:
            eval_seconds[side] += lookahead_seconds
    tune_seconds = {}
    for side in SIDES:
        units = [event["wall_seconds"] for event in tune if event["stage"] == "tuning_unit" and event["side"] == side]
        diagnostics = sum(event["wall_seconds"] for event in tune
                          if event["stage"] == "tuning_diagnostics" and event["side"] == side)
        # The full tuning lookahead-8 cell has fewer arms than the timed eval cell.
        tune_seconds[side] = mean(units) + extra_diagnostics * diagnostics / len(units) + lookahead_seconds
    target_seconds = sum(event["wall_seconds"] for event in fidelity if event["stage"] == "l2r_target")
    output_scale = FULL_FIDELITY_OUTPUTS / manifest["fidelity_outputs"]
    fidelity_seconds = target_seconds + (fidelity_unit["wall_seconds"] - target_seconds) * output_scale

    def prep_seconds(stage):
        return mean(event["wall_seconds"] for event in prep if event["stage"] == stage)

    def training_work(sizes, pilot):
        return sum(size * value_epochs(size, pilot, manifest["fitted_value_iteration"]) for size in sizes)

    checkpoints = len(SEEDS)
    preparation_hours = checkpoints / 3600 * (
        prep_seconds("train_base") * 1200 / manifest["train_steps"]
        + prep_seconds("value_rollouts") * (max(LEARNED_SIZES) + 4096) / (max(PILOT_LEARNED_SIZES) + 64)
        + prep_seconds("train_values") * training_work(LEARNED_SIZES, False) / training_work(PILOT_LEARNED_SIZES, True)
        + prep_seconds("value_split_diagnostics") * 8 * FULL_DIAGNOSTIC_DRAWS / 16
    )
    projections = {}
    for board_count in (64, 128):
        serial = dict(prepare=preparation_hours, tune=sum(tune_seconds.values()) * TUNING_BOARD_COUNT * checkpoints / 3600,
                      eval=sum(eval_seconds.values()) * board_count * checkpoints / 3600,
                      fidelity=fidelity_seconds * board_count * checkpoints / 3600)
        packed = {stage: hours if stage == "prepare" else hours / 4 for stage, hours in serial.items()}
        projections[board_count] = dict(packed_gpu_hours=packed, serial_gpu_hours=serial,
                                        packed_total_gpu_hours=sum(packed.values()), serial_total_gpu_hours=sum(serial.values()))
        print(f"projected full-run GPU-hours boards_per_side={board_count} "
              f"packed_total={sum(packed.values()):.2f} serial_total={sum(serial.values()):.2f} "
              + " ".join(f"{stage}={hours:.2f}" for stage, hours in packed.items()), flush=True)
    print(f"pilot completed wall_seconds={wall_seconds:.3f}", flush=True)
    write_json(out / "pilot-timings.json", dict(units=examples, full_run=projections, pilot_wall_seconds=wall_seconds))


def run_pilot(out, steps, device, *, fitted_value_iteration):
    started = perf_counter()
    module = [sys.executable, "-u", "-m"]
    common = ["src.maze.v3", "--pilot", "--output-dir", str(out), "--device", device]

    def check_quota():
        if os.environ.get("MAZE_V3_CHECK_QUOTA") == "1":
            subprocess.run(["bash", str(Path(__file__).with_name("cecs_common.sh"))], check=True)

    def run(command):
        subprocess.run([*module, *command], check=True)

    def stage(name, *options):
        print(f"pilot stage={name}", flush=True)
        check_quota()
        run([*common, "--stage", name, *options])

    fitted = ["--fitted-value-iteration"] if fitted_value_iteration else []
    stage("prepare", "--train-steps", str(steps), *fitted)
    prepared = Path(read_json(out / "prepared-path.json")["prepared_dir"])
    inputs = ["--prepared-dir", str(prepared)]
    print("pilot stage=tune array_shards=2", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        shards = [workers.submit(stage, "tune", *inputs, "--shard-index", str(shard), "--shard-count", "2")
                  for shard in range(2)]
        for shard in shards:
            shard.result()
    stage("tune-merge", *inputs)
    stage("evaluate", *inputs)
    stage("fidelity", *inputs)
    for name, options in (("prereg", []), ("analysis", ["--output-dir", str(out / "analysis")])):
        print(f"pilot stage={name}", flush=True)
        check_quota()
        run([f"src.maze.v3.{name}", "--input", str(out), *options])
    report_timings(prepared, out, perf_counter() - started)
