"""Run the CECS Maze v3 chain on Modal using a pinned source archive."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

SOURCE_COMMIT = "2a08bf5f941051cb28dd839024ac77f76ab850b4"
REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
VOLUME_NAME = "nam-maze-v3"
VOLUME_PATH = "/mnt/maze-v3"
MODULE = "src.maze.v3"
ARRAY_SIZES = {"tune": 24, "evaluate": 256, "fidelity": 256}
PROCESSES_PER_TASK = 4
FULL_STAGES = ("prepare", "tune", "tune-merge", "evaluate", "fidelity", "prereg", "analysis")

launcher = modal.App("nam-maze-v3-launcher", include_source=False)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def build_image(workspace: Path):
    checkout = workspace / "checkout"
    checkout.mkdir()
    archive = workspace / "source.tar"
    subprocess.run(["git", "archive", "--output", str(archive), SOURCE_COMMIT], cwd=REPO_ROOT, check=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(checkout)], check=True)
    revision = checkout / "SOURCE_COMMIT"
    revision.write_text(f"{SOURCE_COMMIT}\n", encoding="utf-8")

    # Stage the worker module separately from the experiment source.
    runner = workspace / "maze_app.py"
    shutil.copyfile(__file__, runner)
    return (
        modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.10")
        .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("numpy==2.2.6", "scipy", "matplotlib", "tqdm")
        .env({"PYTHONPATH": f"{PROJECT_DIR}:/root", "PYTHONDONTWRITEBYTECODE": "1"})
        .workdir(PROJECT_DIR)
        .add_local_dir(checkout / "src", f"{PROJECT_DIR}/src", ignore=[], copy=True)
        .add_local_file(revision, f"{PROJECT_DIR}/SOURCE_COMMIT", copy=True)
        .add_local_file(runner, "/root/maze_app.py")
    )


def prepared_dir(root: str) -> Path:
    pointer = Path(root) / "prepared-path.json"
    if not pointer.is_file():
        raise FileNotFoundError(f"Missing {pointer}. Run the prepare stage first.")
    return Path(json.loads(pointer.read_text(encoding="utf-8"))["prepared_dir"])


def stage_env(root: str, threads: str) -> dict[str, str]:
    env = dict(os.environ, MAZE_V3_ROOT=root, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    env.pop("MAZE_V3_CHECK_QUOTA", None)
    if threads == "1":
        env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def run_command(args: list[str], env: dict[str, str], *, check: bool = True):
    command = [sys.executable, "-u", "-m", *args]
    print(shlex.join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT_DIR, env=env, check=check)


def check_run_mode(root: str, mode: str):
    if (Path(root) / "prepared-path.json").is_file():
        manifest = prepared_dir(root) / "manifest.json"
        if json.loads(manifest.read_text(encoding="utf-8"))["mode"] != mode:
            raise ValueError(f"{root} belongs to a different run mode. Choose a separate --run for {mode}.")


def run_prepare(root: str):
    volume.reload()
    check_run_mode(root, "full")
    try:
        run_command([MODULE, "--full", "--stage", "prepare", "--output-dir", root], stage_env(root, "2"))
        (prepared_dir(root) / "tuning-units").mkdir(exist_ok=True)
    finally:
        volume.commit()


def run_prepare_manifest(root: str):
    """Write the prepared manifest and tuning boards without training any checkpoint."""
    volume.reload()
    check_run_mode(root, "full")
    import src.maze.v3.__main__ as cli

    original = cli.prepare_checkpoints
    cli.prepare_checkpoints = lambda *args, **kwargs: None
    try:
        out = cli.prepare(Path(root), False, 1200, "cuda")
    finally:
        cli.prepare_checkpoints = original
        volume.commit()
    return str(out)


def run_prepare_checkpoint(root: str, seed: int):
    """Train one checkpoint exactly as prepare_checkpoints does (each seed is self-seeded, so order is irrelevant)."""
    volume.reload()
    import src.maze.v3.__main__ as cli
    from src.maze.v3.potentials import FULL_POTENTIALS

    out = prepared_dir(root)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    sizes = sorted({spec.samples for spec in FULL_POTENTIALS if spec.samples})
    stage = cli.timing(out / f"preparation-timing-{seed}.jsonl")
    try:
        cli.prepare_checkpoints(out, checkpoints=[seed], board_seed=manifest["board_seed"], steps=manifest["train_steps"],
                                sizes=sizes, device="cuda", stage=stage, pilot=False,
                                fitted_value_iteration=manifest["fitted_value_iteration"])
    finally:
        volume.commit()
    return seed


def run_pilot(root: str):
    volume.reload()
    check_run_mode(root, "pilot")
    try:
        run_command([MODULE, "--pilot", "--stage", "all", "--output-dir", root], stage_env(root, "1"))
    finally:
        volume.commit()


def run_array_task(root: str, stage: str, array_index: int, array_size: int) -> int:
    volume.reload()
    prepared = prepared_dir(root)
    env = stage_env(root, "1")
    env.update(SLURM_ARRAY_TASK_ID=str(array_index), MAZE_V3_ARRAY_SIZE=str(array_size))
    shard_count = array_size * PROCESSES_PER_TASK
    first_shard = array_index * PROCESSES_PER_TASK
    common = [MODULE, "--full", "--stage", stage, "--prepared-dir", str(prepared), "--output-dir", root]
    failures = []
    try:
        with ThreadPoolExecutor(max_workers=PROCESSES_PER_TASK) as pool:
            jobs = {
                pool.submit(
                    run_command,
                    [*common, "--shard-index", str(shard), "--shard-count", str(shard_count)],
                    env,
                    check=False,
                ): shard
                for shard in range(first_shard, first_shard + PROCESSES_PER_TASK)
            }
            for job in as_completed(jobs):
                result = job.result()
                # Volume v2 can commit via sync while the sibling processes are still writing.
                subprocess.run(["sync", VOLUME_PATH], check=True)
                if result.returncode:
                    failures.append((jobs[job], result.returncode))
    finally:
        volume.commit()
    if failures:
        raise RuntimeError(f"{stage} array task {array_index} failed (shard, exit code): {failures}")
    return array_index


def run_cpu_stage(root: str, stage: str):
    volume.reload()
    try:
        if stage == "open-evaluation":
            # Publish the shared manifest once before the array starts on separate Volume mounts.
            from src.maze.v3.__main__ import evaluation_manifest

            evaluation_manifest(prepared_dir(root), Path(root), pilot=False)
            (Path(root) / "units").mkdir(exist_ok=True)
            (Path(root) / "fidelity").mkdir(exist_ok=True)
        elif stage == "tune-merge":
            run_command(
                [MODULE, "--full", "--stage", stage, "--prepared-dir", str(prepared_dir(root)), "--output-dir", root],
                stage_env(root, "1"),
            )
        elif stage == "prereg":
            run_command([f"{MODULE}.prereg", "--input", root], stage_env(root, "2"))
        elif stage == "analysis":
            run_command(
                [f"{MODULE}.analysis", "--input", root, "--output-dir", f"{root}/analysis"], stage_env(root, "2")
            )
        else:
            raise ValueError(f"Unknown CPU stage {stage!r}")
    finally:
        volume.commit()


@launcher.local_entrypoint()
def pipeline(run: str = "full-r6", stage: str = "all"):
    """Run the whole chain or resume a single stage against the same Volume path."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run):
        raise ValueError("Pass a run name such as full-r6 or pilot-r6")
    stage = {"eval": "evaluate", "tune_merge": "tune-merge"}.get(stage, stage)
    if stage not in ("all", *FULL_STAGES, "pilot"):
        raise ValueError(f"Choose a stage from {('all', *FULL_STAGES, 'pilot')}")
    stages = FULL_STAGES if stage == "all" else (stage,)
    max_containers = int(os.environ.get("MODAL_MAX_CONTAINERS", "64"))
    if max_containers < 1:
        raise ValueError("MODAL_MAX_CONTAINERS must be positive")
    gpu = os.environ.get("MODAL_GPU", "L4")
    root = f"{VOLUME_PATH}/outputs/maze_v3/{run}"

    print(f"Maze v3 run={run} source={SOURCE_COMMIT} stage={stage} volume={VOLUME_NAME}", flush=True)
    with TemporaryDirectory(prefix="maze-v3-modal-") as directory:
        # Register the worker functions after the local entrypoint has staged the archive.
        app = modal.App("nam-maze-v3", image=build_image(Path(directory)), include_source=False)
        resources = dict(volumes={VOLUME_PATH: volume}, timeout=6 * 3600, retries=1)
        gpu_resources = dict(**resources, cpu=8, memory=16 * 1024)
        prepare = app.function(gpu="L40S", **gpu_resources)(run_prepare)
        big = dict(**resources, cpu=8, memory=32 * 1024)
        prepare_manifest = app.function(gpu="L4", **big)(run_prepare_manifest)
        prepare_checkpoint = app.function(gpu=os.environ.get("MODAL_PREPARE_GPU", "H100"),
                                          **{**big, "timeout": 24 * 3600})(run_prepare_checkpoint)
        pilot = app.function(gpu=gpu, **gpu_resources)(run_pilot)
        array_task = app.function(gpu=gpu, max_containers=max_containers, **gpu_resources)(run_array_task)
        cpu_stage = app.function(cpu=2, memory=32 * 1024, **resources)(run_cpu_stage)

        with app.run():
            for step in stages:
                print(f"Starting {step} for {run}", flush=True)
                if step == "prepare":
                    # Parallel per-checkpoint training (pilot r6 projected 36.5 GPU-h serial), then the stock prepare
                    # call, which finds every checkpoint present and only writes prepared-path.json.
                    print(f"prepared manifest: {prepare_manifest.remote(root)}", flush=True)
                    from_seeds = json.loads(os.environ.get("MAZE_SEEDS", "[461, 462, 463]"))
                    for seed in prepare_checkpoint.map([root] * len(from_seeds), from_seeds):
                        print(f"checkpoint {seed} prepared", flush=True)
                    prepare.remote(root)
                elif step == "pilot":
                    pilot.remote(root)
                elif step in ARRAY_SIZES:
                    if step == "evaluate":
                        cpu_stage.remote(root, "open-evaluation")
                    size = ARRAY_SIZES[step]
                    inputs = ((root, step, index, size) for index in range(size))
                    print(f"{step}: {size} array tasks, {PROCESSES_PER_TASK} shards per task", flush=True)
                    failures = 0
                    for finished, result in enumerate(
                        array_task.starmap(inputs, order_outputs=False, return_exceptions=True), start=1
                    ):
                        if isinstance(result, Exception):
                            failures += 1
                            print(f"{step}: {finished}/{size} finished, array task failed: {result}", flush=True)
                        else:
                            print(f"{step}: {finished}/{size} finished, array index {result} complete", flush=True)
                    if failures:
                        raise RuntimeError(f"{step}: {failures}/{size} array tasks failed. Resume with --stage {step}.")
                else:
                    cpu_stage.remote(root, step)
                print(f"Finished {step} for {run}", flush=True)

    print(f"Outputs saved to {VOLUME_NAME} at /outputs/maze_v3/{run}", flush=True)
