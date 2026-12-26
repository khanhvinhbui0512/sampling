"""Run paper-aligned LLaDA/GSM8K Base, TLC, and adapted ReMDM-loop settings.

Base and TLC execute the Two-Temperatures authors' pinned evaluation code.
ReMDM-loop uses a local adaptation on the same GSM8K inputs.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
OFFICIAL_DIR = "/opt/2-temps-dLLM"
DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"
OFFICIAL_COMMIT = "23e6d8831c7e81fa98365ebfc4fe123a43280230"

volume = modal.Volume.from_name("sampling-data", create_if_missing=True)
app = modal.App("sampling-paper-two-temperatures")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.52.4", "accelerate==1.4.0", "trl==0.19.1",
        "datasets==4.0.0", "tiktoken==0.9.0", "evaluate", "sentencepiece",
        "pyyaml", "tqdm", "numpy>=1.26.0", "pandas", "einops",
    )
    .run_commands(
        "git clone https://github.com/metodj/2-temps-dLLM.git /opt/2-temps-dLLM",
        f"cd {OFFICIAL_DIR} && git checkout {OFFICIAL_COMMIT}",
        f"pip install --no-deps -e {OFFICIAL_DIR}",
    )
    .env({"HF_HOME": f"{DATA_DIR}/.cache/huggingface", "PYTHONUNBUFFERED": "1"})
    .workdir(PROJECT_DIR)
    .add_local_dir(REPO_ROOT / "src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__/**"])
)


def _result_path(root: Path, method: str, seed: int) -> Path:
    return root / method / f"checkpoint-{method}_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"


def _run_chunk_impl(method: str, first_seed: int, seed_count: int, questions: int, output_dir: str, batch_size: int):
    """Run a restartable slice of the authors' 64-seed evaluation."""
    if method not in {"Base", "TLC", "ReMDM-Loop"}:
        raise ValueError("method must be Base, TLC, or ReMDM-Loop")
    if not 1 <= questions <= 300 or first_seed < 0 or seed_count <= 0 or first_seed + seed_count > 64:
        raise ValueError("questions must be 1..300 and seed slice must fit in 0..63")
    if batch_size <= 0 or Path(output_dir).is_absolute() or ".." in Path(output_dir).parts:
        raise ValueError("invalid batch_size or output_dir")

    volume.reload()
    root = Path(DATA_DIR) / output_dir
    root.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first_seed, first_seed + seed_count))
    pending = []
    for seed in seeds:
        files = list(_result_path(root, method, seed).glob("gsm8k_*_generations.json"))
        if len(files) == 1:
            try:
                if len(json.loads(files[0].read_text())["generations"]) == questions:
                    continue
            except (OSError, ValueError, KeyError):
                pass
        pending.append(seed)
    if not pending:
        print(f"{method} seeds {seeds}: already complete", flush=True)
        return {"method": method, "seeds": seeds, "skipped": True}

    tag = "low_confidence-K256" if method == "Base" else method
    if method == "ReMDM-Loop":
        # The original ReMDM paper did not evaluate GSM8K. This arm adapts its
        # 32-token LLaDA loop independently to each of the eight GSM8K blocks.
        pending = seeds
        command = [
            "python", "-m", "src.text_generation.shared_paper",
            "--first-seed", str(first_seed), "--seed-count", str(seed_count),
            "--questions", str(questions), "--output-dir", str(root / method),
            "--batch-size", str(batch_size),
        ]
        cwd = PROJECT_DIR
    else:
        command = [
            "accelerate", "launch", "--config_file", f"{OFFICIAL_DIR}/accelerate_configs/1gpu.yaml",
            "-m", "eval.eval", "--config", f"{OFFICIAL_DIR}/configs/llada_8b_instruct.yaml",
            "--dataset", "gsm8k", "--batch_size", str(batch_size),
            "--output_dir", str(root / method), "--run_name", method,
            "--seeds", ",".join(map(str, pending)), "--temperature", "0.8",
            "--temperature_pos", "1.0", "--n_test", str(questions),
            "--remasking", "low_confidence" if method == "Base" else "TLC",
        ]
        if method == "Base":
            command.extend(["--diffusion_steps", "256"])
        cwd = OFFICIAL_DIR
    manifest = {
        "paper": "A Tale of Two Temperatures, Table 1, LLaDA-8B-Instruct/GSM8K"
                 if method != "ReMDM-Loop" else "ReMDM-loop adapted to the shared GSM8K protocol",
        "official_code": "https://github.com/metodj/2-temps-dLLM",
        "official_commit": OFFICIAL_COMMIT,
        "method": tag,
        "questions": questions,
        "sample_seeds": seeds,
        "generation_length": 256,
        "block_length": 32,
        "token_temperature": 0.8,
        "position_temperature": 1.0 if method == "TLC" else None,
        "command": command,
    }
    (root / f"{method}_seed_{first_seed:02d}_{seeds[-1]:02d}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print("Running paper protocol:", " ".join(command), flush=True)
    try:
        environment = dict(os.environ, PYTHONPATH=f"{PROJECT_DIR}:{OFFICIAL_DIR}")
        subprocess.run(command, cwd=cwd, env=environment, check=True)
    finally:
        volume.commit()
    return {"method": method, "seeds": pending, "questions": questions}


@app.function(
    image=image,
    gpu=os.environ.get("MODAL_GPU", "RTX-PRO-6000:1"),
    volumes={DATA_DIR: volume},
    cpu=8,
    memory=32768,
    max_containers=4,
    timeout=24 * 3600,
)
def run_chunk(method: str, first_seed: int, seed_count: int, questions: int, output_dir: str, batch_size: int):
    """Run a restartable slice of the authors' 64-seed evaluation."""
    return _run_chunk_impl(method, first_seed, seed_count, questions, output_dir, batch_size)


@app.function(
    image=image,
    gpu="RTX-PRO-6000:1",
    volumes={DATA_DIR: volume},
    cpu=8,
    memory=32768,
    max_containers=1,
    timeout=7 * 3600,
)
def run_capped_comparison(output_dir: str, questions: int = 300, samples: int = 2,
                          batch_size: int = 8, first_seed: int = 0):
    """One GPU call for a small paired run with a seven-hour execution ceiling.

    At Modal's 2026-11-27 RTX PRO 6000 rate of $3.03/GPU-hour, the seven-hour
    function limit caps execution at $21.21 GPU, leaving room below $30 for
    startup/idle time. Submit this function at most once per workspace after
    checking its existing GPU spend and active workloads.
    """
    if not 1 <= samples <= 2 or questions != 300 or batch_size <= 0 or first_seed < 0 or first_seed + samples > 64:
        raise ValueError("capped comparison requires 300 questions and one or two valid seeds")
    if Path(output_dir).is_absolute() or ".." in Path(output_dir).parts:
        raise ValueError("output_dir must be relative to the sampling-data volume")
    methods = ("Base", "TLC", "ReMDM-Loop")
    started = time.monotonic()
    completed = []
    for seed in range(first_seed, first_seed + samples):
        for method in methods:
            # Leave at least one seed's typical duration before Modal's hard
            # timeout. Every completed method/seed is committed separately.
            if time.monotonic() - started > 5.5 * 3600:
                return {"complete": False, "completed": completed, "reason": "time reserve reached"}
            _run_chunk_impl(method, seed, 1, questions, output_dir, batch_size)
            completed.append({"method": method, "seed": seed})
    from src.text_generation.paper_metrics import summarize_results

    root = Path(DATA_DIR) / output_dir
    result = summarize_results(root, list(methods), questions, samples, first_seed=first_seed)
    (root / "paper_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return {"complete": True, "completed": completed, "comparison": result}


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=2, timeout=600)
def summarize(questions: int, samples: int, methods: str, output_dir: str, first_seed: int = 0):
    from src.text_generation.paper_metrics import summarize_results

    volume.reload()
    root = Path(DATA_DIR) / output_dir
    result = summarize_results(root, methods.split(","), questions, samples, first_seed=first_seed)
    (root / "paper_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=2, timeout=600)
def progress(questions: int, samples: int, methods: str, output_dir: str, first_seed: int = 0):
    if Path(output_dir).is_absolute() or ".." in Path(output_dir).parts:
        raise ValueError("output_dir must be relative to the sampling-data volume")
    volume.reload()
    root = Path(DATA_DIR) / output_dir
    result = {}
    for method in methods.split(","):
        complete = 0
        for seed in range(first_seed, first_seed + samples):
            files = list(_result_path(root, method, seed).glob("gsm8k_*_generations.json"))
            if len(files) == 1:
                try:
                    complete += int(len(json.loads(files[0].read_text())["generations"]) == questions)
                except (OSError, ValueError, KeyError):
                    pass
        result[method] = {"complete_seeds": complete, "total_seeds": samples}
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def main(
    questions: int = 1,
    samples: int = 1,
    first_seed: int = 0,
    seeds_per_job: int = 4,
    methods: str = "Base,TLC",
    output_dir: str = "outputs/text/paper-two-temperatures",
    batch_size: int = 8,
    summarize_only: bool = False,
    status_only: bool = False,
):
    selected = [part.strip() for part in methods.split(",")]
    if not selected or len(set(selected)) != len(selected) or any(x not in {"Base", "TLC", "ReMDM-Loop"} for x in selected):
        raise ValueError("methods must be Base,TLC,ReMDM-Loop or a subset")
    if not 1 <= samples <= 64 or first_seed < 0 or first_seed + samples > 64 or seeds_per_job <= 0:
        raise ValueError("seed range must fit in 0..63 and seeds_per_job must be positive")
    if summarize_only and status_only:
        raise ValueError("choose only one of summarize_only or status_only")
    if status_only:
        progress.remote(questions, samples, ",".join(selected), output_dir, first_seed)
        return
    if summarize_only:
        summarize.remote(questions, samples, ",".join(selected), output_dir, first_seed)
        return
    for method in selected:
        for first in range(first_seed, first_seed + samples, seeds_per_job):
            count = min(seeds_per_job, first_seed + samples - first)
            run_chunk.remote(method, first, count, questions, output_dir, batch_size)
    summarize.remote(questions, samples, ",".join(selected), output_dir, first_seed)
