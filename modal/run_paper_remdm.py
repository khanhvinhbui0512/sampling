"""Run the ReMDM paper's 32-token Countdown protocol on supplied instances."""

import json
import os
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"

volume = modal.Volume.from_name("sampling-data", create_if_missing=True)
app = modal.App("sampling-paper-remdm")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.57.1", "datasets==4.3.0", "huggingface_hub==0.36.0",
        "pyyaml", "numpy", "tqdm", "einops",
    )
    .env({
        "PYTHONPATH": PROJECT_DIR,
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": f"{DATA_DIR}/.cache/huggingface",
    })
    .workdir(PROJECT_DIR)
    .add_local_dir(REPO_ROOT / "src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO_ROOT / "config" / "text", f"{PROJECT_DIR}/config/text")
)


def _paths(dataset_path, output_dir):
    for value in (dataset_path, output_dir):
        if Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError("dataset_path and output_dir must be relative")
    source = (
        Path(PROJECT_DIR) / dataset_path if dataset_path.startswith("config/text/")
        else Path(DATA_DIR) / dataset_path
    )
    return source, Path(DATA_DIR) / output_dir


@app.function(
    image=image,
    gpu=os.environ.get("MODAL_GPU", "RTX-PRO-6000:1"),
    volumes={DATA_DIR: volume},
    cpu=8,
    memory=32768,
    timeout=24 * 3600,
)
def run_chunk(dataset_path: str, output_dir: str, count: int, samples: int, first_seed: int, seed_count: int):
    from src.text_generation.remdm_countdown import run

    if not 1 <= count <= 256 or not 1 <= samples <= 10 or first_seed < 0 or seed_count <= 0 or first_seed + seed_count > 20:
        raise ValueError("count 1..256, samples 1..10, seeds within 0..19 required")
    source, destination = _paths(dataset_path, output_dir)
    volume.reload()
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        "paper": "ReMDM Table 3 Countdown",
        "source": str(source),
        "source_rows": count,
        "samples_per_question": samples,
        "seeds": list(range(first_seed, first_seed + seed_count)),
        "generation_length": 32,
        "initial_tokens": 28,
        "loop_steps": 32,
        "remask_count": 1,
        "prompt_provenance": "supplied JSONL; the official four-shot template is public, but the 256 test rows are not bundled",
    }
    (destination / f"seed_{first_seed:02d}_{first_seed + seed_count - 1:02d}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    try:
        run(source, destination, count=count, seeds=range(first_seed, first_seed + seed_count), samples=samples)
    finally:
        volume.commit()


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=2, timeout=600)
def summarize_results(output_dir: str, count: int, samples: int, seeds: int):
    from src.text_generation.remdm_countdown import summarize

    _, destination = _paths("config/text/countdown_example.jsonl", output_dir)
    volume.reload()
    result = summarize(destination, count, samples, seeds)
    (destination / "paper_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.local_entrypoint()
def main(
    dataset_path: str = "config/text/countdown_example.jsonl",
    output_dir: str = "outputs/text/paper-remdm-countdown-smoke",
    count: int = 1,
    samples: int = 1,
    seeds: int = 1,
    seeds_per_job: int = 1,
):
    if not 1 <= seeds <= 20 or seeds_per_job <= 0:
        raise ValueError("seeds must be 1..20 and seeds_per_job positive")
    for first in range(0, seeds, seeds_per_job):
        run_chunk.remote(dataset_path, output_dir, count, samples, first, min(seeds_per_job, seeds - first))
    summarize_results.remote(output_dir, count, samples, seeds)
