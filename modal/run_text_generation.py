"""Run the LLaDA/GSM8K text-generation comparison on Modal."""

import os
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"

volume = modal.Volume.from_name("sampling-data", create_if_missing=True)
app = modal.App("sampling-text-generation")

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
    .add_local_dir(REPO_ROOT / "tests", f"{PROJECT_DIR}/tests", ignore=["**/__pycache__/**"])
)


@app.function(
    image=image,
    gpu=os.environ.get("MODAL_GPU", "RTX-PRO-6000:1"),
    volumes={DATA_DIR: volume},
    cpu=8,
    memory=32768,
    timeout=24 * 3600,
)
def run_text_generation(
    count: int = 1,
    samples: int = 1,
    length: int = 32,
    steps: int = 8,
    methods: str = "Base,ReMDM,Two-Temperatures,VGB,VGB-Momentum",
    output_dir: str = "outputs/text/gsm8k-modal-smoke",
    seed: int = 42,
):
    """Run a smoke by default; override flags for the pilot or full benchmark."""
    import json

    from src.text_generation.harness import LLaDAHarness
    from src.text_generation.run import METHODS, load_config, run
    from src.text_generation.task import load_examples

    if min(count, samples, length, steps) <= 0 or steps > length:
        raise ValueError("count, samples, length, steps must be positive and steps <= length")
    selected = [method.strip() for method in methods.split(",")]
    if not selected or len(set(selected)) != len(selected) or any(method not in METHODS for method in selected):
        raise ValueError(f"methods must be a comma-separated subset of {METHODS}")
    if Path(output_dir).is_absolute() or ".." in Path(output_dir).parts:
        raise ValueError("output_dir must be relative to the sampling-data volume")

    volume.reload()
    config = load_config(f"{PROJECT_DIR}/config/text/gsm8k_llada.yaml")
    config["methods"] = selected
    config["seed"] = seed
    config["data"]["count"] = count
    config["generation"].update(length=length, steps=steps, samples_per_question=samples)
    config["output_dir"] = str(Path(DATA_DIR) / output_dir)

    print(f"Model: {config['model']['name']}", flush=True)
    print(f"Methods: {', '.join(selected)}; problems={count}; samples={samples}; length={length}; steps={steps}", flush=True)
    try:
        examples = load_examples(config["data"]["split"], count)
        harness = LLaDAHarness(config["model"]["name"], dtype=config["model"]["dtype"])
        metrics = run(config, harness, examples)
        print(json.dumps(metrics, indent=2), flush=True)
        return metrics
    finally:
        volume.commit()


@app.function(image=image, cpu=2, timeout=600)
def run_tests():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", "test_text_generation.py", "-v"],
        cwd=PROJECT_DIR, check=True,
    )


@app.local_entrypoint()
def main(
    count: int = 1,
    samples: int = 1,
    length: int = 32,
    steps: int = 8,
    methods: str = "Base,ReMDM,Two-Temperatures,VGB,VGB-Momentum",
    output_dir: str = "outputs/text/gsm8k-modal-smoke",
    seed: int = 42,
):
    run_text_generation.remote(
        count=count, samples=samples, length=length, steps=steps,
        methods=methods, output_dir=output_dir, seed=seed,
    )
