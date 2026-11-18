"""Run the existing QM9 methods and diffusion baselines on one Modal volume."""

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"
NEW_METHODS = ("ReMDM", "Two-Temperatures")
DIVERSITY_METHODS = ("Temperature", "VGR-SWR", "BoN-MMR")
PROPOSAL_METHODS = NEW_METHODS + ("Temperature", "Base", "BoN", "BoN-MMR")
METHODS = ("Base", "BoN", "VGR", "VGB", "VGB-Momentum") + NEW_METHODS + DIVERSITY_METHODS + ("SMC",)

volume = modal.Volume.from_name("sampling-data")
app = modal.App("sampling-qm9-inference")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.11"
    )
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.57.1",
        "datasets==4.3.0",
        "huggingface_hub==0.36.0",
        "numpy",
        "pyyaml",
        "einops",
        "rdkit",
        "tqdm",
    )
    .env(
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONPATH": PROJECT_DIR,
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": f"{DATA_DIR}/.cache/huggingface",
        }
    )
    .workdir(PROJECT_DIR)
    .add_local_dir(REPO_ROOT / "src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO_ROOT / "config-25000", f"{PROJECT_DIR}/config-25000")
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
def run_inference(
    algorithm: str = "all", count: int = -1, output_dir: str = "outputs/modal-comparison",
    steps: int = -1, seed: int = -1, candidates: int = -1,
    token_temperature: float = -1.0, position_temperature: float = -1.0,
    two_temperatures_mode: str = "", remdm_eta: float = -1.0,
    candidate_k: int = -1, mmr_lambda: float = -1.0, archive_size: int = -1,
    smc_particles: int = -1,
):
    import json
    import subprocess
    import sys

    import yaml

    selected = {"all": METHODS, "new": NEW_METHODS, "diversity": DIVERSITY_METHODS}.get(algorithm, (algorithm,))
    if any(method not in METHODS for method in selected):
        raise ValueError(f"Choose all, new, diversity or one of {METHODS}")
    if steps == 0 or steps < -1 or candidates == 0 or candidates < -1:
        raise ValueError("steps and candidates must be positive, or -1 to use the config")
    if smc_particles == 0 or smc_particles < -1:
        raise ValueError("smc_particles must be positive, or -1 to use the config")

    volume.reload()
    config_path = Path(PROJECT_DIR) / "config-25000/qm9/qm9_inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    required_paths = [
        config["data"]["dataset_dir"],
        config["model"]["model_name"],
        config["model"]["tokenizer_path"],
    ]
    if any(method in {"VGR", "VGR-SWR", "VGB", "VGB-Momentum", "SMC"} for method in selected):
        required_paths.append(config["verifier"]["checkpoint"])
    for path in required_paths:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Missing {path}. Run modal run modal/download_data.py first."
            )

    results_dir = Path(DATA_DIR) / output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    for method in selected:
        slug = method.lower().replace("-", "_")
        command = [
            sys.executable,
            "src/qm9/inference.py",
            "--config", "config-25000/qm9/qm9_inference.yaml",
            "--algorithm", method,
            "--output", str(results_dir / f"{slug}.jsonl"),
        ]
        if count >= 0:
            command.extend(["--count", str(count)])
        if seed >= 0:
            command.extend(["--seed", str(seed)])
        if steps > 0 and method in PROPOSAL_METHODS + ("SMC",):
            command.extend(["--steps", str(steps)])
        if candidates > 0 and method in NEW_METHODS + ("Temperature", "BoN", "BoN-MMR"):
            command.extend(["--N", str(candidates)])
        if method == "SMC" and smc_particles > 0:
            command.extend(["--particles", str(smc_particles)])
        if token_temperature >= 0:
            command.extend(["--token-temperature", str(token_temperature)])
        if candidate_k > 0 and method in {"VGR", "VGR-SWR", "VGB", "VGB-Momentum"}:
            command.extend(["--K", str(candidate_k)])
        if method == "BoN-MMR":
            if mmr_lambda >= 0:
                command.extend(["--mmr-lambda", str(mmr_lambda)])
            if archive_size >= 0:
                command.extend(["--archive-size", str(archive_size)])
        if method == "Two-Temperatures":
            if position_temperature >= 0:
                command.extend(["--position-temperature", str(position_temperature)])
            if two_temperatures_mode:
                command.extend(["--two-temperatures-mode", two_temperatures_mode.lower()])
        if remdm_eta >= 0 and method == "ReMDM":
            command.extend(["--remdm-eta", str(remdm_eta)])
        print("Running:", " ".join(command), flush=True)
        try:
            with (results_dir / f"{slug}.log").open("w") as log:
                with subprocess.Popen(
                    command,
                    cwd=PROJECT_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                ) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        if " | INFO | metrics {" in line:
                            metrics = json.loads(line.split("metrics ", 1)[1])
                            (results_dir / f"{slug}.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                    returncode = process.wait()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, command)
        finally:
            volume.commit()
    print(f"Outputs and metric logs saved to volume sampling-data: {results_dir}")


@app.function(image=image, cpu=2, timeout=600)
def run_tests():
    """Run CPU unit tests in the same dependency image; no GPU allocation."""
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=PROJECT_DIR, check=True,
    )


@app.local_entrypoint()
def main(
    algorithm: str = "all", count: int = -1, output_dir: str = "outputs/modal-comparison",
    steps: int = -1, seed: int = -1, candidates: int = -1,
    token_temperature: float = -1.0, position_temperature: float = -1.0,
    two_temperatures_mode: str = "", remdm_eta: float = -1.0,
    candidate_k: int = -1, mmr_lambda: float = -1.0, archive_size: int = -1,
    smc_particles: int = -1,
):
    run_inference.remote(
        algorithm=algorithm, count=count, output_dir=output_dir, steps=steps,
        seed=seed, candidates=candidates, token_temperature=token_temperature,
        position_temperature=position_temperature,
        two_temperatures_mode=two_temperatures_mode, remdm_eta=remdm_eta,
        candidate_k=candidate_k, mmr_lambda=mmr_lambda, archive_size=archive_size,
        smc_particles=smc_particles,
    )
