"""Run the SDAR AIME study (screens, verifier collection/training, PRM scoring, samplers) on Modal.

Each Modal workspace gets its own volume ``nam-aime`` mounted at /vol. Code is the committed tree at
AIME_SOURCE_COMMIT (default: local HEAD), so every remote run is reproducible from git.

    MODAL_PROFILE=<workspace> modal run modal/aime_app.py::assets
    MODAL_PROFILE=<workspace> modal run --detach modal/aime_app.py --module src.text_generation.sdar_value.prm \
        --args "--input-dir /vol/sdar_value/collection --output-dir /vol/sdar_value/prm"

Arguments may use /vol paths. Copy results back with ``modal volume get nam-aime <path> <local>``.
"""

import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path("/root/sampling")
VOLUME_DIR = Path("/vol")
HF_HOME = VOLUME_DIR / "hf"
GPU = os.environ.get("MODAL_GPU", "H100")
TIMEOUT = int(float(os.environ.get("MODAL_TIMEOUT_HOURS", "2")) * 3600)  # bounds the worst-case spend
MEMORY_MIB = int(os.environ.get("MODAL_MEMORY_GIB", "48")) * 1024
SDAR = ("JetLM/SDAR-8B-Chat-b64", "421b64ca04e1ca4d84faddb0fc7ab89e1dc25066")
PRM = ("Qwen/Qwen2.5-Math-PRM-7B", "0610740060112df12585d00a1c5f4624d2f59051")

if modal.is_local():
    SOURCE_COMMIT = os.environ.get("AIME_SOURCE_COMMIT") or subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
    ).stdout.strip()
else:
    SOURCE_COMMIT = (PROJECT_DIR / "SOURCE_COMMIT").read_text().strip() if (PROJECT_DIR / "SOURCE_COMMIT").exists() else "?"

app = modal.App("sampling-aime")
volume = modal.Volume.from_name("nam-aime", create_if_missing=True, version=2)
volumes = {str(VOLUME_DIR): volume}
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.57.0", "tokenizers==0.22.2", "datasets==4.4.1", "huggingface_hub==0.36.2",
        "accelerate", "safetensors", "numpy==2.2.6", "scipy", "sympy==1.14.0", "einops",
        "math-verify[antlr4_13_2]==0.9.0", "pytest",
    )
    .env({
        "PYTHONPATH": str(PROJECT_DIR), "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": str(HF_HOME), "HF_HUB_CACHE": str(HF_HOME / "hub"),
        "HF_DATASETS_CACHE": str(HF_HOME / "datasets"), "HF_MODULES_CACHE": "/tmp/hf-modules",
        "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "AIME_MODEL_REVISION": SDAR[1], "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
    })
    .workdir(str(PROJECT_DIR))
)

if modal.is_local():
    source_temp = TemporaryDirectory(prefix="sampling-aime-")  # kept alive until the image upload finishes
    source = Path(source_temp.name)
    subprocess.run(["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(source / "src.tar"),
                    SOURCE_COMMIT], check=True)
    subprocess.run(["tar", "-xf", str(source / "src.tar"), "-C", str(source)], check=True)
    (source / "SOURCE_COMMIT").write_text(SOURCE_COMMIT + "\n", encoding="utf-8")
    image = (
        image.add_local_dir(source / "src", str(PROJECT_DIR / "src"), copy=True)
        .add_local_dir(source / "jobs", str(PROJECT_DIR / "jobs"), copy=True)
        .add_local_dir(source / "tests", str(PROJECT_DIR / "tests"), copy=True)
        .add_local_file(source / "SOURCE_COMMIT", str(PROJECT_DIR / "SOURCE_COMMIT"), copy=True)
    )

ONLINE = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}
PREFETCH = f"""
from huggingface_hub import snapshot_download
for repo, rev in ({SDAR!r}, {PRM!r}):
    print(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model"]))
from src.text_generation.math_base_benchmark import load_benchmark
from src.text_generation.aime_screen import load_rcd_aime25
from src.text_generation.sdar_value.data import load_problem_pool
print("aime24", len(load_benchmark("aime24", 30)), "aime25", len(load_benchmark("aime25", 30)))
print("rcd aime25", len(load_rcd_aime25()), "value pool", len(load_problem_pool()))
"""


def run_python(args, env=None):
    command = [sys.executable, *map(str, args)]
    print(f"[{SOURCE_COMMIT[:7]}] {shlex.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, env={**os.environ, **(env or {})}, check=True)


@app.function(image=image, volumes=volumes, cpu=4, memory=16384, timeout=TIMEOUT)
def assets():
    volume.reload()
    try:
        # The SDAR remote code needs the modules cache on a writable path; datasets land in /vol/hf.
        run_python(["-u", "-c", PREFETCH], env=ONLINE)
    finally:
        volume.commit()


@app.function(image=image, volumes=volumes, cpu=8, gpu=GPU, memory=MEMORY_MIB, timeout=TIMEOUT)
def gpu_module(module, args):
    volume.reload()
    try:
        run_python(["-u", "-m", module, *args])
    finally:
        volume.commit()


@app.function(image=image, volumes=volumes, cpu=8, memory=65536, timeout=TIMEOUT)
def cpu_module(module, args):
    volume.reload()
    try:
        run_python(["-u", "-m", module, *args])
    finally:
        volume.commit()


@app.local_entrypoint()
def main(module: str, args: str = "", cpu: bool = False, spawn: bool = False):
    """--spawn (with `modal run --detach`) returns at once; the call keeps running without this client."""
    print(f"source {SOURCE_COMMIT} gpu {'none' if cpu else GPU} timeout {TIMEOUT}s", flush=True)
    function = cpu_module if cpu else gpu_module
    if spawn:
        print(f"spawned {function.spawn(module, shlex.split(args)).object_id}", flush=True)
    else:
        function.remote(module, shlex.split(args))
