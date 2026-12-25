"""Train a verifier and run VGB or VGB-Momentum on paper GSM8K inputs."""

import json
from pathlib import Path

import modal


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = "/root/sampling"
OFFICIAL_DIR = "/opt/2-temps-dLLM"
DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"
OFFICIAL_COMMIT = "23e6d8831c7e81fa98365ebfc4fe123a43280230"

volume = modal.Volume.from_name("sampling-data", create_if_missing=True)
app = modal.App("sampling-paper-vgb")
base_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.52.4", "accelerate==1.4.0", "datasets==4.0.0",
                 "tiktoken==0.9.0", "pyyaml", "numpy>=1.26.0", "einops", "tqdm")
    .run_commands(
        "git clone https://github.com/metodj/2-temps-dLLM.git /opt/2-temps-dLLM",
        f"cd {OFFICIAL_DIR} && git checkout {OFFICIAL_COMMIT}",
        f"pip install --no-deps -e {OFFICIAL_DIR}",
    )
    .env({"HF_HOME": f"{DATA_DIR}/.cache/huggingface", "PYTHONPATH": PROJECT_DIR,
          "PYTHONUNBUFFERED": "1"})
    .workdir(PROJECT_DIR)
)
image = base_image.add_local_dir(REPO_ROOT / "src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__/**"])


def _safe_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("path must be relative to the sampling-data volume")
    return Path(DATA_DIR) / path


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=4, memory=8192, timeout=1800)
def train_verifier(output_path: str = "outputs/text/paper-vgb/verifier_train.json",
                   count: int = 2000):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from src.text_generation.paper_train_verifier import MODEL, REVISION, fit

    if count < 20 or count > 7473:
        raise ValueError("count must be 20..7473")
    volume.reload()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    rows = load_dataset("openai/gsm8k", "main", split="train")
    checkpoint = fit(rows, tokenizer, count=count)
    target = _safe_path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(checkpoint) + "\n")
    volume.commit()
    result = {"output": output_path, "validation": checkpoint["validation"],
              "train_records": checkpoint["train_records"],
              "provenance": checkpoint["data_provenance"]}
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=3600)
def smoke(first_seed: int = 0, questions: int = 20, batch_size: int = 4,
          output_dir: str = "outputs/text/paper-vgb-smoke",
          verifier_path: str = "outputs/text/paper-vgb/verifier_train.json",
          method: str = "VGB"):
    from src.text_generation.paper_vgb import run

    if not 1 <= questions <= 40:
        raise ValueError("smoke questions must be 1..40")
    volume.reload()
    result = run(first_seed, 1, questions, _safe_path(output_dir),
                 _safe_path(verifier_path), batch_size=batch_size,
                 on_seed_complete=volume.commit, method=method)
    return {"completed_seeds": result, "questions": questions}


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=7 * 3600)
def run_capped(first_seed: int = 0, seed_count: int = 2, questions: int = 300,
               batch_size: int = 8,
               output_dir: str = "outputs/text/paper-vgb-300x2",
               verifier_path: str = "outputs/text/paper-vgb/verifier_train.json",
               method: str = "VGB"):
    from src.text_generation.paper_vgb import run

    if questions != 300 or not 1 <= seed_count <= 5:
        raise ValueError("capped VGB run requires 300 questions and 1..5 seeds")
    volume.reload()
    completed = run(first_seed, seed_count, questions, _safe_path(output_dir),
                    _safe_path(verifier_path), batch_size=batch_size,
                    on_seed_complete=volume.commit, max_wall_seconds=5.5 * 3600,
                    method=method)
    result = {"method": method, "requested_seeds": list(range(first_seed, first_seed + seed_count)),
              "completed_seeds": completed, "questions": questions}
    print(json.dumps(result), flush=True)
    return result


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=2, memory=4096, timeout=600)
def feedback_preflight(manifest: dict, verifier_path: str = "outputs/text/paper-vgb/verifier_train.json"):
    from src.text_generation.paper_feedback import preflight

    volume.reload()
    return preflight(manifest, _safe_path(verifier_path))


def _feedback_run(manifest, output_dir, verifier_path, first_seed, seed_count, questions, *,
                  momentum_only=False, baseline_tasks=None):
    from src.text_generation.paper_feedback import run_feedback

    volume.reload()
    return run_feedback(manifest, _safe_path(verifier_path), _safe_path(output_dir),
                        first_seed=first_seed, seed_count=seed_count, questions=questions,
                        on_seed_complete=volume.commit, momentum_only=momentum_only,
                        baseline_tasks=baseline_tasks)


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=3600)
def feedback_smoke(manifest: dict, output_dir: str,
                   verifier_path: str = "outputs/text/paper-vgb/verifier_train.json"):
    return _feedback_run(manifest, output_dir, verifier_path, 0, 1, 8)


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=5 * 3600)
def feedback_evaluate(manifest: dict, output_dir: str, first_seed: int, seed_count: int,
                      verifier_path: str = "outputs/text/paper-vgb/verifier_train.json",
                      momentum_only: bool = False, baseline_tasks: list[tuple[str, int]] | None = None):
    if not 1 <= seed_count <= 2:
        raise ValueError("Submit at most two full seeds per GPU call")
    return _feedback_run(manifest, output_dir, verifier_path, first_seed, seed_count, 300,
                         momentum_only=momentum_only, baseline_tasks=baseline_tasks)


@app.local_entrypoint()
def main(mode: str = "train", first_seed: int = 0, questions: int = 20,
         batch_size: int = 4, output_dir: str = "outputs/text/paper-vgb-smoke",
         verifier_path: str = "outputs/text/paper-vgb/verifier_train.json",
         method: str = "VGB", seed_count: int = 2):
    if mode == "train":
        print(train_verifier.remote(verifier_path))
    elif mode == "smoke":
        print(smoke.remote(first_seed, questions, batch_size, output_dir, verifier_path, method))
    elif mode == "capped":
        print(run_capped.remote(first_seed, seed_count, 300, batch_size, output_dir, verifier_path, method))
    else:
        raise ValueError("mode must be train, smoke, or capped")
