"""Modal workers for the paired LLaDA-8B-Base math comparison."""

from pathlib import Path
import json
from uuid import UUID

import modal

from run_paper_vgb import DATA_DIR, PROJECT_DIR, REPO_ROOT, _safe_path, base_image, volume


APP_NAME = "sampling-llada-base-math"
VERIFIER_PATH = "outputs/text/llada-base-math/verifier_train.json"
app = modal.App(APP_NAME)
image = (
    base_image.pip_install("numpy==1.26.4", "pandas==2.2.3", "pyarrow==20.0.0",
                           "math-verify[antlr4_13_2]==0.9.0")
    .add_local_dir(REPO_ROOT / "src", f"{PROJECT_DIR}/src", ignore=["**/__pycache__/**"])
    .add_local_file(Path(__file__).with_name("run_paper_vgb.py"), "/root/run_paper_vgb.py")
)


def _touch_attempt(base_dir: Path, attempt_id: str) -> None:
    attempt = base_dir / ".attempts" / UUID(attempt_id).hex
    attempt.parent.mkdir(parents=True, exist_ok=True)
    try:
        attempt.touch(exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError("GPU attempt already started. Check billing before continuing.") from error
    volume.commit()


def _resolve_verifier_arg(verifier_path):
    if isinstance(verifier_path, dict):
        return {dataset: _safe_path(path) for dataset, path in verifier_path.items()}
    return _safe_path(verifier_path)


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=3, memory=8192, timeout=3600, scaledown_window=2)
def prepare(benchmarks: dict, train_verifier: bool = False, cache_neural_backbone: bool = False):
    """Cache public inputs and optionally train the shared verifier on CPU."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from src.text_generation.feedback_verifier import load, vocab_sha256
    from src.text_generation.math_base_benchmark import GSM8K_REVISION, MODEL, REVISION, load_benchmark
    from src.text_generation.neural_verifier import (
        VERIFIER_BACKBONE, VERIFIER_BACKBONE_REVISION, load_train_corpus,
    )
    from src.text_generation.paper_train_verifier import fit

    volume.reload()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("LLaDA-8B-Base needs pad and EOS tokens for batched evaluation")
    prepared = {dataset: len(load_benchmark(dataset, count)) for dataset, count in benchmarks.items()}
    checkpoint = None
    if train_verifier:
        path = _safe_path(VERIFIER_PATH)
        if path.is_file():
            checkpoint = load(path)
            if (checkpoint["tokenizer_vocab_sha256"] != vocab_sha256(tokenizer)
                    or checkpoint["data_provenance"]["model_revision"] != REVISION):
                raise ValueError(f"Conflicting verifier at {VERIFIER_PATH}")
        else:
            rows = load_dataset("openai/gsm8k", "main", split="train", revision=GSM8K_REVISION)
            checkpoint = fit(rows, tokenizer, model_revision=REVISION)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(checkpoint) + "\n")
            temporary.replace(path)
            volume.commit()
    snapshot_download(repo_id=MODEL, revision=REVISION, max_workers=4,
                      allow_patterns=["*.json", "*.py", "*.safetensors", "*.model"])
    train_counts = {}
    if cache_neural_backbone:
        snapshot_download(repo_id=VERIFIER_BACKBONE, revision=VERIFIER_BACKBONE_REVISION, max_workers=4,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"])
        for dataset in benchmarks:
            if dataset in ("gsm8k", "math"):
                rows, prov = load_train_corpus(dataset)
                train_counts[dataset] = {"filtered": len(rows), "dropped": prov["test_overlap_dropped"]}
    volume.commit()
    return {"prepared": prepared, "revision": REVISION, "has_verifier": checkpoint is not None,
            "train_corpora": train_counts}


def _evaluate(benchmarks, seeds, methods, output_dir, attempt_id, batch_size, verifier_path,
              question_start=None, question_end=None):
    volume.reload()
    output = _safe_path(output_dir)
    _touch_attempt(output, attempt_id)

    from src.text_generation.math_base_benchmark import run

    completed = run(benchmarks, seeds, methods, output, _resolve_verifier_arg(verifier_path),
                    batch_size=batch_size, save=volume.commit,
                    question_start=question_start, question_end=question_end)
    return {"completed": completed}


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=4, memory=32768, max_containers=1, timeout=5 * 3600,
              startup_timeout=120, scaledown_window=2, retries=0)
def evaluate(benchmarks: dict, seeds: list[int], methods: list[str], output_dir: str, attempt_id: str,
             batch_size: int = 8, verifier_path: str | dict = VERIFIER_PATH,
             question_start: int | None = None, question_end: int | None = None):
    return _evaluate(benchmarks, seeds, methods, output_dir, attempt_id, batch_size, verifier_path,
                     question_start=question_start, question_end=question_end)


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=4, memory=32768, max_containers=1, timeout=600,
              startup_timeout=45, scaledown_window=2, retries=0)
def evaluate_cached(benchmarks: dict, seeds: list[int], methods: list[str], output_dir: str,
                    attempt_id: str, batch_size: int = 8, verifier_path: str | dict = VERIFIER_PATH,
                    question_start: int | None = None, question_end: int | None = None):
    """Evaluate an assignment with a short startup limit after CPU preparation."""
    return _evaluate(benchmarks, seeds, methods, output_dir, attempt_id, batch_size, verifier_path,
                     question_start=question_start, question_end=question_end)


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=5 * 3600,
              startup_timeout=120, scaledown_window=2, retries=0)
def collect_rollouts(dataset: str, output_path: str, question_start: int, question_count: int,
                     seeds: list[int], attempt_id: str, batch_size: int = 16):
    """Collect real on-policy LLaDA-8B-Base rollouts on strictly train-split problems."""
    volume.reload()
    target = _safe_path(output_path)
    _touch_attempt(target.parent, attempt_id)

    from src.text_generation.neural_verifier import collect_train_rollouts

    return collect_train_rollouts(
        dataset, target, question_start=question_start, question_count=question_count,
        seeds=tuple(seeds), batch_size=batch_size, save=volume.commit,
    )


@app.function(image=image, gpu="RTX-PRO-6000:1", volumes={DATA_DIR: volume},
              cpu=8, memory=32768, max_containers=1, timeout=5 * 3600,
              startup_timeout=120, scaledown_window=2, retries=0)
def train_neural_verifier_job(dataset: str, output_dir: str, rollout_paths: list[str],
                              attempt_id: str, max_questions: int = 2500, epochs: int = 2,
                              lr: float = 2e-5, batch_size: int = 32, grad_accum: int = 2,
                              seed: int = 42):
    """Train and calibrate a task-specific Qwen2.5-0.5B neural process verifier."""
    volume.reload()
    target = _safe_path(output_dir)
    _touch_attempt(target, attempt_id)

    from src.text_generation.neural_verifier import train_neural_verifier

    return train_neural_verifier(
        dataset, target, rollout_paths=[_safe_path(p) for p in rollout_paths],
        max_questions=max_questions, epochs=epochs, lr=lr, batch_size=batch_size,
        grad_accum=grad_accum, seed=seed, save=volume.commit,
    )


@app.function(image=image, volumes={DATA_DIR: volume}, cpu=3, memory=8192,
              timeout=1800, scaledown_window=2)
def train_logistic_v2_job(dataset: str, output_path: str, rollout_paths: list[str],
                          max_questions: int = 3500, epochs: int = 10, seed: int = 42):
    """Train a zero-GPU upgraded per-task Logistic Regression v2 verifier on CPU."""
    volume.reload()
    target = _safe_path(output_path)

    from src.text_generation.neural_verifier import train_logistic_v2_verifier

    return train_logistic_v2_verifier(
        dataset, target, rollout_paths=[_safe_path(p) for p in rollout_paths],
        max_questions=max_questions, epochs=epochs, seed=seed, save=volume.commit,
    )
