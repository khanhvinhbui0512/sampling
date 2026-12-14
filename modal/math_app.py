"""Run the pinned CECS MATH experiment on Modal."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import modal


SOURCE_COMMIT = "83a35bdbec00f2e7d720dda30389293586ad4a93"
REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path("/root/sampling")
VOLUME_DIR = Path("/vol")
HF_HOME = VOLUME_DIR / "hf"
OUTPUTS = VOLUME_DIR / "outputs"
REPORT_CONFIG = PROJECT_DIR / "src/text/math/report_config.json"
GPU = os.environ.get("MODAL_GPU", "H100")
SCALES = tuple(os.environ.get("MATH_SCALES", "2000 8000 16000").split())
HELDOUT = os.environ.get("MATH_HELDOUT")
SCALE_ARGS = ("--scales", *SCALES, *(("--heldout-states", HELDOUT) if HELDOUT else ()))
B1_DRAWS = int(os.environ.get("MATH_B1_DRAWS", "8"))
GUIDED_DRAWS = int(os.environ.get("MATH_GUIDED_DRAWS", "2"))
CAL_DRAWS = int(os.environ.get("MATH_CAL_DRAWS", "1"))
STAGES = ("assets", "pilot", "b1", "rollout", "features", "train", "guided64",
          "guided128", "score_final", "calibrate", "report", "oracle")
REPORT_INPUTS = tuple(os.environ.get("MATH_REPORT_INPUTS", "b1 score_final guided64 guided128 calibrate").split())
KNOBS = ("MATH_SCALES", "MATH_HELDOUT", "MATH_B1_DRAWS", "MATH_GUIDED_DRAWS", "MATH_CAL_DRAWS",
         "MATH_ROLLOUT_PROBLEMS", "MATH_REPORT_INPUTS", "MATH_MAIN_GUIDED", "MATH_ROLLOUT_DRAWS")
GUIDED_CAPS = {"guided64": "64", "guided128": "128"}
TIMEOUT = 6 * 3600
# Pilot math-m2-01: Base Pass@1 = 0 at 32 NFE, so 32-NFE labels carry no positives. Labels, calibration and
# oracle use the 256-NFE eval policy instead (the label policy and V_MC still match).
ROLLOUT_NFE = "256"
ROLLOUT_PROBLEMS = os.environ.get("MATH_ROLLOUT_PROBLEMS", "2048")

app = modal.App("sampling-math")
volume = modal.Volume.from_name("nam-math", create_if_missing=True, version=2)
volumes = {str(VOLUME_DIR): volume}
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04", add_python="3.10"
    )
    .apt_install("git")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.57.0",
        "tokenizers==0.22.2",
        "datasets==4.4.1",
        "huggingface_hub==0.36.2",
        "accelerate",
        "safetensors",
        "numpy==2.2.6",
        "scipy",
        "sympy==1.14.0",
        "einops",
        "matplotlib",
        "math-verify[antlr4_13_2]",
    )
    .env(
        {
            "PYTHONPATH": str(PROJECT_DIR),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HOME": str(HF_HOME),
            "HF_HUB_CACHE": str(HF_HOME / "hub"),
            "HF_MODULES_CACHE": "/tmp/math-hf-modules",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "MPLCONFIGDIR": "/tmp/math-matplotlib",
        }
    )
    .workdir(str(PROJECT_DIR))
)

if modal.is_local():
    # Containers must see the same knobs as the launcher: bake the launcher's values into the image env.
    image = image.env({knob: os.environ[knob] for knob in KNOBS if knob in os.environ})
    # Keep the archive alive until the CLI finishes uploading the image layers.
    source_temp = TemporaryDirectory(prefix="sampling-math-")
    source = Path(source_temp.name)
    archive = source / "source.tar"
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "-o", str(archive), SOURCE_COMMIT],
        check=True,
    )
    subprocess.run(["tar", "-xf", str(archive), "-C", str(source)], check=True)
    (source / "SOURCE_COMMIT").write_text(SOURCE_COMMIT + "\n", encoding="utf-8")
    image = (
        image.add_local_dir(source / "src", str(PROJECT_DIR / "src"), copy=True)
        .add_local_dir(source / "jobs", str(PROJECT_DIR / "jobs"), copy=True)
        .add_local_file(source / "SOURCE_COMMIT", str(PROJECT_DIR / "SOURCE_COMMIT"), copy=True)
    )


@contextmanager
def stage_writes():
    volume.reload()
    try:
        yield
    finally:
        volume.commit()


def run_python(*args, env=None):
    command = [sys.executable, *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, env={**os.environ, **(env or {})}, check=True)


@app.function(image=image, volumes=volumes, cpu=4, memory=16384, timeout=TIMEOUT)
def assets(stage_id):
    env = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}
    if not (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")):
        # The pinned downloader checks for a CECS proxy. Modal can reach HF directly.
        env.update(https_proxy="http://127.0.0.1:9", no_proxy="*", NO_PROXY="*")
    with stage_writes():
        run_python("-u", "-m", "src.text.math.data", "--out", OUTPUTS / stage_id, env=env)


@app.function(image=image, volumes=volumes, cpu=4, gpu=GPU, memory=32768,
              timeout=TIMEOUT, retries=1)
def gpu_stage(mode, stage_id, shard, shards, extra_args):
    out = OUTPUTS / stage_id
    asset_dir = out.parent / "assets"
    with stage_writes():
        if mode == "pilot":
            target = out / "length-256"
            run_python("-m", "unittest", "src.text.math.test_math")
            run_python("-u", "-m", "src.text.math.run", "pilot", "--assets", asset_dir,
                       "--out", target, "--draws", 4, "--length", 256, "--budget", 256)
            run_python("-u", "-m", "src.text.math.diagnostics", target,
                       "--out", target / "summary.json", "--config", REPORT_CONFIG)
        elif mode == "features":
            run_python("-u", "-m", "src.text.math.features", "--assets", asset_dir,
                       "--rollouts", out.parent / "rollout", "--out", out,
                       "--shards", shards, "--shard", shard, "--batch-size", 4, *extra_args)
        else:
            draws = {"rollout": int(os.environ.get("MATH_ROLLOUT_DRAWS", "2")), "guided": GUIDED_DRAWS, "calibrate": CAL_DRAWS, "oracle": 1}.get(mode, B1_DRAWS)
            env = {"MATH_ROLLOUT_NFE": ROLLOUT_NFE}
            if mode == "baseline":
                env["MATH_ARMS"] = "base,tlc"
            elif mode == "guided":
                env.update(MATH_ARMS="vgb,vgb_momentum,vgb_const",
                           MATH_CAPS=GUIDED_CAPS[out.name], MATH_VALUE_GAMMA="1")
            elif mode == "oracle":
                env["MATH_CAPS"] = "64"
            run_python("-u", "-m", "src.text.math.run", mode, "--assets", asset_dir,
                       "--out", out, "--shard", shard, "--shards", shards,
                       "--length", 256, "--draws", draws, *extra_args, env=env)


@app.function(image=image, volumes=volumes, cpu=4, memory=32768, timeout=TIMEOUT)
def cpu_stage(mode, stage_id, extra_args):
    out = OUTPUTS / stage_id
    with stage_writes():
        if mode == "train":
            run_python("-u", "-m", "src.text.math.verifier", "--features", out.parent / "features",
                       "--out", out, "--epochs", 10, "--device", "cpu", *extra_args)
        elif mode == "report":
            run_python("-u", "-m", "src.text.math.diagnostics", *extra_args,
                       "--out", out / "summary.json", "--config", REPORT_CONFIG)
        else:
            raise ValueError(f"Unknown CPU stage {mode!r}")


def run_gpu_shards(ids, jobs, shards, *stages):
    inputs = []
    for stage in stages:
        mode, args = jobs[stage]
        inputs.extend((mode, ids[stage], shard, shards, args) for shard in range(shards))
    for _ in gpu_stage.starmap(inputs, order_outputs=False):
        pass


@app.function(image=image, volumes=volumes, cpu=1, memory=512, timeout=24 * 3600)
def run_pipeline(run, shards, stage, gpu, gate_override=""):
    ids = {name: f"{run}/{name}" for name in STAGES}
    paths = {name: OUTPUTS / stage_id for name, stage_id in ids.items()}
    manifest = OUTPUTS / run / "pipeline.json"
    plan = dict(run=run, source_commit=SOURCE_COMMIT, shards=shards, gpu=gpu,
                stages={name: dict(id=ids[name], path=str(path)) for name, path in paths.items()})
    for name, path in paths.items():
        print(f"{ids[name]} -> {path}", flush=True)
    print(f"Pipeline manifest -> {manifest}", flush=True)
    with stage_writes():
        manifest.parent.mkdir(parents=True, exist_ok=True)
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Resume with the original source commit, shard count and MODAL_GPU.")
        else:
            pending = manifest.with_suffix(".tmp")
            pending.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            pending.replace(manifest)

    if stage in ("all", "assets"):
        assets.remote(ids["assets"])
        if stage == "assets":
            return
    if stage in ("all", "pilot"):
        gpu_stage.remote("pilot", ids["pilot"], 0, 1, ())
        if stage == "pilot":
            return

    volume.reload()
    pilot = paths["pilot"] / "length-256"
    summary = pilot / "summary.json"
    timing = pilot / "timing.json"
    gate = json.loads(summary.read_text())["sanity_gate"] if summary.is_file() else None
    override = pilot / "gate_override.txt"
    if gate_override and gate and not gate["passed"]:
        with stage_writes():
            override.write_text(json.dumps(dict(reason=gate_override, gate=gate), indent=2) + "\n", encoding="utf-8")
    if not timing.is_file() or not gate or not (gate["passed"] or override.is_file()):
        raise RuntimeError(f"Run the pilot and pass its sanity gate at {pilot} before {stage}.")

    values = [str(paths["train"] / scale / "value.pt") for scale in SCALES]
    value = values[-1]
    value_args = tuple(arg for path in values for arg in ("--value", path))
    timing = str(timing)
    guided_args = ("--value", value, "--timing", timing, "--budget", "256")
    gpu_jobs = {
        "b1": ("baseline", ("--budget", "256", "--timing", timing)),
        "rollout": ("rollout", ("--budget", ROLLOUT_NFE, "--train-problems", ROLLOUT_PROBLEMS)),
        "features": ("features", SCALE_ARGS),
        "guided64": ("guided", guided_args),
        "guided128": ("guided", guided_args),
        "score_final": ("score_final", ("--value", value, "--baseline", str(paths["b1"]))),
        "calibrate": ("calibrate", ("--budget", ROLLOUT_NFE, *value_args)),
        "oracle": ("oracle", ("--value", value, "--timing", timing,
                              "--budget", "256", "--oracle-walks", "16")),
    }
    cpu_jobs = {"train": ("--scales", *SCALES), "report": tuple(str(paths[name]) for name in REPORT_INPUTS)}
    if stage in ("all", "main"):
        run_gpu_shards(ids, gpu_jobs, shards, "b1", "rollout")
        run_gpu_shards(ids, gpu_jobs, shards, "features")
        cpu_stage.remote("train", ids["train"], cpu_jobs["train"])
        run_gpu_shards(ids, gpu_jobs, shards, *os.environ.get("MATH_MAIN_GUIDED", "guided64 guided128").split(),
                       "score_final", "calibrate")
        cpu_stage.remote("report", ids["report"], cpu_jobs["report"])
    elif stage in cpu_jobs:
        cpu_stage.remote(stage, ids[stage], cpu_jobs[stage])
    else:
        run_gpu_shards(ids, gpu_jobs, shards, stage)


@app.local_entrypoint()
def pipeline(run: str, shards: int = 20, stage: str = "all", gate_override: str = ""):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run):
        raise ValueError("Use a run name starting with a letter or digit and containing only letters, digits, ., _, or -.")
    if shards < 1:
        raise ValueError("--shards must be positive.")
    if stage not in ("all", "main", *STAGES):
        raise ValueError(f"--stage must be one of: all, {', '.join(STAGES)}")
    call = run_pipeline.spawn(run, shards, stage, GPU, gate_override)
    print(f"Pipeline call {call.object_id}", flush=True)
    call.get()
