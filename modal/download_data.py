"""Download the Hugging Face assets directly into the shared Modal volume."""

import os

import modal

DATA_DIR = "/mnt/data2/vinhbk/sampling-25000"
volume = modal.Volume.from_name("sampling-data", create_if_missing=True)
app = modal.App("sampling-download-data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub==0.36.0")
    .env({"HF_HOME": f"{DATA_DIR}/.cache/huggingface"})
)


@app.function(
    image=image,
    volumes={DATA_DIR: volume},
    secrets=[
        modal.Secret.from_name(
            os.environ.get("HF_SECRET_NAME", "huggingface"),
            required_keys=["HF_TOKEN"],
        )
    ],
    cpu=4,
    timeout=24 * 3600,
)
def download_data(revision: str = "main"):
    from pathlib import Path

    from huggingface_hub import snapshot_download

    try:
        snapshot_download(
            repo_id="khanhvinh9/sampling-data",
            repo_type="dataset",
            revision=revision,
            local_dir=DATA_DIR,
            token=os.environ["HF_TOKEN"],
        )
        files = list(Path(DATA_DIR).rglob("*"))
        print(f"Downloaded assets into volume sampling-data at {DATA_DIR}")
        print(f"Files: {sum(path.is_file() for path in files)}")
    finally:
        # Persist partial downloads too, so a failed transfer can be resumed.
        volume.commit()
