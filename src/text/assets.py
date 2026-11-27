"""Prepare one cache-native checkpoint and the official HumanEval file on CECS."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

from .grading import load_cases


MODEL = "GSAI-ML/LLaDA-8B-Instruct"
DATA_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
RESERVE = 2 * 1024**3


def require_proxy():
    if not os.getenv("https_proxy") and not os.getenv("HTTPS_PROXY"):
        raise RuntimeError("Export the CECS HTTPS proxy or supply local HUMANEVAL_FILE and LLADA_CHECKPOINT.")


def check_space(cache, missing):
    free = shutil.disk_usage(cache).free
    print(f"Cache filesystem free={free} required_download={missing} reserve={RESERVE}", flush=True)
    if free < missing + RESERVE:
        raise RuntimeError("Insufficient cache space for the missing files and 2 GiB reserve.")


def weight_files(names):
    for stem, ext in (("model", "safetensors"), ("pytorch_model", "bin")):
        index = f"{stem}.{ext}.index.json"
        if index in names:
            return [n for n in names if n == index or (n.startswith(stem + "-") and n.endswith("." + ext))]
        if f"{stem}.{ext}" in names:
            return [f"{stem}.{ext}"]
    raise ValueError("No supported root-level HF weight files found.")


def verify_weights(path):
    names = {p.name for p in path.iterdir() if p.is_file()}
    weights = weight_files(names)
    for f in weights:
        if f.endswith(".index.json"):
            required = set(json.loads((path / f).read_text())["weight_map"].values())
            if not required or not required <= names:
                raise ValueError("Incomplete sharded model snapshot.")
    if "config.json" not in names or "tokenizer_config.json" not in names:
        raise ValueError("Missing model or tokenizer configuration.")
    return path.resolve()


def checkpoint(cache):
    if os.getenv("LLADA_CHECKPOINT"):
        return verify_weights(Path(os.environ["LLADA_CHECKPOINT"]))
    revision = os.getenv("LLADA_REVISION", "main")
    hub = cache / "hub"
    # Only reuse a snapshot automatically after this job downloaded its entire manifest.
    marker = cache / "task-c" / ("llada-" + revision.replace("/", "_") + ".json")
    if marker.exists():
        record = json.loads(marker.read_text())
        path = Path(record["path"])
        if all((path / name).is_file() and (path / name).stat().st_size == size
               for name, size in record["sizes"].items()):
            return verify_weights(path)
    require_proxy()
    info = HfApi().model_info(MODEL, revision=revision, files_metadata=True)
    files = {f.rfilename: f.size for f in info.siblings if "/" not in f.rfilename}
    weights = weight_files(files)
    metadata = [n for n in files if n.endswith((".json", ".py", ".model", ".tiktoken", ".txt"))
                and not n.endswith(".index.json")]
    names = sorted(set(weights + metadata))
    sizes = {n: files[n] for n in names}
    missing = 0
    for name, size in sizes.items():
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"Missing size metadata for {name}")
        existing = try_to_load_from_cache(MODEL, name, cache_dir=hub, revision=info.sha)
        if not isinstance(existing, str) or not Path(existing).is_file() or Path(existing).stat().st_size != size:
            missing += size
    if missing:
        check_space(cache, missing)
    for name in names:
        snapshot_file = hf_hub_download(MODEL, name, revision=info.sha, cache_dir=hub)
    path = verify_weights(Path(snapshot_file).parent)
    with tempfile.NamedTemporaryFile(mode="w", dir=marker.parent, delete=False) as pending:
        json.dump(dict(path=str(path), sizes=sizes), pending)
    Path(pending.name).replace(marker)
    return path


def dataset(cache):
    data = Path(os.environ.get("HUMANEVAL_FILE", cache / "task-c" / "HumanEval.jsonl.gz"))
    if data.is_file():
        load_cases(data)
        return data.resolve()
    if os.getenv("HUMANEVAL_FILE"):
        raise FileNotFoundError(data)
    require_proxy()
    check_space(cache, 2 << 20)
    with tempfile.NamedTemporaryFile(dir=data.parent, suffix=".gz", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with urlopen(DATA_URL, timeout=60) as response, tmp.open("wb") as out:
            out.write(response.read((2 << 20) + 1))
        if tmp.stat().st_size > 2 << 20:
            raise ValueError("Unexpected size for the HumanEval data.")
        load_cases(tmp)
        tmp.replace(data)
    finally:
        tmp.unlink(missing_ok=True)
    return data.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cache = Path(os.environ["HF_HOME"])
    (cache / "task-c").mkdir(parents=True, exist_ok=True)
    data = dataset(cache)
    model = checkpoint(cache)
    args.output.write_text(json.dumps(dict(data=str(data), checkpoint=str(model)), indent=2) + "\n")


if __name__ == "__main__":
    main()
