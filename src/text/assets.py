"""Prepare one cache-native checkpoint and the official HumanEval file on CECS."""

import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from urllib.parse import urlencode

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


def checkpoint(cache, model=None, revision=None):
    model = model or os.getenv("LLADA_CHECKPOINT", MODEL)
    if Path(model).is_dir():
        return verify_weights(Path(model))
    revision = revision or os.getenv("LLADA_REVISION", "main")
    hub = cache / "hub"
    # Only reuse a snapshot automatically after this job downloaded its entire manifest.
    marker = cache / "task-c" / (model.replace("/", "_") + "-" + revision.replace("/", "_") + ".json")
    if marker.exists():
        record = json.loads(marker.read_text())
        path = Path(record["path"])
        if all((path / name).is_file() and (path / name).stat().st_size == size
               for name, size in record["sizes"].items()):
            return verify_weights(path)
    require_proxy()
    info = HfApi().model_info(model, revision=revision, files_metadata=True)
    files = {f.rfilename: f.size for f in info.siblings}
    weights = weight_files({n for n in files if "/" not in n})
    metadata = [n for n in files if ("/" not in n or n.startswith("chat_templates/"))
                and n.endswith((".json", ".py", ".model", ".tiktoken", ".txt", ".jinja"))
                and not n.endswith(".index.json")]
    names = sorted(set(weights + metadata))
    sizes = {n: files[n] for n in names}
    missing = 0
    for name, size in sizes.items():
        if not isinstance(size, int) or size < 0:
            raise ValueError(f"Missing size metadata for {name}")
        existing = try_to_load_from_cache(model, name, cache_dir=hub, revision=info.sha)
        if not isinstance(existing, str) or not Path(existing).is_file() or Path(existing).stat().st_size != size:
            missing += size
    if missing:
        check_space(cache, missing)
    for name in names:
        hf_hub_download(model, name, revision=info.sha, cache_dir=hub)
    path = verify_weights(Path(try_to_load_from_cache(model, "config.json", cache_dir=hub, revision=info.sha)).parent)
    with tempfile.NamedTemporaryFile(mode="w", dir=marker.parent, delete=False) as pending:
        json.dump(dict(path=str(path), sizes=sizes), pending)
    Path(pending.name).replace(marker)
    return path


def hf_test_rows(repo, config, count):
    query = urlencode(dict(dataset=repo, config=config, split="test", length=100))
    records = []
    for offset in range(0, count, 100):
        with urlopen(f"https://datasets-server.huggingface.co/rows?{query}&offset={offset}", timeout=120) as response:
            rows = json.load(response)["rows"]
        if ([r["row_idx"] for r in rows] != list(range(offset, min(offset + 100, count)))
                or any(r.get("truncated_cells") for r in rows)):
            raise ValueError(f"Incomplete {repo} test page at offset {offset}.")
        records.extend(r["row"] for r in rows)
    return records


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
        try:
            with urlopen(DATA_URL, timeout=60) as response, tmp.open("wb") as out:
                out.write(response.read((2 << 20) + 1))
        except OSError:
            # Cold caches on networks allowing only HF can use the OpenAI-hosted mirror.
            repo = "openai/openai_humaneval"
            with urlopen("https://datasets-server.huggingface.co/splits?" + urlencode(dict(dataset=repo)),
                         timeout=60) as response:
                config, = [s["config"] for s in json.load(response)["splits"] if s["split"] == "test"]
            with gzip.open(tmp, "wt", encoding="utf-8") as out:
                for row in hf_test_rows(repo, config, 164):
                    out.write(json.dumps(row) + "\n")
        if tmp.stat().st_size > 2 << 20:
            raise ValueError("Unexpected size for the HumanEval data.")
        load_cases(tmp)
        tmp.replace(data)
    finally:
        tmp.unlink(missing_ok=True)
    return data.resolve()


def mbpp_dataset(cache):
    path = Path(os.environ.get("MBPP_FILE", cache / "task-c" / "mbpp-sanitized-test.json"))
    if path.is_file():
        return path.resolve()
    if os.getenv("MBPP_FILE"):
        raise FileNotFoundError(path)
    require_proxy()
    records = hf_test_rows("google-research-datasets/mbpp", "sanitized", 257)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as pending:
        json.dump(records, pending)
    Path(pending.name).replace(path)
    return path.resolve()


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
