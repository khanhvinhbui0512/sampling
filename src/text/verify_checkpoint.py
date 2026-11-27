"""Inspect pinned Hub metadata on the login node. No model loading is needed."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


PARENT = "GSAI-ML/LLaDA-8B-Instruct"
CHILD = "GSAI-ML/LLaDA-1.5"
TOKEN_FILES = {"tokenizer.json", "tokenizer.model", "sentencepiece.bpe.model", "spiece.model",
               "tokenizer.tiktoken", "merges.txt", "vocab.json", "vocab.txt", "added_tokens.json",
               "special_tokens_map.json"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def inspect_model(api, repo):
    info = api.model_info(repo, files_metadata=True)
    sizes = {f.rfilename: f.size for f in info.siblings}

    def read(name):
        return Path(hf_hub_download(repo, name, revision=info.sha)).read_bytes()

    card = read("README.md").decode()
    config = json.loads(read("config.json"))
    tokenizer = json.loads(read("tokenizer_config.json"))
    templates = tokenizer.pop("chat_template", None)
    # Transformers checks the standalone default and named templates when present.
    external = {n: read(n).decode() for n in sizes
                if n == "chat_template.jinja" or (n.startswith("chat_templates/") and n.endswith(".jinja"))}
    if isinstance(templates, list):
        templates = {t["name"]: t["template"] for t in templates}
    if isinstance(templates, str):
        templates = {"default": templates}
    templates = dict(templates or {})
    for name, content in sorted(external.items()):
        templates["default" if name == "chat_template.jinja" else Path(name).stem] = content

    tokenizer.pop("name_or_path", None)
    tokenizer.pop("_name_or_path", None)
    components = {}
    for name in sorted(sizes):
        if name in TOKEN_FILES or ("/" not in name and name.startswith("tokenization_") and name.endswith(".py")):
            components[name] = hashlib.sha256(read(name)).hexdigest()
    meta = info.card_data.to_dict() if info.card_data else {}
    return dict(repository=repo, revision=info.sha, files=sizes, config=config,
                license=meta.get("license"), parent_model=meta.get("base_model"),
                card_metadata=meta, card_sha256=hashlib.sha256(card.encode()).hexdigest(),
                card_evidence=[line.strip() for line in card.splitlines()
                               if any(term in line.lower() for term in
                                      ("base model", "llada-8b-instruct", "preference", "vrpo"))][:12],
                tokenizer_components=components, tokenizer_config_sha256=digest(tokenizer),
                template_names=sorted(templates), chat_template_sha256=digest(templates) if templates else None)


def compare(first, second):
    def tokenizer_signature(model):
        return model["tokenizer_components"], model["tokenizer_config_sha256"]
    return dict(tokenizer_equal=(tokenizer_signature(first) == tokenizer_signature(second))
                if first["tokenizer_components"] and second["tokenizer_components"] else None,
                chat_template_equal=(first["chat_template_sha256"] == second["chat_template_sha256"])
                if first["chat_template_sha256"] and second["chat_template_sha256"] else None)


def markdown(models, comparison):
    lines = ["# LLaDA checkpoint inspection", "",
             "Equality covers the tokenizer files and configuration, and the effective chat templates. "
             "The paired evaluation also checks prompt-token hashes on the evaluated tasks.", "",
             f"Tokenizer equality = {comparison['tokenizer_equal']}. "
             f"Chat-template equality = {comparison['chat_template_equal']}.", ""]
    for repo, item in models.items():
        sizes = item["files"]
        lines.extend([f"## {repo}", "", f"Revision `{item['revision']}`  ",
                      f"License `{item['license'] or 'unknown'}`  ",
                      f"Card-declared parent `{item['parent_model'] or 'unknown'}`  ",
                      f"Model type `{item['config'].get('model_type')}`  ",
                      f"[Pinned model card](https://huggingface.co/{repo}/blob/{item['revision']}/README.md)",
                      "", "| File | Bytes |", "|---|---:|"])
        lines.extend(f"| `{name}` | {size if size is not None else 'unknown'} |" for name, size in sorted(sizes.items()))
        if item["card_evidence"]:
            lines.extend(["", "Relevant model-card lines", ""])
            lines.extend("> " + line for line in item["card_evidence"])
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()
    api = HfApi()
    models = {repo: inspect_model(api, repo) for repo in (PARENT, CHILD)}
    comparison = compare(models[PARENT], models[CHILD])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, content in (("json", json.dumps(dict(models=models, **comparison), indent=2) + "\n"),
                            ("md", markdown(models, comparison))):
        path = args.output_dir / f"llada15_checkpoint.{suffix}"
        path.write_text(content)
        print(path)
    print(json.dumps(comparison))


if __name__ == "__main__":
    main()
