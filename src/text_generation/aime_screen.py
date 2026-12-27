"""Screen block-diffusion chat checkpoints on the pinned AIME cohorts."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
import fcntl
from functools import cache
import hashlib
import json
import os
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

from .math_base_benchmark import (
    BENCHMARKS, extract_answer, grade_answer, load_benchmark, validate_question_slice,
)
from .paper_metrics import pass_at_k


DATASETS = ("aime24", "aime25")
MATH_INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
SDAR_MASK_ID = 151669
SDAR_STOP_IDS = (151645, 151643)
MAX_NEW_TOKENS = 16384
PASS_K = (1, 2, 4, 8, 16)
PROMPT_STYLES = ("sdar", "rcd")
# RCD (arXiv 2601.22954) evaluates SDAR Chat with lighteval's aime_prompt_fn under the chat
# template (seqd-sdar/lighteval/src/lighteval/tasks/default_prompts.py), verbatim.
RCD_QUERY_TEMPLATE = """
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{Question}
""".strip()
# lighteval's aime25 tasks read yentinglin/aime_2025; its AIME II wording differs from opencompass.
RCD_AIME25 = ("yentinglin/aime_2025", "6f71d77b0b89b9dabe07ab466c51df33f514df7f", "train")


@dataclass(frozen=True)
class DecodeSettings:
    hub: str
    block_length: int
    steps: int
    temperature: float
    threshold: float
    top_k: int | None
    top_p: float | None


MODELS = {
    # JetAstra/SDAR generate.py, with the RCD paper's b64 AIME sampling settings.
    "sdar8b": DecodeSettings("JetLM/SDAR-8B-Chat-b64", 64, 64, 0.6, 0.85, 0, 1.0),
    # Gen-Verse/dLLM-RL configs/trado_eval.yaml and sample/jetengine_ext.
    "trado8b": DecodeSettings("Gen-Verse/TraDo-8B-Instruct", 4, 4, 1.0, 0.9, 0, 1.0),
    # inclusionAI/LLaDA2.0-mini model card and native generate defaults.
    "llada2mini": DecodeSettings("inclusionAI/LLaDA2.0-mini", 32, 32, 0.0, 0.95, None, None),
}


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: tuple[int, ...]
    nfe: int
    batch_forwards: int
    hit_max_length: bool
    stop_token_id: int | None = None

    @property
    def tokens_generated(self):
        return len(self.token_ids)


class ScreenAdapter:
    """Decode one question batch and count its top-level model forwards."""

    prompt_style = "sdar"

    def __init__(self, model, tokenizer, settings, mask_id, stop_ids, *, backend=None):
        self.model = model
        self.tokenizer = tokenizer
        self.settings = settings
        self.mask_id = mask_id
        self.stop_ids = frozenset(stop_ids)
        self.backend = backend
        self.nfe = 0

    def _forward(self, input_ids, **kwargs):
        self.nfe += 1
        return self.model(input_ids, **kwargs)

    def denoise_step(self, input_ids, **forward_kwargs):
        """Return raw active-block logits for the supplied model inputs and cache.

        For SDAR/TraDo, pass active block tokens and the frozen prefix cache.
        For LLaDA2, pass the entire prefix through the active block.
        """
        return self._forward(input_ids, **forward_kwargs).logits[:, -self.settings.block_length:]

    def render_prompt(self, question):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{question}\n{MATH_INSTRUCTION}"}],
            tokenize=False, add_generation_prompt=True,
        )

    def encode_prompt(self, question):
        return self.tokenizer(self.render_prompt(question), add_special_tokens=self.prompt_style == "rcd",
                              return_tensors="pt")["input_ids"].to(self.model.device)

    def generate(self, question, *, seed, max_new_tokens, batch_size=1, transform_logits=None):
        """Decode identical prompts using one RNG seed per batch."""
        import torch

        input_ids = self.encode_prompt(question).expand(batch_size, -1)
        self.nfe = 0
        generator = torch.Generator(device=input_ids.device).manual_seed(seed)
        with torch.inference_mode():
            output, row_nfe = self._generate_tokens(
                input_ids, max_new_tokens, transform_logits, generator,
            )
            continuations = output.tolist()
        if self.nfe == 0:
            raise RuntimeError("The adapter generated without a counted model forward")
        rcd = self.prompt_style == "rcd"
        results = []
        for continuation, nfe in zip(continuations, row_nfe, strict=True):
            limit = len(continuation) if rcd else min(max_new_tokens, len(continuation))
            end = next((i for i, token in enumerate(continuation[:limit]) if token in self.stop_ids), limit)
            stop_id = continuation[end] if end < limit else None
            if rcd and stop_id is not None:
                end += 1
            tokens = continuation[:end]
            generated = self.tokenizer.decode(tokens, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
            if rcd:
                generated = generated.replace(self.tokenizer.mask_token, "")
            results.append(Generation(generated, tuple(tokens), nfe, self.nfe,
                                      stop_id is None and limit >= max_new_tokens, stop_id))
        return results

    def _generate_tokens(self, input_ids, max_new_tokens, transform_logits, generator):
        raise NotImplementedError


class SDARAdapter(ScreenAdapter):
    """JetAstra's KV-cached denoising loop with the threshold transfer rule."""

    def __init__(self, *args, cache_factory=None, **kwargs):
        super().__init__(*args, **kwargs)
        if cache_factory is None:
            from transformers import DynamicCache

            cache_factory = DynamicCache
        self.cache_factory = cache_factory

    def render_prompt(self, question):
        if self.prompt_style == "rcd":
            content = RCD_QUERY_TEMPLATE.format(Question=question)
        else:
            content = f"{question}\n{MATH_INSTRUCTION}\n"
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True, tokenize=False,
        )

    def _generate_tokens(self, input_ids, max_new_tokens, transform_logits, generator):
        import torch

        rcd = self.prompt_style == "rcd"
        size = self.settings.block_length
        temperature = self.settings.temperature
        batch_size, prompt_length = input_ids.shape
        prefill = prompt_length // size * size
        limit = prompt_length + max_new_tokens
        total = ((limit + size - 1) // size) * size
        device = input_ids.device
        positions = torch.arange(total, device=device).unsqueeze(0)
        tokens = input_ids.new_full((batch_size, total), self.mask_id)
        tokens[:, :prompt_length] = input_ids
        kv = self.cache_factory()
        active = torch.ones(batch_size, device=device, dtype=torch.bool)
        row_nfe = torch.zeros(batch_size, device=device, dtype=torch.long)
        stop_ids = tokens.new_tensor(sorted(self.stop_ids))

        if prefill:
            blocks = positions[:, :prefill] // size
            attention = blocks[:, :, None] >= blocks[:, None, :]
            self._forward(tokens[:, :prefill], attention_mask=attention,
                          position_ids=positions[:, :prefill], past_key_values=kv,
                          use_cache=True, store_kv=True)
            row_nfe += 1

        minimum, extra = divmod(size, self.settings.steps)
        for start in range(prefill, total, size):
            end = start + size
            block = tokens[:, start:end]
            if not rcd:
                block[~active] = min(self.stop_ids)
            # Every query in this block can see the entire cached prefix and block.
            kwargs = {
                "attention_mask": torch.ones((1, size, end), device=device, dtype=torch.bool),
                "position_ids": positions[:, start:end],
                "past_key_values": kv,
                "use_cache": True,
            }
            for step in range(self.settings.steps):
                masked = (block == self.mask_id) & active[:, None]
                pending = masked.any(dim=-1)
                if not pending.any().item():
                    break
                row_nfe += pending
                logits = self.denoise_step(block, store_kv=False, **kwargs)
                if transform_logits is not None:
                    logits = transform_logits(logits)
                logits = logits.reshape(-1, logits.shape[-1])
                probs = (logits if temperature == 1.0 else logits / temperature).softmax(dim=-1)
                candidates = torch.multinomial(probs, num_samples=1, generator=generator)
                if rcd and temperature != 1.0:
                    # LightEval uses the unscaled distribution for token transfer.
                    del probs
                    probs = logits.softmax(dim=-1)
                confidence = probs.gather(-1, candidates).reshape(batch_size, size)
                del logits, probs
                confidence = confidence.masked_fill(~masked, -torch.inf)
                high = confidence > self.settings.threshold
                quota = minimum + (step < extra)
                fallback = torch.zeros_like(high).scatter_(-1, confidence.topk(quota).indices, True)
                transfer = torch.where(high.sum(dim=-1, keepdim=True) >= quota, high, fallback)
                transfer &= masked
                block[transfer] = candidates.reshape(batch_size, size)[transfer]
            if ((block == self.mask_id) & active[:, None]).any().item():
                raise RuntimeError(f"Denoising left mask tokens in the block at offset {start}")
            self._forward(block, store_kv=True, **kwargs)
            row_nfe += active
            # Apply EOS after completing the block so earlier positions can still denoise.
            # LightEval returns the rounded final block, including a stop beyond the token budget.
            output_end = end if rcd else min(end, limit)
            generated = tokens[:, max(start, prompt_length):output_end]
            active &= ~torch.isin(generated, stop_ids).any(dim=-1)
            if not active.any().item():
                break
        return tokens[:, prompt_length:output_end], row_nfe.tolist()


class TraDoAdapter(SDARAdapter):
    """TraDo's JetEngine evaluation schedule executed on its SDAR HF backbone."""

    def render_prompt(self, question):
        return (f"<|im_start|>user\n{question}\n{MATH_INSTRUCTION}<|im_end|>\n"
                "<|im_start|>assistant\n")


class LLaDA2Adapter(ScreenAdapter):
    """Untested native LLaDA2 generation, limited to one sequence at a time."""

    def _generate_tokens(self, input_ids, max_new_tokens, transform_logits, generator):
        import torch

        if input_ids.shape[0] != 1:
            raise ValueError("LLaDA2 supports only batch size 1")
        torch.manual_seed(generator.initial_seed())
        eos_id, = self.stop_ids
        # The native early return searches for EOS across the entire sequence.
        early_stop = not (input_ids == eos_id).any().item()
        settings = self.settings
        native_forward = self.model.forward
        native_sample = self.model._sample_with_temperature_topk_topp

        def counted_forward(*args, **kwargs):
            self.nfe += 1
            # Native generate recomputes the prefix and discards returned KV state.
            return native_forward(*args, use_cache=False, **kwargs)

        def sample_block(logits, temperature, top_k, top_p):
            if transform_logits is not None:
                logits = transform_logits(logits)
            if temperature == 0:
                # The documented greedy mode still calls multinomial upstream.
                tokens = logits.argmax(dim=-1, keepdim=True)
                confidence = logits.softmax(dim=-1).gather(-1, tokens)
                return tokens.squeeze(-1), confidence.squeeze(-1)
            return native_sample(logits, temperature=temperature, top_k=top_k, top_p=top_p)

        def active_hidden_states(_module, args):
            # The native loop consumes only the active block's vocabulary logits.
            return (args[0][:, -settings.block_length:],)

        with (patch.object(self.model, "forward", counted_forward),
              patch.object(self.model, "_sample_with_temperature_topk_topp", sample_block),
              self.model.get_output_embeddings().register_forward_pre_hook(active_hidden_states)):
            output = self.model.generate(
                inputs=input_ids, gen_length=max_new_tokens, block_length=settings.block_length,
                steps=settings.steps, temperature=settings.temperature, top_k=settings.top_k,
                top_p=settings.top_p, threshold=settings.threshold, minimal_topk=1,
                eos_early_stop=early_stop, eos_id=eos_id, mask_id=self.mask_id,
            )
        prompt_length = input_ids.shape[1]
        # Early EOS returns prompt + continuation; the normal path returns continuation.
        if (early_stop and output.shape[1] > prompt_length
                and output[0, -1].item() == eos_id
                and output[:, :prompt_length].equal(input_ids)):
            output = output[:, prompt_length:]
        return output, [self.nfe]


def sdar_token_ids(model_name, tokenizer, eos=None):
    mask_id = tokenizer.convert_tokens_to_ids("<|MASK|>")
    if mask_id != SDAR_MASK_ID:
        raise ValueError(f"{model_name} must map <|MASK|> to {SDAR_MASK_ID}, got {mask_id}")
    if model_name == "trado8b":
        eos = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    if not isinstance(eos, (list, tuple)) or tuple(eos) != SDAR_STOP_IDS:
        raise ValueError(f"{model_name} must use EOS IDs {SDAR_STOP_IDS}, got {eos}")
    return mask_id, SDAR_STOP_IDS


def use_aten_kernels():
    """Route torch>=2.14 "native" DSL overrides back to the stock ATen kernels.

    torch 2.14 sends some ops (e.g. the fp32 bmm outer product in SDAR's rotary
    embedding) to Triton/CuteDSL kernels. Triton must compile a C helper, which
    fails on CECS compute nodes (no Python.h). ATen/cuBLAS is also what the
    upstream SDAR evaluation used.
    """
    try:
        from torch._native import registry
    except ImportError:
        return False
    registry.deregister_op_overrides(disable_dsl_names=["triton", "cutedsl"])
    return True


def load_adapter(model_name, settings, revision, *, prompt_style="sdar"):
    import torch

    use_aten_kernels()
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    from .flash_attn_shim import sdar_runtime

    # Single-GPU models load on CPU and move to cuda:0, so `accelerate` is not required.
    model_kwargs = {"attn_implementation": "sdpa"}
    gpus = 1
    if model_name == "llada2mini":
        gpus = 2
        model_kwargs = {
            "device_map": "auto",
            "max_memory": {0: "24GiB", 1: "24GiB", "cpu": 0},
            "attn_implementation": "sdpa",
        }
    if torch.cuda.device_count() < gpus:
        raise RuntimeError(f"{model_name} requires {gpus} visible CUDA GPU(s)")
    pinned = {"revision": revision, "code_revision": revision, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(settings.hub, **pinned)
    if model_name == "llada2mini":
        adapter_class = LLaDA2Adapter
        mask_id, stop_ids = 156895, [156892]
        runtime = nullcontext("sdpa")
    else:
        eos = None
        if model_name == "sdar8b":
            eos = GenerationConfig.from_pretrained(settings.hub, revision=revision).eos_token_id
        mask_id, stop_ids = sdar_token_ids(model_name, tokenizer, eos)
        if prompt_style == "rcd":
            stop_ids = (tokenizer.eos_token_id,)
            tokenizer.pad_token_id = mask_id
            tokenizer.padding_side = "right"
        adapter_class = TraDoAdapter if model_name == "trado8b" else SDARAdapter
        runtime = sdar_runtime()
    with runtime as backend:
        model = AutoModelForCausalLM.from_pretrained(
            settings.hub, **pinned, **model_kwargs, dtype=torch.bfloat16, use_safetensors=True,
        ).eval()
        if "device_map" not in model_kwargs:
            model = model.to("cuda:0")
    adapter = adapter_class(model, tokenizer, settings, mask_id, stop_ids, backend=backend)
    adapter.prompt_style = prompt_style
    return adapter


def chunk_seed(seed, prompt_id, chunk_index):
    digest = hashlib.sha256(f"{seed}:{prompt_id}:{chunk_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty sample set")
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["prompt_id"]].append(row["correct"])
    n = len(next(iter(by_question.values())))
    if any(len(results) != n for results in by_question.values()):
        raise ValueError("Each question must have the same sample count")
    counts = [sum(results) for results in by_question.values()]
    pass_rates = {"1": mean(c / n for c in counts)}
    pass_rates.update({str(k): mean(pass_at_k(c, n, k) for c in counts)
                       for k in PASS_K if 1 < k <= n})
    batches = {(row["prompt_id"], row["batch_chunk"]): row for row in rows}
    extra = {}
    if all("correct_math_verify" in row for row in rows):
        verified = defaultdict(list)
        for row in rows:
            verified[row["prompt_id"]].append(row["correct_math_verify"])
        extra["pass_at_k_math_verify"] = {"1": mean(sum(r) / n for r in verified.values())}
        extra["pass_at_k_math_verify"].update({
            str(k): mean(pass_at_k(sum(r), n, k) for r in verified.values())
            for k in PASS_K if 1 < k <= n})
    return {
        "questions": len(counts),
        "samples_per_question": n,
        "pass_at_k": pass_rates,
        "parse_rate": mean(row["parsed"] for row in rows),
        "truncation_rate": mean(row["hit_max_length"] for row in rows),
        "mean_tokens": mean(row["tokens_generated"] for row in rows),
        "mean_nfe": mean(row["nfe"] for row in rows),
        "batch_forwards": sum(row["batch_forwards"] for row in batches.values()),
        "wall_time_seconds": sum(row["seconds"] for row in batches.values()),
        **extra,
    }


@contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_write(path, contents):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(contents)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2) + "\n")


def pin_run(root, metadata):
    path = root / "run.json"
    with file_lock(root / "run.lock"):
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            revision = saved.pop("model_revision")
            saved.pop("backend", None)
            saved.pop("question_0_prompts", None)
            if saved != metadata:
                raise ValueError(f"Run configuration conflicts with {path}")
            return revision

        revision = os.environ.get("AIME_MODEL_REVISION")
        if not revision:
            from huggingface_hub import HfApi

            revision = HfApi().model_info(metadata["decode"]["hub"], revision="main").sha
        if not revision or len(revision) != 40:
            raise RuntimeError("Hugging Face did not return a commit SHA for main")
        write_json(path, {**metadata, "model_revision": revision})
        return revision


def audit_run(root, dataset, question, adapter):
    path = root / "run.json"
    with file_lock(root / "run.lock"):
        saved = json.loads(path.read_text(encoding="utf-8"))
        prompts = saved.setdefault("question_0_prompts", {})
        prompt = {"prompt_id": question["id"], "rendered_prompt": adapter.render_prompt(question["question"])}
        if saved.setdefault("backend", adapter.backend) != adapter.backend:
            raise ValueError(f"Backend conflicts with {path}")
        if prompts.setdefault(dataset, prompt) != prompt:
            raise ValueError(f"Rendered prompt for {dataset} conflicts with {path}")
        write_json(path, saved)


@cache
def rcd_math_scorer():
    from lighteval.metrics.metrics import Metrics

    return Metrics.avg_at_n_math(sample_params={"n": 1}).sample_level_fn


def rcd_scorer_name():
    try:
        rcd_math_scorer()
    except (ImportError, AttributeError):
        return "math-verify-standalone"
    return "lighteval-avg-at-n-math"


def _standalone_math_verify(generation, answer):
    """Fallback when the RCD LightEval fork is absent: Expr+Latex extraction, precision 6."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    targets = [ExprExtractionConfig(), LatexExtractionConfig()]
    try:
        gold = parse(answer, extraction_config=targets)
        pred = parse(generation, extraction_config=targets)
        return bool(gold and pred and verify(gold, pred, float_rounding=6))
    except Exception:
        return False


def grade_math_verify(generation, answer):
    """Score one draw with the RCD LightEval fork's AIME metric (standalone fallback)."""
    if rcd_scorer_name() != "lighteval-avg-at-n-math":
        return _standalone_math_verify(generation, answer)
    from lighteval.models.model_output import ModelResponse
    from lighteval.tasks.requests import Doc

    doc = Doc(query="", choices=[answer], gold_index=0)
    # AvgAtN indexes ModelResponse, which takes its raw decoded text.
    return bool(rcd_math_scorer().compute(doc, ModelResponse(text=[generation])))


def load_rcd_aime25():
    """yentinglin/aime_2025 in the same seeded order and id scheme as load_benchmark."""
    import numpy as np
    from datasets import load_dataset

    hub, revision, split = RCD_AIME25
    rows = list(load_dataset(hub, "default", split=split, revision=revision))
    if len(rows) != BENCHMARKS["aime25"].count:
        raise RuntimeError(f"Expected 30 rows in {hub}, got {len(rows)}")
    order = np.random.RandomState(42).choice(len(rows), len(rows), replace=False)
    return [{"id": f"aime25-{int(i)}", "question": rows[int(i)]["problem"],
             "answer": rows[int(i)]["answer"]} for i in order]


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def question_path(directory, index):
    return directory / "questions" / f"{index:02d}.jsonl"


def run_shard(directory, dataset, examples, start, end, *, samples, batch, seed, max_new_tokens,
              get_adapter, math_verify=False):
    """Checkpoint only complete questions, then publish the shard summary."""
    shard = directory / "shards" / f"{start:02d}-{end:02d}.json"
    with file_lock(shard.with_suffix(".lock")):
        if shard.exists():
            return shard

        shard_rows = []
        for index in range(start, end):
            example = examples[index]
            path = question_path(directory, index)
            with file_lock(path.with_suffix(".lock")):
                rows = read_rows(path)
                prompt_id = example["id"]
                if rows and (len(rows) != samples or any(
                    (row["prompt_id"], row["sample_index"], row["batch_chunk"], row["seed"])
                    != (prompt_id, i, i // batch, chunk_seed(seed, prompt_id, i // batch))
                    for i, row in enumerate(rows)
                )):
                    raise ValueError(f"Conflicting saved samples in {path}")
                if not rows:
                    adapter = get_adapter()
                    for chunk_index, first in enumerate(range(0, samples, batch)):
                        draw_seed = chunk_seed(seed, prompt_id, chunk_index)
                        size = min(batch, samples - first)
                        started = perf_counter()
                        generations = adapter.generate(
                            example["question"], seed=draw_seed, max_new_tokens=max_new_tokens,
                            batch_size=size,
                        )
                        seconds = perf_counter() - started
                        if len(generations) != size:
                            raise ValueError(f"Expected {size} generations for {prompt_id}")
                        for i, generation in enumerate(generations, first):
                            parsed, correct = grade_answer(dataset, generation.text, example["answer"])
                            rows.append({
                                "prompt_id": prompt_id,
                                "sample_index": i,
                                "batch_chunk": chunk_index,
                                "seed": draw_seed,
                                "generated_text": generation.text,
                                "extracted_answer": extract_answer(generation.text),
                                "parsed": parsed,
                                "correct": correct,
                                "tokens_generated": generation.tokens_generated,
                                "nfe": generation.nfe,
                                "batch_forwards": generation.batch_forwards,
                                "seconds": seconds,
                                "hit_max_length": generation.hit_max_length,
                            })
                            if math_verify:
                                rows[-1]["correct_math_verify"] = grade_math_verify(
                                    generation.text, example["answer"])
                    atomic_write(path, "".join(json.dumps(row) + "\n" for row in rows))
                shard_rows.extend(rows)

        write_json(shard, {"dataset": dataset, "start": start, "end": end,
                           **summarize(shard_rows)})
    return shard


def publish_full_summaries(root, dataset, samples):
    directory = root / dataset
    questions = [read_rows(question_path(directory, i)) for i in range(BENCHMARKS[dataset].count)]
    if any(len(rows) != samples for rows in questions):
        return
    rows = [row for question in questions for row in question]
    write_json(directory / "summary.json", summarize(rows))
    if all((root / name / "summary.json").exists() for name in DATASETS):
        combined = [row for name in DATASETS for i in range(BENCHMARKS[name].count)
                    for row in read_rows(question_path(root / name, i))]
        write_json(root / "summary.json", summarize(combined))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dataset", required=True, choices=DATASETS, action="append")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--batch", type=int,
                        help="Samples per batch (default: all samples, or 1 for LLaDA2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--question-start", type=int)
    parser.add_argument("--question-end", type=int)
    parser.add_argument("--smoke", action="store_true",
                        help="Run two questions per dataset with two samples and 256 tokens")
    parser.add_argument("--temperature", type=float, help="LLaDA2-mini temperature override")
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="sdar",
                        help="rcd: RCD paper protocol (lighteval prompt, yentinglin AIME25, "
                             "LightEval scoring); sdar8b only")
    args = parser.parse_args(argv)
    rcd = args.prompt_style == "rcd"
    if rcd and args.model != "sdar8b":
        parser.error("--prompt-style rcd requires --model sdar8b")
    if rcd:
        import math_verify  # noqa: F401  (fallback scorer; fail before loading the model)
    if args.smoke:
        args.samples, args.max_new_tokens, args.question_start, args.question_end = 2, 256, 0, 2
    if args.max_new_tokens is None:
        args.max_new_tokens = {"sdar8b": 2048, "trado8b": 2000, "llada2mini": 8192}[args.model]
    if args.samples < 1 or not 1 <= args.max_new_tokens <= MAX_NEW_TOKENS:
        parser.error(f"Require samples >= 1 and max-new-tokens in 1..{MAX_NEW_TOKENS}")
    if args.batch is not None and args.batch < 1:
        parser.error("--batch must be positive")
    if args.model == "llada2mini" and args.batch not in (None, 1):
        parser.error("LLaDA2 supports only --batch 1")
    batch = min(args.batch or args.samples, args.samples) if args.model != "llada2mini" else 1
    settings = MODELS[args.model]
    if args.temperature is not None:
        if args.model != "llada2mini" or not math.isfinite(args.temperature) or args.temperature < 0:
            parser.error("--temperature requires llada2mini and a finite nonnegative value")
        settings = replace(settings, temperature=args.temperature or 0.0)
    datasets = tuple(dict.fromkeys(args.dataset))
    try:
        slices = {name: validate_question_slice(BENCHMARKS[name].count, 1,
                                                args.question_start, args.question_end)
                  for name in datasets}
    except ValueError as error:
        parser.error(str(error))
    run_name = (f"seed-{args.seed}-n{args.samples}-b{batch}-len{args.max_new_tokens}"
                f"-t{settings.temperature}" + ("-rcd-v2" if rcd else ""))
    root = args.output_dir / args.model / run_name
    dataset_revisions = {name: BENCHMARKS[name].revision for name in DATASETS}
    if rcd:
        dataset_revisions["aime25"] = RCD_AIME25[1]
    revision = pin_run(root, {
        "protocol": "aime-screen-v2",
        "model": args.model,
        "decode": asdict(settings),
        "method": "Base",
        "dtype": "bfloat16",
        "batch_size": batch,
        "seed": args.seed,
        "samples": args.samples,
        "max_new_tokens": args.max_new_tokens,
        "math_instruction": MATH_INSTRUCTION,
        "dataset_revisions": dataset_revisions,
        **({"prompt_style": "rcd", "rcd_query_template": RCD_QUERY_TEMPLATE,
            "aime25_source": list(RCD_AIME25), "secondary_grader": rcd_scorer_name()} if rcd else {}),
    })

    @cache
    def get_adapter():
        return load_adapter(args.model, settings, revision, prompt_style=args.prompt_style)

    print(f"{settings.hub}@{revision} -> {root}", flush=True)
    for dataset, (start, end) in slices.items():
        directory = root / dataset
        shard = directory / "shards" / f"{start:02d}-{end:02d}.json"
        if not shard.exists():
            if rcd and dataset == "aime25":
                examples = load_rcd_aime25()
            else:
                examples = load_benchmark(dataset, BENCHMARKS[dataset].count)

            @cache
            def get_audited_adapter():
                adapter = get_adapter()
                audit_run(root, dataset, examples[0], adapter)
                return adapter

            run_shard(directory, dataset, examples, start, end, samples=args.samples, batch=batch,
                      seed=args.seed, max_new_tokens=args.max_new_tokens, get_adapter=get_audited_adapter,
                      math_verify=rcd)
        publish_full_summaries(root, dataset, args.samples)
        print(shard, flush=True)


if __name__ == "__main__":
    main()
