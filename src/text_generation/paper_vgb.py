"""Answer-blind VGB and VGB-Momentum on the pinned GSM8K protocol.

Every sample uses eight 32-token blocks, 32 model evaluations per block, and
the same LLaDA checkpoint as Base/TLC. Within a block VGB walks for a short
budget; remaining masks are completed by confidence unmasking. The verifier
is a train-only learned proxy and never receives the held-out answer.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum
from .feedback_verifier import ConstantVerifier, LearnedVerifier, load as load_verifier, vocab_sha256
from .paper_train_verifier import MODEL, REVISION


LENGTH = 256
BLOCK = 32
MASK_ID = 126336
CONSTANT_METHOD = "VGB-Momentum-Constant"
SAMPLERS = {"VGB": sample_vgb, "VGB-Momentum": sample_vgb_momentum,
            CONSTANT_METHOD: sample_vgb_momentum}
MOMENTUM_CHI = 1.0


class PaperTask:
    EXACT_LEAF_VALUE = False

    @staticmethod
    def make_prompt(example):
        return example["prompt"]

    @staticmethod
    def default_length(example):
        return len(example["state"]) if "state" in example else LENGTH

    @staticmethod
    def initial_state(example, harness):
        del harness
        return list(example["state"])

    @staticmethod
    def locked_positions(example, state, harness):
        del harness
        start = int(example["block_start"])
        return set(range(start)) | set(range(start + BLOCK, len(state)))

    @staticmethod
    def reward(example, output):
        # No target answer exists in the sampler-side example.
        assert "ground_truth" not in example and "answer" not in example
        del output
        return None


class PaperHarness:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.mask_id = int(getattr(model.config, "mask_token_id", MASK_ID))
        if self.mask_id != MASK_ID:
            raise ValueError("Unexpected LLaDA mask token")
        self.eos_id = tokenizer.eos_token_id
        self.model_rows = 0

    def decode_state(self, state):
        return self.tokenizer.decode(state, skip_special_tokens=True)

    @torch.no_grad()
    def raw_logits_batch(self, prompts, states):
        encoded = self.tokenizer(prompts, padding_side="left", padding="longest",
                                 return_tensors="pt")
        prefix = encoded.input_ids.to(self.model.device)
        state_tensor = torch.as_tensor(states, dtype=torch.long, device=self.model.device)
        attention = torch.cat((encoded.attention_mask.to(self.model.device),
                               torch.ones_like(state_tensor)), dim=1).to(self.model.dtype)
        full = torch.cat((prefix, state_tensor), dim=1)
        raw = self.model(full, attention_mask=attention).logits[:, prefix.shape[1]:]
        self.model_rows += len(states)
        return raw

    @torch.no_grad()
    def logits_batch(self, prompts, states):
        scores = self.raw_logits_batch(prompts, states).float()
        scores[..., self.mask_id] = -torch.inf
        return scores.log_softmax(-1)


@torch.no_grad()
def complete_block(harness, prompts, states, block_start, remaining_steps,
                   temperature=0.8):
    """Fill only this block, using its remaining NFE and high-confidence positions."""
    from common.generation.generation import add_gumbel_noise

    block_end = block_start + BLOCK
    calls = [0] * len(states)
    for step in range(remaining_steps):
        active = [index for index, state in enumerate(states)
                  if harness.mask_id in state[block_start:block_end]]
        if not active:
            break
        raw = harness.raw_logits_batch([prompts[index] for index in active],
                                       [states[index] for index in active])
        raw[..., harness.mask_id] = -torch.inf
        tokens = add_gumbel_noise(raw, temperature).argmax(-1)
        confidence = torch.softmax(raw.float(), -1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        for row, index in enumerate(active):
            calls[index] += 1
            masked = [position for position in range(block_start, block_end)
                      if states[index][position] == harness.mask_id]
            quota = max(1, len(masked) - (remaining_steps - step - 1))
            ranked = sorted(masked, key=lambda position: float(confidence[row, position]), reverse=True)
            for position in ranked[:quota]:
                states[index][position] = int(tokens[row, position])
    if any(harness.mask_id in state[block_start:block_end] for state in states):
        raise RuntimeError("VGB completion left masks in an active block")
    return calls


@torch.no_grad()
def generate_batch(harness, examples, verifier, *, graph_steps=8, temperature=0.8,
                   method="VGB", length=LENGTH):
    if not 1 <= graph_steps < BLOCK:
        raise ValueError("graph_steps must be 1..31")
    if length <= 0 or length % BLOCK:
        raise ValueError("Generation length must be a positive multiple of the block size")
    sampler = SAMPLERS[method]
    config = {
        "max_steps": graph_steps, "L_f": 4, "K": 2, "B": 1, "L_b": 4,
        "temperature": temperature, "forward_selection": "high_conf",
        "backward_selection": "low_conf", "stop_on_eos": False,
        "terminal_force_complete": False, "terminal_value": "learned",
        "terminal_candidate_value": "learned",
    }
    if sampler is sample_vgb_momentum:
        config.update(chi=MOMENTUM_CHI, strict_max_steps=True)
    score_key = "constant_score_assignments" if method == CONSTANT_METHOD else "verifier_calls"
    prompts = [example["prompt"] for example in examples]
    states = [[harness.mask_id] * length for _ in examples]
    totals = [{"model_nfe": 0, "verifier_calls": 0, "constant_score_assignments": 0, "graph_forward": 0,
               "graph_backward": 0, "graph_nfe": 0, "completion_nfe": 0,
               "graph_switch_up": 0, "graph_switch_down": 0}
              for _ in examples]
    for block_start in range(0, length, BLOCK):
        private = [dict(example, state=list(state), block_start=block_start)
                   for example, state in zip(examples, states)]
        before = dict(verifier.calls_by_id)
        graph = sampler(harness, PaperTask, private, verifier=verifier, config=config)
        states = [list(sample["state"]) for sample in graph]
        for index, sample in enumerate(graph):
            graph_nfe = int(sample["stats"]["nfe"])
            totals[index]["graph_nfe"] += graph_nfe
            totals[index]["graph_forward"] += int(sample["stats"]["forward"])
            totals[index]["graph_backward"] += int(sample["stats"]["backward"])
            totals[index]["graph_switch_up"] += int(sample["stats"].get("switch_up", 0))
            totals[index]["graph_switch_down"] += int(sample["stats"].get("switch_down", 0))
            totals[index]["model_nfe"] += graph_nfe
        for index, example in enumerate(examples):
            identifier = example["id"]
            totals[index][score_key] += (
                verifier.calls_by_id.get(identifier, 0) - before.get(identifier, 0)
            )
        remaining = [BLOCK - int(sample["stats"]["nfe"]) for sample in graph]
        if len(set(remaining)) != 1:
            raise RuntimeError("Variable graph NFE within one batch is unsupported")
        completion = complete_block(harness, prompts, states, block_start, remaining[0], temperature)
        for index, calls in enumerate(completion):
            totals[index]["completion_nfe"] += calls
            totals[index]["model_nfe"] += calls
            if totals[index]["model_nfe"] != block_start + BLOCK:
                raise RuntimeError("VGB model NFE did not match the 32-per-block budget")
    if any(harness.mask_id in state for state in states):
        raise RuntimeError("VGB left masks in the final response")
    return states, totals


def run(first_seed, seed_count, questions, output_dir, verifier_path, *, batch_size=8,
        graph_steps=8, model_name=MODEL, on_seed_complete=None,
        max_wall_seconds=None, method="VGB"):
    from data.loaders.gsm8k import GSM8KDataset
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Paper VGB run requires CUDA")
    if not 1 <= questions <= 300 or first_seed < 0 or seed_count <= 0 or first_seed + seed_count > 64:
        raise ValueError("Invalid paper GSM8K seed range")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if method not in SAMPLERS:
        raise ValueError(f"Unknown VGB method: {method}")
    use_constant = method == CONSTANT_METHOD
    checkpoint = None
    verifier_hash = None
    if not use_constant:
        if verifier_path is None:
            raise ValueError("A verifier checkpoint is required for a learned verifier")
        checkpoint = load_verifier(verifier_path)
        verifier_hash = hashlib.sha256(Path(verifier_path).read_bytes()).hexdigest()
        if checkpoint.get("data_provenance", {}).get("split") != "train":
            raise ValueError("VGB verifier must be trained on GSM8K train only")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=REVISION, trust_remote_code=True)
    if checkpoint is not None and checkpoint.get("tokenizer_vocab_sha256") != vocab_sha256(tokenizer):
        raise ValueError("Verifier tokenizer differs from LLaDA tokenizer")
    dataset = GSM8KDataset(tokenizer, num_examples=0, add_reasoning=True, subsample=300)
    model = AutoModel.from_pretrained(model_name, revision=REVISION,
                                      trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    harness = PaperHarness(model, tokenizer)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    run_started = time.monotonic()
    for seed in range(first_seed, first_seed + seed_count):
        if max_wall_seconds is not None and time.monotonic() - run_started > max_wall_seconds:
            break
        directory = output_dir / f"checkpoint-{method}_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
        target = directory / "gsm8k_LLaDA-8B-Instruct_generations.json"
        if target.exists():
            try:
                existing = json.loads(target.read_text())
                if (len(existing["generations"]) == questions
                        and existing.get("method", "VGB") == method
                        and existing.get("graph_steps_per_block") == graph_steps
                        and existing.get("constant_score") == (ConstantVerifier.score if use_constant else None)
                        and existing.get("verifier_sha256", verifier_hash) == verifier_hash):
                    completed.append(seed)
                    continue
            except (OSError, ValueError, KeyError):
                pass
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        rows = []
        for first in range(0, questions, batch_size):
            batch = dataset.collate_fn([dataset[index] for index in range(first, min(first + batch_size, questions))])
            private = [{"id": f"gsm8k-paper-{first + index}", "question": question,
                        "prompt": prompt}
                       for index, (question, prompt) in enumerate(zip(batch["questions"], batch["prompts"]))]
            verifier = ConstantVerifier() if use_constant else LearnedVerifier(checkpoint)
            before_rows = harness.model_rows
            started = time.perf_counter()
            token_states, stats = generate_batch(harness, private, verifier,
                                                 graph_steps=graph_steps, method=method)
            wall_time = (time.perf_counter() - started) / len(token_states)
            if harness.model_rows - before_rows != sum(item["model_nfe"] for item in stats):
                raise RuntimeError("LLaDA NFE accounting mismatch")
            for index, (tokens, stat) in enumerate(zip(token_states, stats)):
                rows.append({"question": batch["questions"][index],
                             "prompt_input": batch["prompts"][index],
                             "generations": tokenizer.decode(tokens, skip_special_tokens=True),
                             "raw_token_ids": tokens,
                             "ground_truth": batch["answers"][index],
                             "steps": stat["model_nfe"],
                             "verifier_calls": stat["verifier_calls"],
                             "constant_score_assignments": stat["constant_score_assignments"],
                             "graph_forward": stat["graph_forward"],
                             "graph_backward": stat["graph_backward"],
                             "graph_switch_up": stat["graph_switch_up"],
                             "graph_switch_down": stat["graph_switch_down"],
                             "graph_nfe": stat["graph_nfe"],
                             "completion_nfe": stat["completion_nfe"],
                             "wall_time": wall_time})
            print(f"{method} seed {seed} questions {first + 1}-{len(rows)}/{questions}: "
                  f"NFE={sum(item['model_nfe'] for item in stats)} "
                  f"{'constant_scores' if use_constant else 'verifier_calls'}={verifier.num_calls}", flush=True)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"generations": rows, "model_path": model_name,
                                      "method": method,
                                      "momentum_chi": MOMENTUM_CHI if SAMPLERS[method] is sample_vgb_momentum else None,
                                      "model_revision": REVISION, "gen_length": LENGTH,
                                      "block_length": BLOCK, "graph_steps_per_block": graph_steps,
                                      "verifier_access": "constant" if use_constant else "learned_train_only",
                                      "constant_score": ConstantVerifier.score if use_constant else None,
                                      "verifier_sha256": verifier_hash,
                                      "verifier_provenance": checkpoint.get("data_provenance") if checkpoint else None,
                                      "seed": seed}, ensure_ascii=False) + "\n")
        temporary.replace(target)
        completed.append(seed)
        if on_seed_complete is not None:
            on_seed_complete()
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=1)
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--graph-steps", type=int, default=8)
    parser.add_argument("--method", choices=SAMPLERS, default="VGB")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--verifier", help="Checkpoint path required for learned verifier modes")
    args = parser.parse_args()
    print(run(args.first_seed, args.seed_count, args.questions, args.output_dir,
              args.verifier, batch_size=args.batch_size, graph_steps=args.graph_steps,
              method=args.method))


if __name__ == "__main__":
    main()
