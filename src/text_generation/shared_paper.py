"""ReMDM-loop on the Two-Temperatures GSM8K questions and prompt.

This is a shared-benchmark adaptation. The ReMDM paper itself evaluated
Countdown and TruthfulQA, not GSM8K.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_remdm_loop(
    model, prompt, attention_mask, *, gen_length=256, block_length=32,
    initial_tokens=28, loop_steps=32, remask_count=1, temperature=0.8,
    mask_id=126336,
):
    """Apply the published 28/32/4 MaskGiT loop independently in each block."""
    from common.generation.generation import add_gumbel_noise

    if prompt.shape[0] < 1 or gen_length % block_length or block_length != 32:
        raise ValueError("ReMDM-loop expects a nonempty batch and 32-token blocks")
    if not 0 < initial_tokens < block_length or not 0 < remask_count <= block_length - initial_tokens:
        raise ValueError("invalid initial_tokens or remask_count")
    prompt_length = prompt.shape[1]
    state = torch.full(
        (prompt.shape[0], prompt_length + gen_length), mask_id,
        dtype=torch.long, device=prompt.device
    )
    state[:, :prompt_length] = prompt
    model_dtype = model.dtype
    full_attention = torch.ones_like(state, dtype=model_dtype)
    full_attention[:, :prompt_length] = attention_mask.to(model_dtype)
    calls = 0

    for block_start in range(0, gen_length, block_length):
        block = state[:, prompt_length + block_start:prompt_length + block_start + block_length]

        def predict():
            nonlocal calls
            logits = model(state, attention_mask=full_attention).logits[
                :, prompt_length + block_start:prompt_length + block_start + block_length
            ]
            calls += 1
            tokens = add_gumbel_noise(logits, temperature).argmax(-1)
            probabilities = F.softmax(logits.float(), dim=-1)
            confidence = probabilities.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
            return tokens, probabilities, confidence

        for _ in range(initial_tokens):
            tokens, _, confidence = predict()
            masked = block.eq(mask_id)
            reveal = confidence.masked_fill(~masked, -torch.inf).argmax(-1, keepdim=True)
            block.scatter_(1, reveal, tokens.gather(1, reveal))

        for _ in range(loop_steps):
            tokens, probabilities, confidence = predict()
            masked = block.eq(mask_id)
            old_confidence = probabilities.gather(-1, block.unsqueeze(-1)).squeeze(-1)
            remask = old_confidence.masked_fill(masked, torch.inf).topk(
                remask_count, dim=-1, largest=False
            ).indices
            reveal = confidence.masked_fill(~masked, -torch.inf).topk(
                remask_count, dim=-1
            ).indices
            chosen = tokens.gather(1, reveal)
            block.scatter_(1, remask, mask_id)
            block.scatter_(1, reveal, chosen)

        for _ in range(block_length - initial_tokens):
            tokens, _, confidence = predict()
            masked = block.eq(mask_id)
            reveal = confidence.masked_fill(~masked, -torch.inf).argmax(-1, keepdim=True)
            block.scatter_(1, reveal, tokens.gather(1, reveal))
    if state[:, prompt_length:].eq(mask_id).any():
        raise RuntimeError("ReMDM-loop left masked output tokens")
    return state[:, prompt_length:], calls


def run(first_seed: int, seed_count: int, questions: int, output_dir: Path, batch_size: int = 8):
    """Use the official GSM8K loader and output schema for paired evaluation."""
    from data.loaders.gsm8k import GSM8KDataset
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("ReMDM-loop paper run requires a CUDA GPU")
    model_name = "GSAI-ML/LLaDA-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    dataset = GSM8KDataset(tokenizer, num_examples=0, add_reasoning=True, subsample=300)
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(first_seed, first_seed + seed_count):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        rows = []
        for first in range(0, questions, batch_size):
            batch = dataset.collate_fn([
                dataset[index] for index in range(first, min(first + batch_size, questions))
            ])
            started = time.perf_counter()
            token_ids, nfe = generate_remdm_loop(
                model, batch["input_ids"].to("cuda"),
                batch["attention_mask"].to("cuda"),
            )
            texts = tokenizer.batch_decode(token_ids, skip_special_tokens=True)
            wall_time = (time.perf_counter() - started) / len(texts)
            for local_index, text in enumerate(texts):
                rows.append({
                    "question": batch["questions"][local_index],
                    "prompt_input": batch["prompts"][local_index],
                    "generations": text,
                    "raw_token_ids": token_ids[local_index].tolist(),
                    "ground_truth": batch["answers"][local_index],
                    "steps": nfe,
                    "wall_time": wall_time,
                })
            print(f"ReMDM-Loop seed {seed} questions {first + 1}-{len(rows)}/{questions}: NFE={nfe}", flush=True)
        directory = output_dir / f"checkpoint-ReMDM-Loop_seed_{seed}_temp_policy_0.8_temp_dllm_0.8"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "gsm8k_LLaDA-8B-Instruct_generations.json").write_text(
            json.dumps({
                "generations": rows,
                "model_path": model_name,
                "gen_length": 256,
                "block_length": 32,
                "remasking": "ReMDM-Loop",
                "loop_steps_per_block": 32,
                "remask_count_per_block": 1,
                "seed": seed,
            }, ensure_ascii=False) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--questions", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.questions <= 300 or args.first_seed < 0 or args.seed_count <= 0 or args.first_seed + args.seed_count > 64 or args.batch_size <= 0:
        parser.error("questions must be 1..300 and seed slice must fit in 0..63")
    run(args.first_seed, args.seed_count, args.questions, args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
