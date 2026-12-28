"""GPU check on real SDAR: one block-causal full forward == block-by-block KV-cached decode states."""

import random

import torch

from src.text_generation.aime_screen import MODELS, SDAR_MASK_ID, load_adapter
from src.text_generation.sdar_value.features import block_causal_mask, rollout_snapshots

REVISION = "421b64ca04e1ca4d84faddb0fc7ab89e1dc25066"


def main():
    adapter = load_adapter("sdar8b", MODELS["sdar8b"], REVISION)
    question = "Find the number of positive integers n <= 100 such that n^2 + n + 1 is divisible by 7."
    draw = adapter.generate(question, seed=17, max_new_tokens=256, batch_size=1)[0]
    prompt = adapter.encode_prompt(question)
    size = MODELS["sdar8b"].block_length
    answer = torch.tensor([list(draw.token_ids)], device=prompt.device)
    tokens = torch.cat((prompt, answer), dim=1)
    pad = (-tokens.shape[1]) % size
    tokens = torch.cat((tokens, tokens.new_full((1, pad), min(adapter.stop_ids))), dim=1)
    backbone = adapter.model.get_decoder()
    length = tokens.shape[1]
    positions = torch.arange(length, device=tokens.device).unsqueeze(0)
    with torch.inference_mode():
        full = backbone(tokens, attention_mask=block_causal_mask(positions, size), position_ids=positions,
                        use_cache=False, store_kv=False).last_hidden_state
        cache = adapter.cache_factory()
        pieces = []
        for start in range(0, length, size):
            end = start + size
            out = backbone(tokens[:, start:end],
                           attention_mask=torch.ones((1, size, end), device=tokens.device, dtype=torch.bool),
                           position_ids=positions[:, start:end], past_key_values=cache, use_cache=True,
                           store_kv=True).last_hidden_state
            pieces.append(out)
        incremental = torch.cat(pieces, dim=1)
    # Prompt blocks are prefilled together in the decoder; compare answer blocks.
    # Compare decoded positions only: the padding appended after the answer was never decoded.
    first = prompt.shape[1] // size * size
    last = prompt.shape[1] + draw.tokens_generated
    diff = (full[:, first:last] - incremental[:, first:last]).float().abs()
    scale = incremental[:, first:last].float().abs().mean()
    rel = (diff.mean() / scale).item()
    cos = torch.nn.functional.cosine_similarity(full[0, first:last].float(), incremental[0, first:last].float(), dim=-1)
    print(f"tokens={draw.tokens_generated} blocks={(length - first) // size} mean_rel_diff={rel:.2e} "
          f"max_abs={diff.max().item():.3e} min_cos={cos.min().item():.6f}")
    snaps = rollout_snapshots(backbone, tokens, prompt_length=prompt.shape[1], answer_length=draw.tokens_generated,
                              block_size=size, mask_id=SDAR_MASK_ID, masked_snapshots=2,
                              cache_factory=adapter.cache_factory, rng=random.Random(0))
    print("snapshots", len(snaps), "feature_dim", snaps[0].features.numel(),
          "finite", all(torch.isfinite(s.features).all().item() for s in snaps),
          [(s.block_index, s.is_masked, round(s.prefix_frac, 3), round(s.mask_frac, 3)) for s in snaps])
    assert min_ok(cos), "full block-causal forward disagrees with incremental decode"
    print("SDAR value feature check passed")


def min_ok(cos):
    return cos.min().item() > 0.99  # bf16 flash-shim vs SDPA paths over 36 layers


if __name__ == "__main__":
    main()
