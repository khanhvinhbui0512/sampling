"""Locate where a block-causal full forward disagrees with block-by-block SDAR decoding."""

import torch
import torch.nn.functional as F

from src.text_generation.aime_screen import MODELS, load_adapter
from src.text_generation.sdar_value.features import block_causal_mask

REVISION = "421b64ca04e1ca4d84faddb0fc7ab89e1dc25066"


def cos_rows(a, b):
    return F.cosine_similarity(a[0].float(), b[0].float(), dim=-1)


def main():
    adapter = load_adapter("sdar8b", MODELS["sdar8b"], REVISION)
    size = MODELS["sdar8b"].block_length
    question = "Find the number of positive integers n <= 100 such that n^2 + n + 1 is divisible by 7."
    draw = adapter.generate(question, seed=17, max_new_tokens=256, batch_size=1)[0]
    prompt = adapter.encode_prompt(question)
    tokens = torch.cat((prompt, torch.tensor([list(draw.token_ids)], device=prompt.device)), dim=1)
    tokens = torch.cat((tokens, tokens.new_full((1, (-tokens.shape[1]) % size), min(adapter.stop_ids))), dim=1)
    L = tokens.shape[1]; P = prompt.shape[1]
    pos = torch.arange(L, device=tokens.device).unsqueeze(0)
    bb = adapter.model.get_decoder()
    ones = lambda q, k: torch.ones((1, q, k), device=tokens.device, dtype=torch.bool)
    with torch.inference_mode():
        full = bb(tokens, attention_mask=block_causal_mask(pos, size), position_ids=pos,
                  use_cache=False, store_kv=False).last_hidden_state
        full_kv = bb(tokens, attention_mask=block_causal_mask(pos, size), position_ids=pos,
                     past_key_values=adapter.cache_factory(), use_cache=True, store_kv=True).last_hidden_state
        # Variant A: every block separately, all-ones mask (flash shim path), like decode steps.
        cache = adapter.cache_factory(); A = []
        for s in range(0, L, size):
            A.append(bb(tokens[:, s:s + size], attention_mask=ones(size, s + size), position_ids=pos[:, s:s + size],
                        past_key_values=cache, use_cache=True, store_kv=True).last_hidden_state)
        A = torch.cat(A, 1)
        # Variant B: decode-style prefill of full prompt blocks, then per block.
        pre = P // size * size; cache = adapter.cache_factory(); B = []
        if pre:
            B.append(bb(tokens[:, :pre], attention_mask=block_causal_mask(pos[:, :pre], size), position_ids=pos[:, :pre],
                        past_key_values=cache, use_cache=True, store_kv=True).last_hidden_state)
        for s in range(pre, L, size):
            B.append(bb(tokens[:, s:s + size], attention_mask=ones(size, s + size), position_ids=pos[:, s:s + size],
                        past_key_values=cache, use_cache=True, store_kv=True).last_hidden_state)
        B = torch.cat(B, 1)
        # Variant C: per block but with an SDPA path (mask with one False column cannot be used); instead
        # recompute block s via full forward of tokens[:, :s+size] block-causal (no cache).
        C = []
        for s in range(0, L, size):
            sub = tokens[:, :s + size]; sp = pos[:, :s + size]
            C.append(bb(sub, attention_mask=block_causal_mask(sp, size), position_ids=sp,
                        use_cache=False, store_kv=False).last_hidden_state[:, s:s + size])
        C = torch.cat(C, 1)
    print(f"L={L} prompt={P} blocks={L // size} answer_tokens={draw.tokens_generated}")
    pairs = {"full~full_kv": (full, full_kv), "full~A(ones)": (full, A), "full~B(decode)": (full, B),
             "full~C(prefixfull)": (full, C), "A~B": (A, B), "B~C": (B, C)}
    for name, (x, y) in pairs.items():
        c = cos_rows(x, y)
        per_block = [round(c[s:s + size].min().item(), 4) for s in range(0, L, size)]
        worst = torch.topk(-c, 5).indices.tolist()
        print(f"{name:20s} min={c.min().item():.4f} mean={c.mean().item():.5f} per_block_min={per_block} worst_pos={worst}")
    norms = full[0].float().norm(dim=-1)
    print("norm quantiles", [round(v, 1) for v in torch.quantile(norms, torch.tensor([0, .5, .99, 1.], device=norms.device)).tolist()])


if __name__ == "__main__":
    main()
