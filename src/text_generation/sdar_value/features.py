"""Extract SDAR's final normalized hidden states with the decoder's attention masks."""

from dataclasses import dataclass
import random

import torch

from ..aime_screen import SDAR_MASK_ID


@dataclass(frozen=True)
class Snapshot:
    features: torch.Tensor
    prefix_tokens: int
    prefix_frac: float
    mask_frac: float
    block_index: int
    is_masked: bool


def block_causal_mask(positions, block_size):
    blocks = positions // block_size
    return blocks[:, :, None] >= blocks[:, None, :]


def generated_stats(hidden, generated_mask):
    """Return the FP32 sum [batch, hidden] and token count [batch, 1]."""
    return (hidden.masked_fill(~generated_mask[..., None], 0).sum(dim=1, dtype=torch.float32),
            generated_mask.sum(dim=1, keepdim=True))


def block_features(hidden, block_tokens, generated_mask, *, prefix_sum=None, prefix_count=None,
                   mask_id=SDAR_MASK_ID):
    """Pool an already computed active block with cached clean-prefix statistics.

    `generated_mask` marks answer positions, with prompt and optional terminal padding
    excluded. Mask IDs are excluded from the cumulative mean. The block component is
    the last position for clean blocks and the mean of all positions for masked blocks.
    """
    is_masked = block_tokens == mask_id
    total, count = generated_stats(hidden, generated_mask & ~is_masked)
    if prefix_sum is not None:
        total = total + prefix_sum
        count = count + prefix_count
    block_summary = torch.where(is_masked.any(dim=1, keepdim=True),
                                hidden.mean(dim=1, dtype=torch.float32), hidden[:, -1].float())
    return torch.cat((total / count.clamp_min(1), block_summary), dim=-1)


@torch.inference_mode()
def live_features(backbone, block_tokens, prefix_kv, generated_mask, *, prefix_sum=None,
                  prefix_count=None, mask_id=SDAR_MASK_ID):
    """Run only the current physical block on the decoder backbone and clean prefix KV.

    Pass `adapter.model.get_decoder()` and the running sum/count from committed
    answer tokens. Add `generated_stats` from a block's clean hidden states when
    committing it. Save or roll back the stats alongside the KV when backtracking.
    """
    start = prefix_kv.get_seq_length() if prefix_kv is not None else 0
    end = start + block_tokens.shape[1]
    positions = torch.arange(start, end, device=block_tokens.device).unsqueeze(0)
    attention = torch.ones((1, block_tokens.shape[1], end), device=block_tokens.device, dtype=torch.bool)
    hidden = backbone(block_tokens, attention_mask=attention, position_ids=positions,
                      past_key_values=prefix_kv, use_cache=True, store_kv=False).last_hidden_state
    return block_features(hidden, block_tokens, generated_mask, prefix_sum=prefix_sum,
                          prefix_count=prefix_count, mask_id=mask_id)


@torch.inference_mode()
def rollout_snapshots(backbone, tokens, *, prompt_length, answer_length, block_size, mask_id,
                      masked_snapshots, cache_factory, rng: random.Random):
    """Extract clean boundaries and synthetic within-block masks for a single rollout.

    `tokens` includes the entire last committed block. EOS and post-cutoff positions
    contribute block context. The cumulative answer mean is over the trimmed answer.
    """
    sequence_length = tokens.shape[1]
    if (tokens.shape[0] != 1 or sequence_length % block_size
            or not 0 <= prompt_length <= prompt_length + answer_length <= sequence_length
            or prompt_length >= sequence_length):
        raise ValueError("Expected one block-aligned committed rollout with a generated block")

    positions = torch.arange(sequence_length, device=tokens.device).unsqueeze(0)
    answer_end = prompt_length + answer_length
    answer_mask = (positions >= prompt_length) & (positions < answer_end)
    use_cache = masked_snapshots > 0
    output = backbone(tokens, attention_mask=block_causal_mask(positions, block_size),
                      position_ids=positions, past_key_values=cache_factory() if use_cache else None,
                      use_cache=use_cache, store_kv=use_cache)
    hidden = output.last_hidden_state
    prefix_sums = hidden.masked_fill(~answer_mask[..., None], 0).cumsum(dim=1, dtype=torch.float32)
    first_block = prompt_length // block_size
    num_blocks = sequence_length // block_size
    snapshots = []
    for block_index in range(first_block, num_blocks):
        last = (block_index + 1) * block_size - 1
        count = min(last + 1, answer_end) - prompt_length
        features = torch.cat((prefix_sums[0, last] / max(1, count), hidden[0, last].float()))
        prefix_frac = count / answer_length if answer_length else 1.0
        snapshots.append(Snapshot(features, count, prefix_frac, 0.0, block_index, False))

    # Sample with replacement. Crop the full-pass cache in descending order so
    # each masked state uses exactly one block forward and never sees a future key.
    draws = []
    for _ in range(masked_snapshots):
        block_index = rng.randrange(first_block, num_blocks)
        start = block_index * block_size
        eligible = range(max(0, prompt_length - start), block_size)
        draws.append((block_index, rng.sample(eligible, rng.randint(1, len(eligible)))))
    for block_index, masked in sorted(draws, key=lambda draw: draw[0], reverse=True):
        start = block_index * block_size
        end = start + block_size
        cache = output.past_key_values
        cache.crop(start)
        block = tokens[:, start:end].clone()
        block[:, masked] = mask_id
        prefix_sum = prefix_sums[:, start - 1] if start else None
        prefix_count = max(0, min(start, answer_end) - prompt_length)
        active_answer = answer_mask[:, start:end]
        features = live_features(backbone, block, cache, active_answer, prefix_sum=prefix_sum,
                                 prefix_count=prefix_count, mask_id=mask_id)[0]
        masked_answer = sum(prompt_length <= start + offset < answer_end for offset in masked)
        visible = min(end, answer_end) - prompt_length - masked_answer
        prefix_frac = visible / answer_length if answer_length else 0.0
        snapshots.append(Snapshot(features, visible, prefix_frac, len(masked) / block_size, block_index, True))
    return snapshots
