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
    trajectory_step: int = -1


@dataclass(frozen=True)
class DenoisingTrace:
    block_starts: list[int]
    blocks: torch.Tensor  # [denoising step, batch row, block position]


def snapshot_indices(num_states, count):
    """Use the MDM-VGB Dyck spacing rule, keeping each index at most once."""
    if num_states == 0 or count == 0:
        return []
    last = num_states - 1
    if count == 1:
        return [last]
    return list(dict.fromkeys(round(i * last / (count - 1)) for i in range(count)))


def select_trajectory_states(trace, row, *, prompt_length, answer_end, mask_id, count):
    if trace is None or not count or answer_end == prompt_length:
        return []
    blocks = trace.blocks[:, row:row + 1]
    device = blocks.device
    starts = torch.tensor(trace.block_starts, device=device)[:, None]
    positions = starts + torch.arange(blocks.shape[-1], device=device)
    # SDAR marks a row inactive after its EOS block commits. All later blocks
    # are outside its trimmed answer span, even if other rows keep denoising.
    answer = (positions >= prompt_length) & (positions < answer_end)
    eligible = ((blocks[:, 0] == mask_id) & answer).any(dim=1).nonzero(as_tuple=True)[0].tolist()
    steps = [eligible[index] for index in snapshot_indices(len(eligible), count)]
    return [(trace.block_starts[step], blocks[step], step) for step in steps]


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
                      masked_snapshots, cache_factory, rng: random.Random | None = None, trajectory_states=None):
    """Extract clean boundaries and score selected denoising inputs for a single rollout.

    `tokens` includes the entire last committed block. EOS and post-cutoff positions
    contribute block context. The cumulative answer mean is over the trimmed answer.
    Pass `trajectory_states=None` to use synthetic masks with the supplied RNG.
    """
    sequence_length = tokens.shape[1]
    if (tokens.shape[0] != 1 or sequence_length % block_size
            or not 0 <= prompt_length <= prompt_length + answer_length <= sequence_length
            or prompt_length >= sequence_length):
        raise ValueError("Expected one block-aligned committed rollout with a generated block")

    positions = torch.arange(sequence_length, device=tokens.device).unsqueeze(0)
    answer_end = prompt_length + answer_length
    answer_mask = (positions >= prompt_length) & (positions < answer_end)
    first_block = prompt_length // block_size
    num_blocks = sequence_length // block_size
    draws = trajectory_states
    if draws is None:
        draws = []
        for _ in range(masked_snapshots):
            start = rng.randrange(first_block, num_blocks) * block_size
            eligible = range(max(0, prompt_length - start), block_size)
            masked = rng.sample(eligible, rng.randint(1, len(eligible)))
            block = tokens[:, start:start + block_size].clone()
            block[:, masked] = mask_id
            draws.append((start, block, -1))

    use_cache = masked_snapshots > 0 or bool(draws)
    output = backbone(tokens, attention_mask=block_causal_mask(positions, block_size),
                      position_ids=positions, past_key_values=cache_factory() if use_cache else None,
                      use_cache=use_cache, store_kv=use_cache)
    hidden = output.last_hidden_state
    prefix_sums = hidden.masked_fill(~answer_mask[..., None], 0).cumsum(dim=1, dtype=torch.float32)
    snapshots = []
    for block_index in range(first_block, num_blocks):
        last = (block_index + 1) * block_size - 1
        count = min(last + 1, answer_end) - prompt_length
        features = torch.cat((prefix_sums[0, last] / max(1, count), hidden[0, last].float()))
        prefix_frac = count / answer_length if answer_length else 1.0
        snapshots.append(Snapshot(features, count, prefix_frac, 0.0, block_index, False))

    # Crop in descending order so each state uses one block forward with only its prefix keys.
    for start, block, step in sorted(draws, key=lambda draw: draw[0], reverse=True):
        end = start + block_size
        cache = output.past_key_values
        cache.crop(start)
        masked = block == mask_id
        answer_start = max(0, prompt_length - start)
        answer_stop = min(block_size, answer_end - start)
        masked_answer = int(masked[:, answer_start:answer_stop].sum())
        mask_frac = int(masked.sum()) / block_size
        prefix_sum = prefix_sums[:, start - 1] if start else None
        prefix_count = max(0, min(start, answer_end) - prompt_length)
        active_answer = answer_mask[:, start:end]
        features = live_features(backbone, block.to(tokens), cache, active_answer, prefix_sum=prefix_sum,
                                 prefix_count=prefix_count, mask_id=mask_id)[0]
        visible = min(end, answer_end) - prompt_length - masked_answer
        prefix_frac = visible / answer_length if answer_length else 0.0
        snapshots.append(Snapshot(features, visible, prefix_frac, mask_frac, start // block_size, True, step))
    return snapshots
