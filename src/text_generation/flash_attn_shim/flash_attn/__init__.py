"""FlashAttention imports used by the SDAR inference path."""

import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False):
    """Run SDPA over FlashAttention-layout tensors (batch, length, heads, dim)."""
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    mask = None
    if causal and q.size(-2) != k.size(-2):
        # FlashAttention aligns unequal-length causal sequences at the end.
        queries = torch.arange(q.size(-2), device=q.device) + k.size(-2) - q.size(-2)
        keys = torch.arange(k.size(-2), device=q.device)
        mask = queries[:, None] >= keys
    result = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=causal and mask is None,
        scale=softmax_scale, enable_gqa=q.size(1) != k.size(1),
    )
    return result.transpose(1, 2).contiguous()


def flash_attn_varlen_func(*args, **kwargs):
    raise NotImplementedError("The AIME screen shim supports only dense, unpadded attention")
