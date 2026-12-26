"""RMSNorm used by the SDAR inference path."""

import torch


def rms_norm_fn(x, weight, bias=None, eps=1e-6):
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    result = normalized * weight.float()
    if bias is not None:
        result = result + bias.float()
    return result.to(x.dtype)
