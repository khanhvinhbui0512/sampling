"""GPU-node checks for the AIME shim and the SDAR adapter's token parity."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from huggingface_hub import HfApi
import torch

from src.text_generation.aime_screen import MODELS, load_adapter
from src.text_generation.flash_attn_shim.flash_attn import flash_attn_func
from src.text_generation.flash_attn_shim.flash_attn.ops.triton.layer_norm import rms_norm_fn


def eager_attention(q, k, v, *, scale, causal):
    q, k, v = (tensor.transpose(1, 2).float() for tensor in (q, k, v))
    groups = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    scores = (q @ k.transpose(-2, -1)) * scale
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device)
        scores = scores.masked_fill(~mask.tril(diagonal=k.size(-2) - q.size(-2)), -torch.inf)
    return (scores.softmax(dim=-1) @ v).transpose(1, 2)


def check_kernels():
    try:
        from flash_attn import flash_attn_func as real_attention
        from flash_attn.ops.triton.layer_norm import rms_norm_fn as real_rms
    except (ImportError, OSError, RuntimeError) as error:
        print(f"Real FlashAttention import unavailable: {error}")
        real_attention = real_rms = None

    q = torch.randn(2, 32, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 96, 2, 128, device=q.device, dtype=q.dtype)
    v = torch.randn_like(k)
    scale = 0.11
    for causal in (False, True):
        expected = eager_attention(q, k, v, scale=scale, causal=causal)
        shim = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal).float()
        torch.testing.assert_close(shim, expected, atol=0.012, rtol=0.02)
        if real_attention is not None:
            real = real_attention(q, k, v, softmax_scale=scale, causal=causal).float()
            torch.testing.assert_close(shim, real, atol=0.012, rtol=0.02)

    hidden = torch.randn(2, 32, 512, device=q.device, dtype=q.dtype)
    weight = torch.rand(512, device=q.device, dtype=q.dtype)
    values = hidden.float()
    expected = values / (values.square().sum(-1, keepdim=True) / 512 + 1e-6).sqrt()
    expected = (expected * weight.float()).to(hidden.dtype)
    shim = rms_norm_fn(hidden, weight, bias=None, eps=1e-6)
    torch.testing.assert_close(shim, expected, atol=0.016, rtol=0.01)
    if real_rms is not None:
        real = real_rms(hidden, weight=weight, bias=None, eps=1e-6)
        torch.testing.assert_close(shim, real, atol=0.016, rtol=0.01)
    print("Attention and RMSNorm comparisons passed")


def check_sdar(revision, seed):
    path = Path(__file__).resolve().parents[1] / "tests" / "vendor" / "sdar_generate_ref.py"
    spec = spec_from_file_location("sdar_generate_ref", path)
    reference = module_from_spec(spec)
    spec.loader.exec_module(reference)

    settings = MODELS["sdar8b"]
    revision = revision or HfApi().model_info(settings.hub, revision="main").sha
    adapter = load_adapter("sdar8b", settings, revision)
    question = (
        "A school is buying notebooks for three classes. The first class has twenty students, "
        "the second class has seventeen students, and the third class has thirteen students. "
        "The school wants to give two identical notebooks to each student and to keep five "
        "additional notebooks in the office. The store sells notebooks only in identical sealed "
        "packs. Every pack contains exactly eight notebooks and costs twelve dollars, including "
        "tax. There are no discounts or delivery charges. The school can keep any extra notebooks. "
        "The school has already spent six dollars on a reusable carrier. What is the smallest "
        "total amount in dollars the school will have spent after buying enough notebooks?"
    )
    prompt_ids = adapter.encode_prompt(question)
    max_new_tokens = 128
    generated, = adapter.generate(question, seed=seed, max_new_tokens=max_new_tokens)
    torch.manual_seed(seed)
    output = reference.block_diffusion_generate(
        adapter.model, {"input_ids": prompt_ids}, mask_id=adapter.mask_id,
        gen_length=max_new_tokens, block_length=settings.block_length,
        denoising_steps=settings.steps, temperature=settings.temperature,
        top_k=settings.top_k, top_p=settings.top_p,
        remasking_strategy="low_confidence_dynamic", confidence_threshold=settings.threshold,
        stopping_criteria_idx=sorted(adapter.stop_ids),
    )
    expected = output[0, prompt_ids.shape[1]:prompt_ids.shape[1] + max_new_tokens].tolist()
    for i, token in enumerate(expected):
        if token in adapter.stop_ids:
            expected = expected[:i + 1]
            break

    observed = list(generated.token_ids)
    if generated.stop_token_id is not None:
        observed.append(generated.stop_token_id)
    assert observed == expected, f"Token mismatch for {settings.hub}@{revision} ({adapter.backend})"
    print(f"{settings.hub}@{revision} matched upstream on {len(expected)} tokens ({adapter.backend})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="SDAR checkpoint commit SHA (default: resolve main)")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run the shim check on a CUDA GPU node")
    torch.manual_seed(args.seed)
    check_kernels()
    check_sdar(args.revision, args.seed)


if __name__ == "__main__":
    main()
