"""ReMDM and TLC/TCT samplers for QM9 and text generation.

ReMDM: https://arxiv.org/abs/2503.00307, Eqs. (6)-(7), Algorithms 1-2.
Two Temperatures: https://arxiv.org/abs/2604.09921, Algorithms 2 and 4.
These are proposal samplers: neither calls a learned reward verifier.
"""

import math

import torch

from .algorithm_utils import initial_states_and_prompts, sampler_outputs


def _draw(probs):
    """Sample in float64, avoiding low-precision categorical noise."""
    probs = probs.double()
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(probs.shape[:-1])


def _clean_probs(logits, mask_id, temperature=1.0):
    scores = logits.double().clone()
    scores[..., mask_id] = -math.inf
    if temperature == 0:
        return torch.nn.functional.one_hot(scores.argmax(-1), scores.shape[-1]).double()
    return torch.softmax(scores / temperature, dim=-1)


def remdm_sigma(alpha_t, alpha_s, eta, schedule="rescale"):
    """Paper Eq. (7) and the rescale/cap schedules; alpha decreases with noise."""
    if not 0 <= alpha_t <= alpha_s <= 1:
        raise ValueError("Expected 0 <= alpha_t <= alpha_s <= 1")
    if not 0 <= eta <= 1 or schedule not in {"rescale", "cap"}:
        raise ValueError("ReMDM needs eta in [0, 1] and schedule rescale or cap")
    bound = min(1.0, (1.0 - alpha_s) / alpha_t) if alpha_t > 0 else 1.0
    return eta * bound if schedule == "rescale" else min(eta, bound)


def remdm_posterior(clean_probs, state, mask_id, alpha_t, alpha_s, sigma):
    """Normalized ReMDM posterior, with SUBS carry-over on revealed tokens."""
    if not 0 <= alpha_t < 1 or not alpha_t <= alpha_s <= 1:
        raise ValueError("Expected 0 <= alpha_t < 1 and alpha_t <= alpha_s <= 1")
    probs = clean_probs.double()
    sigma = torch.as_tensor(sigma, dtype=probs.dtype, device=probs.device)
    masked = state.eq(mask_id)
    decode = (alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t)
    posterior = probs * decode[..., None]
    posterior[..., mask_id] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
    carry = torch.nn.functional.one_hot(state, probs.shape[-1]).double()
    carry = carry * (1 - sigma)[..., None]
    carry[..., mask_id] = sigma
    posterior = torch.where(masked[..., None], posterior, carry).clamp_min(0)
    return posterior / posterior.sum(dim=-1, keepdim=True)


def tlc_positions(confidence, masked, count, position_temperature):
    """Sample positions with weights confidence**(1/T_pos), without replacement."""
    if position_temperature == 0:
        scores = confidence.double()
    else:
        scores = confidence.double().clamp_min(torch.finfo(torch.float64).tiny).log()
        scores = scores / position_temperature
        uniform = torch.rand_like(scores).clamp_min(torch.finfo(torch.float64).tiny)
        scores = scores - (-uniform.log()).log()
    order = scores.masked_fill(~masked, -math.inf).argsort(dim=-1, descending=True)
    selected = torch.arange(masked.shape[1], device=masked.device)[None, :] < count[:, None]
    result = torch.zeros_like(masked)
    result.scatter_(1, order, selected)
    return result & masked


def tct_positions(confidence, masked, threshold, position_temperature):
    """Paper Eq. (8) / Algorithm 4, with the authors' per-row argmax fallback."""
    if position_temperature == 0:
        selected = confidence > threshold
    else:
        probability = torch.sigmoid((confidence.double() - threshold) / position_temperature)
        selected = torch.rand_like(probability) < probability
    selected &= masked
    fallback = masked.any(-1) & ~selected.any(-1)
    rows = fallback.nonzero(as_tuple=True)[0]
    best = confidence.masked_fill(~masked, -math.inf).argmax(-1)
    selected[rows, best[rows]] = True
    return selected


def _initial(harness, task, examples, config):
    states, prompts = initial_states_and_prompts(task, harness, examples, config)
    state = torch.tensor(states, dtype=torch.long, device=harness.device)
    stats = [
        {"nfe": 0, "forward": 0, "backward": 0, "steps": 0, "forced": 0,
         "unmasked_tokens": 0, "remasked_tokens": 0, "budget_exhausted": False}
        for _ in examples
    ]
    return state, prompts, stats


def _outputs(harness, state, stats):
    outputs = sampler_outputs(harness, state.cpu().tolist(), stats)
    for item in outputs:
        if harness.mask_id in item["state"]:
            # Cleaning an unfinished SMILES could otherwise turn it into a valid fragment.
            item["output"] = ""
            item["stats"]["budget_exhausted"] = True
    return outputs


def _denoise(harness, state, prompts, time=None):
    if getattr(harness, "prompted_denoising", False):
        return harness.denoise_logits(state, time=time, prompts=prompts)
    return harness.denoise_logits(state, time=time) if time is not None else harness.denoise_logits(state)


@torch.no_grad()
def sample_temperature(harness, task, examples, config):
    """Temper the MDLM clean-token distribution; retain the native mask schedule."""
    if not examples:
        return []
    _, prompts = initial_states_and_prompts(task, harness, examples, config)
    length = max(task.default_length(example) for example in examples)
    return harness.generate_batch_with_stats(
        prompts, max_new_tokens=length, steps=config["steps"],
        temperature=config["temperature"],
    )


@torch.no_grad()
def sample_remdm(harness, task, examples, config):
    if not examples:
        return []
    state, prompts, stats = _initial(harness, task, examples, config)
    original = state.clone()
    editable = original.eq(harness.mask_id)
    active = editable.any(-1).nonzero(as_tuple=True)[0]
    stored_confidence = torch.full_like(state, math.inf, dtype=torch.float64)
    steps = config["steps"]
    for step in range(steps):
        if not len(active):
            break
        t, s = 1 - step / steps, 1 - (step + 1) / steps
        old = state[active]
        logits = _denoise(harness, old, [prompts[i] for i in active.tolist()], time=t)
        clean = _clean_probs(logits, harness.mask_id, config["temperature"])
        sigma = remdm_sigma(1 - t, 1 - s, config["eta"], config["schedule"])
        if t > config["switch_time"]:
            sigma = 0.0
        if config["confidence"]:
            weights = torch.exp(-stored_confidence[active]).masked_fill(~editable[active], 0)
            sigma = sigma * weights / weights.sum(-1, keepdim=True).clamp_min(1e-300)
        posterior = remdm_posterior(clean, old, harness.mask_id, 1 - t, 1 - s, sigma)
        new = _draw(posterior)
        new = torch.where(editable[active], new, original[active])
        revealed = old.eq(harness.mask_id) & new.ne(harness.mask_id)
        remasked = old.ne(harness.mask_id) & new.eq(harness.mask_id)
        if config["confidence"]:
            confidence = stored_confidence[active].clone()
            token_probs = clean.gather(-1, new[..., None]).squeeze(-1)
            confidence[revealed] = token_probs[revealed]
            confidence[remasked] = math.inf
            stored_confidence[active] = confidence
        state[active] = new
        reveals, remasks = revealed.sum(-1).tolist(), remasked.sum(-1).tolist()
        for local, idx in enumerate(active.tolist()):
            stats[idx]["nfe"] += 1
            stats[idx]["forward"] += 1
            stats[idx]["steps"] += 1
            stats[idx]["unmasked_tokens"] += reveals[local]
            stats[idx]["remasked_tokens"] += remasks[local]
    return _outputs(harness, state, stats)


@torch.no_grad()
def sample_remdm_loop(harness, task, examples, config):
    """LLaDA MaskGiT adaptation from ReMDM Appendix D.4.

    The published 32-token protocol first commits 28 tokens, then performs 32
    remask/reveal iterations, then fills the four remaining masks. Countdown
    remasks one token per loop step; TruthfulQA remasks four.
    """
    if not examples:
        return []
    state, prompts, stats = _initial(harness, task, examples, config)
    if state.shape[1] != 32:
        raise ValueError("paper ReMDM-loop requires a 32-token generation length")
    initial_tokens = int(config.get("initial_tokens", 28))
    loop_steps = int(config.get("loop_steps", 32))
    remask_count = int(config.get("remask_count", 1))
    temperature = float(config.get("temperature", 1.0))
    if not 0 < initial_tokens < 32 or loop_steps < 0 or not 0 < remask_count <= 32 - initial_tokens:
        raise ValueError("invalid ReMDM-loop counts")

    def predict():
        logits = _denoise(harness, state, prompts)
        clean = _clean_probs(logits, harness.mask_id, temperature)
        tokens = _draw(clean)
        confidence = _clean_probs(logits, harness.mask_id, 1.0).gather(
            -1, tokens[..., None]
        ).squeeze(-1)
        for item in stats:
            item["nfe"] += 1
            item["forward"] += 1
            item["steps"] += 1
        return tokens, confidence, logits

    for _ in range(initial_tokens):
        tokens, confidence, _ = predict()
        masked = state.eq(harness.mask_id)
        position = confidence.masked_fill(~masked, -math.inf).argmax(-1)
        chosen = tokens.gather(1, position[:, None])
        state.scatter_(1, position[:, None], chosen)
        for item in stats:
            item["unmasked_tokens"] += 1

    for _ in range(loop_steps):
        tokens, confidence, logits = predict()
        masked = state.eq(harness.mask_id)
        current_confidence = _clean_probs(logits, harness.mask_id, 1.0).gather(
            -1, state[..., None]
        ).squeeze(-1)
        to_remask = current_confidence.masked_fill(masked, math.inf).topk(
            remask_count, dim=-1, largest=False
        ).indices
        to_reveal = confidence.masked_fill(~masked, -math.inf).topk(
            remask_count, dim=-1
        ).indices
        chosen = tokens.gather(1, to_reveal)
        state.scatter_(1, to_remask, harness.mask_id)
        state.scatter_(1, to_reveal, chosen)
        for item in stats:
            item["remasked_tokens"] += remask_count
            item["unmasked_tokens"] += remask_count

    for _ in range(32 - initial_tokens):
        tokens, confidence, _ = predict()
        masked = state.eq(harness.mask_id)
        position = confidence.masked_fill(~masked, -math.inf).argmax(-1)
        state.scatter_(1, position[:, None], tokens.gather(1, position[:, None]))
        for item in stats:
            item["unmasked_tokens"] += 1
    return _outputs(harness, state, stats)


@torch.no_grad()
def sample_two_temperatures(harness, task, examples, config):
    if not examples:
        return []
    state, prompts, stats = _initial(harness, task, examples, config)
    initial_masks = state.eq(harness.mask_id).sum(-1)
    steps = config["steps"]
    for step in range(steps):
        masked = state.eq(harness.mask_id)
        active_mask = masked.any(-1)
        if config["mode"] == "tlc":
            # Distribute remainders too, so steps not dividing L still finish within budget.
            quota = initial_masks // steps + (step < initial_masks % steps).long()
            active_mask &= quota > 0
        active = active_mask.nonzero(as_tuple=True)[0]
        if not len(active):
            if not masked.any():
                break
            continue
        old = state[active]
        logits = _denoise(harness, old, [prompts[i] for i in active.tolist()])
        base_probs = _clean_probs(logits, harness.mask_id)
        tokens = _draw(_clean_probs(logits, harness.mask_id, config["token_temperature"]))
        confidence = base_probs.gather(-1, tokens[..., None]).squeeze(-1)
        if config["mode"] == "tlc":
            selected = tlc_positions(confidence, masked[active], quota[active], config["position_temperature"])
        else:
            selected = tct_positions(confidence, masked[active], config["threshold"], config["position_temperature"])
        state[active] = torch.where(selected, tokens, old)
        counts = selected.sum(-1).tolist()
        for local, idx in enumerate(active.tolist()):
            stats[idx]["nfe"] += 1
            stats[idx]["forward"] += 1
            stats[idx]["steps"] += 1
            stats[idx]["unmasked_tokens"] += counts[local]
    return _outputs(harness, state, stats)
