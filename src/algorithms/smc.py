"""Verifier-guided SMC over the QM9 MDLM transition kernel.

The base proposal is unchanged; incremental weights are G(new)/G(old).
ESS triggers resampling within populations of identical task contexts.
Terminal particles can be returned together or drawn by weight, one per population.
Shared population work is charged before its first output, so a completed
output-prefix comparison cannot receive particles before paying for them.
"""

import torch

from .algorithm_utils import initial_states_and_prompts
from .diffusion_baselines import _clean_probs, _draw


def resampling_indices(log_weights, scheme):
    probabilities = torch.softmax(log_weights.double(), dim=0)
    count = len(probabilities)
    if scheme == "multinomial":
        return torch.multinomial(probabilities, count, replacement=True)
    if scheme != "systematic":
        raise ValueError("SMC resampling must be systematic or multinomial")
    positions = (
        torch.arange(count, device=probabilities.device, dtype=torch.float64)
        + torch.rand((), device=probabilities.device, dtype=torch.float64)
    ) / count
    cumulative = probabilities.cumsum(0)
    cumulative[-1] = 1.0
    return torch.searchsorted(cumulative.contiguous(), positions).clamp_max(count - 1)


def _populations(task, harness, examples, config):
    context_key = getattr(task, "smc_context_key", None)
    if not callable(context_key):
        raise ValueError("SMC needs task.smc_context_key to declare identical reward contexts")
    states, prompts = initial_states_and_prompts(task, harness, examples)
    size = config["num_particles"]
    if config.get("output_mode") == "weighted_one":
        return states, [[index] * size for index in range(len(examples))]
    grouped = {}
    for index, (example, state, prompt) in enumerate(zip(examples, states, prompts)):
        key = (context_key(example, harness), prompt, tuple(state))
        grouped.setdefault(key, []).append(index)
    populations = []
    for indices in grouped.values():
        populations.extend(indices[start : start + size] for start in range(0, len(indices), size))
    return states, populations


def _potentials(harness, task, verifier, examples, state, indices, floor, terminal):
    """Use exact completed-state rewards and learned values for partial states."""
    values = torch.ones(len(indices), device=state.device, dtype=torch.float64)
    partial, owners, partial_states = [], [], []
    exact = []
    for local, (index, tokens) in enumerate(zip(indices, state[indices].cpu().tolist())):
        if harness.mask_id in tokens:
            if terminal:
                values[local] = floor  # An unfinished state is never a scored SMILES fragment.
            else:
                partial.append(local)
                owners.append(examples[index])
                partial_states.append(tokens)
        else:
            if hasattr(task, "reward_state"):
                value = task.reward_state(examples[index], tokens, harness)
            else:
                value = task.reward(examples[index], harness.decode_state(tokens))
            values[local] = float(value)
            exact.append(local)
    if partial:
        predictions = verifier.values(owners, partial_states, harness)
        if len(predictions) != len(partial):
            raise ValueError("Verifier returned the wrong number of SMC values")
        values[partial] = torch.as_tensor(predictions, device=state.device, dtype=torch.float64)
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("SMC potentials must be finite and nonnegative")
    return values.clamp_min(floor), partial, exact


def _sample_batch(harness, task, verifier, examples, initial, populations, config, group_ids):
    from ..qm9.harness import absorbing_posterior, loglinear_sigma

    indices = [index for population in populations for index in population]
    owners = [examples[index] for index in indices]
    state = torch.tensor(
        [initial[index] for index in indices], device=harness.device, dtype=torch.long
    )
    fixed = state.clone()
    editable = fixed.eq(harness.mask_id)
    log_weights = torch.zeros(len(state), device=state.device, dtype=torch.float64)
    ancestry = torch.arange(len(state), device=state.device)
    slices, totals, traces = [], [], []
    start = 0
    for population in populations:
        slices.append(slice(start, start + len(population)))
        totals.append(
            {
                "nfe": 0,
                "verifier_nfe": 0,
                "scorer_evaluations": 0,
                "smc_resampling_events": 0,
                "steps": 0,
            }
        )
        traces.append([])
        start += len(population)

    def evaluate(selected, terminal=False):
        result, partial, exact = _potentials(
            harness,
            task,
            verifier,
            owners,
            state,
            selected,
            config["value_floor"],
            terminal,
        )
        # Count actual evaluated rows, including values later discarded by resampling.
        partial_indices = {selected[index] for index in partial}
        exact_indices = {selected[index] for index in exact}
        for block, total in zip(slices, totals):
            total["verifier_nfe"] += sum(
                index in partial_indices for index in range(block.start, block.stop)
            )
            total["scorer_evaluations"] += sum(
                index in exact_indices for index in range(block.start, block.stop)
            )
        return result

    previous = evaluate(list(range(len(state))))
    finished = [not state[block].eq(harness.mask_id).any() for block in slices]
    timesteps = torch.linspace(1, 1e-5, config["steps"] + 1, device=state.device)
    dt = (1 - 1e-5) / config["steps"]
    for step, time in enumerate(timesteps[:-1]):
        active = state.eq(harness.mask_id).any(-1).nonzero(as_tuple=True)[0]
        if not len(active):
            break
        old = state[active]
        logits = harness.denoise_logits(old, time=float(time))
        clean = _clean_probs(logits, harness.mask_id, config["temperature"])
        # This is the same absorbing transition as sample_mdlm. No model-logit
        # cache is shared across resampled particles; all model rows are billed.
        move_t = (1 - torch.exp(-loglinear_sigma(time))).expand(len(old), 1, 1)
        move_s = (1 - torch.exp(-loglinear_sigma(time - dt))).expand(len(old), 1, 1)
        posterior = absorbing_posterior(clean, old, harness.mask_id, move_t, move_s)
        state[active] = torch.where(editable[active], _draw(posterior), fixed[active])
        active_list = active.tolist()
        active_set = set(active_list)
        for block, total in zip(slices, totals):
            charged = sum(index in active_set for index in range(block.start, block.stop))
            total["nfe"] += charged
            total["steps"] += int(charged > 0)
        new = evaluate(active_list, terminal=step == config["steps"] - 1)
        log_weights[active] += new.log() - previous[active].log()
        previous[active] = new
        for group, block in enumerate(slices):
            if finished[group]:
                continue
            weights = torch.softmax(log_weights[block], dim=0)
            ess = float(weights.square().sum().reciprocal())
            traces[group].append(ess)
            complete = not state[block].eq(harness.mask_id).any()
            finished[group] = complete
            if complete and not config["terminal_resample"]:
                continue
            trigger = ess < config["ess_threshold"] * len(weights)
            final = config["terminal_resample"] and (complete or step == config["steps"] - 1)
            if trigger or final:
                selected = (
                    resampling_indices(log_weights[block], config["resampling"]) + block.start
                )
                state[block] = state[selected].clone()
                previous[block] = previous[selected].clone()
                ancestry[block] = ancestry[selected].clone()
                log_weights[block] = 0
                totals[group]["smc_resampling_events"] += 1
    outputs = []
    final_states = state.cpu().tolist()
    final_ancestry = ancestry.cpu().tolist()
    for group, (population, block, total) in enumerate(zip(populations, slices, totals)):
        offsets = range(len(population))
        output_law = "unweighted terminal population; no exact target-law claim"
        if config.get("output_mode") == "weighted_one":
            weights = torch.softmax(log_weights[block], dim=0)
            offsets = [torch.multinomial(weights, 1).item()]
            output_law = "one draw proportional to final particle weights"
        for emitted, offset in enumerate(offsets):
            original_index = population[offset]
            index = block.start + offset
            tokens = final_states[index]
            unfinished = harness.mask_id in tokens
            stats = {
                "nfe": total["nfe"] if emitted == 0 else 0,
                "verifier_nfe": total["verifier_nfe"] if emitted == 0 else 0,
                "scorer_evaluations": total["scorer_evaluations"] if emitted == 0 else 0,
                "forward": total["nfe"] if emitted == 0 else 0,
                "backward": 0,
                "forced": 0,
                "steps": total["steps"],
                "budget_exhausted": unfinished,
                "smc_group": group_ids[group],
                "smc_particles": len(population),
                "smc_ancestor": final_ancestry[index] - block.start,
                "smc_resampling_events": total["smc_resampling_events"] if emitted == 0 else 0,
                "smc_log_weight": float(log_weights[index]),
                "smc_cost_scope": "shared population work charged before first output",
                "smc_output_law": output_law,
            }
            if emitted == 0:
                stats["smc_ess_trace"] = traces[group]
            outputs.append(
                (
                    original_index,
                    {
                        "output": "" if unfinished else harness.decode_state(tokens),
                        "state": tokens,
                        "stats": stats,
                    },
                )
            )
    return outputs


@torch.no_grad()
def sample_smc(harness, task, examples, verifier, config):
    if not examples:
        return []
    if verifier is None:
        raise ValueError("SMC requires a learned verifier")
    initial, populations = _populations(task, harness, examples, config)
    by_length = {}
    for group_index, population in enumerate(populations):
        by_length.setdefault(len(initial[population[0]]), []).append((group_index, population))
    result = [None] * len(examples)
    groups_per_batch = max(1, config["batch_size"] // config["num_particles"])
    for groups in by_length.values():
        for start in range(0, len(groups), groups_per_batch):
            batch = groups[start : start + groups_per_batch]
            for index, sample in _sample_batch(
                harness,
                task,
                verifier,
                examples,
                initial,
                [group for _, group in batch],
                config,
                [index for index, _ in batch],
            ):
                result[index] = sample
    return result
