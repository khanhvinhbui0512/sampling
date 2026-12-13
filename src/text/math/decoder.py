"""Reuse the text denoiser and decoder kernels with a shared row budget."""

from itertools import groupby
import random

import torch

from src.algorithms.diffusion_baselines import sample_two_temperatures
from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum
from ..llada_pilot import AnswerTask, BlockHarness
from .backbone import MathHarness
from .data import seed_for
from .grading import correct, equivalent, last_boxed

BLOCK = 32
TOKEN_TEMPERATURE = 0.8
MC_DRAWS = 8
MC_STEPS = 8
ORACLE_WALKS = 4
RATIOS = (0.25, 0.5, 0.75)
BASELINES = {
    "base": (0.8, 0.0),
    "tlc": (0.8, 1.0),
    "tlc_pos0.5": (0.8, 0.5),
    "tlc_pos2": (0.8, 2.0),
    "tlc_tok0.6": (0.6, 1.0),
    "tlc_tok1": (1.0, 1.0),
}
# One reveal per transition bounds the minimum remaining masks by the remaining NFE.
# One forward position (two tokens), one backward position, and the current state.
GUIDE = dict(B=1, K=2, L_f=1, L_b=1, temperature=TOKEN_TEMPERATURE,
             forward_selection="high_conf", backward_selection="low_conf", up_prob=0.2,
             gamma=1.0, chi=1.0, terminal_keep_best=True, terminal_force_complete=False,
             terminal_value="learned", terminal_candidate_value="learned",
             terminal_accept_without_exact=True, stop_on_eos=False, **{"lambda": 1.0})
VALUES_PER_MOVE = 1 + GUIDE["K"] * GUIDE["L_f"] + GUIDE["L_b"]


def block_schedule(counts, steps):
    """Allocate one step per active block, then apportion the remaining capacity."""
    active = sum(count > 0 for count in counts)
    if not active <= steps <= sum(counts):
        raise ValueError(f"{steps} steps cannot fill blocks with {counts} masks.")
    spare = sum(counts) - active
    previous = allocated = 0
    schedule = []
    for count in counts:
        if not count:
            schedule.append(0)
            continue
        allocated += count - 1
        upto = allocated * (steps - active) // spare if spare else 0
        schedule.append(1 + upto - previous)
        previous = upto
    return schedule


def tlc(harness, initial, steps, temperatures, examples):
    token, position = temperatures
    return sample_two_temperatures(harness, AnswerTask(initial), examples, dict(
        mode="tlc", steps=steps, token_temperature=token, position_temperature=position))


def fill(harness, state, steps, temperatures=BASELINES["base"], block_size=BLOCK, end=None):
    state = list(state)
    end = len(state) if end is None else end
    starts = list(range(0, end, block_size))
    blocks = [state[start:min(start + block_size, end)] for start in starts]
    schedule = block_schedule([block.count(harness.mask_id) for block in blocks], steps)
    before = harness.nfe
    for start, block, quota in zip(starts, blocks, schedule):
        if quota:
            view = BlockHarness(harness, state, start)
            row, = tlc(view, block, quota, temperatures, [{}])
            state[start:start + len(block)] = row["state"]
    if harness.nfe - before != steps or harness.mask_id in state[:end]:
        raise RuntimeError("TLC completion and denoiser ledger disagree.")
    return state


@torch.inference_mode()
def mc_value(harness, state, reference, steps, seed):
    """Estimate V_MC with K independent, full-answer TLC continuations from this state."""
    steps = min(steps, state.count(harness.mask_id))
    if not steps:
        passed = int(correct(harness.decode_state(state), reference))
        return passed * MC_DRAWS
    devices = [harness.device] if torch.device(harness.device).type == "cuda" else []
    before = harness.nfe
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        passes = 0
        for _ in range(MC_DRAWS):
            row, = tlc(harness, state, steps, BASELINES["base"], [{}])
            passes += correct(row["output"], reference)
    if harness.nfe - before != MC_DRAWS * steps:
        raise RuntimeError("Monte Carlo denoiser ledger disagrees with the completion count.")
    return passes


class Oracle:
    def __init__(self, harness, steps, seed):
        self.harness = harness
        self.steps = steps
        self.seed = seed
        self.cache = {}
        self.requests = 0

    def values(self, examples, states, harness):
        values = []
        for example, state in zip(examples, states):
            self.requests += 1
            key = tuple(state)
            if key not in self.cache:
                hits = mc_value(self.harness, state, example["answer"], self.steps, seed_for(self.seed, state))
                self.cache[key] = hits / MC_DRAWS
            values.append(self.cache[key])
        return values


def partial_answer(harness, state):
    eos = harness.tokenizer.eos_token_id
    if eos in state:
        state = state[:state.index(eos)]
    # The marker prevents splicing a box or an expression across a mask gap.
    text = "".join("\x00" if masked else harness.decode_state(list(tokens))
                   for masked, tokens in groupby(state, key=lambda token: token == harness.mask_id))
    answer = last_boxed(text)
    return answer if answer and "\x00" not in answer else None


def walk_diagnostics(harness, states, reference):
    remasks = []
    for step, (before, after) in enumerate(zip(states, states[1:])):
        positions = [pos for pos, (old, new) in enumerate(zip(before, after))
                     if old != harness.mask_id and new == harness.mask_id]
        if positions:
            remasks.append(dict(step=step + 1, positions=positions))
    flips = overwritten = 0
    previous_state = None
    previous_correct = False
    for state in states:
        if state == previous_state:
            continue
        answer = partial_answer(harness, state)
        passed = equivalent(reference, answer)
        if previous_correct and not passed:
            flips += 1
            overwritten += answer is not None
        previous_state, previous_correct = state, passed
    return dict(remasks=remasks, backtracks=len(remasks), right_then_wrong_flips=flips,
                correct_to_different_box=overwritten)


def guided(harness, initial, example, arm, search_cap, verifier, seed, mc_steps, oracle_walks, block_size):
    """Use the same draft and proposals for an oracle walk and its short learned control."""
    budget = harness.budget
    short = arm in ("vgb_oracle", "vgb_short")
    steps = min(search_cap, oracle_walks) if short else search_cap
    oracle = None
    if arm == "vgb_oracle":
        mc = MathHarness(harness.model, harness.tokenizer, harness.prompt, harness.mask_id,
                         steps * VALUES_PER_MOVE * MC_DRAWS * mc_steps)
        oracle = Oracle(mc, mc_steps, seed)
        verifier = oracle
    if verifier is None:
        raise ValueError(f"{arm} requires a value model.")
    draft_nfe = ((budget - search_cap) // 2 // block_size) * block_size
    draft = fill(harness, initial, draft_nfe, block_size=block_size, end=draft_nfe)
    sampler = sample_vgb_momentum if arm == "vgb_momentum" else sample_vgb
    harness.reuse_features = oracle is None
    try:
        row, = sampler(harness, AnswerTask(draft), [example], verifier, dict(GUIDE, max_steps=steps))
    finally:
        harness.reuse_features = False
        harness.recent.clear()
    walk = row["stats"]
    walk_nfe = harness.nfe - draft_nfe
    if walk_nfe != walk["nfe"] or walk_nfe != steps:
        raise RuntimeError("VGB proposal ledger differs from the walk schedule.")
    tail_nfe = budget - harness.nfe
    state = fill(harness, row["state"], tail_nfe, block_size=block_size)
    diagnostic = walk_diagnostics(harness, row["trajectory"] + [row["state"], state], example["answer"])
    if diagnostic["backtracks"] != walk["backward"]:
        raise RuntimeError("VGB trajectory and backward-move count disagree.")
    oracle_nfe = oracle.harness.nfe if oracle else 0
    return state, dict(search_nfe=walk_nfe + oracle_nfe, completion_nfe=draft_nfe + tail_nfe,
                       draft_nfe=draft_nfe, tail_nfe=tail_nfe, walk_nfe=walk_nfe,
                       oracle_nfe=oracle_nfe, oracle_value_requests=oracle.requests if oracle else 0,
                       move_accept_rate=(walk["forward"] + walk["backward"]) / walk_nfe,
                       **diagnostic, walk_stats=walk)


@torch.inference_mode()
def decode(harness, example, arm, length, seed, search_cap=0, verifier=None, mc_steps=MC_STEPS,
           oracle_walks=ORACLE_WALKS, bon_n=4, block_size=BLOCK):
    random.seed(seed)
    torch.manual_seed(seed)
    initial = [harness.mask_id] * length
    costs = dict(search_nfe=0, completion_nfe=harness.budget, draft_nfe=0, tail_nfe=harness.budget,
                 walk_nfe=0, oracle_nfe=0, oracle_value_requests=0, remasks=[], backtracks=0,
                 move_accept_rate=None, right_then_wrong_flips=0, correct_to_different_box=0)
    if arm in BASELINES:
        state = fill(harness, initial, harness.budget, BASELINES[arm], block_size)
    elif arm == "bon":
        if verifier is None:
            raise ValueError("BoN requires a value model.")
        steps, remainder = divmod(harness.budget, bon_n)
        candidates = []
        for i in range(bon_n):
            torch.manual_seed(seed_for(seed, "bon", i))
            candidates.append(fill(harness, initial, steps + (i < remainder), block_size=block_size))
        scores = verifier.values([example] * bon_n, candidates, harness)
        winner = max(range(bon_n), key=scores.__getitem__)
        state = candidates[winner]
        costs.update(bon_candidates=bon_n, bon_winner=winner, bon_scores=scores)
    else:
        state, costs = guided(harness, initial, example, arm, search_cap, verifier, seed,
                              mc_steps, oracle_walks, block_size)
    model_nfe = harness.nfe + costs["oracle_nfe"]
    if (harness.nfe != harness.budget or model_nfe != costs["search_nfe"] + costs["completion_nfe"]
            or harness.mask_id in state):
        raise RuntimeError("Denoiser, oracle and completion ledgers disagree.")
    return state, dict(model_nfe=model_nfe, **costs)
