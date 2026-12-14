"""LLaDA forward sharing and answer-state features."""

from statistics import median
from time import perf_counter

import torch

from ..llada_pilot import LLaDA
from .compute import RewardCost, clock, synchronize


def pool_answer(hidden, states, mask_id, eos_id):
    """Mean-pool visible answer tokens before EOS, falling back to all answer positions."""
    visible = states.ne(mask_id) & states.eq(eos_id).cumsum(dim=1).eq(0)
    visible = visible | ~visible.any(dim=1, keepdim=True)
    selected = hidden.float().masked_fill(~visible[..., None], 0)
    return (selected.sum(dim=1) / visible.sum(dim=1, keepdim=True)).half()


class MathHarness(LLaDA):
    def __init__(self, *args):
        super().__init__(*args)
        self.snapshots = {}
        self.capture_masks = set()
        self.reuse_features = False
        self.recent = {}
        self.reward_cost = RewardCost()
        self.denoiser_events = []
        self.cpu_denoiser_seconds = 0.0
        self.walk_start = None
        self.walk_masks = None

    def decode_state(self, state):
        # Preserve stop markers for grading and for the raw completion log.
        eos = self.tokenizer.eos_token_id
        eos_text = getattr(self.tokenizer, "eos_token", None)
        if eos in state and eos_text and eos_text not in ("<|eot_id|>", "<|endoftext|>"):
            before = self.tokenizer.decode(state[:state.index(eos)], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
            return before + "<|endoftext|>"
        return self.tokenizer.decode(state, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def record_values(self, states, scores, extra=0, reused=0, seconds=0.0):
        move = None if self.walk_start is None else self.nfe - self.walk_start
        children = move is not None and all(state.count(self.mask_id) == self.walk_masks - 1 for state in states)
        self.reward_cost.record(scores, extra, reused, seconds, move, children)

    def denoiser_seconds(self):
        if not self.denoiser_events:
            return self.cpu_denoiser_seconds
        synchronize(self.device)
        return sum(start.elapsed_time(end) for start, end in self.denoiser_events) / 1000

    def forward(self, states, features=False):
        context = self.prompt.expand(len(states), -1)
        ids = torch.cat((context, states), dim=1)
        if features:
            return self.model(ids, output_hidden_states=True)
        return self.model(ids)

    def pool(self, output, states):
        hidden = output.hidden_states[-1][:, self.prompt.shape[1]:]
        return pool_answer(hidden, states, self.mask_id, self.tokenizer.eos_token_id)

    def extract(self, states):
        inputs = torch.tensor(states, device=self.device)
        return self.pool(self.forward(inputs, features=True), inputs)

    def denoise_logits(self, states, time=None):
        if self.nfe + len(states) > self.budget:
            raise RuntimeError("Denoiser NFE budget exceeded.")
        self.nfe += len(states)
        keys = states.tolist() if self.capture_masks or self.reuse_features or self.walk_start is not None else []
        if self.walk_start is not None:
            self.walk_masks = keys[0].count(self.mask_id)
        for state in keys:
            count = state.count(self.mask_id)
            if count in self.capture_masks:
                self.snapshots[count] = state
                self.capture_masks.remove(count)
        if self.device.type == "cuda":
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
            output = self.forward(states, features=self.reuse_features)
            end.record(stream)
            self.denoiser_events.append((start, end))
        else:
            start = perf_counter()
            output = self.forward(states, features=self.reuse_features)
            self.cpu_denoiser_seconds += perf_counter() - start
        if self.reuse_features:
            self.reward_cost.shared_rows += len(states)
            # Views retain only the final hidden tensor, for the current call's states.
            hidden = output.hidden_states[-1][:, self.prompt.shape[1]:]
            self.recent = {tuple(state): hidden[i] for i, state in enumerate(keys)}
        logits = output.logits[:, self.prompt.shape[1]:]
        logits[..., self.mask_id] = -torch.inf
        logits[..., len(self.tokenizer):] = -torch.inf
        return logits


@torch.inference_mode()
def benchmark(harnesses, length, pairs=6):
    """Measure single-row backbone cost and the marginal cost of exposing hidden states."""
    plain, differences = [], []
    for harness in harnesses:
        state = torch.full((1, length), harness.mask_id, device=harness.device)
        harness.budget = 1
        for pair in range(-1, pairs):
            elapsed = {}
            order = (False, True) if pair % 2 == 0 else (True, False)
            for features in order:
                harness.nfe = 0
                harness.reuse_features = features
                harness.recent.clear()
                start = clock(harness.device)
                harness.denoise_logits(state)
                elapsed[features] = clock(harness.device) - start
            if pair >= 0:
                plain.append(elapsed[False])
                differences.append(elapsed[True] - elapsed[False])
    return dict(seconds_per_nfe=median(plain), shared_seconds_per_row=max(0, median(differences)),
                paired_measurements=len(plain))
