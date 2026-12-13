"""Deterministic L2R completion guides and sibling diagnostics."""

from dataclasses import dataclass
from hashlib import blake2b
from math import exp
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..task import ACTIONS, EOS, MASK, PAD
from .boards import MODEL_HORIZON, MODEL_SIDE
from .evaluation import Proposal, fixed_ending


class Lookahead:
    """Sum base-model mass to depth h, with a Manhattan boundary value of one."""

    def __init__(self, board, proposal, endings, depth):
        self.board = board
        self.proposal = proposal
        self.endings = endings
        self.depth = depth
        self.root = (MASK,) * board.horizon
        self.cache = {}

    def cell(self, state, pos):
        maze = self.board.maze
        cell = maze.start
        for token in state[:pos]:
            if cell == maze.goal:
                return None
            cell = maze.moves[cell][token]
            if cell is None:
                return None
        return cell

    def __call__(self, states):
        pending, edges = set(), {}
        requested = [(state, self.depth) for state in states]

        def add(key):
            if key not in self.cache:
                pending.add(key)

        for key in requested:
            add(key)
        while pending:
            batch, pending = sorted(pending), set()
            model_keys, model_states, next_states = [], [], []
            for key in batch:
                if key in self.cache or key in edges:
                    continue
                state, depth = key
                if state == self.root:
                    # Conditioning on the fixed ending precedes the h action steps.
                    edges[key] = [(p, (fixed_ending(self.board.horizon, end), depth))
                                  for end, p in self.endings]
                    for _, child in edges[key]:
                        add(child)
                    continue
                end = state.index(EOS)
                pos = state.index(MASK) if MASK in state else end
                cell = self.cell(state, pos)
                goal, left = self.board.maze.goal, end - pos
                if cell is None:
                    self.cache[key] = 0.0
                    continue
                distance = abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])
                if left == 0 or cell == goal or distance > left or (left - distance) % 2:
                    self.cache[key] = float(left == 0 and cell == goal)
                    continue
                if depth == 0:
                    self.cache[key] = 1.0
                    continue
                children = [(token, (state[:pos] + (token,) + state[pos + 1:], depth - 1))
                            for token, dest in enumerate(self.board.maze.moves[cell]) if dest is not None]
                model_keys.append(key)
                model_states.append(state)
                next_states.append(children)
            rows = self.proposal.action_probs(model_states)
            for key, row, children in zip(model_keys, rows, next_states):
                edges[key] = [(row[token], child) for token, child in children]
                for _, child in edges[key]:
                    if child not in edges:
                        add(child)

        def mass(key):
            if key not in self.cache:
                self.cache[key] = sum(p * mass(child) for p, child in edges[key])
            return self.cache[key]

        values = [mass(key) for key in requested]
        if len(self.cache) > 150_000:
            self.cache.clear()
            self.proposal.action_cache.clear()
        return values


class Noisy:
    def __init__(self, board, exact, sigma, q):
        self.exact = exact
        self.board_key = board.key.encode()
        self.sigma = sigma
        self.q = q

    def __call__(self, states):
        values = []
        for state in states:
            digest = blake2b(self.board_key + bytes(state), digest_size=16).digest()
            rng = Random(int.from_bytes(digest, "big"))
            value = self.exact(state)
            if rng.random() < self.q:
                value = 0.0 if value else len(ACTIONS) ** -state.count(MASK)
            values.append(value * exp(self.sigma * rng.gauss(0.0, 1.0)))
        return values


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(MODEL_SIDE ** 2 + MODEL_HORIZON * (MASK + 1), 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, boards, states):
        tokens = F.one_hot(states.long(), num_classes=MASK + 1).flatten(1)
        return self.layers(torch.cat((boards.float(), tokens.float()), dim=1)).squeeze(1)


class Learned:
    def __init__(self, board, model):
        self.board = torch.tensor([board.features()], dtype=torch.float32)
        self.model = model

    @torch.inference_mode()
    def __call__(self, states):
        padded = [state + (PAD,) * (MODEL_HORIZON - len(state)) for state in states]
        logits = self.model(self.board.expand(len(states), -1), torch.tensor(padded))
        return logits.double().sigmoid().clamp_min(torch.finfo(torch.float64).tiny).tolist()


@dataclass(frozen=True)
class PotentialSpec:
    name: str
    depth: int = 0
    sigma: float = 0.0
    q: float = 0.0
    samples: int = 0

    def bind(self, board, proposal, endings, exact, learned):
        if self.samples:
            return Learned(board, learned[self.samples])
        if self.name == "exact":
            return exact.values
        if self.name == "const":
            return lambda states: [1.0] * len(states)
        if self.name.startswith("lookahead"):
            # Keep verifier work out of the sampler's proposal budget and cache.
            unbilled = Proposal(proposal.model, board, proposal.calls, row_counter="lookahead_rows")
            return Lookahead(board, unbilled, endings, self.depth)
        return Noisy(board, exact, self.sigma, self.q)


LEARNED_SIZES = (1_000, 10_000, 100_000)
EXACT = PotentialSpec("exact")
CONST = PotentialSpec("const")
PILOT_LOOKAHEAD_TIMING = PotentialSpec("lookahead-8", depth=8)
PILOT_POTENTIALS = (EXACT, CONST, PotentialSpec("lookahead-2", depth=2), PILOT_LOOKAHEAD_TIMING,
                    PotentialSpec("noisy-s1-q0", sigma=1.0),
                    PotentialSpec("noisy-s1-q0.2", sigma=1.0, q=0.2),
                    PotentialSpec("learned-10000", samples=10_000))
FULL_POTENTIALS = (
    EXACT, CONST,
    *(PotentialSpec(f"lookahead-{h}", depth=h) for h in (0, 1, 2, 4, 8)),
    *(PotentialSpec(f"noisy-s{s:g}-q{q:g}", sigma=s, q=q)
      for s in (0.25, 0.5, 1, 2) for q in (0, 0.05, 0.2)),
    *(PotentialSpec(f"learned-{n}", samples=n) for n in LEARNED_SIZES),
)


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def auc_score(values, positives):
    n_positive = int(positives.sum())
    n_negative = len(positives) - n_positive
    if not n_positive or not n_negative:
        return None
    return float((ranks(values)[positives].sum() - n_positive * (n_positive + 1) / 2)
                 / (n_positive * n_negative))


def potential_error(predict, families):
    """Families are (base probabilities, children, V*, is_terminal) at sampled parents."""
    epsilon, mismatch = [], []
    comparisons, auc_sum, false_zeros, positives = 0, 0.0, 0, 0
    all_exact, all_values = [], []
    states = list(dict.fromkeys(state for _, children, _, terminal in families
                                if not terminal for state in children))
    predictions = {}
    for start in range(0, len(states), 32):
        batch = states[start:start + 32]
        predictions.update(zip(batch, predict(batch)))
    for probs, children, exact, terminal in families:
        values = np.asarray(exact if terminal else [predictions[child] for child in children], dtype=float)
        exact = np.asarray(exact, dtype=float)
        true_weights, estimated = np.asarray(probs) * exact, np.asarray(probs) * values
        true_weights /= true_weights.sum()
        # Zero proposal mass means the approximate sampler terminates here.
        epsilon.append(float(np.abs(true_weights - estimated / estimated.sum()).sum() / 2)
                       if estimated.any() else 1.0)
        # Remove missing true mass before comparing the relative sibling weights.
        retained = (true_weights == 0) | (estimated > 0)
        remaining = true_weights[retained]
        if remaining.any():
            mismatch.append(float(np.abs(remaining / remaining.sum()
                                         - estimated[retained] / estimated.sum()).sum() / 2))
        if terminal:
            continue
        feasible = exact > 0
        n_positive = int(feasible.sum())
        n_pairs = n_positive * (len(feasible) - n_positive)
        if n_pairs:
            auc_sum += n_pairs * auc_score(values, feasible)
            comparisons += n_pairs
        positives += n_positive
        false_zeros += int((values[feasible] == 0).sum())
        all_exact.extend(exact)
        all_values.extend(values)
    truth_ranks, guide_ranks = ranks(all_exact), ranks(all_values)
    spearman = None
    if len(truth_ranks) and np.ptp(truth_ranks) and np.ptp(guide_ranks):
        spearman = (1.0 if np.array_equal(truth_ranks, guide_ranks)
                    else float(np.corrcoef(truth_ranks, guide_ranks)[0, 1]))
    return dict(epsilon=float(np.mean(epsilon)), epsilon_mis=float(np.mean(mismatch)) if mismatch else None,
                epsilon_mis_parents=len(mismatch), sibling_auc=auc_sum / comparisons if comparisons else None,
                child_false_zero_rate=false_zeros / positives if positives else None,
                spearman=spearman, parents=len(epsilon), sibling_pairs=comparisons, positive_children=positives)
