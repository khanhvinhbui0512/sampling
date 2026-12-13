"""Intermediate potentials on the completion-probability scale."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from math import exp, inf
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..task import ACTIONS, EOS, MASK, PAD, CompletionValue
from .boards import MODEL_HORIZON, MODEL_SIDE, draw_uniform


class Lookahead:
    """Follow the revealed prefix and h more slots, then ignore walls and tokens."""

    def __init__(self, maze, depth):
        if depth < 0:
            raise ValueError("Lookahead depth must be nonnegative.")
        self.maze = maze
        self.depth = depth
        self.exact = CompletionValue(maze) if depth == inf else None

        @lru_cache(maxsize=8192)
        def visit(cell, suffix, left):
            if cell == maze.goal:
                return (1.0 / MASK ** suffix.count(MASK)
                        if suffix and suffix[0] in (EOS, MASK)
                        and all(t in (PAD, MASK) for t in suffix[1:]) else 0.0)
            distance = sum(abs(a - b) for a, b in zip(cell, maze.goal))
            if distance >= len(suffix):
                return 0.0
            if left == 0:
                return 1.0
            token, rest = suffix[0], suffix[1:]
            if token == MASK:
                return sum(visit(dest, rest, left - 1) for dest in maze.moves[cell]
                           if dest is not None) / MASK
            if token in range(len(ACTIONS)) and maze.moves[cell][token] is not None:
                return visit(maze.moves[cell][token], rest, left - 1)
            return 0.0

        self.visit = visit

    def __call__(self, state):
        if self.exact is not None:
            return self.exact(state)
        prefix = state.index(MASK) if MASK in state else len(state)
        return self.visit(self.maze.start, tuple(state), prefix + self.depth)


class Noisy:
    def __init__(self, board, sigma, q):
        if sigma < 0 or not 0 <= q <= 1:
            raise ValueError("Expected sigma >= 0 and q in [0, 1].")
        self.exact = CompletionValue(board.maze)
        self.board_key = board.key.encode()
        self.sigma = sigma
        self.q = q

    def __call__(self, state):
        digest = blake2b(self.board_key + bytes(state), digest_size=16).digest()
        rng = Random(int.from_bytes(digest, "big"))
        value = self.exact(state)
        if rng.random() < self.q:
            value = 0.0 if value else MASK ** -state.count(MASK)
        return value * exp(self.sigma * rng.gauss(0.0, 1.0))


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
        padded = [tuple(state) + (PAD,) * (MODEL_HORIZON - len(state)) for state in states]
        logits = self.model(self.board.expand(len(states), -1), torch.tensor(padded))
        return logits.sigmoid().tolist()


@dataclass(frozen=True)
class PotentialSpec:
    name: str
    depth: int = 0
    sigma: float = 0.0
    q: float = 0.0
    samples: int = 0

    def bind(self, board, learned):
        if self.samples:
            return Learned(board, learned[self.samples])
        if self.name == "exact":
            scalar = CompletionValue(board.maze)
        elif self.name.startswith("lookahead"):
            scalar = Lookahead(board.maze, self.depth)
        else:
            scalar = Noisy(board, self.sigma, self.q)
        return lambda states: [scalar(state) for state in states]


LEARNED_SIZES = (1_000, 10_000, 100_000)
EXACT = PotentialSpec("exact")
PILOT_POTENTIALS = (EXACT, PotentialSpec("lookahead-2", depth=2),
                    PotentialSpec("noisy-s1-q0", sigma=1.0))
FULL_POTENTIALS = (
    EXACT,
    *(PotentialSpec(f"lookahead-{h}", depth=h) for h in (0, 1, 2, 4, 8)),
    *(PotentialSpec(f"noisy-s{s:g}-q{q:g}", sigma=s, q=q)
      for s in (0.25, 0.5, 1, 2) for q in (0.05, 0.2)),
    *(PotentialSpec(f"learned-{n}", samples=n) for n in LEARNED_SIZES),
)


def held_out_partials(board, pairs=32):
    """Pair a masked valid route with a corrupted version at the same mask level."""
    rng = Random(f"maze-v3/diagnostics/{board.key}")
    exact = CompletionValue(board.maze)
    states, targets = [], []
    for pair in range(pairs):
        route = draw_uniform(board, exact, rng)
        revealed = rng.randrange(1, board.horizon)
        positions = (list(range(revealed)) if pair % 2 == 0
                     else rng.sample(range(board.horizon), revealed))
        good = [MASK] * board.horizon
        for pos in positions:
            good[pos] = route[pos]
        corrupt = good.copy()
        for pos in rng.sample(positions, rng.randint(1, min(3, len(positions)))):
            corrupt[pos] = (good[pos] + rng.randrange(1, MASK)) % MASK
        states.extend((tuple(good), tuple(corrupt)))
        targets.extend((exact(good), exact(corrupt)))
    return states, targets


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def potential_error(predict, states, targets):
    values = np.asarray(predict(states), dtype=float)
    targets = np.asarray(targets, dtype=float)
    feasible = targets > 0
    positives = int(feasible.sum())
    negatives = len(feasible) - positives
    predicted_ranks, exact_ranks = ranks(values), ranks(targets)
    auc = ((predicted_ranks[feasible].sum() - positives * (positives + 1) / 2)
           / (positives * negatives)) if positives and negatives else None
    rho = None
    if np.ptp(predicted_ranks) and np.ptp(exact_ranks):
        rho = (1.0 if np.array_equal(predicted_ranks, exact_ranks)
               else float(np.corrcoef(predicted_ranks, exact_ranks)[0, 1]))
        rho = max(-1.0, min(1.0, rho))
    false_zeros = int((values[feasible] == 0).sum())
    return dict(auc=None if auc is None else float(auc), spearman=rho,
                epsilon=1.0 - (rho if rho is not None else 0.0),
                false_zero_rate=false_zeros / positives if positives else None,
                positives=positives, negatives=negatives)
